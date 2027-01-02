# SPDX-License-Identifier: Apache-2.0
"""Live maintenance and entry-point tests against isolated Memgraph workspaces."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_memgraph_integration import _wipe_workspace

from flambeau import FlambeauRuntime, PluginRegistry, cli
from flambeau.db import pool
from flambeau.lifecycle import jobs
from flambeau.schema import purge, runner
from flambeau.spi import in_bolt_write_tx
from flambeau.storage import unified

pytestmark = pytest.mark.integration


class Extension:
    def __init__(self, number, name, callback):
        self.step = runner.Migration(number, name, callback)

    def identities(self):
        return []

    def migrations(self):
        return [self.step]


def entry_points(*plugins):
    entries = [SimpleNamespace(load=lambda obj=plugin: obj) for plugin in plugins]
    return patch(
        "importlib.metadata.entry_points",
        return_value=SimpleNamespace(select=lambda **_: entries),
    )


async def test_cli_migration_history_survives_absent_and_late_plugins(ws, capsys):
    calls = []

    async def record(ctx):
        calls.append(ctx.workspace)
        return {}

    async def migrate(*flags):
        args = cli.build_parser().parse_args(["migrate", "--workspace", ws, *flags])
        assert await cli._run_async(args) == 0
        return json.loads(capsys.readouterr().out)

    first = Extension(10, "example.alpha", record)
    with entry_points(first):
        initial = await migrate("--discover-plugins")
        absent = await migrate()
        again = await migrate("--discover-plugins")
    assert calls == [ws]
    assert initial["applied"] == ["unified-chunks-and-facts", "example.alpha"]
    assert absent["after"] == again["after"] == 10
    assert initial["history"] == absent["history"] == again["history"]
    assert absent["skipped"] and again["skipped"]

    late = Extension(9, "example.older", record)
    other = Extension(10, "example.beta", record)
    with entry_points(other, first, late):
        added = await migrate("--discover-plugins")
    assert added["applied"] == ["example.older", "example.beta"]
    assert added["history"] == initial["history"] + added["applied"]
    assert added["after"] == 10 and calls == [ws] * 3

    with (
        entry_points(first, first),
        pytest.raises(ValueError, match="duplicate migration name"),
    ):
        await migrate("--discover-plugins")


async def test_pending_step_requires_its_plugin_and_resumes_without_replaying_peers(ws):
    calls = []

    async def alpha(ctx):
        calls.append("alpha")
        return {}

    async def beta(ctx):
        calls.append("beta")

        async def seed(tx):
            assert in_bolt_write_tx()
            await (
                await tx.run(f"MERGE (:`Example_{ctx.workspace}` {{id:'item'}})")
            ).consume()

        await ctx.write("example.seed", seed)
        if calls.count("beta") == 1:
            raise RuntimeError("interrupted after write")
        return {}

    registry = PluginRegistry()
    registry.register(Extension(10, "example.beta", beta))
    registry.register(Extension(10, "example.alpha", alpha))
    with pytest.raises(RuntimeError, match="interrupted"):
        await runner.run_migration(ws, plugins=registry)
    pending = await runner.read_state(ws)
    assert pending.in_progress and not pending.current
    assert pending.applied[-1] == "example.alpha" and pending.pending == "example.beta"
    with pytest.raises(runner.SchemaOutOfDate, match="example.beta"):
        await runner.run_migration(ws)
    with pytest.raises(runner.SchemaOutOfDate):
        await purge.purge_legacy_stores(ws)
    # Copy this fixture's complete node set into a fresh namespace. Rehearse
    # recovery against the copy and leave the interrupted original untouched.
    restored = f"copy_{uuid4().hex[:12]}"
    try:
        async with pool.get_session() as session:
            for label in ("Folder", "SchemaVersion", "Example"):
                await (
                    await session.run(
                        f"MATCH (n:`{label}_{ws}`) CREATE (c:`{label}_{restored}`) SET c=properties(n)"
                    )
                ).consume()
        resumed = await runner.run_migration(restored, plugins=registry)
        assert resumed.after.current and resumed.after.pending is None
        assert resumed.applied == ["example.beta"] and calls == [
            "alpha",
            "beta",
            "beta",
        ]
        assert await runner.MigrationContext(restored).read(
            f"MATCH (e:`Example_{restored}`) RETURN count(e) AS n"
        ) == [{"n": 1}]
        assert await runner.read_state(ws) == pending
    finally:
        await _wipe_workspace(restored)


async def test_schema_lease_excludes_competition_and_recovery_matches_owner(ws):
    started = asyncio.Event()
    release = asyncio.Event()
    owners = []

    async def wait_for_maintenance(ctx):
        owners.append(ctx.owner)
        started.set()
        await release.wait()
        return {}

    registry = PluginRegistry(
        schema_plugins=[Extension(10, "example.slow", wait_for_maintenance)]
    )
    await runner.run_migration(ws)
    worker = await jobs.admit(ws, "in-flight", owner="worker")
    with pytest.raises(runner.SchemaLeaseBusy, match="Drain active ingestion"):
        await runner.run_migration(ws, plugins=registry)
    assert not started.is_set()
    await jobs.abandon(worker, retry=False)
    task = asyncio.create_task(runner.run_migration(ws, plugins=registry))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        with pytest.raises(jobs.JobBusy):
            await jobs.admit(ws, "new", owner="worker")
        with pytest.raises(runner.SchemaLeaseBusy, match=owners[0]):
            await runner.run_migration(ws, plugins=registry)
    finally:
        release.set()
        await task
    assert (await runner.run_migration(ws, plugins=registry)).skipped
    assert len(owners) == 1

    # A restored copy can contain the lock left by a terminated process.
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (:`SchemaLease_{ws}` {{id:'lease',owner:'stopped'}})"
            )
        ).consume()
    with pytest.raises(runner.SchemaLeaseBusy, match="No matching"):
        await runner.run_migration(ws, recover_lease="wrong")
    with pytest.raises(runner.SchemaLeaseBusy, match="owner=stopped"):
        await runner.run_migration(ws)
    args = cli.build_parser().parse_args(
        ["migrate", "--workspace", ws, "--recover-lease", "stopped"]
    )
    assert await cli._run_async(args) == 0
    stale = runner.MigrationContext(ws, owner="stopped")
    with pytest.raises(runner.SchemaLeaseBusy, match="Lost"):
        await stale.write(
            "stale", lambda tx: pytest.fail("stale owner was allowed to write")
        )
    assert (await runner.run_migration(ws)).skipped


async def test_migration_dimension_matches_legacy_and_existing_indexes(ws, monkeypatch):
    monkeypatch.setenv("EMBEDDING_DIM", "7")
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (:`SourceGraphFact_{ws}` {{embedding:[1.0,0.0,0.0,0.0]}})"
            )
        ).consume()
    with pytest.raises(ValueError, match="expected 7, found 4"):
        await runner.run_migration(ws)
    resumed = await runner.run_migration(ws, embedding_dim=4)
    assert resumed.details["unified-chunks-and-facts"]["embedding_dim"] == 4
    with pytest.raises(ValueError, match="dimension 4, expected 7"):
        await runner.run_migration(ws)
    assert (await runner.read_state(ws)) == resumed.after


async def test_v8_document_without_generation_stays_visible_and_purge_checks_chunk_ids(
    ws,
):
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (d:`DocStatus_{ws}` {{id:'doc',status:'processed', chunks_list:$ids, chunks_count:1}})"
                f"-[:MEMBER_OF]->(:`Folder_{ws}` {{id:'main'}}) "
                "WITH d UNWIND ['active','retired'] AS cid "
                f"CREATE (:`Vec_{ws}_chunks` {{id:cid,full_doc_id:d.id, embedding:[1.0,0.0,0.0,0.0], "
                "content:'paper', __native_generation:'vector-only'})",
                ids=json.dumps(["active"]),
            )
        ).consume()
    report = await runner.run_migration(ws)
    assert report.details["unified-chunks-and-facts"]["chunks_migrated"] == 1
    _, lexical, _ = await unified.fast_snapshot_search(
        ws, "main", "paper", [1.0, 0.0, 0.0, 0.0], top_k=2
    )
    assert [(row["id"], row["gen"]) for row in lexical] == [("active", "legacy-v8")]
    preview = await purge.purge_legacy_stores(ws)
    assert preview["blocked"] == {}
    async with pool.get_session() as session:
        await (await session.run(f"MATCH (c:`Chunk_{ws}`) SET c.id='wrong'")).consume()
    blocked = await purge.purge_legacy_stores(
        ws, apply=True, confirm=preview["fingerprint"]
    )
    assert blocked["blocked"] == {"missing_v9_chunks": 1}
    assert blocked["nodes_freed"] == 0


async def test_cli_rechecks_chunk_content_after_preview_on_later_pages(ws, capsys):
    # Put the damaged document beyond the first 128-document inventory page.
    async with pool.get_session() as session:
        await (
            await session.run(
                "UNWIND $ids AS id "
                f"CREATE (:`DocStatus_{ws}` {{id:id, status:'processed', "
                "chunks_list:[id], chunks_count:1, __graph_deferred:true}), "
                f"(:`Vec_{ws}_chunks` {{id:id, full_doc_id:id, content:'paper', "
                "embedding:[1.0,0.0,0.0,0.0]})",
                ids=[f"doc{i:03}" for i in range(129)],
            )
        ).consume()
    await runner.run_migration(ws)

    async def run(*flags):
        args = cli.build_parser().parse_args(
            ["purge-legacy-stores", "--workspace", ws, *flags]
        )
        code = await cli._run_async(args)
        return code, json.loads(capsys.readouterr().out)

    code, preview = await run("--dry-run")
    assert code == 0 and preview["nodes"] == 129
    async with pool.get_session() as session:
        await (
            await session.run(
                f"MATCH (c:`Chunk_{ws}` {{id:'doc128'}}) REMOVE c.content"
            )
        ).consume()

    code, applied = await run("--apply", "--confirm", preview["fingerprint"])
    assert code == 3 and applied["nodes_freed"] == 0
    assert applied["blocked"] == {"missing_v9_chunks": 1}
    code, after = await run("--dry-run")
    assert code == 3 and after["targets"] == preview["targets"]


def test_serve_discovery_hooks_and_failed_cleanup_are_observable(
    workspace, monkeypatch, caplog
):
    ws = workspace
    events = []

    class Service:
        async def evaluate(self, doc_id, file_path, metadata, text):
            events.append(("evaluate", doc_id, metadata["decision"]))
            return metadata["decision"]

        async def prepare_scope(self, folder, scope, runtime):
            events.append(("prepare", folder, runtime.workspace))

        def doc_predicates(self, folder, scope, params):
            events.append(("predicate", folder))
            params["example_doc"] = "visible"
            return ["d.id = $example_doc"]

        async def record(self, kind, payload):
            events.append(("activity", kind, payload["workspace"]))
            raise RuntimeError("private message")

        async def before_commit_tx(self, tx, workspace, removed_doc_ids, folder):
            events.append(
                ("before", workspace, removed_doc_ids, folder, in_bolt_write_tx())
            )

        async def after_commit(self, workspace, removals):
            events.append(("after", workspace, sorted(removals), in_bolt_write_tx()))
            raise RuntimeError("private message")

        async def index_window(self, chunks, job):
            pytest.fail("Native indexing should use Memgraph")

        async def search_dense(self, folder, vector, top_k, filters):
            pytest.fail("Native search should use Memgraph")

        async def delete_docs(self, workspace, chunk_ids):
            events.append(("delete", workspace, chunk_ids, in_bolt_write_tx()))
            raise RuntimeError("private message")

    async def embed(self, texts):
        events.append(("embed", len(texts)))
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(FlambeauRuntime, "embed_texts", embed)
    with entry_points(Service):
        app = cli.create_discovered_app()
    with TestClient(app) as client:
        try:
            for doc_id, decision in (
                ("skipped", "park"),
                ("visible", "allow"),
                ("hidden", "allow"),
            ):
                response = client.post(
                    "/v2/documents",
                    json={
                        "document_id": doc_id,
                        "text": "Storage manual",
                        "metadata": {"decision": decision},
                    },
                )
                assert response.status_code == 200 and response.json()["status"] == (
                    "parked" if decision == "park" else "processed"
                )

            result = client.post(
                "/v2/retrieve", json={"query": "Storage", "strategy": "fast"}
            ).json()
            assert [row["document_id"] for row in result["sources"]] == ["visible"]
            chunk_id = result["sources"][0]["chunk_id"]
            removed = client.delete("/v2/documents/visible")
            assert (
                removed.status_code == 200
                and removed.json()["physically_deleted"] is True
            )
            assert removed.json()["hooks_status"] == "failed"
            assert client.delete("/v2/documents/visible").status_code == 404
            assert (
                "private message" not in removed.text
                and "private message" not in caplog.text
            )
            assert events == [
                ("evaluate", "skipped", "park"),
                ("evaluate", "visible", "allow"),
                ("embed", 1),
                ("activity", "document-ingested", ws),
                ("evaluate", "hidden", "allow"),
                ("embed", 1),
                ("activity", "document-ingested", ws),
                ("prepare", "main", ws),
                ("predicate", "main"),
                ("embed", 1),
                ("prepare", "main", ws),
                ("predicate", "main"),
                ("before", ws, ["visible"], "main", True),
                ("delete", ws, [chunk_id], False),
                ("after", ws, ["visible"], False),
                ("activity", "document-removed", ws),
            ]
        finally:
            client.portal.call(_wipe_workspace, ws)


async def _index_widths(ws):
    names = {
        unified.chunk_vector_index(ws),
        unified.fact_entity_vector_index(ws),
        unified.fact_relation_vector_index(ws),
    }
    return {
        row["index_name"]: row["dimension"]
        for row in await runner.MigrationContext(ws).read("SHOW VECTOR INDEX INFO")
        if row["index_name"] in names
    }


async def test_1_0_workspace_preserves_1024_embeddings_and_explicit_values_win(
    ws, monkeypatch, capsys
):
    from flambeau import FlambeauConfig

    monkeypatch.delenv("EMBEDDING_DIM")
    # Seed v9 as written by 1.0.0, without using the new runner.
    vec = [1.0] + [0.0] * 1023
    await unified.ensure_unified_indexes(ws, embedding_dim=1024)
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (:`SchemaVersion_{ws}` {{id:'schema', version:9, identity_revision:11, "
                "applied:['unified-chunks-and-facts']}), "
                f"(d:`DocStatus_{ws}` {{id:'legacy',status:'processed',file_path:'old.md',"
                "__native_generation:'g1', chunks_list:$ids, chunks_count:1})"
                f"-[:MEMBER_OF]->(:`Folder_{ws}` {{id:'main'}}), "
                f"(:`Chunk_{ws}` {{id:'old',doc_id:'legacy', gen:'g1',file_path:'old.md', "
                "content:'Old manual',embedding:$vec})",
                ids=json.dumps(["old"]),
                vec=vec,
            )
        ).consume()
    args = cli.build_parser().parse_args(["migrate", "--workspace", ws])
    assert await cli._run_async(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["embedding_dim"] == 1024 and report["skipped"]

    async def embed(texts):
        return [vec for _ in texts]

    # The HTTP service also builds this runtime from the environment.
    async with FlambeauRuntime(embed=embed) as runtime:
        assert runtime.config.embedding_dim == 1024
        result = await runtime.retrieve("manual", strategy="fast")
        assert result["sources"][0]["generation"] == "g1"
        assert (await runtime.ingest_text("New manual", doc_id="new"))[
            "status"
        ] == "processed"
    config = FlambeauConfig(workspace=ws)
    async with FlambeauRuntime(config, embed=embed) as runtime:
        assert runtime.config.embedding_dim == 1024 and config.embedding_dim == 1536
    with pytest.raises(ValueError, match="dimension 1024, expected 1536"):
        await FlambeauRuntime(
            FlambeauConfig(workspace=ws, embedding_dim=1536)
        ).initialize()
    monkeypatch.setenv("EMBEDDING_DIM", "1536")
    with pytest.raises(ValueError, match="dimension 1024, expected 1536"):
        await cli._run_async(args)
    with pytest.raises(ValueError, match="dimension 1024, expected 1536"):
        await FlambeauRuntime().initialize()
    widths = await _index_widths(ws)
    assert len(widths) == 3 and set(widths.values()) == {1024}


@pytest.mark.parametrize("source", ["new", "one_index", "data_only", "legacy_vectors"])
async def test_workspace_dimension_inference(ws, monkeypatch, source):
    monkeypatch.delenv("EMBEDDING_DIM")
    async with pool.get_session() as session:
        if source == "one_index":
            await (
                await session.run(
                    f"CREATE VECTOR INDEX `{unified.fact_relation_vector_index(ws)}` "
                    f"ON :`{unified.fact_relation_label(ws)}`(embedding) "
                    'WITH CONFIG {"dimension": 1024, "capacity": 64, "metric": "cos"}'
                )
            ).consume()
        if source in {"data_only", "legacy_vectors"}:
            label = (
                unified.fact_entity_label(ws)
                if source == "data_only"
                else f"SourceGraphFact_{ws}"
            )
            await (
                await session.run(
                    f"CREATE (:`{label}` {{id:'e',embedding:$vec}})", vec=[1.0] * 1024
                )
            ).consume()
    expected = 1536 if source == "new" else 1024
    report = await runner.run_migration(ws)
    assert report.embedding_dim == expected
    widths = await _index_widths(ws)
    assert len(widths) == 3 and set(widths.values()) == {expected}
    assert (await runner.run_migration(ws)).skipped


async def test_mixed_workspace_widths_fail_before_creating_another_index(
    ws, monkeypatch
):
    monkeypatch.delenv("EMBEDDING_DIM")
    async with pool.get_session() as session:
        for index, label, width in (
            (unified.chunk_vector_index(ws), unified.chunk_label(ws), 1024),
            (unified.fact_entity_vector_index(ws), unified.fact_entity_label(ws), 1536),
        ):
            await (
                await session.run(
                    f"CREATE VECTOR INDEX `{index}` ON :`{label}`(embedding) "
                    f'WITH CONFIG {{"dimension": {width}, "capacity": 64, "metric": "cos"}}'
                )
            ).consume()
    with pytest.raises(ValueError, match="dimension (1024|1536), expected (1024|1536)"):
        await runner.run_migration(ws)
    widths = await _index_widths(ws)
    assert len(widths) == 2 and set(widths.values()) == {1024, 1536}
    assert not (await runner.read_state(ws)).current
