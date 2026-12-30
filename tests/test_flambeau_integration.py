# SPDX-License-Identifier: Apache-2.0
"""Live Memgraph 3.12.0 integration tests for standalone Flambeau."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import numpy as np
import pytest

from flambeau import FlambeauConfig, FlambeauRuntime, PluginRegistry
from flambeau.db import pool as _pool
from flambeau.lifecycle import jobs
from flambeau.schema import purge, runner
from flambeau.storage import unified
from flambeau.spi import assert_outside_bolt_tx

pytestmark = [pytest.mark.integration]


async def _cleanup(ws: str) -> None:
    async with _pool.get_session() as s:
        for label in (f"Chunk_{ws}", f"FactEntity_{ws}", f"FactRelation_{ws}"):
            await (
                await s.run(
                    f"MATCH (n:`{label}`) REMOVE n:`{label}` WITH n DETACH DELETE n"
                )
            ).consume()
        await (
            await s.run(
                "MATCH (n) WHERE any(l IN labels(n) WHERE l ENDS WITH $suf OR l STARTS WITH $kv OR l STARTS WITH $vec) "
                "DETACH DELETE n",
                suf=f"_{ws}",
                kv=f"KV_{ws}_",
                vec=f"Vec_{ws}_",
            )
        ).consume()
        for row in [r async for r in await s.run("SHOW CONSTRAINT INFO")]:
            lbl = str(row["label"])
            if lbl.endswith(f"_{ws}") or lbl.startswith((f"KV_{ws}_", f"Vec_{ws}_")):
                props = ", ".join(f"n.`{p}`" for p in row["properties"])
                await (
                    await s.run(
                        f"DROP CONSTRAINT ON (n:`{lbl}`) ASSERT {props} IS UNIQUE"
                    )
                ).consume()
        for row in [r async for r in await s.run("SHOW INDEX INFO")]:
            itype = str(row["index type"])
            lbl = str(row["label"] or "").lstrip(":")
            if not (
                lbl.endswith(f"_{ws}") or lbl.startswith((f"KV_{ws}_", f"Vec_{ws}_"))
            ):
                continue
            if itype.startswith("label_text (name: "):
                name = itype.removeprefix("label_text (name: ").rstrip(")")
                await (await s.run(f"DROP TEXT INDEX `{name}`")).consume()
            elif itype == "label+property":
                for prop in row["property"] or []:
                    await (await s.run(f"DROP INDEX ON :`{lbl}`(`{prop}`)")).consume()
        for row in [r async for r in await s.run("SHOW VECTOR INDEX INFO")]:
            lbl = str(row["label"] or "").lstrip(":")
            if lbl.endswith(f"_{ws}") or lbl.startswith(f"Vec_{ws}_"):
                await (
                    await s.run(f"DROP VECTOR INDEX `{row['index_name']}`")
                ).consume()


@pytest.mark.asyncio
async def test_flambeau_end_to_end_live_memgraph(monkeypatch):
    ws = f"flb_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")

    hook_events: list[tuple[str, object]] = []

    class _ExternalVec:
        async def index_window(self, chunks, job):
            return []

        async def search_dense(self, folder, vector, top_k, filters):
            return []

        async def delete_docs(self, workspace, chunk_ids):
            # Must execute outside Bolt write tx!
            assert_outside_bolt_tx("test_delete_docs")
            hook_events.append(("ext_delete", list(chunk_ids)))

    class _DelHook:
        async def before_commit_tx(self, tx, workspace, removed_doc_ids, folder):
            hook_events.append(("before_commit", list(removed_doc_ids)))

        async def after_commit(self, workspace, removals):
            assert_outside_bolt_tx("test_after_commit")
            hook_events.append(("after_commit", sorted(removals)))

    plugins = PluginRegistry()
    plugins.register(_ExternalVec())
    plugins.register(_DelHook())

    async def embed(texts):
        return np.asarray(
            [
                (
                    [1.0, 0.0, 0.0, 0.0]
                    if ("AB-4821" in t or "KMS" in t)
                    else [0.0, 1.0, 0.0, 0.0]
                )
                for t in texts
            ],
            dtype=np.float32,
        )

    async def llm(prompt, system_prompt=None, stream=False, **kwargs):
        if "knowledge graph specialist" in str(system_prompt or "").lower():
            return (
                "entity<|#|>KMS<|#|>system<|#|>Key rotation.\n"
                "entity<|#|>HSM<|#|>hardware<|#|>Security module.\n"
                "relation<|#|>KMS<|#|>HSM<|#|>depends_on<|#|>KMS uses HSM.\n"
                "<|COMPLETE|>"
            )
        return "Rotation des clés KMS pour AB-4821 [1]."

    cfg = FlambeauConfig(workspace=ws, embedding_dim=4)
    rt = FlambeauRuntime(cfg, plugins=plugins, embed=embed, llm=llm)
    try:
        await rt.initialize()
        ing = await rt.ingest_text(
            "Procédure AB-4821 : rotation des clés KMS, œuvre critique.",
            doc_id="doc-fr",
            file_path="fr.md",
            allocation="now",
        )
        assert ing["chunks"] >= 1 and ing["facts"] >= 2

        # Diacritic ASCII query 'cles oeuvre' hits accented French via folded_terms!
        ret = await rt.retrieve("cles oeuvre AB-4821", strategy="auto", top_k=4)
        assert ret["meta"]["strategy_used"] == "fast"
        assert ret["sources"][0]["document_id"] == "doc-fr"

        ans = await rt.answer("Quelle procédure pour AB-4821 ?", strategy="fast")
        assert ans["status"] == "grounded"
        assert ans["sources"][0]["document_id"] == "doc-fr"

        # Multi-worker fenced lease check on real Memgraph clock.
        lease1 = await jobs.admit(ws, "doc-lease", owner="pod-a", ttl=60)
        assert lease1.fence == 1
        await jobs.dismiss(lease1)

        # Relational query escalates to deep graph via auto cascade!
        ret_rel = await rt.retrieve(
            "Quel lien entre KMS et HSM ?", strategy="auto", top_k=4
        )
        assert ret_rel["meta"]["strategy_used"] == "deep"
        assert ret_rel["meta"]["escalated"] is True
        assert ret_rel["sources"][0]["document_id"] == "doc-fr"

        # Offline purge-legacy-stores dry-run on clean v9 workspace.
        dry = await purge.purge_legacy_stores(ws, apply=False)
        assert dry["dry_run"] is True and dry["nodes"] == 0 and not dry["blocked"]

        # Atomic deletion + SPI outside Bolt tx verification + no HNSW crash.
        rems = await rt.delete_documents(["doc-fr"])
        assert rems["doc-fr"].physical is True
        assert [e[0] for e in hook_events] == [
            "before_commit",
            "ext_delete",
            "after_commit",
        ]

        ret_after = await rt.retrieve("cles AB-4821", strategy="fast", top_k=4)
        assert ret_after["passages"] == []
    finally:
        await rt.close()
        await _cleanup(ws)
        await _pool.close_driver()


def test_flambeau_fastapi_v2_http_and_cli_live_memgraph(monkeypatch):
    import asyncio

    from fastapi.testclient import TestClient

    from flambeau import FlambeauClient
    from flambeau.cli import build_parser
    from flambeau.server import create_app

    ws = f"flb_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")

    # CLI parser sanity (serve, migrate, purge-legacy-stores)
    parser = build_parser()
    assert parser.parse_args(["migrate", "--workspace", ws]).command == "migrate"
    assert (
        parser.parse_args(
            ["purge-legacy-stores", "--workspace", ws, "--dry-run"]
        ).dry_run
        is True
    )

    async def embed(texts):
        return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    async def llm(prompt, system_prompt=None, stream=False, **kwargs):
        if stream:

            async def _gen():
                yield "Rotation des clés KMS pour AB-4821 [1]."

            return _gen()
        return "Rotation des clés KMS pour AB-4821 [1]."

    rt = FlambeauRuntime(
        FlambeauConfig(workspace=ws, embedding_dim=4), embed=embed, llm=llm
    )
    app = create_app(runtime=rt)
    try:
        with TestClient(app) as tc:
            # Initialize on the TestClient portal's loop.
            tc.portal.call(rt.initialize)
            sdk = FlambeauClient(tc)
            assert sdk.health()["status"] == "ok"

            ing = sdk.ingest_text(
                "Procédure AB-4821 : rotation des clés KMS.",
                document_id="doc-http",
                file_path="http.md",
                allocation="deferred",
            )
            assert ing["document_id"] == "doc-http" and ing["chunks"] == 1

            ret = sdk.retrieve("cles AB-4821", strategy="fast")
            assert ret["sources"][0]["document_id"] == "doc-http"

            ans = sdk.answer(
                "Quelle procédure pour AB-4821 ?", strategy="fast", stream=False
            )
            assert ans["status"] == "grounded"

            events = list(
                sdk.answer(
                    "Quelle procédure pour AB-4821 ?", strategy="fast", stream=True
                )
            )
            assert events[0]["type"] == "delta"
            assert events[-1]["type"] == "done" and events[-1]["status"] == "grounded"

            resp = tc.delete("/v2/documents/doc-http")
            assert resp.status_code == 200 and resp.json()["physically_deleted"] is True

            tc.portal.call(rt.close)
            tc.portal.call(_cleanup, ws)
            tc.portal.call(_pool.close_driver)
    finally:
        asyncio.run(_pool.close_driver())


@pytest.fixture
async def publication_workspace(monkeypatch):
    ws = f"pub_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    try:
        yield ws
    finally:
        await _cleanup(ws)
        await _pool.close_driver()


async def _evidence(ws):
    """Include obsolete nodes in the snapshot so cleanup failures are visible."""
    read = runner.MigrationContext(ws).read
    docs = await read(
        f"MATCH (d:`DocStatus_{ws}`) RETURN d.id AS id, d.__native_generation AS gen, "
        "d.facts_gen AS facts_gen, d.facts_count AS facts, d.__graph_deferred AS deferred, "
        "d.__ingestion_job AS job"
    )
    chunks = await read(
        f"MATCH (c:`Chunk_{ws}`) RETURN c.gen AS gen, c.content AS text ORDER BY c.id"
    )
    facts = await read(
        f"MATCH (f:`FactEntity_{ws}`) RETURN f.gen AS gen, f.name AS name ORDER BY f.id "
        f"UNION ALL MATCH (f:`FactRelation_{ws}`) RETURN f.gen AS gen, f.keywords AS name ORDER BY f.id"
    )
    return docs, chunks, facts


async def _embed(texts):
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


async def test_inline_concurrency_deletion_and_shrinking_replacement(
    publication_workspace,
):
    ws = publication_workspace
    started, resume = asyncio.Event(), asyncio.Event()

    async def llm(prompt, **_kwargs):
        if "SLOW" in prompt:
            started.set()
            await resume.wait()
            name = "SLOW"
        else:
            name = "CURRENT"
        return f"entity<|#|>{name}<|#|>system<|#|>Owner.\n<|COMPLETE|>"

    config = FlambeauConfig(
        workspace=ws, embedding_dim=4, chunk_token_size=8, chunk_overlap_token_size=0
    )
    async with FlambeauRuntime(config, embed=_embed, llm=llm) as rt:
        initial = await rt.ingest_text("start", doc_id="d")
        old = asyncio.create_task(rt.ingest_text("SLOW", doc_id="d", allocation="now"))
        try:
            await asyncio.wait_for(started.wait(), 5)
            with pytest.raises(jobs.JobBusy):
                await rt.ingest_text("losing writer", doc_id="d")
            docs, chunks, facts = await _evidence(ws)
            assert docs[0]["job"]
            assert chunks == [{"gen": initial["generation"], "text": "start"}]
            assert facts == []
            assert (await rt.delete_documents(["d"]))["d"].physical
            assert await _evidence(ws) == ([], [], [])
            # Reuse the identifier while the old provider call is still in flight.
            current = await rt.ingest_text(" word" * 80, doc_id="d", allocation="now")
        finally:
            resume.set()
            await asyncio.gather(old, return_exceptions=True)
        with pytest.raises(jobs.LeaseLost):
            await old

        docs, chunks, facts = await _evidence(ws)
        assert current["chunks"] == len(chunks) == 10
        assert current["facts"] == len(facts) > 0
        assert docs[0]["gen"] == docs[0]["facts_gen"] == current["generation"]
        assert {row["gen"] for row in chunks + facts} == {current["generation"]}
        assert {f["name"] for f in facts} == {"CURRENT"}
        assert docs[0]["job"] is None
        assert not await jobs.has_active_jobs(ws)

        latest = await rt.ingest_text("short", doc_id="d", allocation="deferred")
        docs, chunks, facts = await _evidence(ws)
        assert chunks == [{"gen": latest["generation"], "text": "short"}]
        assert docs[0]["facts_gen"] is None and docs[0]["deferred"] is True
        assert docs[0]["facts"] == 0 and facts == []


async def test_unshare_and_cancel_prevent_publication(publication_workspace):
    ws = publication_workspace
    started, resume = asyncio.Event(), asyncio.Event()

    async def llm(prompt, **_kwargs):
        started.set()
        await resume.wait()
        return "<|COMPLETE|>"

    config = FlambeauConfig(workspace=ws, embedding_dim=4)
    async with FlambeauRuntime(config, embed=_embed, llm=llm) as rt:
        for folder in ("primary", "shared"):
            await rt.ingest_text("original", doc_id="d", folder=folder)
        original = await _evidence(ws)
        for action in ("unshare", "cancel"):
            started.clear()
            resume.clear()
            work = asyncio.create_task(
                rt.ingest_text("edited", doc_id="d", folder="shared", allocation="now")
            )
            try:
                await asyncio.wait_for(started.wait(), 5)
                if action == "unshare":
                    removed = await rt.delete_documents(["d"], folder="shared")
                    assert not removed["d"].physical
                    resume.set()
                    with pytest.raises(jobs.LeaseLost):
                        await work
                else:
                    work.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await work
            finally:
                resume.set()
                await asyncio.gather(work, return_exceptions=True)
            assert await _evidence(ws) == original
            assert not await jobs.has_active_jobs(ws)
            assert not await rt.delete_documents(["d"], folder="shared")
            if action == "cancel":
                assert (await jobs.queue_status(ws))[0]["state"] == "cancelled"


async def test_provider_failure_retry_and_history_with_real_openai_sdk(
    publication_workspace,
):
    import httpx
    import openai

    from flambeau.server import create_app

    ws = publication_workspace
    chats, batches = [], []
    fail = True

    def provider(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            batches.append(body["input"])
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "local",
                    "data": [
                        {
                            "object": "embedding",
                            "index": i,
                            "embedding": [1.0, 0.0, 0.0, 0.0],
                        }
                        for i in reversed(range(len(body["input"])))
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        assert request.url.path.endswith("/chat/completions")
        assert "history_messages" not in body and "response_format" not in body
        chats.append(body["messages"])
        if fail:
            return httpx.Response(500, json={"error": {"message": "provider-secret"}})
        answer = (
            "entity<|#|>KMS<|#|>system<|#|>Key rotation.\n"
            "entity<|#|>HSM<|#|>hardware<|#|>Security module.\n"
            "relation<|#|>KMS<|#|>HSM<|#|>depends_on<|#|>KMS uses HSM.\n"
            "<|COMPLETE|>"
        )
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
            },
        )

    config = FlambeauConfig(
        workspace=ws, embedding_dim=4, embedding_batch_num=2, max_gleaning=1
    )
    async with (
        FlambeauRuntime(config) as rt,
        openai.AsyncOpenAI(
            api_key="local",
            base_url="https://local.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),
        ) as sdk,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(runtime=rt)),
            base_url="http://test",
        ) as api,
    ):
        rt._clients.update(query=sdk, embedding=sdk)
        body = {"text": "KMS uses HSM", "allocation": "now"}
        error = await api.post("/v2/documents", json=body)
        assert error.status_code == 503 and "provider-secret" not in error.text
        assert await _evidence(ws) == ([], [], [])
        history = await jobs.queue_status(ws)
        assert history[0]["state"] == "failed"
        assert "provider-secret" not in str(history)
        assert not await jobs.has_active_jobs(ws)

        class BrokenSink:
            async def record(self, kind, payload):
                raise RuntimeError("Telemetry offline")

        rt.plugins.register(BrokenSink())
        fail = False
        response = await api.post("/v2/documents", json=body)
        assert response.status_code == 200 and response.json()["facts"] == 3
        assert [m["role"] for m in chats[-1]] == ["system", "user", "assistant", "user"]
        assert chats[-1][:2] == chats[-2]
        assert [len(batch) for batch in batches] == [1, 1, 2, 1]
        previous = await _evidence(ws)
        assert len(previous[0]) == len(previous[1]) == 1
        assert len(previous[2]) == 3
        fail = True
        body.update(document_id=response.json()["document_id"], text="replacement")
        error = await api.post("/v2/documents", json=body)
        assert error.status_code == 503
        assert await _evidence(ws) == previous
        assert not await jobs.has_active_jobs(ws)
        for stream in (False, True):
            error = await api.post(
                "/v2/answer",
                json={"query": "KMS", "strategy": "fast", "stream": stream},
            )
            assert error.status_code == 503 and "provider-secret" not in error.text


async def test_expired_inline_lease_and_write_rollback(
    publication_workspace, monkeypatch
):
    ws = publication_workspace
    config = FlambeauConfig(workspace=ws, embedding_dim=4)

    async def llm(prompt, **kwargs):
        return "entity<|#|>API<|#|>system<|#|>Interface.\n<|COMPLETE|>"

    async with FlambeauRuntime(config, embed=_embed, llm=llm) as rt:
        monkeypatch.setattr(jobs, "_INLINE_HISTORY", 2)
        with pytest.raises(ValueError, match="dimension"):
            await unified.ensure_unified_indexes(ws, embedding_dim=5)
        await rt.ingest_text("previous", doc_id="d", allocation="now")
        previous = await _evidence(ws)
        async with runner.schema_lease(ws):
            with pytest.raises(jobs.JobBusy):
                await rt.delete_documents(["d"])
            with pytest.raises(jobs.JobBusy):
                await rt.ingest_text("replacement", doc_id="d")
        assert await _evidence(ws) == previous
        write = unified.write_facts_v9

        async def fail_after_stamping(*args, **kwargs):
            await write(*args, **kwargs)
            raise RuntimeError("transaction aborted")

        with monkeypatch.context() as patch:
            patch.setattr(unified, "write_facts_v9", fail_after_stamping)
            with pytest.raises(RuntimeError, match="aborted"):
                await rt.ingest_text("replacement", doc_id="d", allocation="now")
        assert await _evidence(ws) == previous
        assert not await jobs.has_active_jobs(ws)

        # Simulate a crashed worker. Its in-memory text is unavailable to the queue.
        lease = await jobs._submit(ws, "d", "dead", "ingest", {}, 60, None, inline=True)
        async with _pool.get_session() as session:
            await (
                await session.run(
                    f"MATCH (j:`IngestionJob_{ws}` {{id:$id}}) SET j.lease_expires_at = 0",
                    id=lease.job_id,
                )
            ).consume()
        await rt.ingest_text("recovered", doc_id="d")
        assert await jobs.claim(ws, owner="other") is None
        with pytest.raises(jobs.LeaseLost):
            await jobs.complete(lease)
        assert not await jobs.has_active_jobs(ws)
        assert len(await jobs.queue_status(ws)) == 2


async def test_long_preparation_renews_lease_and_write_retry_reuses_vectors(
    publication_workspace, monkeypatch
):
    """A confirmed Bolt write conflict retries only the transaction."""
    ws = publication_workspace
    heartbeat_seen = asyncio.Event()
    real_heartbeat = jobs.heartbeat
    real_publish = jobs.publish_inline
    real_upsert = unified.upsert_chunks_v9
    calls = []

    async def heartbeat(*args, **kwargs):
        await real_heartbeat(*args, **kwargs)
        heartbeat_seen.set()

    async def publish(*args):
        return await real_publish(*args, ttl=3)

    async def embed(texts):
        calls.append("embed")
        await asyncio.wait_for(heartbeat_seen.wait(), 6)
        return await _embed(texts)

    async def upsert(*args, **kwargs):
        calls.append("upsert")
        result = await real_upsert(*args, **kwargs)
        if calls.count("upsert") == 1:
            raise RuntimeError("Cannot resolve conflicting transactions")
        return result

    monkeypatch.setattr(jobs, "heartbeat", heartbeat)
    monkeypatch.setattr(jobs, "publish_inline", publish)
    monkeypatch.setattr(unified, "upsert_chunks_v9", upsert)
    config = FlambeauConfig(workspace=ws, embedding_dim=4)
    async with FlambeauRuntime(config, embed=embed) as rt:
        result = await rt.ingest_text("one", doc_id="d")
        assert calls == ["embed", "upsert", "upsert"]
        docs, chunks, _ = await _evidence(ws)
        assert len(docs) == 1
        assert chunks == [{"gen": result["generation"], "text": "one"}]
        assert [job["state"] for job in await jobs.queue_status(ws)] == ["succeeded"]


async def test_busy_delete_claim_aborts_batch_before_effects(publication_workspace):
    ws = publication_workspace
    config = FlambeauConfig(workspace=ws, embedding_dim=4)
    effects = []

    class Observer:
        async def record(self, kind, payload):
            effects.append(kind)

        async def before_commit_tx(self, *args):
            effects.append("before")

        async def after_commit(self, *args):
            effects.append("after")

    async with FlambeauRuntime(config, embed=_embed) as rt:
        for did in ("a", "b"):
            await rt.ingest_text("shared text", doc_id=did)
        rt.plugins.register(Observer())
        async with _pool.get_session() as session:
            await (
                await session.run(
                    f"MATCH (d:`DocStatus_{ws}` {{id:'b'}}) SET d.__delete_claim='busy'"
                )
            ).consume()
        with pytest.raises(jobs.JobBusy):
            await rt.delete_documents(["a", "b"])
        assert effects == []
        memberships = await runner.MigrationContext(ws).read(
            f"MATCH (d:`DocStatus_{ws}`)-[:MEMBER_OF]->(:`Folder_{ws}`) "
            "RETURN d.id AS id ORDER BY id"
        )
        assert memberships == [{"id": "a"}, {"id": "b"}]
        assert len((await _evidence(ws))[1]) == 2


async def test_colliding_chunk_and_fact_ids_cannot_transfer_ownership(
    publication_workspace,
):
    ws = publication_workspace
    config = FlambeauConfig(workspace=ws, embedding_dim=4)

    def chunker(tokenizer, text, *_args):
        return [{"content": text, "chunk_id": "a-b-000", "chunk_order_index": 0}]

    async with FlambeauRuntime(config, embed=_embed) as rt:
        rt.chunking_func = chunker
        first = await rt.ingest_text("original", doc_id="a")
        await unified.write_facts_v9(
            ws,
            "a",
            first["generation"],
            entities=[{"id": "shared", "name": "original"}],
            relations=[],
        )
        expected = await _evidence(ws)
        with pytest.raises(jobs.JobBusy):
            await rt.ingest_text("other", doc_id="a-b")
        with pytest.raises(unified.OwnershipConflict):
            await unified.write_facts_v9(
                ws,
                "a-b",
                "other",
                entities=[{"id": "shared", "name": "other"}],
                relations=[],
            )
        assert await _evidence(ws) == expected
        assert not await jobs.has_active_jobs(ws)


def test_http_legacy_id_with_spaces_survives_update_delete_and_recreation(monkeypatch):
    from functools import partial

    from fastapi.testclient import TestClient

    from flambeau import FlambeauClient
    from flambeau.server import create_app

    ws = f"spaces_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    rt = FlambeauRuntime(FlambeauConfig(workspace=ws, embedding_dim=4), embed=_embed)
    did = " Guide  2025 "
    with TestClient(create_app(runtime=rt)) as client:
        try:
            client.portal.call(rt.initialize)
            # Seed an existing ID without passing through HTTP validators.
            first = client.portal.call(partial(rt.ingest_text, "old", doc_id=did))
            sdk = FlambeauClient(client)
            sdk.ingest_text("neighbor", document_id=did.strip())
            new = sdk.ingest_text(
                "current", document_id=did, file_path=" plan 2025.md "
            )
            assert (
                new["document_id"] == did and new["generation"] != first["generation"]
            )
            for selector in (did, " plan 2025.md "):
                got = sdk.retrieve("current", docs=[selector], strategy="fast")
                assert got["doc_generations"] == {did: new["generation"]}
                assert [p["text"] for p in got["passages"]] == ["current"]

            assert sdk.delete_document(did)["physically_deleted"] is True
            assert not sdk.retrieve("current", docs=[did])["passages"]
            assert sdk.retrieve("neighbor", docs=[did.strip()])["passages"]
            restored = client.post(
                "/v2/documents", json={"text": "restored", "document_id": did}
            )
            assert restored.status_code == 200 and restored.json()["document_id"] == did
            assert restored.json()["generation"] != new["generation"]
            deleted = client.delete("/v2/documents/%20Guide%20%202025%20")
            assert deleted.status_code == 200 and deleted.json()["document_id"] == did
            assert sdk.retrieve("neighbor", docs=[did.strip()])["passages"]
        finally:
            client.portal.call(rt.close)
            client.portal.call(_cleanup, ws)
            client.portal.call(_pool.close_driver)
