# SPDX-License-Identifier: Apache-2.0
"""Live Memgraph 3.12.0 integration tests for standalone Flambeau."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from flambeau import FlambeauConfig, FlambeauRuntime, PluginRegistry
from flambeau.db import pool as _pool
from flambeau.lifecycle import jobs
from flambeau.schema import purge
from flambeau.spi import assert_outside_bolt_tx

pytestmark = [pytest.mark.integration]


async def _cleanup(ws: str) -> None:
    async with _pool.get_session() as s:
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
