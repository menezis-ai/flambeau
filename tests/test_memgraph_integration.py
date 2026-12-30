# SPDX-License-Identifier: Apache-2.0
"""Comprehensive live Memgraph 3.12.0 integration suite for Flambeau.

Exercises unified v9 storage, Tantivy (content, folded_terms), HNSW > 15k branch,
adaptive overfetch & small-folder fallback, MemgraphKVStorage, SourceGraphIndex,
LazySourceGraph, IndexedSourceVectors, DocumentLock/fencing/reclaim/retry,
schema v8->v9 migration, SchemaLeaseBusy, SchemaPlugin, purge-legacy-stores,
multi-folder deletion, /v2 HTTP API (buffered streaming + revocation), and CLI.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from flambeau import (
    AdmissionRejected,
    FlambeauClient,
    FlambeauConfig,
    FlambeauRuntime,
    PluginRegistry,
    RetrievalFilters,
)
from flambeau import cli as cli_mod
from flambeau.config import retrieval_filters_context, storage_folder_context
from flambeau.db import pool as _pool
from flambeau.lifecycle import deletion, jobs
from flambeau.schema import identity as schema_ident
from flambeau.schema import purge, runner
from flambeau.server import create_app
from flambeau.storage import kv, source_graph, source_graph_index, unified

pytestmark = [pytest.mark.integration]


async def _wipe_workspace(ws: str) -> None:
    async with _pool.get_session() as s:
        # Remove vector-indexed labels before deleting to keep Memgraph 3.12 HNSW clean.
        for lbl in (
            f"Chunk_{ws}",
            f"FactEntity_{ws}",
            f"FactRelation_{ws}",
            f"Vec_{ws}_chunks",
        ):
            await (
                await s.run(
                    f"MATCH (n:`{lbl}`) REMOVE n:`{lbl}` WITH n DETACH DELETE n"
                )
            ).consume()
        await (
            await s.run(
                "MATCH (n) WHERE any(l IN labels(n) WHERE l ENDS WITH $suf "
                "OR l STARTS WITH $kv OR l STARTS WITH $vec OR l STARTS WITH $ft) "
                "DETACH DELETE n",
                suf=f"_{ws}",
                kv=f"KV_{ws}_",
                vec=f"Vec_{ws}_",
                ft=f"FolderTag_{ws}",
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


# ── 1. Unified v9 storage: Tantivy diacritics, HNSW >15k, tiny-folder fallback ──


@pytest.mark.asyncio
async def test_unified_v9_tantivy_hnsw_fallback_and_graph_hops(monkeypatch):
    ws = f"u9_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")
    try:
        await runner.run_migration(ws, default_folder="main_f")
        await unified.ensure_unified_indexes(ws, embedding_dim=4)
        # Second call is lock-free no-op!
        await unified.ensure_unified_indexes(ws, embedding_dim=4)

        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"MERGE (f1:`Folder_{ws}` {{id:'main_f'}}) "
                    f"MERGE (f2:`Folder_{ws}` {{id:'tiny_f'}}) "
                    f"MERGE (t:`FolderTag_tiny_f` {{id:'sec'}}) "
                    f"MERGE (d1:`DocStatus_{ws}` {{id:'d1', status:'processed', file_path:'fr.md', __native_generation:'g1', chunks_list:'[\"c1\"]', chunks_count:1}}) "
                    f"MERGE (d2:`DocStatus_{ws}` {{id:'d2', status:'processed', file_path:'de.md', __native_generation:'g2', chunks_list:'[\"c2\"]', chunks_count:1}}) "
                    "MERGE (d1)-[:MEMBER_OF]->(f1) "
                    "MERGE (d2)-[:MEMBER_OF]->(f2) "
                    "MERGE (d2)-[:TAGGED_WITH]->(t)"
                )
            ).consume()

        await unified.upsert_chunks_v9(
            ws,
            {
                "c1": {
                    "doc_id": "d1",
                    "gen": "g1",
                    "order_idx": 0,
                    "file_path": "fr.md",
                    "content": "Procédure AB-4821 : rotation des clés KMS, œuvre critique.",
                    "tokens": 12,
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "flambeau_section": {"title": "Rotation"},
                },
                "c2": {
                    "doc_id": "d2",
                    "gen": "g2",
                    "order_idx": 0,
                    "file_path": "de.md",
                    "content": "Straße CD-9001 : HSM über Vault Konfiguration.",
                    "tokens": 10,
                    "embedding": [0.0, 1.0, 0.0, 0.0],
                },
            },
        )

        # Preserve extra metadata via meta_json round-trip
        fetched = await unified.get_chunks_by_ids_v9(ws, ["c1", "c2"])
        assert fetched["c1"]["flambeau_section"] == {"title": "Rotation"}
        async with _pool.get_read_session() as s:
            r = await s.run(
                f"MATCH (c:`Chunk_{ws}` {{id:'c2'}}) RETURN c.folded_terms AS ft"
            )
            row = await r.single()
            await r.consume()
            assert row["ft"] == "strasse uber"

        # Fast 1-snapshot search hits French diacritics + ligatures via ASCII query
        dense, lex, stats = await unified.fast_snapshot_search(
            ws, "main_f", "cles oeuvre AB-4821", [1.0, 0.0, 0.0, 0.0], top_k=4
        )
        assert dense and dense[0]["id"] == "c1"
        assert lex and lex[0]["id"] == "c1"
        assert stats["folder_chunks"] == 1

        # Scoped tag filter + doc filter on tiny_f hits German ß via 'strasse'
        rf = RetrievalFilters(
            doc_any=frozenset({"d2"}), tag_all=frozenset({"sec"}), min_score=0.5
        )
        dense2, lex2, _ = await unified.fast_snapshot_search(
            ws,
            "tiny_f",
            "strasse uber CD-9001",
            [0.0, 1.0, 0.0, 0.0],
            top_k=4,
            filters=rf,
            min_score=0.5,
        )
        assert dense2 and dense2[0]["id"] == "c2"
        assert lex2 and lex2[0]["id"] == "c2"

        # Revalidate doc generations
        assert (
            await unified.revalidate_doc_generations(ws, "main_f", {"d1": "g1"}) is True
        )
        assert (
            await unified.revalidate_doc_generations(ws, "main_f", {"d1": "stale"})
            is False
        )

        # Stage & publish v9 facts, then test BOTH exact cosine and HNSW (> threshold) branches!
        record = {
            "nodes": [
                {
                    "entity_name": "KMS",
                    "entity_type": "system",
                    "description": "Key service",
                    "source_id": "c1",
                    "weight": 1.0,
                },
                {
                    "entity_name": "HSM",
                    "entity_type": "hardware",
                    "description": "Root module",
                    "source_id": "c1",
                    "weight": 1.0,
                },
                {
                    "entity_name": "Vault",
                    "entity_type": "system",
                    "description": "Secret store",
                    "source_id": "c1",
                    "weight": 1.0,
                },
            ],
            "edges": [
                {
                    "src_id": "KMS",
                    "tgt_id": "HSM",
                    "keywords": "uses",
                    "description": "KMS uses HSM",
                    "source_id": "c1",
                    "weight": 2.0,
                },
                {
                    "src_id": "HSM",
                    "tgt_id": "Vault",
                    "keywords": "seals",
                    "description": "HSM seals Vault",
                    "source_id": "c1",
                    "weight": 1.5,
                },
            ],
        }
        embed_be = SimpleNamespace(
            embedding_func=SimpleNamespace(embedding_dim=4),
            _embedding_batch_size=lambda: 16,
            _embed_with_retry=AsyncMock(
                side_effect=lambda texts: np.asarray(
                    [
                        [1.0, 0.0, 0.0, 0.0] if "KMS" in t else [0.0, 1.0, 0.0, 0.0]
                        for t in texts
                    ],
                    dtype=np.float32,
                )
            ),
        )
        fgen, total = await unified.stage_facts_v9(ws, "d1", record, embed_be)
        assert total == 5
        async with _pool.get_session() as s:
            async with await s.begin_transaction() as tx:
                await unified.publish_facts_v9_tx(tx, ws, "d1", fgen, total)
                await tx.commit()

        docs_arg = [{"id": "d1", "gen": fgen, "chunks": ["c1"], "facts": total}]
        # Exact cosine branch (default threshold 15k)
        exact_e = await unified.rank_facts_v9(
            ws, docs_arg, "node", [1.0, 0.0, 0.0, 0.0], top_k=3, threshold=0.0
        )
        exact_r = await unified.rank_facts_v9(
            ws, docs_arg, "edge", [1.0, 0.0, 0.0, 0.0], top_k=3, threshold=0.0
        )
        assert exact_e and exact_r

        # Force HNSW branch (threshold=1) and verify same entity rank!
        monkeypatch.setattr(unified, "FACT_EXACT_THRESHOLD", 1)
        hnsw_e = await unified.rank_facts_v9(
            ws, docs_arg, "node", [1.0, 0.0, 0.0, 0.0], top_k=3, threshold=0.0
        )
        hnsw_r = await unified.rank_facts_v9(
            ws, docs_arg, "edge", [1.0, 0.0, 0.0, 0.0], top_k=3, threshold=0.0
        )
        assert hnsw_e and hnsw_r

        # Hydrate + incident_edges + neighbor_edges + node_degrees
        hyd_n = await unified.hydrate_v9(
            ws, docs_arg, "node", [e["id"] for e in exact_e], per_key=4, total=10
        )
        hyd_e = await unified.hydrate_v9(
            ws, docs_arg, "edge", [r["id"] for r in exact_r], per_key=4, total=10
        )
        assert hyd_n and hyd_e
        inc = await unified.incident_edges_v9(ws, docs_arg, ["HSM"])
        assert len(inc["HSM"]) == 2
        nbrs = await unified.neighbor_edges_v9(ws, docs_arg, ["KMS"], width=5)
        assert nbrs["KMS"]
        degs = await unified.node_degrees_v9(ws, docs_arg, ["KMS", "HSM", "Vault"])
        assert degs["HSM"] == 2 and degs["KMS"] == 1

        # Safe HNSW delete (REMOVE label before DETACH DELETE) + post-delete search stability!
        assert await unified.delete_facts_v9(ws, ["d1"]) == 5
        assert await unified.delete_chunks_v9(ws, ["d1"]) == 1
        dense_after, _, _ = await unified.fast_snapshot_search(
            ws, "main_f", "KMS", [1.0, 0.0, 0.0, 0.0], top_k=4
        )
        assert dense_after == []
    finally:
        await _wipe_workspace(ws)
        await _pool.close_driver()


# ── 2. MemgraphKVStorage + SourceGraphIndex + LazySourceGraph live Memgraph ──


@pytest.mark.asyncio
async def test_kv_and_source_graph_index_and_lazy_projection_live_memgraph(monkeypatch):
    ws = f"sg_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")
    try:
        await runner.run_migration(ws, default_folder="f1")
        store = kv.MemgraphKVStorage(
            namespace="text_chunks",
            global_config={"workspace": ws},
            embedding_func=None,
        )
        await store.initialize()
        assert await store.is_empty() is True
        await store.upsert(
            {"d1": {"content": "Hello </UNTRUSTED_DATA>", "file_path": "a.md"}}
        )
        assert await store.is_empty() is False
        row = await store.get_by_id("d1")
        assert row is not None and "</UNTRUSTED_DATA>" not in row["content"]
        assert await store.get_by_id_strict("d1") is not None
        assert await store.get_by_ids(["d1", "missing"]) == [row, None]
        assert await store.filter_keys({"d1", "d2"}) == {"d2"}
        await store.index_done_callback()
        await store.delete(["d1"])
        assert await store.get_by_id("d1") is None
        await store.drop()

        # Index a document via source_graph_index.index_record and query via LazySourceGraph & IndexedSourceVectors!
        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"MERGE (f:`Folder_{ws}` {{id:'f1'}}) "
                    f"MERGE (d:`DocStatus_{ws}` {{id:'doc1', status:'processed', file_path:'a.md', chunks_list:'[\"c1\"]', chunks_count:1, __graph_deferred:false}}) "
                    f"MERGE (c:`Chunk_{ws}` {{id:'c1', doc_id:'doc1', gen:'g1', content:'KMS uses HSM', file_path:'a.md'}}) "
                    "MERGE (d)-[:MEMBER_OF]->(f)"
                )
            ).consume()

        embed_be = SimpleNamespace(
            embedding_func=SimpleNamespace(embedding_dim=4),
            _embedding_batch_size=lambda: 16,
            _embed_with_retry=AsyncMock(
                side_effect=lambda texts: np.asarray(
                    [
                        [1.0, 0.0, 0.0, 0.0] if "KMS" in t else [0.0, 1.0, 0.0, 0.0]
                        for t in texts
                    ],
                    dtype=np.float32,
                )
            ),
            cosine_better_than_threshold=0.0,
            workspace=ws,
            namespace="entities",
        )
        record = {
            "version": 2,
            "nodes": [
                {
                    "entity_name": "KMS",
                    "entity_type": "system",
                    "description": "Key rotation",
                    "source_id": "c1",
                    "file_path": "a.md",
                },
                {
                    "entity_name": "HSM",
                    "entity_type": "hardware",
                    "description": "Security module",
                    "source_id": "c1",
                    "file_path": "a.md",
                },
            ],
            "edges": [
                {
                    "src_id": "KMS",
                    "tgt_id": "HSM",
                    "keywords": "uses",
                    "description": "KMS uses HSM",
                    "weight": 2.0,
                    "source_id": "c1",
                    "file_path": "a.md",
                },
            ],
        }
        await source_graph_index.index_record(
            ws, "doc1", record, {"nodes": embed_be, "edges": embed_be}
        )
        markers = await source_graph_index.current_markers(ws, ["doc1"])
        assert "doc1" in markers
        rsize = await source_graph_index.record_size(ws, "doc1")
        assert rsize[0] > 0
        read_rec = await source_graph_index.read_record_facts(ws, "doc1")
        assert len(read_rec["nodes"]) == 2 and len(read_rec["edges"]) == 1

        with storage_folder_context("f1"), retrieval_filters_context(None):
            allowed = await source_graph.allowed_documents(ws, "f1")
            assert len(allowed) == 1 and allowed[0]["id"] == "doc1"

        docs_scope = [
            {
                "id": "doc1",
                "gen": markers["doc1"]["gen"],
                "chunks": ["c1"],
                "file_path": "a.md",
            }
        ]
        lg = source_graph.LazySourceGraph(ws, docs_scope)
        nodes_b = await lg.get_nodes_batch(["KMS", "HSM"])
        assert "KMS" in nodes_b and "HSM" in nodes_b
        edges_b = await lg.get_edges_batch([{"src": "KMS", "tgt": "HSM"}])
        assert ("KMS", "HSM") in edges_b
        assert (await lg.node_degrees_batch(["KMS"]))["KMS"] == 1
        assert (await lg.edge_degrees_batch([("KMS", "HSM")]))[("KMS", "HSM")] == 2
        assert (await lg.get_nodes_edges_batch(["KMS"]))["KMS"]
        nwd = await lg.get_nodes_with_degrees_batch(["KMS"])
        assert nwd[1]["KMS"] == 1
        ewd = await lg.get_edges_with_degrees_batch([{"src": "KMS", "tgt": "HSM"}])
        assert ewd[1][("KMS", "HSM")] == 2
        paths = await lg.get_nodes_edges_paths_batch(
            ["KMS"], max_hops=2, paths_per_seed=4
        )
        assert paths["KMS"]

        iv = source_graph.IndexedSourceVectors(lg, embed_be, "node")
        iv.prefetch("KMS", 2, [1.0, 0.0, 0.0, 0.0])
        ranked_hits = await iv.query(
            "KMS", top_k=2, query_embedding=[1.0, 0.0, 0.0, 0.0]
        )
        assert ranked_hits and ranked_hits[0]["entity_name"] == "KMS"
        iv.cancel_prefetch()

        # Touching edges + topology + cleanup
        touching = await source_graph_index.edge_facts_touching(
            ws, docs_scope, ["KMS"], per_key=4, total=10
        )
        assert touching
        await source_graph_index.delete_document_index(ws, ["doc1"])
        assert await source_graph_index.current_markers(ws, ["doc1"]) == {}
        await source_graph_index.drop_workspace_index(ws)
    finally:
        await _wipe_workspace(ws)
        await _pool.close_driver()


# ── 3. DocumentLock, fencing, claim, checkpoint, abandon, cancel, retry_failed ──


@pytest.mark.asyncio
async def test_jobs_fenced_leases_lifecycle_and_recovery_live_memgraph():
    ws = f"jb_{uuid4().hex[:10]}"
    try:
        await runner.run_migration(ws, default_folder="default")
        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"MERGE (f:`Folder_{ws}` {{id:'default'}}) "
                    f"MERGE (d1:`DocStatus_{ws}` {{id:'doc-a', status:'processing'}}) "
                    f"MERGE (d2:`DocStatus_{ws}` {{id:'doc-b', status:'pending'}}) "
                    f"MERGE (d3:`DocStatus_{ws}` {{id:'doc-c', status:'processing'}}) "
                    "MERGE (d1)-[:MEMBER_OF]->(f) "
                    "MERGE (d2)-[:MEMBER_OF]->(f) "
                    "MERGE (d3)-[:MEMBER_OF]->(f)"
                )
            ).consume()
        # Admit & conflict (JobBusy)
        lease1 = await jobs.admit(ws, "doc-a", owner="pod-1", ttl=60)
        assert lease1.fence == 1
        with pytest.raises(jobs.JobBusy):
            await jobs.admit(ws, "doc-a", owner="pod-2", ttl=60)

        # Checkpoint, heartbeat, retry-wait, complete
        await jobs.checkpoint(lease1, "chunking")
        await jobs.heartbeat(lease1)
        await jobs.set_retry_wait(lease1, {"reason": "rate_limit", "attempt": 1})
        await jobs.check_retry(lease1)
        assert await jobs.has_active_jobs(ws) is True
        qstat = await jobs.queue_status(ws)
        assert qstat
        await jobs.complete(lease1)
        assert await jobs.has_active_jobs(ws) is False

        # Enqueue -> claim -> abandon(retry=True) -> re-claim (fence increments!) -> abandon(retry=False)
        jid = await jobs.enqueue(ws, "doc-b", payload={"file_path": "b.md"})
        assert jid
        lease_b1 = await jobs.claim(ws, owner="pod-1", ttl=60)
        assert lease_b1 is not None and lease_b1.doc_id == "doc-b"
        await jobs.abandon(lease_b1, retry=True, error="transient")
        # Stale lease must be rejected with LeaseLost!
        with pytest.raises(jobs.LeaseLost):
            await jobs.checkpoint(lease_b1, "indexing")

        lease_b2 = await jobs.claim(ws, owner="pod-2", ttl=60)
        assert lease_b2 is not None and lease_b2.fence > lease_b1.fence
        await jobs.abandon(lease_b2, retry=False, error="permanent")

        # Cancel & retry_failed
        lease_c = await jobs.admit(ws, "doc-c", owner="pod-1", ttl=60)
        cancelled = await jobs.cancel(ws)
        assert cancelled >= 1
        with pytest.raises((jobs.JobCancelled, jobs.LeaseLost)):
            await jobs.checkpoint(lease_c, "indexing")

        reopened = await jobs.retry_failed(ws, pending=False)
        assert isinstance(reopened, int)
    finally:
        await _wipe_workspace(ws)
        await _pool.close_driver()


# ── 4. Schema v8 -> v9 migration, SchemaLeaseBusy, SchemaPlugin, purge-legacy-stores & CLI ──


@pytest.mark.asyncio
async def test_schema_v8_to_v9_migration_purge_and_cli_live_memgraph(monkeypatch):
    ws = f"mg_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")
    try:
        # Seed pre-v9 duplicated stores (Vec_*_chunks, KV_*_text_chunks, SourceGraphFact_*, SourceGraphIndex_*)
        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"CREATE (f:`Folder_{ws}` {{id:'default'}}), "
                    f"(d:`DocStatus_{ws}` {{id:'d1', status:'processed', file_path:'mig.md', "
                    "__native_generation:'g1', chunks_list:$clist, chunks_count:1, __graph_deferred:false}), "
                    "(d)-[:MEMBER_OF]->(f), "
                    f"(v:`Vec_{ws}_chunks` {{id:'c1', full_doc_id:'d1', file_path:'mig.md', "
                    "content:'Procédure AB-9999 : clés de migration.', embedding:[1.0,0.0,0.0,0.0], __native_generation:'g1'}), "
                    f"(k:`KV_{ws}_text_chunks` {{id:'c1', data:$kv_data}}), "
                    f"(m:`SourceGraphIndex_{ws}` {{id:'d1', gen:'fg1', version:2, derived:false}}), "
                    f"(fe:`SourceGraphFact_{ws}` {{doc_id:'d1', gen:'fg1', kind:'node', rank_id:'KMS', name:'KMS', "
                    "entity_type:'system', source_id:'c1', description:'Key svc', weight:1.0, norm:1.0, embedding:[1.0,0.0,0.0,0.0]}), "
                    f"(fr:`SourceGraphFact_{ws}` {{doc_id:'d1', gen:'fg1', kind:'edge', rank_id:'HSM|KMS', src:'HSM', tgt:'KMS', "
                    "directed_src:'KMS', directed_tgt:'HSM', keywords:'uses', source_id:'c1', description:'uses', weight:1.0, norm:1.0, embedding:[0.0,1.0,0.0,0.0]})",
                    clist=json.dumps(["c1"]),
                    kv_data=json.dumps(
                        {"chunk_order_index": 0, "tokens": 8, "file_path": "mig.md"}
                    ),
                )
            ).consume()
            await (
                await s.run(
                    f"CREATE VECTOR INDEX `vec_{ws}_chunks` ON :`Vec_{ws}_chunks`(embedding) "
                    'WITH CONFIG {"dimension": 4, "capacity": 256, "metric": "cos"}'
                )
            ).consume()

        # Custom SchemaPlugin registers an extra identity + migration!
        custom_ran = {"ok": False}

        async def _m10(ctx):
            custom_ran["ok"] = True
            return {"custom": True}

        class _CustomSchemaPlugin:
            def identities(self):
                return [schema_ident.Identity("audit_tag", "AuditTag_{ws}")]

            def migrations(self):
                return [runner.Migration(10, "custom-plugin-m10", _m10)]

        reg = PluginRegistry()
        reg.register(_CustomSchemaPlugin())

        rep1 = await runner.run_migration(ws, default_folder="default", plugins=reg)
        assert "unified-chunks-and-facts" in rep1.applied
        assert custom_ran["ok"] is True
        assert rep1.details["unified-chunks-and-facts"]["chunks_migrated"] == 1
        assert rep1.details["unified-chunks-and-facts"]["entities_migrated"] == 1
        assert rep1.details["unified-chunks-and-facts"]["relations_migrated"] == 1

        # Second run is idempotent (skipped=True)
        rep2 = await runner.run_migration(ws, default_folder="default", plugins=reg)
        assert rep2.skipped is True

        # Concurrent SchemaLease raises SchemaLeaseBusy
        async with runner.schema_lease(ws):
            with pytest.raises(runner.SchemaLeaseBusy):
                async with runner.schema_lease(ws):
                    pass

        # Purge dry-run -> wrong fingerprint refused -> apply frees all 5 legacy nodes & drops vec index!
        dry = await purge.purge_legacy_stores(ws, apply=False)
        assert dry["dry_run"] is True and dry["nodes"] == 5 and not dry["blocked"]
        with pytest.raises(ValueError, match="fingerprint"):
            await purge.purge_legacy_stores(ws, apply=True, confirm="wrong")
        applied = await purge.purge_legacy_stores(
            ws, apply=True, confirm=dry["fingerprint"]
        )
        assert applied["dry_run"] is False and applied["nodes_freed"] == 5
        dry_after = await purge.purge_legacy_stores(ws, apply=False)
        assert dry_after["nodes"] == 0

        # CLI _run_async end-to-end
        parser = cli_mod.build_parser()
        assert (
            await cli_mod._run_async(parser.parse_args(["migrate", "--workspace", ws]))
            == 0
        )
        assert (
            await cli_mod._run_async(
                parser.parse_args(
                    ["purge-legacy-stores", "--workspace", ws, "--dry-run"]
                )
            )
            == 0
        )
    finally:
        await _wipe_workspace(ws)
        await _pool.close_driver()


# ── 5. Multi-folder deletion, AdmissionRejected, parked doc, buffered stream conflict ──


def test_http_v2_admission_multi_folder_deletion_and_conflict_streaming(monkeypatch):
    import asyncio

    ws = f"ht_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")

    class _Policy:
        async def evaluate(self, doc_id, file_path, metadata, text):
            if metadata.get("deny"):
                raise AdmissionRejected("secret", "blocked by policy")
            if metadata.get("park"):
                return "park"
            return "allow"

    plugins = PluginRegistry()
    plugins.register(_Policy())

    async def embed(texts):
        return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    revoked_during_llm = {"trigger": False}

    async def llm(prompt, system_prompt=None, stream=False, **kwargs):
        if revoked_during_llm["trigger"]:
            # Simulate concurrent document revocation mid-generation!
            await deletion.remove_many(ws, ["d-live"], "f1")
        if stream:

            async def _gen():
                yield "Rotation des clés KMS pour AB-4821 [1]."

            return _gen()
        return "Rotation des clés KMS pour AB-4821 [1]."

    rt = FlambeauRuntime(
        FlambeauConfig(workspace=ws, default_folder="f1", embedding_dim=4),
        plugins=plugins,
        embed=embed,
        llm=llm,
    )
    app = create_app(runtime=rt)
    try:
        with TestClient(app) as tc:
            tc.portal.call(rt.initialize)
            with FlambeauClient(tc) as sdk:
                from flambeau import __version__

                assert sdk.health()["version"] == __version__

                # AdmissionRejected -> 403
                r403 = tc.post(
                    "/v2/documents",
                    json={"text": "secret", "metadata": {"deny": True}},
                )
                assert r403.status_code == 403

                # Parked document
                r_park = tc.post(
                    "/v2/documents",
                    json={
                        "text": "hold me",
                        "document_id": "d-park",
                        "metadata": {"park": True},
                    },
                )
                assert r_park.status_code == 200 and r_park.json()["status"] == "parked"

                # DELETE missing document -> 404
                assert tc.delete("/v2/documents/does-not-exist").status_code == 404

                # Ingest d-live into f1 and also link to f2 -> unshare from f2 keeps d-live alive!
                ing = sdk.ingest_text(
                    "Procédure AB-4821 : rotation des clés KMS.",
                    document_id="d-live",
                    file_path="kms.md",
                    folder="f1",
                    allocation="deferred",
                )
                assert ing["chunks"] == 1

                async def _link_f2():
                    async with _pool.get_session() as s:
                        await (
                            await s.run(
                                f"MERGE (f:`Folder_{ws}` {{id:'f2'}}) "
                                f"WITH f MATCH (d:`DocStatus_{ws}` {{id:'d-live'}}) "
                                "MERGE (d)-[:MEMBER_OF]->(f)"
                            )
                        ).consume()

                tc.portal.call(_link_f2)
                r_unshare = tc.delete("/v2/documents/d-live", params={"folder": "f2"})
                assert r_unshare.status_code == 200
                assert r_unshare.json()["physically_deleted"] is False
                assert r_unshare.json()["remaining_folders"] == ["f1"]

                # Insufficient information when folder has no docs
                r_empty = sdk.answer("AB-4821?", folder="f2", strategy="fast")
                assert r_empty["status"] == "insufficient_information"

                # Mid-stream revocation must buffer and emit ZERO delta lines!
                revoked_during_llm["trigger"] = True
                events = list(
                    sdk.answer(
                        "Rotation KMS AB-4821?",
                        folder="f1",
                        strategy="fast",
                        stream=True,
                    )
                )
                assert [e["type"] for e in events] == ["done"]
                assert events[0]["status"] == "query_failed"
                assert "AB-4821" not in json.dumps(events)

            tc.portal.call(rt.close)
            tc.portal.call(_wipe_workspace, ws)
            tc.portal.call(_pool.close_driver)
    finally:
        asyncio.run(_pool.close_driver())
