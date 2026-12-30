# SPDX-License-Identifier: Apache-2.0
"""Extended unit & live Memgraph tests for source_graph, source_graph_index, unified v9, chunking, and compression."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest

from flambeau.config import (
    RetrievalFilters,
    retrieval_filters_context,
    storage_folder_context,
)
from flambeau.db import pool as _pool
from flambeau.ingest import chunking
from flambeau.query import prompt_compression
from flambeau.schema import runner
from flambeau.storage import kv, source_graph, source_graph_index, unified


class _WordTok:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, toks: list[str]) -> str:
        return " ".join(toks)


async def _wipe(ws: str) -> None:
    async with _pool.get_session() as s:
        for lbl in (f"Chunk_{ws}", f"FactEntity_{ws}", f"FactRelation_{ws}"):
            await (
                await s.run(
                    f"MATCH (n:`{lbl}`) REMOVE n:`{lbl}` WITH n DETACH DELETE n"
                )
            ).consume()
        await (
            await s.run(
                "MATCH (n) WHERE any(l IN labels(n) WHERE l ENDS WITH $suf "
                "OR l STARTS WITH $kv OR l STARTS WITH $vec) DETACH DELETE n",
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


# ── Parametrized source_graph helper coverage ─────────────────────────────


@pytest.mark.parametrize(
    "env_val,default,low,high,expected",
    [
        ("10", 5, 1, 20, 10),
        ("0", 5, 1, 20, 1),
        ("999", 5, 1, 20, 20),
        ("bad", 5, 1, 20, 5),
        ("", 5, 1, 20, 5),
    ],
)
def test_source_graph_bounded_env_and_caps(
    monkeypatch, env_val, default, low, high, expected
):
    monkeypatch.setenv("TEST_BOUNDED_VAR", env_val)
    assert (
        source_graph._bounded_env("TEST_BOUNDED_VAR", default, low, high, int)
        == expected
    )
    per_key, total = source_graph._fact_caps()
    assert per_key >= 1 and total >= per_key
    assert source_graph._max_neighbors() >= 1
    assert source_graph._max_expansions() >= 1


@pytest.mark.parametrize(
    "rows,owned,expected_count",
    [
        (
            [
                {
                    "name": "KMS",
                    "entity_type": "system",
                    "description": "d1",
                    "source_id": "c1",
                    "file_path": "a.md",
                }
            ],
            {"c1"},
            1,
        ),
        (
            [
                {
                    "entity_id": "NOISE",
                    "entity_type": "system",
                    "description": "d",
                    "source_id": "other",
                }
            ],
            {"c1"},
            0,
        ),
    ],
)
def test_source_graph_single_document_fact_extraction(rows, owned, expected_count):
    edge_rows = [
        {
            "src": "KMS",
            "tgt": "HSM",
            "keywords": "uses",
            "description": "KMS uses HSM",
            "source_id": "c1",
            "weight": 2.0,
            "file_path": "a.md",
        }
    ]
    rec = source_graph._single_document_facts(rows, edge_rows, owned)
    assert rec is not None
    assert len(rec["nodes"]) == expected_count
    assert len(rec["edges"]) == 1


@pytest.mark.parametrize(
    "facts,expected_desc",
    [
        (
            [
                {"source_id": "c1", "description": "First desc", "weight": 1.0},
                {"source_id": "c2", "description": "Second desc", "weight": 2.0},
            ],
            "First desc\nSecond desc",
        ),
        (
            [
                {"source_id": "c1", "description": "Same", "weight": 1.0},
                {"source_id": "c2", "description": "Same", "weight": 1.0},
            ],
            "Same",
        ),
    ],
)
def test_source_graph_merge_facts_dedup_and_hide_description(facts, expected_desc):
    merged = source_graph._merge_facts(facts, {"c1": "a.md", "c2": "b.md"})
    assert merged["description"] == expected_desc
    assert "c1" in merged["source_id"]


@pytest.mark.parametrize(
    "folder_chunks,ws_chunks,top_k,min_expected",
    [
        (1000, 1000, 8, 32),
        (500, 5000, 8, 160),
        (10, 10000, 8, 4096),
        (0, 0, 8, 0),
        (50, 50, 16, 64),
    ],
)
def test_adaptive_overfetch_curve(folder_chunks, ws_chunks, top_k, min_expected):
    val = unified.compute_adaptive_overfetch(
        top_k, folder_chunks=folder_chunks, workspace_chunks=ws_chunks
    )
    assert val >= min_expected and val <= unified._OVERFETCH_MAX


@pytest.mark.parametrize(
    "raw_tokens,idx,expected",
    [
        (["The", "system", "runs"], 0, True),
        (["An", "audit", "ran"], 0, True),
        (["A", "key", "rotates"], 0, True),
        (["Done", ".", "The", "end"], 2, True),
        (["In", "The", "middle"], 1, False),
        (["The", "!"], 0, False),
    ],
)
def test_prompt_compression_initial_article_rules(raw_tokens, idx, expected):
    assert prompt_compression._is_initial_article(raw_tokens, idx) is expected


@pytest.mark.asyncio
async def test_prompt_compression_guard_provider_cancellation():
    started = asyncio.Event()

    async def slow_provider(*a, **kw):
        started.set()
        await asyncio.sleep(10)
        return "late"

    guarded = prompt_compression._guard_provider(slow_provider)
    task = asyncio.create_task(guarded("hi"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# ── Chunking: references stripping, sections, tables, paragraph strategies ──


@pytest.mark.parametrize(
    "body,strategy",
    [
        ("# Title\n\nPara one.\n\n## References\n\n[1] Ref A\n[2] Ref B", "P"),
        ("# H1\n\nAlpha beta gamma delta.\n\n## H2\n\nEpsilon zeta eta theta.", "R"),
        ("| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n", "F"),
        ("Line one.\n\nLine two.\n\nLine three.", "V"),
    ],
)
@pytest.mark.asyncio
async def test_chunking_extended_strategies_and_reference_stripping(body, strategy):
    async def fake_embed(texts):
        return np.asarray(
            [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i in range(len(texts))],
            dtype=np.float32,
        )

    rag = SimpleNamespace(
        tokenizer=_WordTok(),
        chunk_token_size=12,
        chunk_overlap_token_size=2,
        embedding_token_limit=32,
        chunking_func=None,
        addon_params={
            "chunker": {
                **chunking.chunker_config(12, 2),
                "paragraph_semantic": {"chunk_token_size": 12, "drop_references": True},
            }
        },
        embedding_func=fake_embed,
    )
    cmap, meta = await chunking.build_chunks(
        rag, "doc-ext", "doc.md", {"content": body, "process_options": strategy}
    )
    assert cmap and meta["chunk_method"] == chunking.METHODS[strategy]


# ── Live Memgraph: legacy conversion, v9 LazySourceGraph, tiny-folder fallback, project_source_graph ──


@pytest.mark.integration
@pytest.mark.asyncio
async def test_source_graph_legacy_conversion_and_v9_projection_live_memgraph(
    monkeypatch,
):
    ws = f"sgl_{uuid4().hex[:10]}"
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")
    source_graph.reset_source_graph_state()
    try:
        await runner.run_migration(ws, default_folder="f_small")
        await unified.ensure_unified_indexes(ws, embedding_dim=4)

        # 1. Seed a legacy v1 KV_source_graph record and convert it via convert_legacy_record!
        legacy_store = kv.MemgraphKVStorage(
            namespace="source_graph",
            global_config={"workspace": ws},
            embedding_func=None,
        )
        await legacy_store.initialize()
        await legacy_store.upsert(
            {
                "doc-leg": {
                    "version": 1,
                    "nodes": [
                        {
                            "entity_name": "Alpha",
                            "entity_type": "system",
                            "description": "Legacy alpha",
                            "source_id": "c-leg",
                            "embedding": [1.0, 0.0, 0.0, 0.0],
                        }
                    ],
                    "edges": [
                        {
                            "src_id": "Alpha",
                            "tgt_id": "Beta",
                            "keywords": "calls",
                            "description": "Alpha calls Beta",
                            "weight": 1.5,
                            "source_id": "c-leg",
                            "embedding": [0.0, 1.0, 0.0, 0.0],
                        }
                    ],
                }
            }
        )
        assert await source_graph_index.legacy_document_count(ws) == 1
        assert await source_graph_index.legacy_documents(ws, limit=10) == ["doc-leg"]
        converted = await source_graph_index.convert_legacy_record(ws, "doc-leg")
        assert len(converted["nodes"]) == 1 and len(converted["edges"]) == 1
        edges_iter = [
            e async for e in source_graph_index.iter_record_edges(ws, "doc-leg", 1024)
        ]
        assert len(edges_iter) == 1

        # 2. IndexWriter add + discard path (leaves zero dangling facts)
        writer = source_graph_index.IndexWriter(ws, "doc-discard")
        await writer.add(
            "nodes",
            {
                "entity_name": "Tmp",
                "entity_type": "sys",
                "description": "x",
                "source_id": "c0",
            },
            [1.0, 0.0, 0.0, 0.0],
        )
        await writer.flush()
        await writer.discard()
        assert await source_graph_index.current_markers(ws, ["doc-discard"]) == {}

        # 3. Seed a v9 document with :Chunk_{ws} + :FactEntity_{ws} + :FactRelation_{ws}
        #    AND a big noise folder so we exercise tiny-folder fallback in fast_snapshot_search!
        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"MERGE (fs:`Folder_{ws}` {{id:'f_small'}}) "
                    f"MERGE (fb:`Folder_{ws}` {{id:'f_big'}}) "
                    f"MERGE (ds:`DocStatus_{ws}` {{id:'d-small', status:'processed', file_path:'small.md', "
                    "__native_generation:'gs1', chunks_list:$cl1, chunks_count:1, __graph_deferred:false}) "
                    f"MERGE (db:`DocStatus_{ws}` {{id:'d-big', status:'processed', file_path:'big.md', "
                    "__native_generation:'gb1', chunks_list:$cl2, chunks_count:10, __graph_deferred:false}) "
                    "MERGE (ds)-[:MEMBER_OF]->(fs) MERGE (db)-[:MEMBER_OF]->(fb)",
                    cl1=json.dumps(["cs1"]),
                    cl2=json.dumps([f"cb{i}" for i in range(10)]),
                )
            ).consume()

        chunk_entries = {
            "cs1": {
                "doc_id": "d-small",
                "gen": "gs1",
                "order_idx": 0,
                "file_path": "small.md",
                "content": "Procédure ZZ-7700 : clé secrète du petit dossier.",
                "tokens": 10,
                "embedding": [0.0, 0.0, 1.0, 0.0],
            }
        }
        for i in range(10):
            chunk_entries[f"cb{i}"] = {
                "doc_id": "d-big",
                "gen": "gb1",
                "order_idx": i,
                "file_path": "big.md",
                "content": f"Big folder document chunk {i} with generic content.",
                "tokens": 8,
                "embedding": [1.0, 0.0, 0.0, 0.0],
            }
        await unified.upsert_chunks_v9(ws, chunk_entries)

        # Force tiny overfetch so global HNSW misses cs1 and triggers the scoped tiny-folder fallback!
        monkeypatch.setattr(unified, "compute_adaptive_overfetch", lambda *a, **k: 1)
        dense_fb, lex_fb, stats = await unified.fast_snapshot_search(
            ws, "f_small", "cle secrete ZZ-7700", [0.99, 0.0, 0.14, 0.0], top_k=2
        )
        assert stats["fallback_dense"]
        assert dense_fb and dense_fb[0]["id"] == "cs1"
        assert lex_fb and lex_fb[0]["id"] == "cs1"

        # 4. Write v9 facts (standalone write_facts_v9) & run full scoped_query_projection!
        await unified.write_facts_v9(
            ws,
            "d-small",
            "fg-v9",
            entities=[
                {
                    "rank_id": source_graph_index._entity_id("KMS"),
                    "name": "KMS",
                    "entity_type": "system",
                    "source_id": "cs1",
                    "description": "Key system",
                    "weight": 1.0,
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                },
                {
                    "rank_id": source_graph_index._entity_id("HSM"),
                    "name": "HSM",
                    "entity_type": "hardware",
                    "source_id": "cs1",
                    "description": "Hardware module",
                    "weight": 1.0,
                    "embedding": [0.0, 1.0, 0.0, 0.0],
                },
            ],
            relations=[
                {
                    "rank_id": source_graph_index._relation_id(("HSM", "KMS")),
                    "src": "HSM",
                    "tgt": "KMS",
                    "directed_src": "KMS",
                    "directed_tgt": "HSM",
                    "keywords": "uses",
                    "source_id": "cs1",
                    "description": "KMS uses HSM",
                    "weight": 2.0,
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                }
            ],
        )

        # Full scoped_query_projection over v9 unified facts!
        embed_be = SimpleNamespace(
            workspace=ws,
            namespace="entities",
            cosine_better_than_threshold=0.0,
            embedding_func=AsyncMock(
                return_value=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            ),
            _embedding_batch_size=lambda: 16,
            _embed_with_retry=AsyncMock(
                return_value=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            ),
        )
        chunks_kv = kv.MemgraphKVStorage(
            namespace="text_chunks",
            global_config={"workspace": ws},
            embedding_func=None,
        )
        # v9 read-through on MemgraphKVStorage("text_chunks") fetches cs1 from :Chunk_{ws}!
        got = await chunks_kv.get_by_ids(["cs1"])
        assert got[0] is not None and "ZZ-7700" in got[0]["content"]

        with (
            storage_folder_context("f_small"),
            retrieval_filters_context(RetrievalFilters(doc_any=frozenset({"d-small"}))),
        ):
            async with source_graph.scoped_query_projection(
                embed_be, embed_be, chunks_kv, None
            ) as (graph, evdb, rvdb):
                nodes = await graph.get_nodes_batch(["KMS", "HSM"])
                assert "KMS" in nodes and "HSM" in nodes
                hits = await evdb.query(
                    "KMS", top_k=2, query_embedding=[1.0, 0.0, 0.0, 0.0]
                )
                assert hits and hits[0]["entity_name"] == "KMS"
                rhits = await rvdb.query(
                    "KMS HSM", top_k=2, query_embedding=[1.0, 0.0, 0.0, 0.0]
                )
                assert rhits
                paths = await graph.get_nodes_edges_paths_batch(
                    ["KMS"], max_hops=2, paths_per_seed=4
                )
                assert paths["KMS"]
    finally:
        source_graph.reset_source_graph_state()
        await _wipe(ws)
        await _pool.close_driver()
