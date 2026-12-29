# SPDX-License-Identifier: Apache-2.0
"""Deep unit tests covering native query engine modes, chunking, compression, cleanup, pool, and recovery."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from flambeau.config import storage_folder_context
from flambeau.db import pool
from flambeau.ingest import (
    chunking,
    extraction,
    import_cleanup,
    markdown_tables,
    pdf_structure,
)
from flambeau.lifecycle import jobs, recovery
from flambeau.query import native, paragraph_anchor, params, prompt_compression
from flambeau.storage import source_graph


class _WordTok:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, toks: list[str]) -> str:
        return " ".join(toks)


# ── Native query engine: local / global / hybrid / mix + helpers ──────────


@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "mix"])
@pytest.mark.asyncio
async def test_native_query_engine_graph_and_mix_modes(mode, monkeypatch):
    chunk_row = {
        "id": "c1",
        "content": "KMS rotates AB-4821 keys every 90 days using HSM.",
        "file_path": "kms.md",
        "similarity": 0.92,
        "full_doc_id": "d1",
        "heading": "Key Rotation",
        "parent_headings": ["Security"],
    }
    chunk_row2 = {
        "id": "c2",
        "content": "HSM stores master keys in tamper-resistant hardware.",
        "file_path": "hsm.md",
        "similarity": 0.85,
        "full_doc_id": "d2",
    }

    node_rows = {
        "KMS": {
            "entity_name": "KMS",
            "entity_type": "system",
            "description": "Manages key rotation.",
            "source_id": "c1",
            "file_path": "kms.md",
        },
        "HSM": {
            "entity_name": "HSM",
            "entity_type": "hardware",
            "description": "Stores master keys.",
            "source_id": "c1<SEP>c2",
            "file_path": "hsm.md",
        },
    }
    edge_rows = {
        ("HSM", "KMS"): {
            "src_id": "KMS",
            "tgt_id": "HSM",
            "keywords": "uses,crypto",
            "description": "KMS uses HSM for root signing.",
            "weight": 2.0,
            "source_id": "c1",
            "file_path": "kms.md",
        }
    }
    sg = source_graph.SourceGraph(node_rows, edge_rows)
    sg.workspace = "ws_modes"
    sg.docs = [{"id": "d1", "path": "kms.md", "chunks": ["c1", "c2"]}]
    evdb = source_graph.SourceVectors(
        [{**v, "id": k} for k, v in node_rows.items()],
        [("KMS", [1.0, 0.0]), ("HSM", [0.8, 0.2])],
        SimpleNamespace(
            embedding_func=AsyncMock(
                return_value=np.asarray([[1.0, 0.0]], dtype=np.float32)
            ),
            cosine_better_than_threshold=0.0,
        ),
    )
    rvdb = source_graph.SourceVectors(
        [{**v, "id": "HSM|KMS"} for v in edge_rows.values()],
        [("HSM|KMS", [0.95, 0.05])],
        SimpleNamespace(
            embedding_func=AsyncMock(
                return_value=np.asarray([[1.0, 0.0]], dtype=np.float32)
            ),
            cosine_better_than_threshold=0.0,
        ),
    )

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_proj(*_a, **_kw):
        yield (sg, evdb, rvdb)

    monkeypatch.setattr(source_graph, "scoped_query_projection", _fake_proj)
    monkeypatch.setattr(source_graph, "_validate_projection_revision", AsyncMock())

    async def fake_llm(prompt, system_prompt=None, stream=False, **kwargs):
        if (
            "high_level_keywords" in str(prompt)
            or "keyword" in str(system_prompt or "").lower()
        ):
            return json.dumps(
                {"high_level_keywords": ["security"], "low_level_keywords": ["KMS"]}
            )
        return "KMS rotates keys using HSM [1]."

    async def fake_embed(texts, **_kw):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    async def fake_rerank(query, documents, top_n=None):
        return [
            {"index": i, "relevance_score": 0.9 - 0.05 * i}
            for i in range(len(documents))
        ]

    rag = SimpleNamespace(
        tokenizer=_WordTok(),
        embedding_func=fake_embed,
        chunks_vdb=SimpleNamespace(
            query=AsyncMock(return_value=[dict(chunk_row), dict(chunk_row2)]),
            get_vectors_by_ids=AsyncMock(
                return_value={"c1": [1.0, 0.0], "c2": [0.8, 0.2]}
            ),
            cosine_better_than_threshold=0.1,
            workspace="ws_modes",
            embedding_func=fake_embed,
        ),
        entities_vdb=SimpleNamespace(
            query=AsyncMock(return_value=[]),
            workspace="ws_modes",
            embedding_func=fake_embed,
        ),
        relationships_vdb=SimpleNamespace(
            query=AsyncMock(return_value=[]),
            workspace="ws_modes",
            embedding_func=fake_embed,
        ),
        text_chunks=SimpleNamespace(
            get_by_ids=AsyncMock(
                side_effect=lambda ids: [
                    dict(chunk_row) if cid == "c1" else dict(chunk_row2)
                    for cid in ids
                    if cid in {"c1", "c2"}
                ]
            ),
            workspace="ws_modes",
            embedding_func=fake_embed,
        ),
        llm_response_cache=None,
        role_llm_funcs={"query": fake_llm, "keyword": fake_llm},
        rerank_model_func=fake_rerank,
        min_rerank_score=0.0,
        related_chunk_number=2,
        kg_chunk_pick_method="VECTOR",
        enable_content_headings=True,
        addon_params={"language": "English"},
    )
    engine = native.FlambeauQueryEngine(rag)
    with storage_folder_context("default"):
        res = await engine.aquery_llm(
            "How does KMS use HSM?",
            params.QueryParam(
                mode=mode,
                top_k=4,
                chunk_top_k=4,
                enable_rerank=True,
                hl_keywords=["security"],
                ll_keywords=["KMS"],
            ),
        )
        assert res["status"] == "success"
        assert res["data"]["entities"] or res["data"]["chunks"]
        assert "KMS" in res["llm_response"]["content"]


@pytest.mark.parametrize("pick_method", ["VECTOR", "WEIGHT"])
@pytest.mark.asyncio
async def test_native_helper_functions_pick_floor_cosine_and_external_adapter(
    pick_method,
):
    assert native._terms("a, b , c") == ["a", "b", "c"]
    assert native._terms(["a", "", "b"]) == ["a", "b"]
    assert native._cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert native._cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert native._sources(
        [{"source_id": "c1<SEP>c2"}, {"source_id": "c2<SEP>c3"}]
    ) == [["c1", "c2"], ["c2", "c3"]]
    picked = native._pick(
        [["c1", "c2"], ["c2", "c3"]],
        {"c1": 0.9, "c2": 0.8, "c3": 0.7},
        count=2,
        exclude={"c1"},
    )
    assert picked == ["c2", "c3"]

    rows = [
        {
            "entity_name": "KMS",
            "_contributions": [
                {"source_id": "c1", "description": "desc1", "file_path": "a.md"}
            ],
        },
        {
            "entity_name": "LOW",
            "_contributions": [
                {"source_id": "c2", "description": "desc2", "file_path": "b.md"}
            ],
        },
    ]
    native._apply_chunk_floor(
        rows, {"c1": "a.md", "c2": "b.md"}, {"c1": 0.9, "c2": 0.1}, 0.5
    )
    assert [r["entity_name"] for r in rows] == ["KMS"]

    # Test pluggable external search adapter & reset back to Noop.
    class _CustomES:
        @staticmethod
        def current_search_status():
            return {"mode": "test"}

        @staticmethod
        def _rank_fusion(branches):
            return native._NoopExternalSearch._rank_fusion(branches)

        @staticmethod
        def _mark_rerank_fallback(state):
            state["rerank_fallback"] = True

        @staticmethod
        async def _es_candidates(query, chunks_vdb, param, vector):
            return []

    native.set_external_search_adapter(_CustomES())
    assert native.es.current_search_status() == {"mode": "test"}
    st = {}
    native.es._mark_rerank_fallback(st)
    assert st["rerank_fallback"] is True
    assert await native.es._es_candidates("q", None, None, None) == []
    native.set_external_search_adapter(None)
    assert native.es.current_search_status() is None


# ── Prompt compression deep guards & edge cases ───────────────────────────


@pytest.mark.parametrize(
    "orig,short,expected",
    [
        (
            "The server is fast and the queue is clear.",
            "server fast and queue clear.",
            True,
        ),
        (
            "The server runs fast on the port 8080.",
            "server runs fast on port 8080.",
            True,
        ),
        ("The server runs `cmd --flag=1`.", "server runs `cmd --flag=2`.", False),
        ('The value is "exact quote" here.', 'value "exact quote" here.', True),
        ('The value is "exact quote" here.', 'value "altered" here.', False),
        (
            "Visit the page https://example.com/a for info.",
            "Visit page https://example.com/a for info.",
            True,
        ),
        (
            "Visit https://example.com/a for info.",
            "Visit https://evil.com/a for info.",
            False,
        ),
        ("Ratio is 12.5/100 today.", "Ratio 12.5/100 today.", True),
        ("Ratio is 12.5/100 today.", "Ratio 13.5/100 today.", False),
        ("Run --verbose mode.", "Run --quiet mode.", False),
        ("Set timeout=30 now.", "Set timeout=60 now.", False),
    ],
)
def test_prompt_compression_protected_spans_and_deletions(orig, short, expected):
    assert prompt_compression._safe_deletions(orig, short) is expected


@pytest.mark.asyncio
async def test_prompt_compression_candidates_timeout_and_failure_fallback(monkeypatch):
    monkeypatch.setenv("FLAMBEAU_CAVEMAN_TIMEOUT_SECONDS", "invalid")
    assert prompt_compression._timeout_seconds() == 5.0
    monkeypatch.setenv("FLAMBEAU_CAVEMAN_TIMEOUT_SECONDS", "12")
    assert prompt_compression._timeout_seconds() == 12.0

    # Too-short chunks are skipped cleanly.
    assert prompt_compression._compression_candidates([{"content": "tiny"}]) == []

    # Provider error degrades fail-soft without altering chunks.
    monkeypatch.setenv("FLAMBEAU_CAVEMAN_PROMPTS", "on")
    long_body = ("The KMS service is rotating the keys in production. " * 10).strip()
    chunks = [{"content": long_body, "file_path": "a.md"}]

    async def boom(*a, **kw):
        raise RuntimeError("upstream 503")

    res = await prompt_compression._compress_selected(chunks, {"llm_model_func": boom})
    assert res == chunks and prompt_compression._PROMPT_CONTENT not in res[0]


# ── Extraction, chunking & cleanup edge cases ─────────────────────────────


@pytest.mark.parametrize(
    "raw,max_rec,max_ent,exp_nodes,exp_edges",
    [
        (
            "entity<|#|>A<|#|>sys<|#|>Desc A\nentity<|#|>B<|#|>sys<|#|>Desc B\n<|COMPLETE|>",
            1,
            None,
            1,
            0,
        ),
        (
            "entity<|#|>A<|#|>sys<|#|>Desc A\nentity<|#|>B<|#|>sys<|#|>Desc B\nrelation<|#|>A<|#|>B<|#|>uses<|#|>A uses B\n<|COMPLETE|>",
            None,
            1,
            1,
            1,
        ),
        (
            "entity<|#|>A<|#|>bad/type<|#|>Desc\nrelation<|#|>A<|#|>A<|#|>self<|#|>skip\n<|COMPLETE|>",
            None,
            None,
            0,
            0,
        ),
        (
            '```json\n{"entities":[{"name":"X","type":"org","description":"Org X"}],"relationships":[]}\n```',
            None,
            None,
            1,
            0,
        ),
    ],
)
def test_extraction_parser_limits_and_malformed_rows(
    raw, max_rec, max_ent, exp_nodes, exp_edges
):
    nodes, edges = extraction.parse_extraction(
        raw, "c1", 1, "a.md", max_records=max_rec, max_entities=max_ent
    )
    assert len(nodes) == exp_nodes and len(edges) == exp_edges


@pytest.mark.asyncio
async def test_extraction_batch_with_gleaning_and_yaml_config(tmp_path, monkeypatch):
    pdir = tmp_path / "prompts" / "entity_type"
    pdir.mkdir(parents=True)
    yfile = pdir / "custom.yaml"
    yfile.write_text(
        "entity_types_guidance: Focus on systems.\n"
        "entity_extraction_examples:\n"
        "  - 'entity<|#|>KMS<|#|>system<|#|>Key service'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PROMPT_DIR", str(tmp_path / "prompts"))
    monkeypatch.setenv("ENTITY_TYPE_PROMPT_FILE", "custom.yaml")
    settings = SimpleNamespace(entity_types_guidance="default", model_fields_set=set())
    cfg = extraction.extraction_config(settings, use_json=False)
    assert cfg["entity_types_guidance"] == "Focus on systems."

    monkeypatch.setenv("ENTITY_TYPE_PROMPT_FILE", "../escape.yaml")
    with pytest.raises(ValueError):
        extraction.extraction_config(settings, use_json=False)
    monkeypatch.delenv("ENTITY_TYPE_PROMPT_FILE", raising=False)

    calls = {"n": 0}

    async def glean_llm(prompt, system_prompt=None, history_messages=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return "entity<|#|>KMS<|#|>system<|#|>Short.\n<|COMPLETE|>"
        return "entity<|#|>KMS<|#|>system<|#|>Much longer detailed KMS description.\n<|COMPLETE|>"

    rag = SimpleNamespace(
        tokenizer=_WordTok(),
        addon_params={"language": "English", "entity_types": ["system"]},
        entity_extraction_use_json=False,
        entity_extract_max_records=None,
        entity_extract_max_entities=None,
        entity_extract_max_gleaning=1,
        enable_llm_cache_for_entity_extract=False,
        llm_model_max_async=2,
        llm_model_name="test-llm",
        llm_response_cache=None,
        role_llm_funcs={"extract": glean_llm},
    )
    out = await extraction.extract_batch(
        rag, {"c1": {"content": "KMS manages keys.", "file_path": "a.md"}}, {}, {}
    )
    assert calls["n"] == 2
    assert "Much longer" in out[0][0]["KMS"][0]["description"]


@pytest.mark.asyncio
async def test_import_cleanup_workspace_subdir_and_parser_hint_matching(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("INPUT_DIR", str(tmp_path))
    monkeypatch.setenv("WORKSPACE", " ws1 ")
    assert import_cleanup._workspace_subdirectory() == "_ws1_"
    ws_dir = tmp_path / "_ws1_"
    ws_dir.mkdir()
    hinted = ws_dir / "report.[native].pdf"
    hinted.write_text("pdf", encoding="utf-8")
    roots = import_cleanup.cleanup_roots()
    assert ws_dir.resolve() in roots
    assert (
        import_cleanup._strip_final_parser_hint("report.[native].pdf") == "report.pdf"
    )
    names = import_cleanup._cleanup_names("report.[native].pdf")
    assert "report.pdf" in names
    assert hinted in import_cleanup._canonical_name_matches(ws_dir, names)
    await import_cleanup.cleanup_processed_imports(
        [{"status": "processed", "file_path": "report.pdf"}]
    )


def test_paragraph_anchor_collector_caps_and_multi_sentence():
    col = paragraph_anchor.CitationEvidenceCollector()
    col.feed("First claim with KMS rotation [1]. Second claim with HSM seals [2]!")
    ev = col.finalize()
    assert 1 in ev and 2 in ev
    assert "kms" in ev[1].tokens and "hsm" in ev[2].tokens

    # Empty / too-long token skipped gracefully.
    long_tok = "x" * 100
    ev_long = paragraph_anchor.collect_citation_evidence(f"{long_tok} [1].")
    assert 1 in ev_long


def test_pool_uri_validation_and_secret_helpers(monkeypatch, tmp_path):
    sec = tmp_path / "secret.txt"
    sec.write_text("  my-pass  \n", encoding="utf-8")
    monkeypatch.setenv("MEMGRAPH_PASSWORD_FILE", str(sec))
    assert pool._read_secret("MEMGRAPH_PASSWORD", "") == "  my-pass  "
    monkeypatch.delenv("MEMGRAPH_PASSWORD_FILE", raising=False)
    monkeypatch.setenv("MEMGRAPH_PASSWORD", "direct")
    assert pool._read_secret("MEMGRAPH_PASSWORD", "") == "direct"

    monkeypatch.setenv("MEMGRAPH_URI", "bolt://127.0.0.1:7687")
    assert pool._uses_routing_protocol() is False
    monkeypatch.setenv("MEMGRAPH_URI", "neo4j://127.0.0.1:7687")
    assert pool._uses_routing_protocol() is True
    monkeypatch.setenv("MEMGRAPH_URI", "bolt://127.0.0.1:7687")

    # Idle expiration helper
    import time

    monkeypatch.setenv("MEMGRAPH_IDLE_DISCONNECT_SECONDS", "10")
    assert pool._idle_expired(0.0) is True
    assert pool._idle_expired(time.monotonic()) is False

    # Unencrypted remote warning does not raise.
    pool._warn_for_unencrypted_remote_connection(
        "bolt://db.remote.internal:7687", "false"
    )
    pool._warn_for_unencrypted_remote_connection(
        "bolt+s://db.remote.internal:7687", "true"
    )


@pytest.mark.asyncio
async def test_recovery_batch_exhaustion_and_cancellation(monkeypatch):
    monkeypatch.setenv("FLAMBEAU_INGESTION_RECOVERY", "on")
    monkeypatch.setenv("FLAMBEAU_INGESTION_RETRY_PAUSE", "0.001")
    monkeypatch.setenv("FLAMBEAU_INGESTION_RETRY_JITTER", "0.001")
    monkeypatch.setattr(jobs, "set_retry_wait", AsyncMock())
    monkeypatch.setattr(jobs, "heartbeat", AsyncMock())
    monkeypatch.setattr(jobs, "check_retry", AsyncMock())

    lease = SimpleNamespace(doc_id="d-ex", workspace="ws_ex", job_id="j1", fence=1)
    async with recovery.document_recovery(lease) as rec:
        with pytest.raises(TimeoutError):
            await rec.embed(
                "chunks",
                AsyncMock(side_effect=TimeoutError("still down")),
                ["x"],
                attempts=1,
            )
        await rec.close()
        with pytest.raises(asyncio.CancelledError):
            rec.check_batch("other")


def test_chunking_paragraph_defaults_and_selector_edge_cases():
    assert chunking._selector(None) is None
    assert chunking._selector("R") == "R"
    assert chunking._selector("invalid") is None
    opts = chunking.chunk_options({}, "P")
    assert "paragraph_semantic" in opts
    assert chunking._value("NONEXISTENT_ENV_VAR_XYZ", 42) == 42


def test_markdown_tables_and_pdf_structure_edge_cases(tmp_path):
    # Escaped pipes inside table cells & indented non-table code blocks.
    doc = "    | indented | code |\n    | --- | --- |\n\n| A \\| B | C |\n| --- | --- |\n| 1 | 2 |\n"
    tables = markdown_tables.markdown_tables(doc)
    assert len(tables) == 1

    # PDF structure extract_outline disabled & oversized file guard.
    fake_pdf = tmp_path / "empty.pdf"
    fake_pdf.write_bytes(b"")
    assert pdf_structure.extract_outline(fake_pdf) is None
    assert pdf_structure._line_key("###   My   Heading  ") == "My Heading"
    assert (
        pdf_structure._valid_outline(
            {
                "version": 1,
                "headings": [
                    {"title": "A", "parents": ["P"], "page_start": 5, "page_end": 2}
                ],
            }
        )
        is False
    )
