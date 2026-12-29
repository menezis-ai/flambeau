# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Flambeau ingest: Markdown tables, chunking, PDF structure, blocks, paths, cleanup, extraction."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from flambeau import PluginRegistry
from flambeau.ingest import (
    blocks,
    chunking,
    extraction,
    extraction_cache,
    import_cleanup,
    markdown_tables,
    parse,
    pdf_structure,
    prompts,
    tokenizer,
    upload_paths,
)


class _WordTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def test_derive_block_boundaries_intersects_and_filters_spans():
    content = "Alpha Beta Gamma"
    spans = {
        "b1": (5, 15),
        "b2": (16, 20),
        "b3": (30, 40),
    }
    out = blocks.derive_block_boundaries(
        content, (10, 26), ["b1", "b1", "b2", "b3", "missing"], spans
    )
    assert out == [
        {"block_id": "b1", "start": 0, "end": 5},
        {"block_id": "b2", "start": 6, "end": 10},
    ]
    assert blocks.derive_block_boundaries(content, (10, 10), ["b1"], spans) == []


def test_markdown_tables_detection_and_header_repeating_chunking():
    doc = (
        "# System Inventory\n\n"
        "Intro paragraph before the table.\n\n"
        "| Service | Owner | SLA |\n"
        "| --- | --- | --- |\n"
        "| KMS-01 | Platform Team Alpha | 99.99% |\n"
        "| HSM-02 | Security Core Beta | 99.95% |\n"
        "| Vault-03 | Identity Ops Gamma | 99.90% |\n"
        "| Proxy-04 | Edge Routing Delta | 99.99% |\n\n"
        "```markdown\n"
        "| Not | A | Table |\n"
        "| --- | --- | --- |\n"
        "```\n\n"
        "Trailing summary line.\n"
    )
    tables = markdown_tables.markdown_tables(doc)
    assert len(tables) == 1
    assert tables[0].width == 3 and tables[0].end > tables[0].body > tables[0].start

    tok = _WordTokenizer()
    chunks = markdown_tables.chunk_tables(tok, doc, tables, cap=24, overlap=2)
    assert chunks is not None and len(chunks) >= 2
    table_chunks = [
        c for c in chunks if "KMS-01" in c["content"] or "Proxy-04" in c["content"]
    ]
    assert table_chunks and all(
        "| Service | Owner | SLA |" in c["content"] for c in table_chunks
    )

    huge_row = "| " + " ".join(f"tok{i}" for i in range(60)) + " | B |\n"
    big_doc = "| ColA | ColB |\n| --- | --- |\n" + huge_row
    big_tables = markdown_tables.markdown_tables(big_doc)
    big_chunks = markdown_tables.chunk_tables(
        tok, big_doc, big_tables, cap=20, overlap=2
    )
    assert big_chunks is not None and len(big_chunks) >= 3
    plain_chunks = markdown_tables.chunk_tables(tok, "no tables", [], cap=20, overlap=2)
    assert plain_chunks and plain_chunks[0]["content"] == "no tables"


def test_pdf_structure_validation_section_starts_and_chunking(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAMBEAU_PDF_STRUCTURE", "on")
    assert pdf_structure.enabled() is True
    monkeypatch.setenv("FLAMBEAU_PDF_STRUCTURE", "off")
    assert pdf_structure.enabled() is False

    outline = {
        "version": 1,
        "headings": [
            {"title": "1. Overview", "parents": [], "page_start": 1, "page_end": 2},
            {"title": "2. Architecture", "parents": [], "page_start": 3, "page_end": 5},
        ],
    }
    assert pdf_structure._valid_outline(outline) is True
    assert pdf_structure._valid_outline({"version": 2, "headings": []}) is False
    assert (
        pdf_structure._valid_outline({"version": 1, "headings": [{"title": ""}]})
        is False
    )

    sidecar = tmp_path / "doc.blocks.jsonl"
    sidecar.write_text(
        json.dumps(
            {
                "type": "meta",
                "document_format": "pdf",
                "split_option": {pdf_structure.OUTLINE_KEY: outline},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert pdf_structure.load_outline(str(sidecar)) == outline
    assert pdf_structure.load_outline(str(tmp_path / "missing.jsonl")) is None

    content = (
        "Preamble text.\n\n"
        "# 1. Overview\n"
        "Alpha beta gamma delta epsilon zeta.\n"
        "```\n1. Overview\n```\n"
        "## 2. Architecture\n"
        "Eta theta iota kappa lambda mu nu xi.\n"
    )
    starts = pdf_structure.section_starts(content, outline)
    assert len(starts) == 2
    chunks = pdf_structure.chunk_sections(
        _WordTokenizer(), content, outline, cap=6, overlap=2
    )
    assert chunks is not None and len(chunks) >= 3
    assert any(
        c.get("flambeau_section", {}).get("title") == "2. Architecture" for c in chunks
    )

    with pytest.raises(ValueError):
        pdf_structure.chunk_sections(
            _WordTokenizer(), content, outline, cap=0, overlap=0
        )
    assert (
        pdf_structure.chunk_sections(
            _WordTokenizer(), "no headings", outline, cap=6, overlap=1
        )
        is None
    )

    bad_order = {
        "version": 1,
        "headings": [
            {"title": "2. Architecture", "parents": [], "page_start": 1, "page_end": 1},
            {"title": "1. Overview", "parents": [], "page_start": 2, "page_end": 2},
        ],
    }
    assert pdf_structure.section_starts(content, bad_order) == []


@pytest.mark.asyncio
async def test_chunking_strategies_fixed_recursive_paragraph_semantic_and_sidecar():
    tok = _WordTokenizer()

    async def fake_embed(texts):
        return np.asarray(
            [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i, _ in enumerate(texts)],
            dtype=np.float32,
        )

    rag = SimpleNamespace(
        tokenizer=tok,
        chunk_token_size=12,
        chunk_overlap_token_size=2,
        embedding_token_limit=32,
        chunking_func=None,
        addon_params={"chunker": chunking.chunker_config(12, 2)},
        embedding_func=fake_embed,
    )

    body = (
        "## Heading One\n\n"
        "First paragraph with enough words to fill a chunk window cleanly.\n\n"
        "Second paragraph discussing KMS rotation and audit trails in detail.\n\n"
        "### Subheading Two\n\n"
        "Third paragraph explaining Memgraph Tantivy indexing and folded terms."
    )
    sidecar = "\n".join(
        [
            json.dumps({"type": "meta", "document_format": "md", "split_option": {}}),
            json.dumps({"type": "content", "blockid": "b1", "content": body}),
        ]
    )

    c_fixed, meta_f = await chunking.build_chunks(
        rag,
        "doc-1",
        "guide.md",
        {
            "content": "{{LRdoc}}" + body,
            "parse_format": "structured",
            "flambeau_blocks_jsonl": sidecar,
        },
    )
    assert c_fixed and meta_f["chunk_method"] == "legacy_chunking_func"
    first_chunk = next(iter(c_fixed.values()))
    assert first_chunk["full_doc_id"] == "doc-1"

    for strat in ("F", "R", "P", "V"):
        cmap, meta = await chunking.build_chunks(
            rag,
            "doc-1",
            "guide.md",
            {"content": body, "process_options": {"chunk_strategy": strat}},
        )
        assert cmap and meta["chunk_method"] in {
            chunking.METHODS[strat],
            "legacy_chunking_func",
        }

    with pytest.raises(ValueError):
        await chunking.build_chunks(
            rag,
            "doc-1",
            "guide.md",
            {
                "content": body,
                "chunk_options": {
                    "fixed_token": {
                        "chunk_token_size": 10,
                        "chunk_overlap_token_size": 10,
                    }
                },
                "process_options": {"chunk_strategy": "F"},
            },
        )

    assert chunking.heading_metadata(
        {"heading": "Sec A", "parent_headings": ["Root"], "level": 2}
    ) == {"heading": "Sec A", "parent_headings": ["Root"], "level": 2}


def test_upload_paths_normalization_encoding_and_parser_hints():
    assert (
        upload_paths.normalize_relative_upload_path("docs/sub/file.md")
        == "docs/sub/file.md"
    )
    for bad in (
        "",
        "/abs.md",
        "a\\b.md",
        "a/../b.md",
        "a/\x00b.md",
        "/".join(["d"] * 25),
    ):
        with pytest.raises(ValueError):
            upload_paths.normalize_relative_upload_path(bad)

    enc = upload_paths.canonical_upload_file_name("team/sub/runbook.pdf")
    assert enc.startswith("flb_rel_") and enc.endswith(".pdf")
    assert upload_paths.relative_path_from_storage_name(enc) == "team/sub/runbook.pdf"
    assert upload_paths.display_upload_file_path(enc) == "team/sub/runbook.pdf"
    assert upload_paths.relative_path_from_storage_name("plain.pdf") is None
    assert upload_paths.relative_path_from_storage_name("flb_rel_!!!.pdf") is None

    aliases = upload_paths.document_filter_paths("team/sub/runbook.pdf")
    assert "team/sub/runbook.pdf" in aliases and enc in aliases
    assert upload_paths.document_filter_paths("/abs/path.pdf") == ["/abs/path.pdf"]

    assert (
        upload_paths.canonicalize_parser_hinted_basename("spec.[native].pdf")
        == "spec.pdf"
    )
    assert upload_paths.canonicalize_parser_hinted_basename("plain.pdf") == "plain.pdf"
    assert upload_paths.normalize_document_file_path("spec.[legacy].md") == "spec.md"


def test_import_cleanup_rules_and_filesystem_hygiene(tmp_path, monkeypatch):
    monkeypatch.setenv("INPUT_DIR", str(tmp_path))
    monkeypatch.delenv("WORKSPACE", raising=False)
    assert import_cleanup.configured_input_dir() == tmp_path

    assert (
        import_cleanup.should_cleanup_import(
            {"status": "processed", "file_path": "a.txt"}
        )
        is True
    )
    assert import_cleanup.should_cleanup_import({"status": "processed"}) is False
    assert (
        import_cleanup.should_cleanup_import(
            {
                "status": "failed",
                "file_path": "b.pdf",
                "error_msg": "image-dropped: logo",
            }
        )
        is True
    )
    assert (
        import_cleanup.should_cleanup_import(
            {
                "status": "failed",
                "file_path": "c.pdf",
                "metadata": json.dumps({"classification_rejected": True}),
            }
        )
        is True
    )
    assert (
        import_cleanup.should_cleanup_import(
            {
                "status": "failed",
                "file_path": "d.txt",
                "error_msg": "Transient socket timeout",
            }
        )
        is False
    )

    f1 = tmp_path / "doc1.txt"
    f1.write_text("hello", encoding="utf-8")
    outside = tmp_path.parent / "do_not_touch.txt"
    assert import_cleanup._confined(f1, tmp_path) == f1.resolve()
    assert import_cleanup._confined(outside, tmp_path) is None

    with import_cleanup.input_workspace("ws_a"):
        ws_dir = tmp_path / "ws_a"
        ws_dir.mkdir()
        f2 = ws_dir / "doc2.txt"
        f2.write_text("world", encoding="utf-8")
        import_cleanup._cleanup_many_sync(["doc2.txt", "../escape.txt"])
        assert not f2.exists()


@pytest.mark.asyncio
async def test_parse_prompts_tokenizer_and_extraction_cache(tmp_path, monkeypatch):
    f = tmp_path / "sample.md"
    f.write_text("# Title\nBody text.", encoding="utf-8")
    rec, txt = await parse.parse_document(f)
    assert rec["parse_format"] == "native_text" and "Body text." in txt

    class _CustomParser:
        def supports(self, file_path, mime=None):
            return file_path.endswith(".md")

        async def parse(self, source_path, context):
            return {"content": "custom", "parse_format": "custom"}, "custom"

    reg = PluginRegistry()
    reg.register(_CustomParser())
    rec2, txt2 = await parse.parse_document(f, plugins=reg)
    assert rec2["parse_format"] == "custom" and txt2 == "custom"

    tok = tokenizer.load_tokenizer()
    ids = tok.encode("Flambeau engine")
    assert tok.decode(ids) == "Flambeau engine"
    with pytest.raises(ValueError):
        tokenizer.load_tokenizer(str(tmp_path / "nonexistent.tiktoken"))

    monkeypatch.setenv("FLAMBEAU_PROMPT_PROFILE", "gemma-4-31b-it")
    assert prompts.enabled() is True and len(prompts.cache_variant()) == 64
    monkeypatch.delenv("FLAMBEAU_PROMPT_PROFILE", raising=False)
    assert prompts.enabled() is False
    assert prompts.load_prompt(tmp_path / "missing.txt", "fallback") == "fallback"
    pfile = tmp_path / "p.txt"
    pfile.write_text("custom prompt", encoding="utf-8")
    assert prompts.load_prompt(pfile, "fallback") == "custom prompt"

    json_reply = json.dumps(
        {
            "entities": [
                {"name": "KMS", "type": "system", "description": "Key service."}
            ],
            "relationships": [
                {
                    "source": "KMS",
                    "target": "HSM",
                    "keywords": ["uses", "crypto"],
                    "description": "KMS delegates to HSM.",
                }
            ],
        }
    )
    nodes, edges = extraction.parse_extraction(json_reply, "c1", 100, "a.md")
    assert "KMS" in nodes and ("KMS", "HSM") in edges

    cache_store = SimpleNamespace(
        get_by_ids=AsyncMock(
            return_value=[
                {"cache_type": "extract", "return": json_reply, "create_time": 100}
            ]
        )
    )
    chunks_store = SimpleNamespace(
        get_by_ids=AsyncMock(
            return_value=[{"id": "c1", "file_path": "a.md", "llm_cache_list": ["k1"]}]
        )
    )
    entries, meta_chunks = await extraction_cache.read_cached_extractions(
        cache_store, ["c1"], chunks_store
    )
    assert "c1" in entries and "c1" in meta_chunks
