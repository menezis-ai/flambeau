# SPDX-License-Identifier: Apache-2.0
"""Standalone unit tests for Flambeau SPI guards, lexical, cascade, citations, and /v2 API."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from flambeau import (
    ExternalIOInsideBoltTransactionError,
    FlambeauClient,
    FlambeauConfig,
    FlambeauRuntime,
    ScopePredicateError,
)
from flambeau.query import cascade, citations, lexical
from flambeau.server import create_app
from flambeau.spi import (
    assert_outside_bolt_tx,
    bolt_write_tx_guard,
    validate_scope_predicates,
)
from flambeau.storage.unified import compute_adaptive_overfetch


def test_scope_predicate_guard_blocks_injection_and_raw_literals():
    assert validate_scope_predicates(["d.tenant_id = $tenant"], {"tenant": "acme"}) == [
        "d.tenant_id = $tenant"
    ]
    with pytest.raises(ScopePredicateError):
        validate_scope_predicates(["d.tenant_id = 'acme'"], {})
    with pytest.raises(ScopePredicateError):
        validate_scope_predicates(["d.id = $missing"], {})
    with pytest.raises(ScopePredicateError):
        validate_scope_predicates(["d.id = $x DETACH DELETE d"], {"x": "1"})
    with pytest.raises(ScopePredicateError):
        validate_scope_predicates(["d.id = $x; DROP INDEX foo"], {"x": "1"})


def test_bolt_write_tx_guard_forbids_external_io_inside_tx():
    assert_outside_bolt_tx("noop")  # Outside tx -> OK
    with bolt_write_tx_guard():
        with pytest.raises(ExternalIOInsideBoltTransactionError):
            assert_outside_bolt_tx("VectorBackendPlugin.delete_docs")
    assert_outside_bolt_tx("noop")  # After exit -> OK


def test_folded_terms_and_tantivy_compiler():
    assert (
        lexical.folded_terms("Procédure AB-4821 : rotation des clés, œuvre critique.")
        == "cles oeuvre procedure"
    )
    assert lexical.folded_terms("Pure ASCII runbook.") == ""
    q, terms, ids = lexical.compile_tantivy_query(
        "Procédure AB-4821 : erreur (HTTP/500) [test] clés ?"
    )
    assert "ab-4821" in ids
    assert 'data.content:"ab-4821"' in q
    assert "(data.content:clés OR data.folded_terms:cles)" in q
    assert lexical.compile_tantivy_query("::: () [] ? *")[0] == ""


def test_adaptive_overfetch_and_selective_escalation():
    assert (
        compute_adaptive_overfetch(8, folder_chunks=1000, workspace_chunks=1000) == 32
    )
    assert (
        compute_adaptive_overfetch(8, folder_chunks=100, workspace_chunks=10_000)
        == 1600
    )
    assert (
        compute_adaptive_overfetch(8, folder_chunks=1, workspace_chunks=100_000) == 4096
    )
    assert (
        cascade.should_escalate_to_graph(
            "Impact sur AB-4821 ?",
            {"ab-4821"},
            [{"similarity": 0.4}],
            [{"matched_terms": ["ab-4821"]}],
            folder_has_graph=True,
        )
        is False
    )
    assert (
        cascade.should_escalate_to_graph(
            "Lien entre AB-4821 et CD-9001 ?",
            {"ab-4821", "cd-9001"},
            [],
            [],
            folder_has_graph=True,
        )
        is True
    )
    assert (
        cascade.should_escalate_to_graph(
            "Lien entre AB-4821 et CD-9001 ?",
            {"ab-4821", "cd-9001"},
            [],
            [],
            folder_has_graph=False,
        )
        is False
    )


def test_signed_numeric_citation_checker():
    ev = {
        1: citations.PassageEvidence.read("La valeur mesurée est -5,25 % pour AB-4821.")
    }
    assert citations.verify_claim_citations(
        "La valeur mesurée est -5,25 % pour AB-4821 [1].", ev
    ) == {1}
    assert not citations.verify_claim_citations(
        "La valeur mesurée est 5,25 % pour AB-4821 [1].", ev
    )


def test_headless_server_strict_buffered_streaming_and_client():
    rt = FlambeauRuntime(FlambeauConfig(workspace="unit_ws", embedding_dim=4))
    rt.retrieve = AsyncMock(
        return_value={
            "passages": [{"n": 1, "text": "AB-4821 : rotation des clés KMS."}],
            "sources": [
                {
                    "n": 1,
                    "document_id": "d1",
                    "chunk_id": "c1",
                    "file_path": "r.md",
                    "generation": "g1",
                }
            ],
            "doc_generations": {"d1": "g1"},
            "meta": {
                "strategy_requested": "fast",
                "strategy_used": "fast",
                "escalated": False,
                "latency_ms": {
                    "total": 1.0,
                    "embedding": 0.2,
                    "search": 0.8,
                    "llm": 0.0,
                },
                "graph": {
                    "entity_keys": 0,
                    "relation_keys": 0,
                    "hops": 0,
                    "facts_hydrated": 0,
                    "passages_added": 0,
                    "limited": False,
                },
                "context_tokens": 12,
            },
        }
    )
    rt.answer = AsyncMock(
        return_value={
            "status": "citation_validation_failed",
            "answer": "",
            "sources": [],
            "meta": rt.retrieve.return_value["meta"],
            "deltas": [{"type": "delta", "text": "MUST NOT LEAK"}],
        }
    )
    app = create_app(runtime=rt)
    tc = TestClient(app)
    sdk = FlambeauClient(tc)
    assert sdk.health()["engine"] == "flambeau"
    assert sdk.retrieve("AB-4821", strategy="fast")["sources"][0]["document_id"] == "d1"
    events = list(sdk.answer("AB-4821", strategy="fast", stream=True))
    assert [e["type"] for e in events] == ["done"]
    assert events[0]["status"] == "citation_validation_failed"
    assert "MUST NOT LEAK" not in json.dumps(events)
