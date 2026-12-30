# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lexical normalization, Tantivy compiler, cascade, citations, language, and params."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from flambeau.query import answer_language, cascade, citations, lexical, params


@pytest.mark.parametrize(
    "raw,expected_fold",
    [
        (
            "Procédure AB-4821 : rotation des clés, œuvre critique.",
            "cles oeuvre procedure",
        ),
        ("Straße über Æther œil café naïve", "aether cafe naive oeil strasse uber"),
        ("Pure ASCII technical guide 42.", ""),
        ("Été été ÉTÉ", "ete"),
    ],
)
def test_folded_terms_handles_diacritics_and_ligatures(raw, expected_fold):
    assert lexical.folded_terms(raw) == expected_fold


@pytest.mark.asyncio
async def test_lexical_tokenize_normalize_bm25_and_exact_identifiers():
    assert lexical.normalize("  Hello\u00a0World\u201342  ").strip() == "hello world-42"
    toks = lexical.tokenize("API-2026_v1: rotation des clés (HTTP/500)")
    assert "api-2026_v1" in toks
    assert "clés" in toks
    assert cascade.extract_identifiers(
        lexical.tokenize("Check AB-4821 and CD9901 now")
    ) == {
        "ab-4821",
        "cd9901",
    }

    q, q_terms, ids = lexical.compile_tantivy_query(
        'Procédure AB-4821 : erreur (HTTP/500) [test] +clés -alpha "quoted" ?'
    )
    assert "ab-4821" in ids
    assert 'data.content:"ab-4821"' in q
    assert "(data.content:clés OR data.folded_terms:cles)" in q
    assert lexical.compile_tantivy_query("   ::: () [] ? * ^ ~  ") == ("", [], set())

    corpus = [
        {
            "nid": 1,
            "id": "c1",
            "content": "General overview of system operations and logs.",
        },
        {
            "nid": 2,
            "id": "c2",
            "content": "Procédure AB-4821 : rotation des clés KMS critique.",
        },
        {
            "nid": 3,
            "id": "c3",
            "content": "Unrelated financial report without identifiers.",
        },
    ]

    class _FakeRes:
        def __init__(self, rows):
            self._rows = rows

        def __aiter__(self):
            async def _g():
                for r in self._rows:
                    yield r

            return _g()

        async def consume(self):
            return None

    class _FakeTx:
        async def run(self, cypher, **params):
            return _FakeRes(corpus)

    terms = dict.fromkeys(lexical.tokenize("clés AB-4821"))
    ranked = await lexical.rank(_FakeTx(), "MATCH (c) RETURN c", {}, terms, top_k=2)
    assert len(ranked) == 1 and ranked[0].chunk_id == "c2" and ranked[0].bm25 > 0
    assert (
        await lexical.rank(
            _FakeTx(), "MATCH (c) RETURN c", {}, {"zzzz_none": None}, top_k=2
        )
        == []
    )


def test_cascade_escalation_rrf_and_non_destructive_augmentation():
    # Single identifier hit in top-3 lexical -> stay on fast (0 graph hops).
    assert (
        cascade.should_escalate_to_graph(
            "Impact de la panne AB-4821 ?",
            {"ab-4821"},
            [{"similarity": 0.4}],
            [{"matched_terms": ["ab-4821"]}],
            folder_has_graph=True,
        )
        is False
    )
    # Two identifiers -> escalate to deep graph.
    assert (
        cascade.should_escalate_to_graph(
            "Lien entre AB-4821 et CD-9001 ?",
            {"ab-4821", "cd-9001"},
            [{"similarity": 0.9}],
            [{"matched_terms": ["ab-4821"]}],
            folder_has_graph=True,
        )
        is True
    )
    # Relational verb with single-chunk coverage -> stay fast.
    assert (
        cascade.should_escalate_to_graph(
            "Dépendances rotation clés ?",
            set(),
            [{"similarity": 0.6}],
            [{"matched_terms": ["dépendances", "rotation", "clés"]}],
            folder_has_graph=True,
        )
        is False
    )
    # Relational verb without single-chunk coverage -> escalate.
    assert (
        cascade.should_escalate_to_graph(
            "Dépendances entre passerelle et coffre ?",
            set(),
            [{"similarity": 0.6}],
            [{"matched_terms": ["passerelle"]}],
            folder_has_graph=True,
        )
        is True
    )
    # Identifier missing from lexical top-3 -> escalate.
    assert (
        cascade.should_escalate_to_graph(
            "Statut de AB-4821 ?",
            {"ab-4821"},
            [{"similarity": 0.8}],
            [],
            folder_has_graph=True,
        )
        is True
    )
    # Low dense similarity and weak lexical -> escalate; high dense -> stay fast.
    assert (
        cascade.should_escalate_to_graph(
            "Question vague", set(), [{"similarity": 0.15}], [], folder_has_graph=True
        )
        is True
    )
    assert (
        cascade.should_escalate_to_graph(
            "Question claire", set(), [{"similarity": 0.72}], [], folder_has_graph=True
        )
        is False
    )
    # Folder without graph facts -> never escalate.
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

    fused = cascade.fuse_rrf(
        [{"id": "c1", "doc_id": "d1", "content": "a", "file_path": "a.md"}],
        [
            {
                "id": "c2",
                "doc_id": "d2",
                "content": "b",
                "file_path": "b.md",
                "matched_terms": ["ab-4821"],
            }
        ],
        {"ab-4821"},
    )
    assert fused[0]["chunk_id"] == "c2"

    augmented = cascade.augment_with_graph(
        [{"chunk_id": "c2"}, {"chunk_id": "c1"}],
        [{"chunk_id": "c1"}, {"chunk_id": "c3"}],
    )
    assert [r["chunk_id"] for r in augmented] == ["c2", "c1", "c3"]


@pytest.mark.parametrize(
    "budget, expected",
    [
        (1, "a"),
        (2, "ax"),
        (3, "abx"),
        (6, "abcdxy"),
        (8, "abcdefxy"),
        (10, "abcdefxyz"),
    ],
)
def test_graph_evidence_has_room_without_displacing_the_winner(budget, expected):
    rows = cascade.augment_with_graph(
        [{"chunk_id": c} for c in "abcdef"],
        [{"chunk_id": c} for c in "aaxxyz"],
        top_k=budget,
    )
    assert "".join(r["chunk_id"] for r in rows) == expected


@pytest.mark.parametrize(
    "passage,claim,expected",
    [
        (
            "La marge est -5,25 % sur AB-4821.",
            "La marge est -5,25 % sur AB-4821 [1].",
            {1},
        ),
        (
            "La marge est -5,25 % sur AB-4821.",
            "La marge est +5,25 % sur AB-4821 [1].",
            set(),
        ),
        (
            "La marge est -5,25 % sur AB-4821.",
            "La marge est 5,25 % sur AB-4821 [1].",
            set(),
        ),
        (
            "Seuil fixé à +1.5e3 ms pour KMS-9.",
            "Seuil fixé à +1.5e3 ms pour KMS-9 [1].",
            {1},
        ),
        (
            "Seuil fixé à +1.5e3 ms pour KMS-9.",
            "Seuil fixé à +1.5e3 ms pour KMS-8 [1].",
            set(),
        ),
        ("Texte supporté.", "Texte supporté [2].", set()),
        ("Texte supporté.", "Texte supporté sans marqueur.", set()),
        ("Texte supporté.", "Texte supporté [1] trailing text.", set()),
        ("Texte supporté.", "Phrase une. Phrase deux [1].", set()),
        ("Texte supporté.", "Crochet ] suspect [1].", set()),
        ("Alpha beta gamma.", "Mot totalement inconnu [1].", set()),
    ],
)
def test_signed_numeric_and_attribution_citations(passage, claim, expected):
    ev = {1: citations.PassageEvidence.read(passage)}
    assert citations.verify_claim_citations(claim, ev) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("What is the rotation policy for this system?", "en"),
        ("Quelle est la politique de rotation des clés ?", "fr"),
        ("¿Cuál es la política de rotación para este sistema?", "es"),
        ("Wie ist die Rotationsrichtlinie für dieses System?", "de"),
        ("Qual è la politica di rotazione per questo sistema?", "it"),
        ("Qual é a política de rotação para este sistema?", "pt"),
        ("Who built El Escorial?", "en"),
        ("AB-4821", None),
    ],
)
def test_answer_language_detection_and_resolution(text, expected):
    assert answer_language.detect_language(text) == expected


def test_answer_language_resolution_and_prompt_composition():
    assert answer_language.resolve_answer_language("fr", "Hello") == "fr"
    with pytest.raises(ValueError):
        answer_language.resolve_answer_language("xx", "Hello")
    # Short question falls back to latest user turn in conversation history.
    history = [
        {"role": "user", "content": "Quelle est la politique de rotation des clés ?"},
        {"role": "assistant", "content": "Tous les 90 jours."},
    ]
    assert answer_language.resolve_answer_language("auto", "AB-4821?", history) == "fr"
    obj_hist = [
        SimpleNamespace(role="user", content="What is the SLA for this service?")
    ]
    assert answer_language.resolve_answer_language("auto", "SLA?", obj_hist) == "en"
    assert answer_language.resolve_answer_language("auto", "123", []) is None

    instr = answer_language.answer_language_instruction("fr")
    assert "French" in instr
    assert answer_language.answer_language_instruction(None) is None
    assert answer_language.compose_user_prompt(None, instr) == instr
    assert "Custom." in answer_language.compose_user_prompt("Custom.", instr)
    assert answer_language.compose_user_prompt("Custom.", None) == "Custom."


def test_query_params_construction_and_language_binding():
    body = SimpleNamespace(
        mode="hybrid",
        query="Quelle est la procédure de rotation des clés ?",
        answer_language="auto",
        response_type="Multiple Paragraphs",
        top_k=12,
        chunk_top_k=6,
        stream=False,
        only_need_context=False,
        only_need_prompt=False,
        enable_rerank=True,
        include_references=True,
        user_prompt="Be concise.",
        conversation_history=[],
        history_turns=3,
        ids=None,
        hl_keywords=[],
        ll_keywords=[],
        max_entity_tokens=1000,
        max_relation_tokens=1000,
        max_total_tokens=4000,
        tag_filter_payload=lambda: None,
        doc_filter_payload=lambda: None,
        property_filter_payload=lambda: None,
        doc_filter=None,
        tag_filter=None,
        property_filter=None,
        min_score=None,
    )
    assert params.answer_language_code(body) == "fr"
    kwargs = params._query_param_kwargs(body, answer=True)
    assert kwargs["mode"] == "hybrid" and kwargs["top_k"] == 12
    assert "French" in kwargs["user_prompt"]
    qp = params._make_query_param(params.QueryParam, kwargs)
    assert isinstance(qp, params.QueryParam)
    assert qp.top_k == 12 and qp.chunk_top_k == 6


@pytest.mark.parametrize(
    "raw_query,must_contain",
    [
        ("HTTP/500 error on KMS-42?", 'data.content:"kms-42"'),
        ("Cœur réseau & clés d'accès", "data.folded_terms:coeur"),
        ("Æther über Straße", "data.folded_terms:strasse"),
        ("path/to/file.md:line[42]", "data.content:"),
        ("query (a + b) * c ^ 2 ~1", "data.content:"),
        ("évènement créé à Noël", "data.folded_terms:noel"),
        ("façade naïve résumé", "data.folded_terms:resume"),
        ("vérification intégrité", "data.folded_terms:integrite"),
    ],
)
def test_tantivy_query_compiler_escaping_and_folded_branches(raw_query, must_contain):
    compiled, terms, _ = lexical.compile_tantivy_query(raw_query)
    assert compiled and terms
    assert must_contain in compiled


@pytest.mark.parametrize(
    "query,ids,dense_sim,lex_matches,has_graph,expected",
    [
        (
            "Statut INC-1001",
            {"inc-1001"},
            0.85,
            [{"matched_terms": ["inc-1001"]}],
            True,
            False,
        ),
        ("Statut INC-1001", {"inc-1001"}, 0.85, [], True, True),
        (
            "INC-1001 et INC-1002",
            {"inc-1001", "inc-1002"},
            0.9,
            [{"matched_terms": ["inc-1001"]}],
            True,
            True,
        ),
        ("INC-1001 et INC-1002", {"inc-1001", "inc-1002"}, 0.9, [], False, False),
        (
            "Comparer alpha et beta",
            set(),
            0.7,
            [{"matched_terms": ["alpha"]}],
            True,
            True,
        ),
        (
            "Comparer alpha et beta",
            set(),
            0.7,
            [{"matched_terms": ["comparer", "alpha", "beta"]}],
            True,
            False,
        ),
        ("Upstream impact on vault", set(), 0.7, [], True, True),
        ("Downstream propagation", set(), 0.7, [], True, True),
        ("Simple lookup", set(), 0.8, [], True, False),
        ("Low confidence query", set(), 0.12, [], True, True),
        (
            "Low dense strong lex",
            set(),
            0.12,
            [{"matched_terms": ["alpha", "beta"]}],
            True,
            False,
        ),
        ("Empty corpus", set(), 0.0, [], True, True),
    ],
)
def test_cascade_escalation_decision_matrix(
    query, ids, dense_sim, lex_matches, has_graph, expected
):
    dense = [{"similarity": dense_sim}] if dense_sim > 0 else []
    assert (
        cascade.should_escalate_to_graph(
            query, ids, dense, lex_matches, folder_has_graph=has_graph
        )
        is expected
    )
