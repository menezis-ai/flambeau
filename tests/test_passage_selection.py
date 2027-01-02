# SPDX-License-Identifier: Apache-2.0
"""Exercise the real cascade through HTTP without a database or model provider."""

from contextlib import nullcontext
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from flambeau import FlambeauClient, FlambeauConfig, FlambeauRuntime
from flambeau.query import cascade
from flambeau.server import create_app
from flambeau.storage import unified


def hit(key, content, *terms):
    return dict(id=key, doc_id=key, gen="g1", content=content, matched_terms=terms)


def graph_hit(key):
    return dict(
        chunk_id=key, doc_id=key, gen="g1", file_path="graph.md", content="Bridge"
    )


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    rt = FlambeauRuntime(FlambeauConfig())
    rt.embed_texts = AsyncMock(return_value=[[1.0]])
    rt._revalidate_scope = AsyncMock(return_value=True)
    monkeypatch.setattr(unified, "read_snapshot", lambda: nullcontext(object()))
    monkeypatch.setattr(unified, "fast_snapshot_search", AsyncMock())
    monkeypatch.setattr(unified, "graph_snapshot_search", AsyncMock())
    return rt


async def test_graph_keeps_unique_reference_at_rank_eight(engine):
    rows = [hit(str(i), "AB-4821", "ab-4821") for i in range(1, 8)]
    rows.append(hit("8", "ORA‑01555", "ora-01555"))
    unified.fast_snapshot_search.return_value = rows, rows, {"folder_chunks": 10}
    unified.graph_snapshot_search.return_value = [graph_hit("x"), graph_hit("y")]
    result = await engine.retrieve("Compare AB-4821 and ORA-01555")
    assert [s["chunk_id"] for s in result["sources"]] == list("123458xy")
    assert result["meta"]["graph"]["passages_added"] == 2
    assert result["passages"][5] == {"n": 6, "text": "ORA‑01555"}
    assert set(engine._revalidate_scope.await_args.args[1]) == set("123458xy")


@pytest.mark.parametrize(
    "texts, expected",
    [
        (["First", "A-1", "B-2"], "012"),
        (["First", "A-1 B-2", "B-2"], "01x"),
        (["First", "A-10", "A-1"], "02x"),
        (["First", "A-1", "A-1", "B-2", "B-2", "A-1"], "0123xy"),
    ],
)
async def test_graph_guards_even_dense_only_coverage(engine, texts, expected):
    rows = [hit(str(i), text) for i, text in enumerate(texts)]
    unified.fast_snapshot_search.return_value = rows, [], {"folder_chunks": 10}
    unified.graph_snapshot_search.return_value = [graph_hit(c) for c in "0xxy"]
    result = await engine.retrieve("A-1 B-2", strategy="deep", top_k=len(rows))
    assert [s["chunk_id"] for s in result["sources"]] == list(expected)
    assert result["meta"]["graph"]["passages_added"] == len(set(expected) & {"x", "y"})


def test_trace_is_opt_in_and_only_describes_selected_passages(engine):
    dense = [hit("a", "AB-42"), hit("b", "Beta"), hit("c", "Gamma"), hit("d", "Gone")]
    lexical = [hit("c", "Gamma"), hit("a", "AB-42", "ab-42", "other")]
    unified.fast_snapshot_search.return_value = dense, lexical, {"folder_chunks": 5}
    unified.graph_snapshot_search.return_value = [graph_hit("g")]
    with TestClient(create_app(engine)) as client:
        sdk = FlambeauClient(client)
        args = dict(query="AB-42", strategy="deep", budget="compact")
        normal = sdk.retrieve(**args)
        assert "trace" not in normal
        result = sdk.retrieve(**args, include_trace=True)
        for key in ("sources", "passages", "doc_generations"):
            assert result[key] == normal[key]
        assert [s["chunk_id"] for s in result["sources"]] == list("acbg")
        assert result["trace"] == [
            dict(
                n=1,
                dense_rank=1,
                lexical_rank=2,
                rrf_rank=1,
                rrf_score=1 + (1 / 11 + 1 / 12),
                matched_identifiers=["ab-42"],
                selected_by="fast",
            ),
            dict(
                n=2,
                dense_rank=3,
                lexical_rank=1,
                rrf_rank=2,
                rrf_score=1 / 13 + 1 / 11,
                matched_identifiers=[],
                selected_by="fast",
            ),
            dict(
                n=3,
                dense_rank=2,
                lexical_rank=None,
                rrf_rank=3,
                rrf_score=1 / 12,
                matched_identifiers=[],
                selected_by="fast",
            ),
            dict(
                n=4,
                dense_rank=None,
                lexical_rank=None,
                rrf_rank=None,
                rrf_score=None,
                matched_identifiers=[],
                selected_by="graph",
            ),
        ]
        for value in ("true", 1, None):
            assert (
                client.post(
                    "/v2/retrieve", json={**args, "include_trace": value}
                ).status_code
                == 422
            )
        assert (
            client.post("/v2/answer", json={**args, "include_trace": True}).status_code
            == 422
        )
        assert (
            "include_trace"
            not in client.get("/openapi.json").json()["components"]["schemas"][
                "AnswerBody"
            ]["properties"]
        )


def test_trace_empty_revoked_and_disabled(engine, monkeypatch):
    unified.fast_snapshot_search.return_value = [], [], {"folder_chunks": 0}
    with TestClient(create_app(engine)) as client:
        sdk = FlambeauClient(client)
        assert sdk.retrieve("None", include_trace=True)["trace"] == []
        unified.fast_snapshot_search.return_value = (
            [],
            [hit("a", "A-2", "a-2")],
            {"folder_chunks": 1},
        )
        trace = sdk.retrieve("A-2", include_trace=True)["trace"]
        assert trace[0]["dense_rank"] is None and trace[0]["lexical_rank"] == 1
        monkeypatch.setattr(
            cascade, "passage_trace", lambda *a, **k: pytest.fail("unnecessary trace")
        )
        assert "trace" not in sdk.retrieve("A-2")
        engine._revalidate_scope.return_value = False
        response = client.post(
            "/v2/retrieve", json={"query": "A-2", "include_trace": True}
        )
        assert response.status_code == 409 and "trace" not in response.json()


async def test_graph_can_admit_a_fused_hit_from_below_the_cut(engine):
    dense = [hit("a", "Alpha"), hit("b", "Beta")]
    lexical = [hit("a", "Alpha"), hit("g", "Bridge")]
    unified.fast_snapshot_search.return_value = dense, lexical, {"folder_chunks": 3}
    unified.graph_snapshot_search.return_value = [graph_hit("g")]
    result = await engine.retrieve(
        "Bridge", top_k=2, strategy="deep", include_trace=True
    )
    assert [s["chunk_id"] for s in result["sources"]] == ["a", "g"]
    row = result["trace"][1]
    assert row["selected_by"] == "graph" and row["rrf_rank"] == 3
    assert row["lexical_rank"] == 2 and row["rrf_score"] == 1 / 12
    unified.fast_snapshot_search.assert_awaited_once()
    unified.graph_snapshot_search.assert_awaited_once()
    engine.embed_texts.assert_awaited_once()
    engine._revalidate_scope.assert_awaited_once()


def test_default_sdk_request_remains_compatible_with_older_services():
    def legacy(request):
        body = json.loads(request.content)
        assert "include_trace" not in body
        return httpx.Response(200, json={"passages": []})

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(legacy)
    ) as http:
        sdk = FlambeauClient(http)
        assert sdk.retrieve("Atlas") == sdk.retrieve("Atlas", include_trace=False)
        with pytest.raises(ValueError):
            sdk.retrieve("Atlas", include_trace="false")
