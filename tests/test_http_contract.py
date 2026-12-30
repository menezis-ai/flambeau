# SPDX-License-Identifier: Apache-2.0
"""Exercise the API through its public SDK and both response media types."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from flambeau import (
    AdmissionRejected,
    FlambeauClient,
    FlambeauConfig,
    FlambeauRuntime,
    PostCommitError,
    __version__,
)
from flambeau import runtime
from flambeau.lifecycle import jobs
from flambeau.query.citations import PassageEvidence, verify_claim_citations
from flambeau.server import create_app


@pytest.fixture
def rt(monkeypatch):
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    return AsyncMock(spec=FlambeauRuntime)


def test_service_auth_and_liveness(rt, monkeypatch):
    monkeypatch.setenv("FLAMBEAU_API_KEY", "local-test-key")
    with TestClient(create_app(rt)) as client:
        with FlambeauClient(client, api_key="local-test-key") as sdk:
            assert sdk.health()["version"] == sdk.ready()["version"] == __version__
            rt.check_ready.side_effect = RuntimeError("internal detail")
            r = client.get("/ready")
            assert r.status_code == 503 and "internal detail" not in r.text
            assert client.get("/health").is_success
            for key in ["", "wrong"]:
                assert (
                    client.post(
                        "/v2/documents", json={"text": "x"}, headers={"X-API-Key": key}
                    ).status_code
                    == 401
                )
            rt.ingest_text.assert_not_called()
            rt.ingest_text.return_value = {
                "status": "parked",
                "folder": "default",
                "document_id": "abc",
            }
            assert sdk.ingest_text("x", metadata={"owner": "qa"})["status"] == "parked"
            assert rt.ingest_text.await_args.kwargs["metadata"] == {"owner": "qa"}
            assert (
                {}
                not in client.get("/openapi.json").json()["paths"]["/v2/answer"][
                    "post"
                ]["security"]
            )
        assert not client.is_closed
    rt.close.assert_not_called()
    monkeypatch.setenv("FLAMBEAU_API_KEY", " ")
    with pytest.raises(ValueError):
        create_app(rt)


def test_openapi_contract(rt):
    schema = create_app(rt).openapi()
    assert schema["info"]["version"] == __version__
    op = schema["paths"]["/v2/answer"]["post"]
    assert {} in op["security"]
    content = op["responses"]["200"]["content"]
    assert content["application/json"]["schema"]["$ref"].endswith("/AnswerResult")
    assert len(content["application/x-ndjson"]["x-ndjson-event"]["anyOf"]) == 3

    def resolve(obj):
        if isinstance(obj, dict):
            if "$ref" in obj:
                node = schema
                for key in obj["$ref"].split("/")[1:]:
                    node = node[key]
            for value in obj.values():
                resolve(value)
        elif isinstance(obj, list):
            for value in obj:
                resolve(value)

    resolve(schema)


@pytest.mark.parametrize(
    "route,body",
    [
        ("documents", {"text": "  "}),
        ("documents", {"text": "ok", "document_id": "."}),
        ("documents", {"text": "ok", "folder": "folder-name"}),
        ("retrieve", {"query": "   "}),
        ("retrieve", {"query": "x", "scope": {"docs": [" "]}}),
        ("retrieve", {"query": "x", "extra": 3}),
        ("answer", {"query": "x", "stream": "false"}),
        ("answer", {"query": "x", "budget": "big"}),
    ],
)
def test_bad_input(rt, route, body):
    with TestClient(create_app(rt)) as client:
        r = client.post("/v2/" + route, json=body)
        assert r.status_code == 422 and r.json()["detail"][0]["loc"]
        assert client.delete("/v2/documents/d?folder=bad-name").status_code == 422
    assert not rt.mock_calls


def test_error_and_deletion_states(rt):
    with TestClient(create_app(rt)) as client:
        sdk = FlambeauClient(client)
        for error, code in [
            (AdmissionRejected("policy", "denied"), 403),
            (jobs.JobBusy("busy"), 409),
            (jobs.LeaseLost("revoked"), 409),
            (RuntimeError("provider detail"), 503),
            (ValueError("input detail"), 422),
        ]:
            rt.ingest_text.side_effect = error
            r = client.post("/v2/documents", json={"text": "a"})
            assert (
                r.status_code == code
                and r.json()["detail"]
                and "provider detail" not in r.text
            )
        rt.delete_documents.return_value = {}
        assert client.delete("/v2/documents/abc").status_code == 404
        rt.delete_documents.side_effect = PostCommitError(
            {"abc": SimpleNamespace(physical=True, remaining=[])}, ["sink"]
        )
        assert sdk.delete_document("abc", folder="one") == {
            "document_id": "abc",
            "physically_deleted": True,
            "remaining_folders": [],
            "hooks_status": "failed",
        }
        rt.delete_documents.assert_awaited_with(["abc"], folder="one")
        with pytest.raises(ValueError):
            sdk.delete_document("../abc")


def test_conflict_never_streams_partial_evidence(rt):
    with TestClient(create_app(rt)) as client:
        sdk = FlambeauClient(client)
        rt.answer.side_effect = RuntimeError(
            "conflict: evidence revoked before emission"
        )
        assert client.post("/v2/answer", json={"query": "query"}).status_code == 409
        assert list(sdk.answer("query", stream=True)) == [
            {"type": "done", "status": "query_failed", "sources": []}
        ]


def test_broken_stream():
    def reply(_request):
        return httpx.Response(200, text=json.dumps({"type": "delta", "text": "Atlas"}))

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(reply)
    ) as client:
        with pytest.raises(httpx.RemoteProtocolError, match="missing done"):
            list(FlambeauClient(client).answer("query", stream=True))


async def test_answer_total_includes_llm_and_final_check(monkeypatch):
    rt = FlambeauRuntime(FlambeauConfig())
    rt.retrieve = AsyncMock(
        return_value={
            "passages": [{"n": 1, "text": "Atlas is online."}],
            "sources": [{"n": 1}],
            "doc_generations": {"abc": "gen"},
            "meta": {"latency_ms": {"total": 0}},
        }
    )
    rt.complete = AsyncMock(return_value="Atlas is online [1].")
    monkeypatch.setattr(
        runtime.unified, "revalidate_doc_generations", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(runtime, "perf_counter", iter([1, 1.1, 1.6, 1.8]).__next__)
    result = await rt.answer("Atlas?")
    assert result["status"] == "grounded"
    assert result["meta"]["latency_ms"] == {"total": 800, "llm": 500}


async def test_lifetime_owns_shared_pools(monkeypatch):
    migrate = AsyncMock(return_value=SimpleNamespace(embedding_dim=1536))
    close = AsyncMock()
    monkeypatch.setattr(runtime.schema_runner, "run_migration", migrate)
    monkeypatch.setattr(runtime._pool, "close_driver", close)
    a, b = FlambeauRuntime(FlambeauConfig()), FlambeauRuntime(FlambeauConfig())
    await asyncio.gather(a.initialize(), a.initialize())
    async with b:
        assert migrate.await_count == 2
        await a.close()
        await a.close()
        close.assert_not_awaited()
    close.assert_awaited_once()
    migrate.side_effect = RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        await a.initialize()
    assert close.await_count == 2


def test_attribution_boundaries():
    # A passing lexical check cannot rule out reversal or negation.
    evidence = {
        1: PassageEvidence.read("Atlas controls Orion at -5%."),
        2: PassageEvidence.read("Beta supplies power."),
    }
    for line in ["Orion controls Atlas [1].", "Atlas does not control Orion [1]."]:
        assert verify_claim_citations(line, evidence) == {1}
    assert verify_claim_citations("Atlas and Beta [1][2].", evidence) == {1, 2}
    for line in [
        "Atlas at +5% [1].",
        "Atlas [1][2].",
        "Atlas [3].",
        "Atlas [1] and more.",
    ]:
        assert not verify_claim_citations(line, evidence)


async def test_unconfigured_providers_never_create_network_clients(monkeypatch):
    import openai
    from flambeau.ingest.errors import ProviderError

    def unexpected_client(**kwargs):
        pytest.fail("No role has a configured provider")

    monkeypatch.setattr(openai, "AsyncOpenAI", unexpected_client)
    rt = FlambeauRuntime(FlambeauConfig())
    with pytest.raises(ProviderError, match="No embedding provider"):
        await rt.embed_texts(["internal"])
    with pytest.raises(ProviderError, match="No query provider"):
        await rt.complete("internal")


@pytest.mark.parametrize(
    "document_id",
    ["", "  ", ".", "..", "a/b", "line\nbreak", "a\t", "a\x00b", "a\u2028b", "x" * 513],
)
def test_invalid_document_ids_never_reach_runtime(rt, document_id):
    from urllib.parse import quote

    with TestClient(create_app(rt)) as client:
        r = client.post("/v2/documents", json={"document_id": document_id, "text": "x"})
        assert r.status_code == 422
        with pytest.raises(ValueError):
            FlambeauClient(client).delete_document(document_id)
        if document_id and "/" not in document_id:
            path = quote(document_id, safe="").replace(".", "%2E")
            assert client.delete("/v2/documents/" + path).status_code == 422
    assert not rt.mock_calls


@pytest.mark.parametrize(
    "document_id", ["Guide 2025", "  Côté  + série #1? ", "x" * 512]
)
def test_sdk_preserves_exact_id_for_writes_and_deletion(rt, document_id):
    from urllib.parse import quote

    with TestClient(create_app(rt)) as client:
        sdk = FlambeauClient(client)
        rt.ingest_text.return_value = {
            "status": "parked",
            "document_id": document_id,
            "folder": "ops",
        }
        assert (
            sdk.ingest_text("x", document_id=document_id, folder="ops")["document_id"]
            == document_id
        )
        assert rt.ingest_text.await_args.kwargs["doc_id"] == document_id
        rt.delete_documents.return_value = {
            document_id: SimpleNamespace(physical=True, remaining=[])
        }
        assert sdk.delete_document(document_id)["document_id"] == document_id
        rt.delete_documents.assert_awaited_once_with([document_id], folder=None)
        response = client.delete("/v2/documents/" + quote(document_id, safe=""))
        assert response.json()["document_id"] == document_id


async def test_double_decoding_cannot_delete_a_neighboring_id(rt):
    from urllib.parse import unquote

    app = create_app(rt)
    rt.delete_documents.return_value = {
        "Guide%202025": SimpleNamespace(physical=True, remaining=[])
    }

    async def broken_adapter(scope, receive, send):
        await app({**scope, "path": unquote(scope["path"])}, receive, send)

    for target, expected in ((app, 200), (broken_adapter, 422)):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=target), base_url="http://test"
        ) as client:
            response = await client.delete("/v2/documents/Guide%25202025")
            assert response.status_code == expected
            if expected == 422:
                assert response.json()["detail"][0]["loc"] == ["path", "doc_id"]
    rt.delete_documents.assert_awaited_once_with(["Guide%202025"], folder=None)


async def test_prefixed_delete_path_preserves_exact_id(rt):
    rt.delete_documents.return_value = {
        " Guide  2025 ": SimpleNamespace(physical=True, remaining=[])
    }
    transport = httpx.ASGITransport(app=create_app(rt), root_path="/gateway/team")
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test/gateway/team"
    ) as client:
        response = await client.delete("v2/documents/%20Guide%20%202025%20?folder=ops")
        assert (
            response.status_code == 200
            and response.json()["document_id"] == " Guide  2025 "
        )
    rt.delete_documents.assert_awaited_once_with([" Guide  2025 "], folder="ops")
