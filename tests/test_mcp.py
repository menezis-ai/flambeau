# SPDX-License-Identifier: Apache-2.0
"""Exercise the CLI over stdio with a disposable loopback HTTP service."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from mcp import Client, StdioServerParameters

from flambeau import __version__, cli


@pytest.fixture
def api():
    docs = Path(__file__).resolve().parents[1] / "docs"
    examples = json.loads((docs / f"examples-{__version__}.json").read_text())
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("X-API-Key"), payload))
            query = payload["query"]
            route = self.path.rsplit("/", 1)[-1]
            status = int(query) if query.isdecimal() else 200
            body = {"detail": "private upstream detail"}
            if status == 200 and query != "invalid":
                body = examples[route]["empty" if query == "empty" else "result"]
                if query == "unsupported":
                    body = dict(
                        body,
                        status="citation_validation_failed",
                        answer="private draft",
                    )
                if payload.get("include_trace"):
                    body = dict(body, trace=[])
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "/other/answer")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield StdioServerParameters(
                command=sys.executable,
                args=["-m", "flambeau.cli", "mcp"],
                env={
                    "FLAMBEAU_BASE_URL": f"http://127.0.0.1:{http.server_port}/search/",
                    "FLAMBEAU_MCP_FOLDER": "ops",
                    "FLAMBEAU_API_KEY": "test-key",
                },
            ), requests, examples
        finally:
            http.shutdown()
            thread.join()


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_stdio_read_only_tools(api, mode):
    params, requests, examples = api
    async with Client(params, mode=mode, read_timeout_seconds=10) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"retrieve", "answer"}
        for name, tool in tools.items():
            assert tool.annotations.read_only_hint
            assert tool.input_schema["additionalProperties"] is False
            fields = {"query", "strategy", "budget", "scope"}
            if name == "retrieve":
                fields.add("include_trace")
            assert set(tool.input_schema["properties"]) == fields
            assert tool.output_schema["type"] == "object"
        assert not requests

        args = {
            "query": "Atlas",
            "budget": "compact",
            "strategy": "fast",
            "scope": {"docs": [" Atlas "], "tags": ["ops"]},
        }
        retrieved = await client.call_tool("retrieve", args)
        assert retrieved.structured_content == examples["retrieve"]["result"]
        assert json.loads(retrieved.content[0].text) == retrieved.structured_content
        assert requests[-1] == (
            "/search/v2/retrieve",
            "test-key",
            dict(args, folder="ops"),
        )
        empty = await client.call_tool(
            "retrieve", {"query": "empty", "include_trace": True}
        )
        assert empty.structured_content == dict(examples["retrieve"]["empty"], trace=[])
        assert requests[-1][2]["include_trace"] is True
        answer = await client.call_tool("answer", {"query": "What powers Atlas?"})
        assert answer.structured_content == examples["answer"]["result"]
        assert requests[-1] == (
            "/search/v2/answer",
            "test-key",
            examples["answer"]["request"],
        )
        failed = await client.call_tool("answer", {"query": "unsupported"})
        assert failed.structured_content["status"] == "citation_validation_failed"
        assert failed.structured_content["answer"] == ""
        assert failed.structured_content["sources"] == []
        assert "private draft" not in str(failed)


async def test_stdio_rejects_mutation_and_sanitizes_errors(api):
    params, requests, _ = api
    async with Client(params, read_timeout_seconds=10) as client:
        for name, args in [
            ("ingest_text", {"text": "unused"}),
            ("delete_document", {"document_id": "unused"}),
            ("retrieve", {"query": "Atlas", "folder": "elsewhere"}),
            ("retrieve", {"query": "Atlas", "api_key": "private input"}),
            ("retrieve", {"query": "Atlas", "scope": {"docs": [" "]}}),
            ("retrieve", {"query": "Atlas", "include_trace": "true"}),
            ("answer", {"query": "Atlas", "include_trace": True}),
            ("answer", {"query": "Atlas", "stream": False}),
            ("answer", {"query": " "}),
        ]:
            failure = await client.call_tool(name, args)
            assert failure.is_error and "private" not in str(failure)
        assert not requests
        for query in ["307", "401", "409", "503", "invalid"]:
            failure = await client.call_tool("retrieve", {"query": query})
            assert failure.is_error and not failure.structured_content
            assert "test-key" not in str(failure) and "private" not in str(failure)
            if query.isdecimal():
                assert query in failure.content[0].text
        assert len(requests) == 5


@pytest.mark.parametrize(
    "name,value",
    [
        ("FLAMBEAU_BASE_URL", None),
        ("FLAMBEAU_BASE_URL", "http://example.org"),
        ("FLAMBEAU_BASE_URL", "https://private@example.org"),
        ("FLAMBEAU_BASE_URL", "https://example.org/?private"),
        ("FLAMBEAU_BASE_URL", "https://example.org:private"),
        ("FLAMBEAU_BASE_URL", "ftp://localhost"),
        ("FLAMBEAU_MCP_FOLDER", None),
        ("FLAMBEAU_MCP_FOLDER", "private-folder"),
        ("FLAMBEAU_API_KEY", " private "),
    ],
)
def test_invalid_config_fails_before_stdio_or_network(monkeypatch, capsys, name, value):
    monkeypatch.setenv("FLAMBEAU_BASE_URL", "https://example.org")
    monkeypatch.setenv("FLAMBEAU_MCP_FOLDER", "ops")
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    assert cli.main(["mcp"]) == 2
    out, err = capsys.readouterr()
    assert not out and name in err and "private" not in err


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
async def test_transport_failure_is_a_tool_error(error):
    from flambeau import FlambeauClient
    from flambeau.mcp import create_server

    def offline(request):
        raise error("private endpoint")

    with httpx.Client(
        base_url="https://example.org", transport=httpx.MockTransport(offline)
    ) as http:
        async with Client(create_server(FlambeauClient(http), "ops")) as client:
            failure = await client.call_tool("answer", {"query": "Atlas"})
            assert failure.is_error and "private" not in str(failure)
