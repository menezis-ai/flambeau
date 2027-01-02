# SPDX-License-Identifier: Apache-2.0
"""Validate published request/response pairs without starting the service."""

import ast
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator

from flambeau import __version__

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_versioned_examples_match_published_schema():
    api = json.loads((DOCS / f"openapi-{__version__}.json").read_text())
    cases = json.loads((DOCS / f"examples-{__version__}.json").read_text())
    assert api["info"]["version"] == cases["version"] == __version__

    def check(schema, data):
        validator = Draft202012Validator({"components": api["components"], **schema})
        validator.validate(data)

    for name, responses in {
        "documents": ("parked", "processed"),
        "retrieve": ("result", "empty"),
        "answer": ("result",),
    }.items():
        operation = api["paths"]["/v2/" + name]["post"]
        request_schema = operation["requestBody"]["content"]["application/json"][
            "schema"
        ]
        check(request_schema, cases[name]["request"])
        content = operation["responses"]["200"]["content"]
        for key in responses:
            check(content["application/json"]["schema"], cases[name][key])
        if name == "retrieve":
            assert "include_trace" not in cases[name]["request"]
            assert "trace" not in cases[name]["result"]
            assert "trace" not in cases[name]["empty"]
            check(request_schema, cases[name]["trace_request"])
            check(content["application/json"]["schema"], cases[name]["trace_result"])
            assert cases[name]["trace_request"]["include_trace"] is True
            traced = cases[name]["trace_result"]
            assert [row["n"] for row in traced["trace"]] == [
                passage["n"] for passage in traced["passages"]
            ]
        if name == "answer":
            check(request_schema, cases[name]["stream_request"])
            event = content["application/x-ndjson"]["x-ndjson-event"]
            for row in cases[name]["events"] + cases[name]["conflict_events"]:
                check(event, row)
    deletion = api["paths"]["/v2/documents/{doc_id}"]["delete"]["responses"]["200"]
    check(deletion["content"]["application/json"]["schema"], cases["delete"])


def test_guides_are_parseable_and_linked():
    for path in [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "llms.txt",
        *DOCS.glob("*.md"),
    ]:
        text = path.read_text()
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if "://" not in link:
                target = link.partition("#")[0]
                assert (path.parent / target).exists(), (path, link)
        for language, block in re.findall(r"```(\w+)\n(.*?)```", text, re.S):
            if language == "json":
                json.loads(block)
            if language == "ndjson":
                for line in block.splitlines():
                    json.loads(line)
            if language == "python":
                ast.parse(block)
        for body in re.findall(r"-d '([^']+)'", text):
            json.loads(body)


def test_documented_admission_example_rejects_large_utf8(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.delenv("FLAMBEAU_API_KEY", None)
    example = (
        (DOCS / "extensions.md")
        .read_text()
        .split("```python\n", 1)[1]
        .split("```", 1)[0]
    )
    namespace = {}
    exec(compile(example, "docs/extensions.md", "exec"), namespace)
    # No lifespan, database or credentials. The policy must stop before any I/O.
    response = TestClient(namespace["app"]).post(
        "/v2/documents", json={"text": "é" * 50001}
    )
    assert response.status_code == 403
    assert "100,000" in response.json()["detail"]
