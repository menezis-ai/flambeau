# SPDX-License-Identifier: Apache-2.0
"""Exercise a freshly generated Python client against the in-process v2 API.

Run from the checkout with an isolated environment.

    uv run --no-project --with . --with openapi-python-client==0.28.0 python scripts/check_generated_client.py

Only the runtime is mocked. The HTTP transport runs the actual FastAPI routes,
validation and response serializers without a database or model provider.
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from export_contract import encode, examples
from flambeau import AdmissionRejected, FlambeauConfig, FlambeauRuntime
from flambeau.server import create_app


async def check():
    from generated import AuthenticatedClient, models
    from generated.api.default import (
        answer_v2_answer_post as answer,
        delete_document_v2_documents_doc_id_delete as delete,
        health_health_get as health,
        ingest_document_v2_documents_post as ingest,
        ready_ready_get as ready,
        retrieve_v2_retrieve_post as retrieve,
    )

    data = json.loads(encode(examples()))
    docs, search, qa = data["documents"], data["retrieve"], data["answer"]
    rt = AsyncMock(spec=FlambeauRuntime)
    key = "test-service-key"
    with patch.dict(os.environ, FLAMBEAU_API_KEY=key):
        app = create_app(runtime=rt)

    async def expect(operation, status, model, **kwargs):
        response = await operation.asyncio_detailed(client=client, **kwargs)
        assert response.status_code == status, response.content
        assert isinstance(response.parsed, model), response.parsed
        assert response.parsed.to_dict() == json.loads(response.content)
        return response.parsed

    async def stream():
        # The generated JSON method assumes every 200 is a single object.
        # Frame NDJSON lines explicitly, using generated request and event models.
        body = models.AnswerBody.from_dict(qa["stream_request"])
        request = answer._get_kwargs(body=body)
        events = []
        async with client.get_async_httpx_client().stream(**request) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/x-ndjson")
            async for line in response.aiter_lines():
                event = json.loads(line)
                if event["type"] == "delta":
                    model = models.Delta
                elif event["status"] == "query_failed":
                    model = models.ConflictDone
                else:
                    model = models.Done
                events.append(model.from_dict(event).to_dict())
        assert [e["type"] for e in events].count("done") == 1
        assert events[-1]["type"] == "done"
        return events

    async with AuthenticatedClient(
        base_url="http://testserver",
        token=key,
        auth_header_name="X-API-Key",
        prefix="",
        raise_on_unexpected_status=True,
        httpx_args={"transport": httpx.ASGITransport(app=app)},
    ) as client:
        await expect(health, 200, models.Health)
        rt.check_ready.side_effect = RuntimeError("offline")
        await expect(ready, 503, models.ErrorBody)

        document = models.DocumentIngestBody.from_dict(docs["request"])
        rt.ingest_text.return_value = docs["processed"]
        added = await expect(ingest, 200, models.ProcessedDocument, body=document)
        assert added.generation == docs["processed"]["generation"]
        rt.ingest_text.return_value = docs["parked"]
        await expect(ingest, 200, models.ParkedDocument, body=document)
        rt.ingest_text.side_effect = AdmissionRejected("blocked", "policy")
        await expect(ingest, 403, models.ErrorBody, body=document)
        await expect(
            ingest,
            422,
            models.HTTPValidationError,
            body=models.DocumentIngestBody(text=" "),
        )

        query = models.RetrieveBody.from_dict(search["request"])
        for case in ("result", "empty"):
            rt.retrieve.return_value = search[case]
            result = await expect(retrieve, 200, models.RetrieveResult, body=query)
            assert result.to_dict() == search[case]
        traced = models.RetrieveBody.from_dict(search["trace_request"])
        rt.retrieve.return_value = search["trace_result"]
        result = await expect(retrieve, 200, models.RetrieveResult, body=traced)
        assert rt.retrieve.await_args.kwargs["include_trace"] is True
        assert result.to_dict() == search["trace_result"]
        await expect(
            retrieve,
            422,
            models.HTTPValidationError,
            body=models.RetrieveBody(query="Atlas", folder="ops-team"),
        )

        question = models.AnswerBody.from_dict(qa["request"])
        rt.answer.return_value = {**qa["result"], "deltas": qa["events"][:-1]}
        await expect(answer, 200, models.AnswerResult, body=question)
        assert await stream() == qa["events"]
        rt.answer.side_effect = RuntimeError("conflict: evidence changed")
        await expect(answer, 409, models.ErrorBody, body=question)
        assert await stream() == qa["conflict_events"]

        did = added.document_id
        rt.delete_documents.return_value = {
            did: SimpleNamespace(physical=True, remaining=[])
        }
        await expect(delete, 200, models.RemovalBody, doc_id=did)
        rt.delete_documents.return_value = {}
        await expect(delete, 404, models.ErrorBody, doc_id=did)
        del client.get_async_httpx_client().headers["X-API-Key"]
        await expect(delete, 401, models.ErrorBody, doc_id=did)


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    with TemporaryDirectory() as temp, patch.dict(os.environ):
        os.environ.pop("FLAMBEAU_API_KEY", None)
        schema = create_app(config=FlambeauConfig()).openapi()
        Path(temp, "openapi.json").write_bytes(encode(schema))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "openapi_python_client",
                "generate",
                "--path",
                "openapi.json",
                "--meta",
                "none",
                "--output-path",
                "generated",
                "--fail-on-warning",
            ],
            cwd=temp,
            check=True,
        )
        sys.path.insert(0, temp)
        try:
            asyncio.run(check())
        finally:
            sys.path.pop(0)
    print("Generated client passed JSON and line-by-line NDJSON checks.")


if __name__ == "__main__":
    main()
