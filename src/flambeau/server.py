# SPDX-License-Identifier: Apache-2.0
"""Headless Flambeau service. Injected runtimes remain caller-owned."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from secrets import compare_digest
from urllib.parse import unquote_to_bytes

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import TypeAdapter

from . import __version__, contracts
from .config import FlambeauConfig
from .contracts import AnswerBody, DocumentIngestBody, RetrieveBody, ScopeBody
from .lifecycle import jobs
from .runtime import FlambeauRuntime
from .spi import AdmissionRejected, PluginRegistry, PostCommitError, ScopePredicateError

__all__ = [
    "create_app",
    "AnswerBody",
    "DocumentIngestBody",
    "RetrieveBody",
    "ScopeBody",
]


def _error(description: str) -> dict:
    return {"model": contracts.ErrorBody, "description": description}


def _ndjson_schema() -> dict:
    # Each line is a separate JSON document. Keep local definitions under
    # components for code generators resolving references from the schema root.
    return TypeAdapter(
        contracts.Delta | contracts.Done | contracts.ConflictDone
    ).json_schema(ref_template="#/components/schemas/{model}")


def create_app(
    runtime: FlambeauRuntime | None = None,
    *,
    config: FlambeauConfig | None = None,
    plugins: PluginRegistry | None = None,
) -> FastAPI:
    rt = runtime or FlambeauRuntime(config=config, plugins=plugins)
    api_key = os.getenv("FLAMBEAU_API_KEY")
    if api_key is not None and (
        not api_key.strip()
        or not api_key.isascii()
        or not api_key.isprintable()
        or api_key != api_key.strip()
    ):
        raise ValueError("FLAMBEAU_API_KEY must be a non-empty ASCII header value")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if runtime is not None:
            yield
        else:
            async with rt:
                yield

    app = FastAPI(
        title="Flambeau",
        version=__version__,
        description="Text retrieval and citation checks. Configure FLAMBEAU_API_KEY for a shared service key. Enforce per-user rights in the host application.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> contracts.Health:
        """Process liveness. No database or provider requests."""
        return contracts.Health(status="ok", engine="flambeau", version=__version__)

    @app.get(
        "/ready",
        responses={503: _error("Database or embedding configuration unavailable")},
    )
    async def ready() -> contracts.Health:
        """Check storage and local embedding settings without calling a model."""
        try:
            await rt.check_ready()
        except Exception as exc:
            raise HTTPException(
                503, "Storage or embedding configuration unavailable"
            ) from exc
        return await health()

    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    async def authenticate(value: str | None = Depends(header)):
        if api_key is not None and (
            not value or not compare_digest(value.encode(), api_key.encode())
        ):
            raise HTTPException(
                401, "Service key required", headers={"WWW-Authenticate": "APIKey"}
            )

    router = APIRouter(
        prefix="/v2",
        dependencies=[Depends(authenticate)],
        responses={
            401: _error("The configured service key is missing or invalid"),
            409: _error("Conflicting write or changed evidence"),
            503: _error("A required dependency is unavailable"),
        },
    )

    async def unavailable(_request: Request, _exc: Exception):
        return JSONResponse(status_code=503, content={"detail": "Service unavailable"})

    for exc_type in (Neo4jError, DriverError, TimeoutError, ScopePredicateError):
        app.add_exception_handler(exc_type, unavailable)

    @app.exception_handler(ValueError)
    async def invalid_input(_request: Request, _exc: ValueError):
        # Match FastAPI's validation error schema without echoing model input.
        error = {
            "loc": ["body"],
            "msg": "Invalid input or token limit exceeded",
            "type": "value_error",
        }
        return JSONResponse(status_code=422, content={"detail": [error]})

    @app.exception_handler(RuntimeError)
    async def runtime_error(request: Request, exc: RuntimeError):
        if isinstance(exc, (jobs.JobBusy, jobs.LeaseLost)):
            return JSONResponse(
                status_code=409, content={"detail": "Document write conflict"}
            )
        if str(exc).startswith("conflict:"):
            return JSONResponse(status_code=409, content={"detail": "Evidence changed"})
        return await unavailable(request, exc)

    @router.post("/documents", responses={403: _error("Rejected by admission policy")})
    async def ingest_document(
        body: DocumentIngestBody,
    ) -> contracts.ProcessedDocument | contracts.ParkedDocument:
        """Index text in a workspace. A parked document was not published."""
        try:
            return await rt.ingest_text(
                body.text,
                doc_id=body.document_id,
                file_path=body.file_path,
                folder=body.folder,
                allocation=body.allocation,
                metadata=body.metadata,
            )
        except AdmissionRejected as exc:
            raise HTTPException(403, str(exc)) from exc

    @router.delete(
        "/documents/{doc_id}",
        responses={404: _error("No such document in this folder")},
    )
    async def delete_document(
        request: Request,
        doc_id: contracts.DocumentId,
        folder: contracts.Folder | None = None,
    ) -> contracts.RemovalBody:
        """Remove one membership. Encode spaces in the ID as %20. Purge on the last membership."""
        # Reject ambiguous paths before a deletion. Some ASGI adapters decode
        # twice, turning a literal "%20" in one ID into a space in another.
        raw_path = request.scope.get("raw_path")
        if raw_path is not None:
            segment = raw_path.rsplit(b"/", 1)[-1]
            if unquote_to_bytes(segment) != doc_id.encode("utf-8"):
                raise HTTPException(
                    422,
                    detail=[
                        {
                            "loc": ["path", "doc_id"],
                            "msg": "Ambiguous document ID encoding",
                            "type": "value_error",
                        }
                    ],
                )
        hooks_status = "ok"
        try:
            removals = await rt.delete_documents([doc_id], folder=folder)
        except PostCommitError as exc:
            removals, hooks_status = exc.removals, "failed"
        if doc_id not in removals:
            raise HTTPException(404, "Document not found in folder")
        rem = removals[doc_id]
        return contracts.RemovalBody(
            document_id=doc_id,
            physically_deleted=rem.physical,
            remaining_folders=rem.remaining,
            hooks_status=hooks_status,
        )

    @router.post("/retrieve")
    async def retrieve(body: RetrieveBody) -> contracts.RetrieveResult:
        """Return passages, sources and generations. This calls the embedder only."""
        return await rt.retrieve(
            body.query,
            folder=body.folder,
            strategy=body.strategy,
            top_k=contracts.BUDGETS[body.budget],
            filters=body.scope.filters(),
        )

    event = _ndjson_schema()
    definitions = event.pop("$defs")
    stream_content = {
        "application/x-ndjson": {
            "schema": {
                "type": "string",
                "description": "One JSON event per line. A conflict yields only done with status query_failed.",
            },
            "x-ndjson-event": event,
        }
    }

    @router.post(
        "/answer",
        response_model=contracts.AnswerResult,
        responses={
            200: {
                "description": "JSON answer or buffered NDJSON ending with done",
                "content": stream_content,
            },
        },
    )
    async def answer(body: AnswerBody):
        """Check attribution and numeric literals. A citation cannot establish meaning."""
        try:
            result = await rt.answer(
                body.query,
                folder=body.folder,
                strategy=body.strategy,
                top_k=contracts.BUDGETS[body.budget],
                filters=body.scope.filters(),
                stream=body.stream,
            )
        except RuntimeError as exc:
            if body.stream and str(exc).startswith("conflict:"):
                line = contracts.ConflictDone().model_dump_json() + "\n"
                return StreamingResponse(
                    iter([line]), media_type="application/x-ndjson"
                )
            raise

        if not body.stream:
            return result
        done = contracts.Done(
            type="done",
            status=result["status"],
            sources=result["sources"],
            meta=result["meta"],
        )
        deltas = (
            [contracts.Delta.model_validate(d) for d in result["deltas"]]
            if done.status == "grounded"
            else []
        )

        async def events():
            for delta in deltas:
                yield delta.model_dump_json() + "\n"
            yield done.model_dump_json() + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    app.include_router(router)
    generate = app.openapi

    def openapi():
        schema = generate()
        schema["components"]["schemas"].update(definitions)
        if api_key is None:
            for path, methods in schema["paths"].items():
                if path.startswith("/v2/"):
                    for operation in methods.values():
                        choices = operation["security"]
                        if {} not in choices:
                            choices.append({})
        return schema

    app.openapi = openapi
    return app
