# SPDX-License-Identifier: Apache-2.0
"""Minimal headless FastAPI server exposing /v2/retrieve, /v2/answer, /v2/documents, /health."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from . import __version__
from .config import FlambeauConfig, RetrievalFilters
from .runtime import FlambeauRuntime
from .spi import AdmissionRejected, PluginRegistry

_BUDGETS = {"compact": 4, "standard": 8, "extended": 16}
_Name = Annotated[str, Field(min_length=1, max_length=512)]
_Strategy = Literal["auto", "fast", "deep"]


class ScopeBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    docs: list[_Name] = Field(default_factory=list, max_length=100)
    tags: list[_Name] = Field(default_factory=list, max_length=100)


class RetrieveBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4096)
    folder: _Name | None = None
    strategy: _Strategy = "auto"
    budget: Literal["compact", "standard", "extended"] = "standard"
    scope: ScopeBody = Field(default_factory=ScopeBody)


class AnswerBody(RetrieveBody):
    stream: StrictBool = False


class DocumentIngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    document_id: _Name | None = None
    file_path: _Name = "document.md"
    folder: _Name | None = None
    allocation: Literal["now", "deferred"] = "deferred"
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_app(
    runtime: FlambeauRuntime | None = None,
    *,
    config: FlambeauConfig | None = None,
    plugins: PluginRegistry | None = None,
) -> FastAPI:
    rt = runtime or FlambeauRuntime(config=config, plugins=plugins)
    owns_runtime = runtime is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if owns_runtime:
            await rt.initialize()
        try:
            yield
        finally:
            if owns_runtime:
                await rt.close()

    app = FastAPI(
        title="Flambeau",
        version=__version__,
        description="Document-owned graph and hybrid retrieval engine",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "engine": "flambeau", "version": __version__}

    @app.post("/v2/documents")
    async def ingest_document(body: DocumentIngestBody) -> dict[str, Any]:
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

    @app.delete("/v2/documents/{doc_id}")
    async def delete_document(doc_id: str, folder: str | None = None) -> dict[str, Any]:
        removals = await rt.delete_documents([doc_id], folder=folder)
        if doc_id not in removals:
            raise HTTPException(404, f"Document {doc_id} not found")
        rem = removals[doc_id]
        return {
            "document_id": doc_id,
            "physically_deleted": rem.physical,
            "remaining_folders": rem.remaining,
        }

    @app.post("/v2/retrieve")
    async def retrieve(body: RetrieveBody) -> dict[str, Any]:
        filters = RetrievalFilters(
            doc_any=frozenset(body.scope.docs),
            tag_all=frozenset(t.lower() for t in body.scope.tags),
        )
        res = await rt.retrieve(
            body.query,
            folder=body.folder,
            strategy=body.strategy,
            top_k=_BUDGETS[body.budget],
            filters=None if filters.is_empty else filters,
        )
        return {
            "passages": res["passages"],
            "sources": res["sources"],
            "meta": res["meta"],
        }

    @app.post("/v2/answer")
    async def answer(body: AnswerBody):
        filters = RetrievalFilters(
            doc_any=frozenset(body.scope.docs),
            tag_all=frozenset(t.lower() for t in body.scope.tags),
        )
        try:
            res = await rt.answer(
                body.query,
                folder=body.folder,
                strategy=body.strategy,
                top_k=_BUDGETS[body.budget],
                filters=None if filters.is_empty else filters,
                stream=body.stream,
            )
        except RuntimeError as exc:
            if str(exc).startswith("conflict:"):
                if body.stream:

                    async def _conflict_stream():
                        yield json.dumps(
                            {
                                "type": "done",
                                "status": "query_failed",
                                "sources": [],
                            },
                            ensure_ascii=False,
                        ) + "\n"

                    return StreamingResponse(
                        _conflict_stream(), media_type="application/x-ndjson"
                    )
                raise HTTPException(409, str(exc)) from exc
            raise HTTPException(503, "Answer unavailable") from exc

        if body.stream:

            async def _strict_stream():
                # Strict buffering: deltas are emitted ONLY after all lines and
                # final revocation validation succeeded.
                if res["status"] == "grounded":
                    for ev in res["deltas"]:
                        yield json.dumps(ev, ensure_ascii=False) + "\n"
                yield json.dumps(
                    {
                        "type": "done",
                        "status": res["status"],
                        "sources": res["sources"],
                        "meta": res["meta"],
                    },
                    ensure_ascii=False,
                ) + "\n"

            return StreamingResponse(
                _strict_stream(), media_type="application/x-ndjson"
            )

        return {
            "status": res["status"],
            "answer": res["answer"],
            "sources": res["sources"],
            "meta": res["meta"],
        }

    return app
