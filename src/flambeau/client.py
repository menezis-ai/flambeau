# SPDX-License-Identifier: Apache-2.0
"""Minimal Python HTTP SDK for Flambeau /v2 endpoints."""

from __future__ import annotations

import json
from typing import Any, Iterator
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter

from .contracts import DocumentId

_DOCUMENT_ID = TypeAdapter(DocumentId)


class FlambeauClient:
    """Synchronous HTTP client for Flambeau's headless /v2 API."""

    def __init__(
        self,
        base_url_or_client: str | httpx.Client,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._headers = {"X-API-Key": api_key} if api_key else {}
        if isinstance(base_url_or_client, str):
            self._client = httpx.Client(
                base_url=base_url_or_client.rstrip("/"),
                timeout=timeout,
            )
            self._owns = True
        else:
            self._client = base_url_or_client
            self._owns = False

    def close(self) -> None:
        if self._owns:
            self._client.close()

    def __enter__(self) -> FlambeauClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        r = self._client.get("/health", headers=self._headers)
        r.raise_for_status()
        return r.json()

    def ready(self) -> dict[str, Any]:
        """Check storage and local provider configuration."""
        r = self._client.get("/ready", headers=self._headers)
        r.raise_for_status()
        return r.json()

    def delete_document(
        self, document_id: str, *, folder: str | None = None
    ) -> dict[str, Any]:
        """Remove one membership. Supply the original ID, including any spaces."""
        document_id = _DOCUMENT_ID.validate_python(document_id)
        r = self._client.delete(
            "/v2/documents/" + quote(document_id, safe=""),
            params={"folder": folder} if folder is not None else {},
            headers=self._headers,
        )
        r.raise_for_status()
        return r.json()

    def ingest_text(
        self,
        text: str,
        *,
        document_id: str | None = None,
        file_path: str = "document.md",
        folder: str | None = None,
        allocation: str = "deferred",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "file_path": file_path,
            "allocation": allocation,
        }
        if metadata is not None:
            payload["metadata"] = metadata
        if document_id is not None:
            payload["document_id"] = document_id
        if folder is not None:
            payload["folder"] = folder
        r = self._client.post("/v2/documents", json=payload, headers=self._headers)
        r.raise_for_status()
        return r.json()

    def retrieve(
        self,
        query: str,
        *,
        folder: str | None = None,
        strategy: str = "auto",
        budget: str = "standard",
        docs: list[str] | None = None,
        tags: list[str] | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "budget": budget,
            "scope": {"docs": docs or [], "tags": tags or []},
        }
        if not isinstance(include_trace, bool):
            raise ValueError("include_trace must be a boolean")
        if include_trace:
            # Older servers reject unknown fields, including explicit false.
            payload["include_trace"] = True
        if folder is not None:
            payload["folder"] = folder
        r = self._client.post("/v2/retrieve", json=payload, headers=self._headers)
        r.raise_for_status()
        return r.json()

    def answer(
        self,
        query: str,
        *,
        folder: str | None = None,
        strategy: str = "auto",
        budget: str = "standard",
        stream: bool = False,
        docs: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any] | Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "budget": budget,
            "stream": stream,
            "scope": {"docs": docs or [], "tags": tags or []},
        }
        if folder is not None:
            payload["folder"] = folder
        if not stream:
            r = self._client.post("/v2/answer", json=payload, headers=self._headers)
            r.raise_for_status()
            return r.json()

        def _iter() -> Iterator[dict[str, Any]]:
            with self._client.stream(
                "POST", "/v2/answer", json=payload, headers=self._headers
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    yield event
                    if event["type"] == "done":
                        return
                raise httpx.RemoteProtocolError(
                    "Incomplete answer stream: missing done event"
                )

        return _iter()
