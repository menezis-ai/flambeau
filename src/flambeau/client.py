# SPDX-License-Identifier: Apache-2.0
"""Minimal Python HTTP SDK for Flambeau /v2 endpoints."""

from __future__ import annotations

import json
from typing import Any, Iterator

import httpx


class FlambeauClient:
    """Synchronous HTTP client for Flambeau's headless /v2 API."""

    def __init__(
        self,
        base_url_or_client: str | httpx.Client,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        if isinstance(base_url_or_client, str):
            headers = {"X-API-Key": api_key} if api_key else {}
            self._client = httpx.Client(
                base_url=base_url_or_client.rstrip("/"),
                headers=headers,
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
        r = self._client.get("/health")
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
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "file_path": file_path,
            "allocation": allocation,
        }
        if document_id is not None:
            payload["document_id"] = document_id
        if folder is not None:
            payload["folder"] = folder
        r = self._client.post("/v2/documents", json=payload)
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
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "budget": budget,
            "scope": {"docs": docs or [], "tags": tags or []},
        }
        if folder is not None:
            payload["folder"] = folder
        r = self._client.post("/v2/retrieve", json=payload)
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
            r = self._client.post("/v2/answer", json=payload)
            r.raise_for_status()
            return r.json()

        def _iter() -> Iterator[dict[str, Any]]:
            with self._client.stream("POST", "/v2/answer", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        yield json.loads(line)

        return _iter()
