# SPDX-License-Identifier: Apache-2.0
"""Document-scoped retry budgets for embeddings and idempotent reads (ADR 012).

Retry waits belong to the fenced job in Memgraph. A restarted worker never
inherits a previous owner's in-memory submissions or status.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import time
from contextvars import ContextVar
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from functools import wraps

from ..types import WorkerTimeoutError

from ..config import get_env as _get_env
from ..db import pool as _pool

logger = logging.getLogger("flambeau")
_active_recovery: ContextVar[IngestionRecovery | None] = ContextVar(
    "flambeau_ingestion_recovery", default=None
)


@dataclass
class EmbeddingBatch:
    """An interrupted caller can rejoin its submission and remaining pause."""

    group_attempts: int
    attempts: int = 0
    deadline: float = 0.0
    pending: asyncio.Task | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def recovery_enabled() -> bool:
    return _get_env("FLAMBEAU_INGESTION_RECOVERY", "on").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _seconds(name: str, default: float) -> float:
    try:
        value = float(_get_env(name, str(default)))
        if math.isfinite(value) and value >= 0:
            return value
    except (TypeError, ValueError):
        pass
    return default


def _is_sdk_transport_error(exc: Exception) -> bool:
    # httpx/OpenAI are optional in the public storage distribution. Their
    # transport exceptions have no status code; class ancestry identifies
    # them without making either SDK a new backend dependency.
    return any(
        (
            cls.__module__.startswith("httpx")
            and cls.__name__
            in {"NetworkError", "TimeoutException", "RemoteProtocolError"}
        )
        or (
            cls.__module__.startswith("openai") and cls.__name__ == "APIConnectionError"
        )
        for cls in type(exc).__mro__
    )


def is_transient_embedding_error(exc: Exception) -> bool:
    """Recognize timeouts/connection errors and retryable HTTP responses.

    SDKs may wrap a standard connection/timeout exception. Inspect causes, not
    arbitrary message substrings (an authentication/validation error must not
    become retryable because its text happens to mention a timeout).
    """
    seen = set()
    transient = False
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (TimeoutError, ConnectionError, WorkerTimeoutError)):
            transient = True
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return status in {408, 429, 500, 502, 503, 504}
        if any(
            cls.__module__.startswith("httpx")
            and cls.__name__ in {"UnsupportedProtocol", "LocalProtocolError"}
            for cls in type(exc).__mro__
        ):
            return False
        if _is_sdk_transport_error(exc):
            transient = True
        exc = exc.__cause__ or exc.__context__
    return transient


def current_recovery():
    return _active_recovery.get() if recovery_enabled() else None


def _parse_retry_after(value) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0


def retry_after_seconds(exc: Exception) -> float:
    """Respect provider back-pressure, including SDK-wrapped HTTP errors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        headers = getattr(getattr(exc, "response", None), "headers", None)
        value = headers.get("retry-after") if headers is not None else None
        if value is not None:
            return _parse_retry_after(value)
        exc = exc.__cause__ or exc.__context__
    return 0.0


def embedding_batch_key(namespace: str, contents: list[str]) -> str:
    raw = json.dumps([namespace, contents], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class IngestionRecovery:
    doc_id: str
    lease: object
    exhausted: dict[str, Exception] = field(default_factory=dict)
    batches: dict[str, EmbeddingBatch] = field(default_factory=dict)
    closed: bool = False

    def check_batch(self, key: str) -> None:
        if self.closed:
            raise asyncio.CancelledError
        if key in self.exhausted:
            raise self.exhausted[key]

    async def wait(self, seconds: float, next_attempt: int, total: int) -> None:
        from . import jobs

        details = {
            "doc_id": self.doc_id,
            "next_attempt": next_attempt,
            "max_attempts": total,
            "resume_at": time.time() + seconds,
        }
        await jobs.set_retry_wait(self.lease, details)
        logger.warning(
            "Ingestion %s: embedding retry %d/%d in %.1fs",
            self.doc_id,
            next_attempt,
            total,
            seconds,
        )
        try:
            deadline = time.monotonic() + seconds
            while True:
                if self.closed:
                    raise asyncio.CancelledError
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(1.0, remaining))
                if remaining > 1:
                    await jobs.check_retry(self.lease)
        finally:
            await jobs.set_retry_wait(self.lease, None)

    async def embed(self, key: str, call, contents: list[str], attempts: int):
        self.check_batch(key)
        batch = self.batches.setdefault(key, EmbeddingBatch(attempts))
        async with batch.lock:
            return await self._resume_batch(key, batch, call, contents)

    async def _resume_batch(self, key, batch, call, contents):
        self.check_batch(key)
        total = batch.group_attempts * 2
        while True:
            self.check_batch(key)
            if batch.deadline:
                await self.wait(
                    max(0.0, batch.deadline - time.monotonic()),
                    batch.attempts + 1,
                    total,
                )
                batch.deadline = 0.0
            if batch.pending is None:
                batch.attempts += 1

                # Own the native queued submission, not its provider worker.
                # A cancelled outer VDB caller must not cancel/lose this future.
                async def submit():
                    timeout = _seconds("FLAMBEAU_EMBEDDING_TIMEOUT", 30.0) or 30.0
                    async with asyncio.timeout(timeout):
                        return await call(contents)

                batch.pending = asyncio.create_task(submit())
            try:
                result = await asyncio.shield(batch.pending)
            except Exception as exc:
                batch.pending = None
                logger.warning(
                    "Ingestion %s: embedding attempt %d/%d failed (%s)",
                    self.doc_id,
                    batch.attempts,
                    total,
                    type(exc).__name__,
                )
                if batch.attempts == total or not is_transient_embedding_error(exc):
                    self.exhausted[key] = exc
                    raise
                delay = 1.0
                if batch.attempts == batch.group_attempts:
                    delay = _seconds("FLAMBEAU_INGESTION_RETRY_PAUSE", 60.0)
                    delay += random.uniform(
                        0, _seconds("FLAMBEAU_INGESTION_RETRY_JITTER", 5.0)
                    )
                delay = max(delay, retry_after_seconds(exc))
                batch.deadline = time.monotonic() + delay
                await self.wait(delay, batch.attempts + 1, total)
                batch.deadline = 0.0
            else:
                # Results belong to the upsert again once handed back. Retain
                # only interrupted batches, never a document-wide vector cache.
                self.batches.pop(key, None)
                return result

    async def close(self):
        self.closed = True
        pending = [batch.pending for batch in self.batches.values() if batch.pending]
        # Do not return the document worker to its queue while a provider runs.
        # Native worker timeouts remain in force; no new submission is allowed.
        cancelled = False
        if pending:
            drain = asyncio.gather(*pending, return_exceptions=True)
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError:
                    cancelled = True
        self.batches.clear()
        self.exhausted.clear()
        if cancelled:
            raise asyncio.CancelledError


@asynccontextmanager
async def document_recovery(lease):
    """Own only this attempt's provider futures. Never replay document writes."""
    recovery = IngestionRecovery(lease.doc_id, lease) if recovery_enabled() else None
    token = _active_recovery.set(recovery)
    try:
        yield recovery
    finally:
        _active_recovery.reset(token)
        if recovery is not None:
            await recovery.close()


def retry_closed_read(function):
    """Replay a complete read once, after its old session has been released."""

    @wraps(function)
    async def read(self, *args, **kwargs):
        try:
            return await function(self, *args, **kwargs)
        except Exception as exc:
            if not recovery_enabled() or not _pool._is_closed_transport_error(exc):
                raise
            logger.warning(
                "%s: closed Bolt transport; retrying read once", function.__qualname__
            )
            return await function(self, *args, **kwargs)

    return read
