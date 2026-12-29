# SPDX-License-Identifier: Apache-2.0
"""Request-local transaction binding for bounded administrative maintenance.

All Flambeau stores and a *copy* of the native graph driver use the same Bolt
transaction. No shared runtime object is replaced or patched per request.
Backend retry helpers cannot open a separate session or commit a partial result.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from contextvars import ContextVar


class AtomicStatementFailed(RuntimeError):
    """Keep a statement failure within its owning administrative transaction."""


class TransactionSession:
    def __init__(self, tx):
        self.tx = tx

    async def run(self, *args, **kwargs):
        try:
            return await self.tx.run(*args, **kwargs)
        except Exception as exc:
            raise AtomicStatementFailed("Administrative transaction failed") from exc

    async def execute_write(self, callback, *args, **kwargs):
        return await callback(self, *args, **kwargs)

    execute_read = execute_write

    async def begin_transaction(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        # Domain errors propagate to the owner, which may persist a failed
        # declaration. Driver errors already invalidate the Bolt transaction.
        return False

    async def rollback(self):
        # A helper may swallow a failure. Never commit its partial writes.
        await self.tx.rollback()

    async def commit(self):
        # The outer owner publishes all nested store writes together.
        pass

    @asynccontextmanager
    async def session(self, **_kwargs):
        yield self


current_transaction: ContextVar[TransactionSession | None] = ContextVar(
    "flambeau_administrative_transaction", default=None
)


@asynccontextmanager
async def bind_transaction(tx):
    session = TransactionSession(tx)
    token = current_transaction.set(session)
    try:
        yield session
    finally:
        current_transaction.reset(token)
