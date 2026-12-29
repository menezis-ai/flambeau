# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Flambeau DB layer (atomic, retry, capabilities, pool) and lifecycle recovery/crash."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from flambeau.db import atomic, capabilities, pool, retry
from flambeau.lifecycle import crash, recovery


class _FakeResult:
    def __init__(self, rows=None):
        self._rows = list(rows or [])

    def __aiter__(self):
        async def _gen():
            for r in self._rows:
                yield r

        return _gen()

    async def single(self):
        return self._rows[0] if self._rows else None

    async def consume(self):
        return None


@pytest.mark.asyncio
async def test_atomic_transaction_session_commit_rollback_and_failure():
    calls = []

    class _FakeTx:
        async def run(self, q, **kw):
            calls.append(("run", q))
            if "BOOM" in q:
                raise RuntimeError("boom")
            return _FakeResult([{"ok": 1}])

        async def commit(self):
            calls.append(("commit",))

        async def rollback(self):
            calls.append(("rollback",))

    tx = _FakeTx()
    async with atomic.bind_transaction(tx) as sess:
        assert atomic.current_transaction.get() is sess
        r = await sess.run("RETURN 1")
        assert await r.single() == {"ok": 1}
        async with await sess.begin_transaction() as nested:
            await nested.run("RETURN 2")
            await nested.commit()
        with pytest.raises(atomic.AtomicStatementFailed):
            await sess.run("BOOM")
    assert atomic.current_transaction.get() is None
    assert ("run", "RETURN 1") in calls and ("run", "RETURN 2") in calls


@pytest.mark.asyncio
async def test_conflict_retry_classifies_transient_and_unique_violations():
    assert retry.is_conflicting_transaction(
        RuntimeError("Cannot resolve conflicting transactions")
    )
    assert not retry.is_conflicting_transaction(ValueError("bad input"))

    assert retry.is_unique_violation(
        RuntimeError("Unable to commit due to unique constraint violation")
    )
    assert not retry.is_unique_violation(ValueError("plain"))

    attempts = {"n": 0}

    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("Cannot resolve conflicting transactions")
        return "ok"

    assert await retry.with_conflict_retry("op", flaky, max_attempts=4) == "ok"
    assert attempts["n"] == 3

    async def unique_flaky():
        attempts["n"] += 1
        if attempts["n"] == 4:
            raise RuntimeError("unique constraint violation")
        return "uok"

    assert (
        await retry.with_conflict_retry(
            "op_u",
            unique_flaky,
            max_attempts=3,
            retry_unique_violation=True,
        )
        == "uok"
    )

    with pytest.raises(ValueError):
        await retry.with_conflict_retry(
            "op_v", AsyncMock(side_effect=ValueError("nope"))
        )


@pytest.mark.asyncio
async def test_capabilities_override_probe_and_fail_closed(monkeypatch):
    capabilities.reset_capability_cache()
    monkeypatch.setenv("FLAMBEAU_MAGE", "off")
    assert await capabilities.has_procedure("community_detection.get") is False
    assert await capabilities.is_mage_available() is False
    snap = await capabilities.get_mage_capability_snapshot()
    assert snap.available is False and snap.procedures is None

    monkeypatch.setenv("FLAMBEAU_MAGE", "on")
    assert await capabilities.has_procedure("community_detection.get") is True
    assert await capabilities.is_mage_available() is True

    monkeypatch.setenv("FLAMBEAU_MAGE", "auto")
    capabilities.reset_capability_cache()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def run(self, q):
            return _FakeResult(
                [{"name": "mg.procedures"}, {"name": "community_detection.get"}]
            )

    monkeypatch.setattr(capabilities, "get_read_session", lambda: _FakeSession())
    procs = await capabilities.get_available_procedures()
    assert "community_detection.get" in procs
    assert (
        await capabilities.has_all_procedures(
            "mg.procedures", "community_detection.get"
        )
        is True
    )
    assert await capabilities.is_mage_available() is True
    snap2 = await capabilities.get_mage_capability_snapshot()
    assert snap2.available is True and snap2.procedures == procs

    capabilities.reset_capability_cache()

    class _BrokenSession:
        async def __aenter__(self):
            raise ConnectionError("down")

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(capabilities, "get_read_session", lambda: _BrokenSession())
    assert await capabilities.get_available_procedures() == frozenset()
    snap3 = await capabilities.get_mage_capability_snapshot()
    assert snap3.available is None
    capabilities.reset_capability_cache()


@pytest.mark.asyncio
async def test_pool_config_helpers_errors_and_write_slot(monkeypatch):
    metrics = []
    pool.set_storage_metric_recorder(lambda outcome: metrics.append(outcome))
    pool._record_storage_metric("ok")
    assert metrics == ["ok"]
    pool.set_storage_metric_recorder(None)

    assert pool._is_closed_transport_error(
        RuntimeError("Failed to read from defunct connection")
    )
    assert not pool._is_closed_transport_error(ValueError("plain"))
    assert pool.is_sync_replication_error(
        RuntimeError("Failed to replicate transaction to SYNC replica")
    )
    sync_payload = pool.memgraph_exception_payload(
        RuntimeError("Failed to replicate transaction to SYNC replica")
    )
    assert sync_payload["type"] == "MemgraphSyncReplicationWarning"
    payload = pool.memgraph_exception_payload(RuntimeError("socket boom"))
    assert payload["type"] == "MemgraphDependencyError"
    assert "socket boom" in pool._short_exception_detail(RuntimeError("socket boom"))

    monkeypatch.setenv("MEMGRAPH_POOL_SIZE", "32")
    assert pool._read_pool_size() == 32
    monkeypatch.setenv("MEMGRAPH_READ_POOL_SIZE", "12")
    assert pool._read_read_pool_size() == 12
    monkeypatch.setenv("MEMGRAPH_WRITE_CONCURRENCY", "4")
    assert pool._read_write_concurrency() == 4
    monkeypatch.setenv("MEMGRAPH_OPERATION_TIMEOUT", "45")
    assert pool._read_operation_timeout() == 45.0
    monkeypatch.setenv("MEMGRAPH_CONNECTION_ACQUIRE_TIMEOUT", "3")
    assert pool._read_connection_acquire_timeout() == 3.0
    monkeypatch.setenv("MEMGRAPH_WRITE_SLOT_ACQUIRE_TIMEOUT", "2")
    assert pool._read_write_slot_acquire_timeout() == 2.0
    monkeypatch.setenv("MEMGRAPH_IDLE_DISCONNECT_SECONDS", "600")
    assert pool._read_idle_disconnect_seconds() == 600.0
    monkeypatch.setenv("MEMGRAPH_MAX_CONNECTION_LIFETIME", "900")
    assert pool._read_max_connection_lifetime() == 900.0

    async with pool.acquire_write_slot():
        assert True

    monkeypatch.setenv("MEMGRAPH_POOL_SIZE", "-5")
    assert pool._read_pool_size() > 0


@pytest.mark.asyncio
async def test_ingestion_recovery_classification_retry_and_crash_hooks(monkeypatch):
    monkeypatch.setenv("FLAMBEAU_INGESTION_RECOVERY", "on")
    assert recovery.recovery_enabled() is True
    monkeypatch.setenv("FLAMBEAU_INGESTION_RECOVERY", "off")
    assert recovery.recovery_enabled() is False

    assert recovery.is_transient_embedding_error(TimeoutError("timed out")) is True
    assert recovery.is_transient_embedding_error(ConnectionResetError("reset")) is True
    http_429 = type(
        "RateErr",
        (Exception,),
        {
            "status_code": 429,
            "response": SimpleNamespace(headers={"retry-after": "1.5"}),
        },
    )()
    assert recovery.is_transient_embedding_error(http_429) is True
    assert recovery.retry_after_seconds(http_429) == 1.5
    assert recovery.is_transient_embedding_error(ValueError("bad dim")) is False

    k1 = recovery.embedding_batch_key("chunks", ["a", "b"])
    k2 = recovery.embedding_batch_key("chunks", ["a", "b"])
    assert k1 == k2

    calls = {"n": 0}

    class _Reader:
        @recovery.retry_closed_read
        async def fetch(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Failed to read from defunct connection")
            return [1, 2, 3]

    monkeypatch.setenv("FLAMBEAU_INGESTION_RECOVERY", "on")
    assert await _Reader().fetch() == [1, 2, 3]
    assert calls["n"] == 2

    monkeypatch.setenv("FLAMBEAU_INGESTION_RETRY_PAUSE", "0.001")
    monkeypatch.setenv("FLAMBEAU_INGESTION_RETRY_JITTER", "0.001")
    monkeypatch.setenv("FLAMBEAU_EMBEDDING_TIMEOUT", "5")
    emb_calls = {"n": 0}

    async def flaky_embed(texts):
        emb_calls["n"] += 1
        if emb_calls["n"] == 1:
            raise TimeoutError("transient timeout")
        return [[1.0, 0.0] for _ in texts]

    from flambeau.lifecycle import jobs as jobs_mod

    monkeypatch.setattr(jobs_mod, "set_retry_wait", AsyncMock())
    monkeypatch.setattr(jobs_mod, "heartbeat", AsyncMock())
    monkeypatch.setattr(jobs_mod, "check_retry", AsyncMock())
    fake_lease = SimpleNamespace(
        doc_id="doc-rec-1", workspace="ws_rec", job_id="j1", fence=1
    )
    async with recovery.document_recovery(fake_lease) as rec:
        assert recovery.current_recovery() is rec
        vecs = await rec.embed("chunks", flaky_embed, ["hello"], attempts=3)
        assert vecs == [[1.0, 0.0]]
        assert emb_calls["n"] == 2
    assert recovery.current_recovery() is None

    crash.install()
    crash.install()
