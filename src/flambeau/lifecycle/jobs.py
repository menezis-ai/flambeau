# SPDX-License-Identifier: Apache-2.0
"""Memgraph-native document jobs, fenced across workers and restarts (ADR 014).

The schema stamp is written only while admitting or claiming work. Execution
uses independent, persistent document locks. A lease is a capability to
*attempt* a write. Each transaction checks it on the server and writes the
same job, lock and document that a takeover or deletion has to change.

The database clock (Memgraph timestamp(), microseconds) owns all expirations.
Never renew a dead lease, including one that has not yet been claimed again.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from ..db import pool as _pool
from ..config import validate_identifier
from ..db.retry import is_unique_violation, with_conflict_retry
from ..schema.runner import CURRENT_VERSION
from ..schema.identity import IDENTITY_REVISION

logger = logging.getLogger(__name__)
_INLINE_HISTORY = 50


class JobBusy(RuntimeError):
    """The document or workspace is unavailable for admission."""


class LeaseLost(RuntimeError):
    """Abort the entire transaction and stop this attempt."""


class JobCancelled(LeaseLost):
    """Stop processing and acknowledge the request with terminal abandon."""


@dataclass(frozen=True)
class Lease:
    workspace: str
    doc_id: str
    job_id: str
    owner: str
    fence: int
    kind: str
    stage: str
    payload: dict
    attempt: int


def _ttl(seconds):
    value = int(seconds * 1_000_000)
    if value <= 0:
        raise ValueError("A lease needs a positive TTL")
    return value


def _payload(payload):
    if not isinstance(payload, dict):
        raise TypeError("Job payload must be a mapping")
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _job(row):
    props = dict(row["job"])
    props["job_id"] = props.pop("id")
    props["payload"] = json.loads(props.pop("payload_json"))
    return props


def _lease(workspace, row):
    job = _job(row)
    return Lease(
        workspace,
        **{
            k: job[k]
            for k in (
                "doc_id",
                "job_id",
                "owner",
                "fence",
                "kind",
                "stage",
                "payload",
                "attempt",
            )
        },
    )


async def _one(tx, query, **params):
    result = await tx.run(query, **params)
    record = await result.single()
    await result.consume()
    return record


async def _write(operation, fn):
    async def attempt():
        async with _pool.acquire_write_slot(), _pool.get_session() as session:
            async with await session.begin_transaction() as tx:
                result = await fn(tx)
                await tx.commit()
                return result

    return await with_conflict_retry(
        f"ingestion_jobs.{operation}",
        attempt,
        # Concurrent multipart uploads all bump the same schema admission
        # epoch. A burst can outlive the smaller independent-operation budget.
        max_attempts=12 if operation in {"submit", "retry_failed", "claim"} else 6,
        retry_unique_violation=operation in {"native_ingest", "parsed"},
    )


def _admission_guard(ws):
    # The lease creator writes this node too. An absent lease alone would be a
    # read/write race under snapshot isolation. Never admit on an old schema.
    return (
        f"MATCH (v:`SchemaVersion_{ws}` {{id:'schema'}}) "
        f"WHERE v.version>={CURRENT_VERSION} AND v.identity_revision>={IDENTITY_REVISION} "
        "AND NOT coalesce(v.run_in_progress,false) "
        f"AND NOT EXISTS {{ MATCH (:`SchemaLease_{ws}` {{id:'lease'}}) }} "
        "SET v.__admission_epoch=coalesce(v.__admission_epoch,0)+1 "
    )


async def guard_workspace_tx(tx, workspace):
    """Fence a destructive reservation against a concurrent maintenance lease."""
    ws = validate_identifier(workspace, "workspace")
    if not await _one(tx, _admission_guard(ws) + "RETURN v.id AS id"):
        raise JobBusy(ws)


async def _submit(
    workspace, doc_id, owner, kind, payload, ttl, job_id, *, inline=False
):
    ws = validate_identifier(workspace, "workspace")
    if kind not in {"ingest", "promote"} or not doc_id:
        raise ValueError("Expected an ingestion or promotion for a document")
    job_id = job_id or uuid4().hex

    async def write(tx):
        if inline:
            # Inline work has no durable text payload. After a crash only a
            # fresh request can restart it, never a queue worker.
            await _cancel_tx(
                tx,
                ws,
                f"MATCH (j:`IngestionJob_{ws}` {{doc_id:$doc, inline:true}}) "
                "WHERE j.state='leased' AND j.lease_expires_at<=timestamp() ",
                failed=False,
                doc=doc_id,
            )
            # Leave room for this attempt in the per-document history.
            # Queue jobs with durable checkpoints have a separate lifecycle.
            await (
                await tx.run(
                    f"MATCH (old:`IngestionJob_{ws}` {{doc_id:$doc, inline:true}}) "
                    "WHERE old.finished_at IS NOT NULL "
                    "WITH old ORDER BY old.finished_at DESC, old.id DESC SKIP $keep "
                    "DELETE old",
                    doc=doc_id,
                    keep=_INLINE_HISTORY - 1,
                )
            ).consume()
        row = await _one(
            tx,
            _admission_guard(ws)
            + f"WITH v OPTIONAL MATCH (d:`DocStatus_{ws}` {{id:$doc}}) "
            "WITH v,d WHERE d.__delete_claim IS NULL AND (d IS NOT NULL OR $kind='ingest') "
            f"MERGE (l:`DocumentLock_{ws}` {{id:$doc}}) "
            "WITH v,d,l WHERE l.job_id IS NULL "
            "SET l.fence=coalesce(l.fence,0)+1, l.job_id=$job, l.updated_at=timestamp() "
            f"CREATE (j:`IngestionJob_{ws}` {{id:$job,doc_id:$doc,kind:$kind,state:$state,"
            "stage:$stage,payload_json:$payload,payload_version:1,owner:$owner,fence:l.fence,cancel_requested:false,"
            "attempt:$attempt,admission_epoch:v.__admission_epoch,created_at:timestamp(),updated_at:timestamp(),"
            "lease_expires_at:timestamp()+$ttl,bound:d IS NOT NULL,inline:$inline,"
            "source_gen:coalesce(d.__native_generation,''),source_epoch:coalesce(d.__membership_epoch,0)}) "
            "FOREACH (_ IN CASE WHEN d IS NOT NULL THEN [1] ELSE [] END | SET d.__ingestion_job=j.id) "
            "RETURN properties(j) AS job",
            doc=doc_id,
            job=job_id,
            kind=kind,
            owner=owner,
            ttl=_ttl(ttl) if owner else 0,
            attempt=1 if owner else 0,
            stage="parsing" if owner and kind == "ingest" else "queued",
            payload=_payload(payload if payload is not None else {}),
            state="leased" if owner else "queued",
            inline=inline,
        )
        if not row:
            raise JobBusy(doc_id)
        return _lease(ws, row) if owner else job_id

    try:
        return await _write("submit", write)
    except Exception as exc:
        if is_unique_violation(exc):
            raise JobBusy(doc_id) from exc
        raise


async def admit(
    workspace, doc_id, *, owner, kind="ingest", payload=None, ttl=60, job_id=None
) -> Lease:
    """Pre-lease before exposing the local upload to another worker."""
    if not owner:
        raise ValueError("An owner is required for a pre-lease")
    return await _submit(workspace, doc_id, owner, kind, payload, ttl, job_id)


async def enqueue(
    workspace, doc_id, *, kind="promote", payload=None, job_id=None
) -> str:
    return await _submit(workspace, doc_id, None, kind, payload, 0, job_id)


async def claim(workspace, *, owner, ttl=60) -> Lease | None:
    """Claim the oldest queued or expired job. Never steal a live local parse."""
    ws = validate_identifier(workspace, "workspace")
    if not owner:
        raise ValueError("An owner is required")

    async def write(tx):
        # A cancelled worker that died cannot acknowledge its request. Close
        # its expired job instead of delivering the cancelled payload again.
        await _cancel_tx(
            tx,
            ws,
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state='leased' "
            "AND (j.cancel_requested OR coalesce(j.inline,false)) "
            "AND j.lease_expires_at<=timestamp() ",
            failed=True,
        )
        row = await _one(
            tx,
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state='queued' OR "
            "(j.state='leased' AND NOT coalesce(j.inline,false) AND NOT j.cancel_requested "
            "AND j.lease_expires_at<=timestamp()) "
            f"MATCH (l:`DocumentLock_{ws}` {{id:j.doc_id}}) "
            "WHERE l.job_id=j.id AND l.fence=j.fence "
            f"OPTIONAL MATCH (d:`DocStatus_{ws}` {{id:j.doc_id}}) "
            "WITH j,l,d WHERE d.__delete_claim IS NULL AND (NOT j.bound OR d.__ingestion_job=j.id) "
            "WITH j,l ORDER BY j.created_at,j.id LIMIT 1 "
            + _admission_guard(ws)
            + "SET l.fence=l.fence+1, l.updated_at=timestamp(), j.fence=l.fence,"
            "j.owner=$owner,j.lease_expires_at=timestamp()+$ttl,j.updated_at=timestamp(),"
            "j.attempt=j.attempt+1,j.admission_epoch=v.__admission_epoch,"
            "j.retry_wait=null,j.state='leased' RETURN properties(j) AS job",
            owner=owner,
            ttl=_ttl(ttl),
        )
        return _lease(ws, row) if row else None

    return await _write("claim", write)


async def _guarded(
    tx,
    lease,
    *,
    require_doc=True,
    allow_cancel=False,
    bind=False,
    check_source=False,
    changes="",
    **params,
):
    ws = validate_identifier(lease.workspace, "workspace")
    row = await _one(
        tx,
        f"MATCH (j:`IngestionJob_{ws}` {{id:$job}}),(l:`DocumentLock_{ws}` {{id:$doc}}) "
        "WHERE j.state='leased' AND j.owner=$owner AND j.fence=$fence AND j.doc_id=$doc "
        "AND j.lease_expires_at>timestamp() AND l.job_id=j.id AND l.fence=$fence "
        "AND ($allow_cancel OR NOT j.cancel_requested) "
        f"OPTIONAL MATCH (d:`DocStatus_{ws}` {{id:$doc}}) "
        "WITH j,l,d WHERE d.__delete_claim IS NULL AND (NOT $required OR d IS NOT NULL) "
        "AND (NOT j.bound OR d.__ingestion_job=j.id) "
        "AND (j.bound OR NOT $required OR ($bind AND d.__ingestion_job IS NULL)) "
        "AND (NOT $check_source OR (j.bound=(d IS NOT NULL) "
        "AND j.source_gen=coalesce(d.__native_generation,'') "
        "AND j.source_epoch=coalesce(d.__membership_epoch,0))) "
        "SET j.updated_at=timestamp(),l.updated_at=timestamp() "
        "FOREACH (_ IN CASE WHEN $required OR j.bound THEN [1] ELSE [] END | "
        "SET d.__ingestion_job=j.id,j.bound=true) " + changes + " RETURN j.id AS id",
        job=lease.job_id,
        doc=lease.doc_id,
        owner=lease.owner,
        fence=lease.fence,
        required=require_doc,
        bind=bind,
        check_source=check_source,
        allow_cancel=allow_cancel,
        **params,
    )
    if not row:
        if not allow_cancel and await _one(
            tx,
            f"MATCH (j:`IngestionJob_{ws}` {{id:$job,owner:$owner,fence:$fence}}) "
            "WHERE j.state='leased' AND j.cancel_requested AND j.lease_expires_at>timestamp() RETURN j.id",
            job=lease.job_id,
            owner=lease.owner,
            fence=lease.fence,
        ):
            raise JobCancelled("cancelled")
        raise LeaseLost(lease.job_id)


async def guard_tx(tx, lease, *, require_doc=True):
    """Call in each bounded write transaction. Only initial ingest may lack d."""
    await _guarded(tx, lease, require_doc=require_doc)


async def checkpoint_tx(tx, lease, stage, *, payload=None, ttl=60):
    """Publish a durable stage in the transaction containing its data."""
    await _guarded(
        tx,
        lease,
        bind=True,
        changes="SET j.stage=$stage,j.lease_expires_at=timestamp()+$ttl,j.payload_json=coalesce($payload,j.payload_json)",
        stage=stage,
        ttl=_ttl(ttl),
        payload=_payload(payload) if payload is not None else None,
    )


async def checkpoint(lease, stage, *, payload=None, ttl=60):
    await _write(
        "checkpoint",
        lambda tx: checkpoint_tx(tx, lease, stage, payload=payload, ttl=ttl),
    )


async def heartbeat(lease, *, ttl=60, allow_cancel=True):
    await _write(
        "heartbeat",
        lambda tx: _guarded(
            tx,
            lease,
            require_doc=False,
            allow_cancel=allow_cancel,
            changes="SET j.lease_expires_at=timestamp()+$ttl",
            ttl=_ttl(ttl),
        ),
    )


async def set_retry_wait(lease, details):
    """A provider pause is visible on all pods and cannot survive a new fence."""
    await _write(
        "retry_wait",
        lambda tx: _guarded(
            tx,
            lease,
            changes="SET j.retry_wait=$details",
            details=json.dumps(details) if details else None,
        ),
    )


async def check_retry(lease):
    """Abort an extended pause promptly when another pod requests cancellation."""
    await _write("retry_check", lambda tx: _guarded(tx, lease))


_RELEASE = (
    "SET j.state=$terminal, j.retry_wait=null,j.owner=null,j.lease_expires_at=null,j.finished_at=timestamp(),"
    "j.updated_at=timestamp(),j.error=$error,l.job_id=null,l.updated_at=timestamp(),"
    "j.payload_json=CASE WHEN j.stage='parsing' OR j.kind='promote' THEN '{}' ELSE j.payload_json END "
    "FOREACH (_ IN CASE WHEN d.__ingestion_job=j.id THEN [1] ELSE [] END | REMOVE d.__ingestion_job) "
)
_FAIL_INGEST = (
    "FOREACH (_ IN CASE WHEN d.__ingestion_job=j.id AND j.kind='ingest' AND "
    "d.__delete_claim IS NULL AND coalesce(d.status,'') <> 'processed' THEN [1] ELSE [] END | "
    "SET d.status='failed',d.__failed_ingestion_job=j.id,d.error_msg=$error,d.updated_at=$now) "
)


async def publish_tx(tx, lease):
    """Fence and complete atomically with the caller's final publication."""
    await _guarded(tx, lease, changes=_RELEASE, terminal="succeeded", error=None)


async def publish_inline(workspace, doc_id, prepare, publish, *, ttl=60):
    """Reserve a document, prepare outside Bolt, then atomically replace it.

    Only the winning request performs provider work. Its in-memory preparation
    can be reused on a write conflict. The lease and source checks run again
    in each attempt, so a deletion or a changed membership wins over stale work.
    """
    lease = await _submit(
        workspace, doc_id, uuid4().hex, "ingest", {}, ttl, None, inline=True
    )
    try:
        work = asyncio.create_task(prepare())
        try:
            while not work.done():
                done, _ = await asyncio.wait({work}, timeout=ttl / 3)
                if not done:
                    await heartbeat(lease, ttl=ttl, allow_cancel=False)
            prepared = work.result()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

        async def commit(tx):
            await _guarded(tx, lease, require_doc=False, check_source=True)
            result = await publish(tx, prepared)
            await _guarded(
                tx, lease, bind=True, changes=_RELEASE, terminal="succeeded", error=None
            )
            return result

        return await _write("native_ingest", commit)
    except BaseException as exc:
        # Never store provider responses, document text or credentials in a job.
        failure = type(exc).__name__
        cancelled = isinstance(exc, (asyncio.CancelledError, JobCancelled))
        try:
            await _write(
                "fail",
                lambda tx: _guarded(
                    tx,
                    lease,
                    require_doc=False,
                    allow_cancel=True,
                    changes=_RELEASE,
                    terminal="cancelled" if cancelled else "failed",
                    error=failure,
                ),
            )
        except LeaseLost:
            pass  # The job was revoked or taken over. Its new owner holds the fence.
        except Exception:
            logger.exception("Could not release ingestion lease %s", lease.job_id)
        raise


async def complete(lease):
    await _write("complete", lambda tx: publish_tx(tx, lease))


async def dismiss(lease):
    """Release a duplicate or rejected admission without altering document status."""
    await _write("dismiss", lambda tx: dismiss_tx(tx, lease))


async def dismiss_tx(tx, lease):
    await _guarded(
        tx, lease, require_doc=False, changes=_RELEASE, terminal="cancelled", error=None
    )


async def abandon(lease, *, retry=True, error=""):
    """Release to another attempt or mark a terminal failure."""
    if retry:
        return await _write(
            "retry",
            lambda tx: _guarded(
                tx,
                lease,
                require_doc=False,
                changes="SET j.state='queued',j.owner=null,j.lease_expires_at=null,j.error=$error",
                error=str(error)[:1024],
            ),
        )
    await _write("fail", lambda tx: fail_tx(tx, lease, error))


_REOPEN = (
    "SET l.job_id=j.id,l.fence=l.fence+1, j.fence=l.fence,j.attempt=0, "
    "j.state='queued',j.cancel_requested=false,j.finished_at=null,j.error=null,"
    "d.__ingestion_job=j.id,d.__failed_ingestion_job=null "
)


async def fail_tx(tx, lease, error):
    await _guarded(
        tx,
        lease,
        require_doc=False,
        allow_cancel=True,
        changes=_FAIL_INGEST + _RELEASE,
        terminal="failed",
        error=str(error)[:1024],
        now=datetime.now(timezone.utc).isoformat(),
    )

    if lease.kind != "ingest":
        return
    # A retry requested during a running job must survive a later failure
    # (#551). Serialize failure and retry on the same admission epoch. The
    # next claim advances the job past every request in this attempt, so
    # repeated requests coalesce and cannot cause an automatic retry loop.
    ws = validate_identifier(lease.workspace, "workspace")
    await _one(
        tx,
        _admission_guard(ws) + f"WITH v MATCH (j:`IngestionJob_{ws}` {{id:$job}}) "
        "WHERE j.admission_epoch<v.__manual_retry_epoch AND j.state='failed' "
        "AND j.stage<>'parsing' AND NOT j.cancel_requested "
        f"MATCH (d:`DocStatus_{ws}` {{id:j.doc_id}}),(l:`DocumentLock_{ws}` {{id:j.doc_id}}) "
        "WHERE d.__failed_ingestion_job=j.id AND d.__delete_claim IS NULL "
        "AND NOT coalesce(d.__upload_properties_state,'') IN ['pending','failed'] "
        "AND d.__ingestion_job IS NULL AND l.job_id IS NULL AND l.fence=j.fence "
        + _REOPEN
        + "RETURN count(j) AS n",
        job=lease.job_id,
    )


async def _cancel_tx(tx, ws, selection, *, failed, **params):
    row = await _one(
        tx,
        selection + f"MATCH (l:`DocumentLock_{ws}` {{id:j.doc_id}}) "
        "WHERE l.job_id=j.id AND j.fence=l.fence AND j.state IN ['queued','leased'] "
        f"OPTIONAL MATCH (d:`DocStatus_{ws}` {{id:j.doc_id}}) "
        + (_FAIL_INGEST if failed else "")
        + _RELEASE
        + "SET l.fence=l.fence+1 RETURN count(j) AS n",
        terminal="cancelled",
        error="cancelled" if failed else None,
        now=datetime.now(timezone.utc).isoformat(),
        **params,
    )
    return row["n"]


async def revoke_many_tx(tx, workspace, doc_ids) -> int:
    """Revoke active jobs in the same transaction as physical deletion."""
    ws = validate_identifier(workspace, "workspace")
    return await _cancel_tx(
        tx,
        ws,
        f"UNWIND $ids AS id MATCH (j:`IngestionJob_{ws}` {{doc_id:id}}) ",
        failed=False,
        ids=sorted(set(doc_ids)),
    )


async def revoke_tx(tx, workspace, doc_id) -> bool:
    return bool(await revoke_many_tx(tx, workspace, [doc_id]))


async def cancel(workspace) -> int:
    ws = validate_identifier(workspace, "workspace")

    async def request(tx):
        # A provider call already in flight remains busy until its worker
        # acknowledges cancellation, or its lease expires.
        terminal = await _cancel_tx(
            tx,
            ws,
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state='queued' OR "
            "(j.state='leased' AND j.lease_expires_at<=timestamp()) ",
            failed=True,
        )
        row = await _one(
            tx,
            f"MATCH (j:`IngestionJob_{ws}` {{state:'leased'}}) "
            "SET j.cancel_requested=true,j.updated_at=timestamp() RETURN count(j) AS n",
        )
        return terminal + row["n"]

    return await _write("cancel", request)


async def has_active_jobs(workspace) -> bool:
    ws = validate_identifier(workspace, "workspace")
    async with _pool.get_session() as session:
        return bool(
            await _one(
                session,
                f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state IN ['queued','leased'] RETURN 1 LIMIT 1",
            )
        )


async def queue_status(workspace) -> list[dict]:
    """All active work plus the most recent fifty terminal jobs, one snapshot."""
    ws = validate_identifier(workspace, "workspace")
    async with _pool.get_session() as session:
        result = await session.run(
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state IN ['queued','leased'] "
            "RETURN properties(j) AS job ORDER BY j.created_at "
            f"UNION ALL MATCH (j:`IngestionJob_{ws}`) WHERE j.finished_at IS NOT NULL "
            "RETURN properties(j) AS job ORDER BY j.finished_at DESC LIMIT 50"
        )
        rows = [_job(row) async for row in result]
        await result.consume()
    return rows


async def retry_failed(workspace, *, pending=False, recover_properties=None):
    """Only reopen an admitted, failed ingestion with a checkpoint still owned by d."""
    ws = validate_identifier(workspace, "workspace")

    async def write(tx):
        # A manual retry may repair an interrupted ADR 015 declaration. Replay
        # only a still-owned failed admission, never an arbitrary FAILED row.
        # The same transaction schedules the recovered document or rolls back
        # on invalid property values, before any text is sent to a model.
        declarations = []
        if not pending and recover_properties is not None:
            from ..db.atomic import bind_transaction

            result = await tx.run(
                f"MATCH (d:`DocStatus_{ws}` {{status:'failed'}}) "
                "WHERE d.__upload_properties_state IN ['pending','failed'] "
                "AND d.__upload_properties_payload IS NOT NULL "
                "AND d.__delete_claim IS NULL AND d.__ingestion_job IS NULL "
                f"WITH d MATCH (j:`IngestionJob_{ws}` {{id:d.__failed_ingestion_job}}) "
                f"MATCH (l:`DocumentLock_{ws}` {{id:d.id}}) "
                "WHERE j.doc_id=d.id "
                "AND j.kind='ingest' AND j.stage<>'parsing' AND j.state IN ['failed','cancelled'] "
                "AND l.job_id IS NULL RETURN d.id AS id ORDER BY d.id LIMIT 100"
            )
            declarations = [
                {"id": row["id"], "props": {}, "folder": None} async for row in result
            ]
            if declarations:
                async with bind_transaction(tx):
                    await recover_properties(ws, declarations)

        row = await _one(
            tx,
            _admission_guard(ws)
            + ("" if pending else "SET v.__manual_retry_epoch=v.__admission_epoch ")
            + f"WITH v MATCH (d:`DocStatus_{ws}`) "
            + (
                "WHERE (d.status=$status OR d.id IN $recovered) "
                if declarations
                else "WHERE d.status=$status "
            )
            + "AND NOT coalesce(d.__upload_properties_state,'') IN ['pending','failed'] "
            "WITH d, coalesce(d.__failed_ingestion_job,d.__native_generation) AS id "
            f"MATCH (j:`IngestionJob_{ws}` {{id:id}}) "
            f"MATCH (l:`DocumentLock_{ws}` {{id:d.id}}) "
            "WHERE j.doc_id=d.id AND j.kind='ingest' AND j.stage<>'parsing' "
            "AND (j.state IN ['failed','cancelled'] OR ($pending AND j.state='succeeded')) AND d.__delete_claim IS NULL "
            "AND l.job_id IS NULL AND d.__ingestion_job IS NULL "
            + _REOPEN
            + "RETURN count(j) AS n",
            recovered=[item["id"] for item in declarations],
            status="pending" if pending else "failed",
            pending=pending,
        )
        return row["n"]

    return await _write("retry_failed", write)
