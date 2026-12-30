# SPDX-License-Identifier: Apache-2.0
"""Lease-serialized Memgraph schema migration runner (Schema v9)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import batched
from typing import Any, Awaitable, Callable
from uuid import uuid4

from ..config import (
    DEFAULT_EMBEDDING_DIM,
    embedding_dim_from_env,
    requested_embedding_dim,
    validate_identifier,
)
from ..db import pool as _pool
from ..db.retry import with_conflict_retry
from ..query import lexical as _lexical
from ..spi import PluginRegistry, bolt_write_tx_guard
from ..storage import unified
from .identity import IDENTITY_REVISION, all_identities

CURRENT_VERSION = 9
# Pre-journal workspaces may only record a version for the core v9 step.
# Higher numbers may belong to extensions, so future core steps must also
# be identified by name and cannot use the highest version as a cutoff.
_LEGACY_CORE_VERSION = 9


class SchemaLeaseBusy(RuntimeError):
    """Another schema runner currently holds the workspace lease."""


class SchemaOutOfDate(RuntimeError):
    """Workspace schema is behind this build."""


@dataclass(frozen=True)
class SchemaState:
    version: int
    identity_revision: int
    applied: tuple[str, ...] = ()
    in_progress: bool = False
    pending: str | None = None

    @property
    def current(self) -> bool:
        return (
            not self.in_progress
            and self.pending is None
            and self.version >= CURRENT_VERSION
            and self.identity_revision >= IDENTITY_REVISION
        )


@dataclass
class SchemaReport:
    workspace: str
    before: SchemaState
    after: SchemaState
    applied: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    embedding_dim: int = int(DEFAULT_EMBEDDING_DIM)


@dataclass
class Migration:
    """Use a stable, globally unique name. Numbers order extension steps."""

    number: int
    name: str
    run: Callable[["MigrationContext"], Awaitable[dict[str, Any]]]


class MigrationContext:
    def __init__(
        self,
        workspace: str,
        *,
        owner: str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self.workspace = validate_identifier(workspace, "workspace")
        self.owner = owner
        self.embedding_dim = embedding_dim

    async def _guard(self, runner, *, write: bool) -> None:
        if self.owner is None:
            return
        # A concurrent manual recovery must conflict with in-flight writes.
        touch = "SET l.checked_at = timestamp() " if write else ""
        res = await runner.run(
            f"MATCH (l:`SchemaLease_{self.workspace}` {{id:'lease',owner:$owner}}) "
            f"{touch}RETURN l.id",
            owner=self.owner,
        )
        row = await res.single()
        await res.consume()
        if not row:
            raise SchemaLeaseBusy(f"Lost schema lease for workspace {self.workspace}")

    async def read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        async with _pool.get_read_session() as session:
            res = await session.run(query, **params)
            rows = [dict(r) async for r in res]
            await res.consume()
            return rows

    async def ddl(self, query: str) -> None:
        async with _pool.get_session() as session:
            await self._guard(session, write=False)
            try:
                res = await session.run(query)
                await res.consume()
            except Exception as exc:
                if "already exists" in str(exc).lower():
                    return
                raise

    async def write(
        self,
        name: str,
        fn: Callable[[Any], Awaitable[Any]],
        *,
        retry_unique_violation: bool = False,
    ) -> Any:
        async def _attempt():
            async with _pool.acquire_write_slot(), _pool.get_session() as s:
                async with await s.begin_transaction() as tx:
                    await self._guard(tx, write=True)
                    with bolt_write_tx_guard():
                        out = await fn(tx)
                    await tx.commit()
                    return out

        return await with_conflict_retry(
            name, _attempt, retry_unique_violation=retry_unique_violation
        )


async def read_state(workspace: str) -> SchemaState:
    ws = validate_identifier(workspace, "workspace")
    async with _pool.get_read_session() as session:
        res = await session.run(
            f"MATCH (s:`SchemaVersion_{ws}` {{id: 'schema'}}) "
            "RETURN s.version AS version, s.identity_revision AS rev, "
            "s.applied AS applied, coalesce(s.run_in_progress, false) AS prog, "
            "s.pending AS pending"
        )
        row = await res.single()
        await res.consume()
    if not row:
        return SchemaState(0, 0)
    return SchemaState(
        version=int(row["version"] or 0),
        identity_revision=int(row["rev"] or 0),
        applied=tuple(row["applied"] or ()),
        in_progress=bool(row["prog"]),
        pending=row["pending"],
    )


@asynccontextmanager
async def schema_lease(workspace: str, *, recover_lease: str | None = None):
    """Acquire the maintenance lock or explicitly recover a stopped owner.

    A time limit cannot distinguish a crashed process from a long-running DDL
    operation. Offline recovery therefore requires the previous owner's ID.
    """
    ws = validate_identifier(workspace, "workspace")
    owner = uuid4().hex
    lease_label = f"SchemaLease_{ws}"
    ctx = MigrationContext(ws)
    await ctx.ddl(f"CREATE CONSTRAINT ON (l:`{lease_label}`) ASSERT l.id IS UNIQUE")

    async def _claim(tx):
        if recover_lease is None:
            res = await tx.run(
                f"MERGE (l:`{lease_label}` {{id:'lease'}}) "
                "ON CREATE SET l.owner=$owner, l.acquired_at=timestamp() "
                "RETURN l.owner AS owner",
                owner=owner,
            )
        else:
            res = await tx.run(
                f"MATCH (l:`{lease_label}` {{id:'lease',owner:$previous}}) "
                "SET l.owner=$owner, l.acquired_at=timestamp() RETURN l.owner AS owner",
                previous=recover_lease,
                owner=owner,
            )
        claim = await res.single()
        await res.consume()
        if not claim:
            raise SchemaLeaseBusy(
                f"No matching schema lease to recover for workspace {ws}"
            )
        if claim["owner"] != owner:
            raise SchemaLeaseBusy(
                f"Schema lease busy for workspace {ws}, owner={claim['owner']}. "
                "Wait for completion. See docs/operations.md for offline recovery."
            )
        # Serialize acquisition with lifecycle.jobs._admission_guard.
        await (
            await tx.run(
                f"MATCH (v:`SchemaVersion_{ws}` {{id:'schema'}}) "
                "SET v.__admission_epoch=coalesce(v.__admission_epoch,0)+1"
            )
        ).consume()

    await ctx.write(f"schema.lease[{ws}]", _claim, retry_unique_violation=True)
    try:
        yield owner
    finally:
        async with _pool.get_session() as s:
            await (
                await s.run(
                    f"MATCH (l:`{lease_label}` {{id: 'lease', owner: $owner}}) DETACH DELETE l",
                    owner=owner,
                )
            ).consume()


def legacy_chunk_ids(raw: str | list[str] | None) -> set[str] | None:
    """Some pre-v9 documents only recorded a count, others list their active IDs."""
    if raw is None:
        return None
    ids = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError("Invalid legacy chunk ID list")
    return set(ids)


async def _workspace_dimension(ctx: MigrationContext, *, legacy: bool) -> int:
    """Resolve the vector width before creating any missing indexes.

    An old workspace can have just one surviving vector index. Inspect each
    existing index, then check data in labels without one. A healthy v9
    workspace needs no scan of its stored vectors during startup.
    """
    ws = ctx.workspace
    dim = ctx.embedding_dim
    indexes = {
        unified.chunk_vector_index(ws): unified.chunk_label(ws),
        unified.fact_entity_vector_index(ws): unified.fact_entity_label(ws),
        unified.fact_relation_vector_index(ws): unified.fact_relation_label(ws),
    }
    scan = set(indexes.values())
    old_labels = {f"Vec_{ws}_chunks", f"SourceGraphFact_{ws}"} if legacy else set()
    for row in await ctx.read("SHOW VECTOR INDEX INFO"):
        name = row["index_name"]
        label = str(row["label"]).lstrip(":")
        if name in indexes:
            if label != indexes[name] or row["property"] != "embedding":
                raise ValueError(f"Index {name} targets the wrong label or property")
            scan.discard(label)
        elif label not in old_labels or row["property"] != "embedding":
            continue
        observed = int(row["dimension"])
        if dim is None:
            dim = observed
        if observed != dim:
            raise ValueError(
                f"Index {name} has dimension {observed}, expected {dim}. "
                "Use a compatible workspace or model."
            )
    for label in sorted(scan | old_labels):
        rows = await ctx.read(
            f"MATCH (v:`{label}`) WHERE v.embedding IS NOT NULL "
            "RETURN DISTINCT size(v.embedding) AS dim LIMIT 2"
        )
        for row in rows:
            observed = int(row["dim"])
            if observed <= 0:
                raise ValueError(f"Empty embedding in {label}")
            if dim is None:
                dim = observed
            if observed != dim:
                raise ValueError(
                    f"Embedding dimension mismatch for {label}: expected {dim}, "
                    f"found {observed}. Check the model or use a new workspace."
                )
    return dim if dim is not None else int(DEFAULT_EMBEDDING_DIM)


async def _m9_unified_chunks_and_facts(ctx: MigrationContext) -> dict[str, Any]:
    ws = ctx.workspace
    procs = await ctx.read(
        "CALL mg.procedures() YIELD name WHERE name = 'text_search.search' RETURN name"
    )
    if not procs:
        raise RuntimeError(
            "Memgraph text_search.search (Tantivy) is required for Flambeau v9"
        )
    dim = ctx.embedding_dim
    await unified.ensure_unified_indexes(ws, embedding_dim=dim)

    chunks_migrated = 0
    after = ""
    while True:
        docs = await ctx.read(
            f"MATCH (d:`DocStatus_{ws}`) WHERE d.id > $after AND d.status = 'processed' "
            "WITH d ORDER BY d.id LIMIT 512 "
            "RETURN d.id AS id, d.file_path AS file_path, d.__native_generation AS gen, "
            "d.chunks_list AS chunks ORDER BY id",
            after=after,
        )
        if not docs:
            break
        after = docs[-1]["id"]
        doc_ids = [d["id"] for d in docs]
        doc_meta = {d["id"]: d for d in docs}
        active = {d["id"]: legacy_chunk_ids(d["chunks"]) for d in docs}
        rows = await ctx.read(
            "UNWIND $ids AS did "
            f"MATCH (v:`Vec_{ws}_chunks` {{full_doc_id: did}}) "
            f"OPTIONAL MATCH (k:`KV_{ws}_text_chunks` {{id: v.id}}) "
            "RETURN v.id AS id, v.full_doc_id AS doc_id, v.file_path AS file_path, "
            "v.content AS v_content, v.embedding AS embedding, "
            "v.__native_generation AS v_gen, k.data AS kv_data",
            ids=doc_ids,
        )
        batch: dict[str, dict[str, Any]] = {}
        for row in rows:
            dmeta = doc_meta[row["doc_id"]]
            ids = active[row["doc_id"]]
            if ids is not None and row["id"] not in ids:
                continue
            gen = dmeta["gen"]
            if gen is not None and row["v_gen"] not in (None, gen):
                if ids is not None:
                    raise SchemaOutOfDate(
                        "Legacy chunk generation differs from its document"
                    )
                continue
            if row["id"] in batch:
                raise SchemaOutOfDate("Duplicate active chunk ID in legacy stores")
            kv = json.loads(row["kv_data"]) if row.get("kv_data") else {}
            content = (
                row["v_content"]
                if row.get("v_content") is not None
                else (kv.get("content") or "")
            )
            batch[row["id"]] = {
                "doc_id": row["doc_id"],
                # The document generation determines visibility in every query.
                "gen": gen if gen is not None else "legacy-v8",
                "order_idx": int(kv.get("chunk_order_index") or 0),
                "file_path": row.get("file_path")
                or kv.get("file_path")
                or dmeta.get("file_path")
                or "unknown_source",
                "content": content,
                "tokens": int(kv.get("tokens") or 0),
                "embedding": row.get("embedding"),
            }
        for window in batched(batch.items(), unified.WRITE_WINDOW):
            chunks_migrated += await ctx.write(
                f"schema.chunks[{ws}]",
                lambda tx: unified.upsert_chunks_v9(ws, dict(window), tx=tx),
            )

    entities_migrated = 0
    relations_migrated = 0
    after = ""
    while True:
        markers = await ctx.read(
            f"MATCH (m:`SourceGraphIndex_{ws}`) WHERE m.id > $after AND m.gen IS NOT NULL "
            "WITH m ORDER BY m.id LIMIT 128 "
            "RETURN m.id AS doc_id, m.gen AS gen, m.version AS version, "
            "coalesce(m.derived, false) AS derived ORDER BY doc_id",
            after=after,
        )
        if not markers:
            break
        after = markers[-1]["doc_id"]
        for m in markers:
            fact_rows = await ctx.read(
                f"MATCH (f:`SourceGraphFact_{ws}` {{doc_id: $doc_id, gen: $gen}}) "
                "RETURN f.kind AS kind, f.rank_id AS rank_id, f.name AS name, "
                "f.entity_type AS entity_type, f.src AS src, f.tgt AS tgt, "
                "f.directed_src AS directed_src, f.directed_tgt AS directed_tgt, "
                "f.keywords AS keywords, f.source_id AS source_id, "
                "f.description AS description, f.weight AS weight, "
                "f.hide_description AS hide_description, f.norm AS norm, "
                "f.embedding AS embedding",
                doc_id=m["doc_id"],
                gen=m["gen"],
            )
            ents = [f for f in fact_rows if f["kind"] == "node"]
            rels = [f for f in fact_rows if f["kind"] == "edge"]
            await ctx.write(
                f"schema.facts[{ws}]",
                lambda tx: unified.write_facts_v9(
                    ws,
                    m["doc_id"],
                    m["gen"],
                    entities=ents,
                    relations=rels,
                    derived=bool(m["derived"]),
                    version=int(m["version"] or 2),
                    tx=tx,
                ),
            )
            entities_migrated += len(ents)
            relations_migrated += len(rels)

    return {
        "embedding_dim": dim,
        "chunks_migrated": chunks_migrated,
        "entities_migrated": entities_migrated,
        "relations_migrated": relations_migrated,
        "tantivy_index": unified.chunk_text_index(ws),
        "folded_terms_enabled": bool(_lexical.folded_terms("clés")),
    }


CORE_MIGRATIONS: tuple[Migration, ...] = (
    Migration(9, "unified-chunks-and-facts", _m9_unified_chunks_and_facts),
)


def _migration_plan(
    before: SchemaState, plugins: PluginRegistry | None
) -> list[Migration]:
    """Track steps by name, including extensions sharing a version number."""
    if before.in_progress and not before.pending:
        raise SchemaOutOfDate(
            "Unfinished migration has no pending step. Verify the backup before restoring."
        )
    extra = [
        step
        for plugin in (plugins.schema_plugins if plugins else ())
        for step in plugin.migrations()
    ]
    names = set()
    for step in (*CORE_MIGRATIONS, *extra):
        if (
            not isinstance(step.name, str)
            or not step.name.strip()
            or step.name in names
        ):
            raise ValueError(f"Missing or duplicate migration name: {step.name!r}")
        if type(step.number) is not int or step.number < 1:
            raise ValueError(f"Invalid migration number for {step.name}")
        names.add(step.name)
    legacy_version = min(before.version, _LEGACY_CORE_VERSION)
    plan = [
        step
        for step in CORE_MIGRATIONS
        if step.number > legacy_version and step.name not in before.applied
    ]
    plan.extend(
        step
        for step in sorted(extra, key=lambda m: (m.number, m.name))
        if step.name not in before.applied
    )
    if before.pending:
        if not any(step.name == before.pending for step in plan):
            raise SchemaOutOfDate(
                f"Cannot resume {before.pending!r}. Enable the original migration plugin."
            )
        # Resume the interrupted step before newly added extension migrations.
        plan.sort(key=lambda step: step.name != before.pending)
    return plan


async def run_migration(
    workspace: str,
    *,
    default_folder: str = "default",
    plugins: PluginRegistry | None = None,
    embedding_dim: int | None = None,
    recover_lease: str | None = None,
) -> SchemaReport:
    """Bring ``workspace`` to schema v9 idempotently under ``SchemaLease_{ws}``."""
    ws = validate_identifier(workspace, "workspace")
    validate_identifier(default_folder, "folder")
    requested = requested_embedding_dim(
        embedding_dim_from_env() if embedding_dim is None else embedding_dim
    )
    applied: list[str] = []
    details: dict[str, Any] = {}

    async with schema_lease(ws, recover_lease=recover_lease) as owner:
        before = await read_state(ws)
        plan = _migration_plan(before, plugins)
        ctx = MigrationContext(ws, owner=owner, embedding_dim=requested)
        # Admission is now closed. A worker admitted before we acquired the
        # lease can still publish until its own lease expires.
        if plan and await ctx.read(
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state='leased' "
            "AND (j.lease_expires_at IS NULL OR j.lease_expires_at>timestamp()) "
            "RETURN 1 LIMIT 1"
        ):
            raise SchemaLeaseBusy(
                f"Drain active ingestion jobs in {ws} before migrating"
            )
        dimension = await _workspace_dimension(
            ctx, legacy=before.version < _LEGACY_CORE_VERSION
        )
        ctx.embedding_dim = dimension
        if before.version >= CURRENT_VERSION:
            await unified.ensure_unified_indexes(ws, embedding_dim=dimension)

        for ident in all_identities(plugins):
            if ident.wildcard:
                continue
            lbl = ident.label.format(ws=ws)
            props = ", ".join(f"n.`{k}`" for k in ident.keys)
            await ctx.ddl(f"CREATE CONSTRAINT ON (n:`{lbl}`) ASSERT {props} IS UNIQUE")
            for k in ident.keys:
                await ctx.ddl(f"CREATE INDEX ON :`{lbl}`(`{k}`)")
        await ctx.ddl(f"CREATE INDEX ON :`IngestionJob_{ws}`(doc_id)")
        await ctx.ddl(f"CREATE INDEX ON :`IngestionJob_{ws}`(state)")
        await ctx.ddl(f"CREATE INDEX ON :`IngestionJob_{ws}`(lease_expires_at)")

        # Ensure default folder exists.
        async def _ensure_folder(tx):
            res = await tx.run(
                f"MERGE (f:`Folder_{ws}` {{id: $fid}}) RETURN f.id",
                fid=default_folder,
            )
            await res.consume()

        await ctx.write(f"schema.folder[{ws}]", _ensure_folder)

        version = before.version
        history = list(before.applied)

        async def _stamp(tx, pending=None):
            res = await tx.run(
                f"MERGE (s:`SchemaVersion_{ws}` {{id: 'schema'}}) "
                "SET s.version = $ver, s.identity_revision = $rev, "
                "s.applied = $applied, s.run_in_progress = $running, s.pending = $pending",
                ver=version,
                rev=max(IDENTITY_REVISION, before.identity_revision),
                applied=history,
                running=pending is not None,
                pending=pending,
            )
            await res.consume()

        # A checkpoint commits the preceding step and names the next one.
        # A crash inside a callback may replay that step. Callbacks must be
        # idempotent because DDL and data changes use separate transactions.
        for step in plan:
            await ctx.write(f"schema.pending[{ws}]", lambda tx: _stamp(tx, step.name))
            details[step.name] = await step.run(ctx)
            version = max(version, step.number)
            history.append(step.name)
            applied.append(step.name)

        version = max(version, CURRENT_VERSION)
        await ctx.write(f"schema.stamp[{ws}]", _stamp)
        after = await read_state(ws)
    return SchemaReport(
        workspace=ws,
        before=before,
        after=after,
        applied=applied,
        details=details,
        skipped=not applied and before.current,
        embedding_dim=dimension,
    )
