# SPDX-License-Identifier: Apache-2.0
"""Lease-serialized Memgraph schema migration runner (Schema v9)."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from uuid import uuid4

from ..config import validate_identifier
from ..db import pool as _pool
from ..db.retry import with_conflict_retry
from ..query import lexical as _lexical
from ..spi import PluginRegistry
from ..storage import unified
from .identity import IDENTITY_REVISION, all_identities

CURRENT_VERSION = 9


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

    @property
    def current(self) -> bool:
        return (
            not self.in_progress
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


@dataclass
class Migration:
    number: int
    name: str
    run: Callable[["MigrationContext"], Awaitable[dict[str, Any]]]


class MigrationContext:
    def __init__(self, workspace: str) -> None:
        self.workspace = validate_identifier(workspace, "workspace")

    async def read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        async with _pool.get_read_session() as session:
            res = await session.run(query, **params)
            rows = [dict(r) async for r in res]
            await res.consume()
            return rows

    async def ddl(self, query: str) -> None:
        async with _pool.get_session() as session:
            try:
                res = await session.run(query)
                await res.consume()
            except Exception as exc:
                if "already exists" in str(exc).lower():
                    return
                raise

    async def write(self, name: str, fn: Callable[[Any], Awaitable[Any]]) -> Any:
        async def _attempt():
            async with _pool.acquire_write_slot(), _pool.get_session() as s:
                async with await s.begin_transaction() as tx:
                    out = await fn(tx)
                    await tx.commit()
                    return out

        return await with_conflict_retry(name, _attempt)


async def read_state(workspace: str) -> SchemaState:
    ws = validate_identifier(workspace, "workspace")
    async with _pool.get_read_session() as session:
        res = await session.run(
            f"MATCH (s:`SchemaVersion_{ws}` {{id: 'schema'}}) "
            "RETURN s.version AS version, s.identity_revision AS rev, "
            "s.applied AS applied, coalesce(s.run_in_progress, false) AS prog"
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
    )


@asynccontextmanager
async def schema_lease(workspace: str):
    ws = validate_identifier(workspace, "workspace")
    owner = uuid4().hex
    lease_label = f"SchemaLease_{ws}"
    async with _pool.get_session() as s:
        try:
            await (
                await s.run(
                    f"CREATE CONSTRAINT ON (l:`{lease_label}`) ASSERT l.id IS UNIQUE"
                )
            ).consume()
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise
        try:
            await (
                await s.run(
                    f"CREATE (l:`{lease_label}` {{id: 'lease', owner: $owner, acquired_at: timestamp()}})",
                    owner=owner,
                )
            ).consume()
        except Exception as exc:
            raise SchemaLeaseBusy(f"Schema lease busy for workspace {ws}") from exc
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


async def _m9_unified_chunks_and_facts(ctx: MigrationContext) -> dict[str, Any]:
    ws = ctx.workspace
    procs = await ctx.read(
        "CALL mg.procedures() YIELD name WHERE name = 'text_search.search' RETURN name"
    )
    if not procs:
        raise RuntimeError(
            "Memgraph text_search.search (Tantivy) is required for Flambeau v9"
        )
    dim: int | None = None
    for q in (
        f"MATCH (v:`Vec_{ws}_chunks`) WHERE v.embedding IS NOT NULL RETURN size(v.embedding) AS dim LIMIT 1",
        f"MATCH (f:`SourceGraphFact_{ws}`) WHERE f.embedding IS NOT NULL RETURN size(f.embedding) AS dim LIMIT 1",
    ):
        rows = await ctx.read(q)
        if rows and rows[0].get("dim"):
            dim = int(rows[0]["dim"])
            break
    if dim is None:
        env_dim = int(os.environ.get("EMBEDDING_DIM", "0") or 0)
        if env_dim > 0:
            dim = env_dim

    await unified.ensure_unified_indexes(ws, embedding_dim=dim)

    chunks_migrated = 0
    after = ""
    while True:
        docs = await ctx.read(
            f"MATCH (d:`DocStatus_{ws}`) WHERE d.id > $after AND d.status = 'processed' "
            "WITH d ORDER BY d.id LIMIT 512 "
            "RETURN d.id AS id, d.file_path AS file_path, d.__native_generation AS gen ORDER BY id",
            after=after,
        )
        if not docs:
            break
        after = docs[-1]["id"]
        doc_ids = [d["id"] for d in docs]
        doc_meta = {d["id"]: d for d in docs}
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
            kv = json.loads(row["kv_data"]) if row.get("kv_data") else {}
            content = (
                row["v_content"]
                if row.get("v_content") is not None
                else (kv.get("content") or "")
            )
            dmeta = doc_meta.get(row["doc_id"], {})
            batch[row["id"]] = {
                "doc_id": row["doc_id"],
                "gen": dmeta.get("gen") or row.get("v_gen") or "legacy-v8",
                "order_idx": int(kv.get("chunk_order_index") or 0),
                "file_path": row.get("file_path")
                or kv.get("file_path")
                or dmeta.get("file_path")
                or "unknown_source",
                "content": content,
                "tokens": int(kv.get("tokens") or 0),
                "embedding": row.get("embedding"),
            }
        if batch:
            chunks_migrated += await unified.upsert_chunks_v9(ws, batch)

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
            await unified.write_facts_v9(
                ws,
                m["doc_id"],
                m["gen"],
                entities=ents,
                relations=rels,
                derived=bool(m["derived"]),
                version=int(m["version"] or 2),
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


async def run_migration(
    workspace: str,
    *,
    default_folder: str = "default",
    plugins: PluginRegistry | None = None,
) -> SchemaReport:
    """Bring ``workspace`` to schema v9 idempotently under ``SchemaLease_{ws}``."""
    ws = validate_identifier(workspace, "workspace")
    before = await read_state(ws)
    ctx = MigrationContext(ws)
    applied: list[str] = []
    details: dict[str, Any] = {}

    async with schema_lease(ws):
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
                fid=validate_identifier(default_folder, "folder"),
            )
            await res.consume()

        await ctx.write(f"schema.folder[{ws}]", _ensure_folder)

        migrations = list(CORE_MIGRATIONS)
        if plugins is not None:
            for sp in plugins.schema_plugins:
                migrations.extend(sp.migrations())
        migrations.sort(key=lambda m: m.number)

        for mig in migrations:
            if before.version < mig.number:
                details[mig.name] = await mig.run(ctx)
                applied.append(mig.name)

        applied_all = list(dict.fromkeys([*before.applied, *applied]))

        async def _stamp(tx):
            res = await tx.run(
                f"MERGE (s:`SchemaVersion_{ws}` {{id: 'schema'}}) "
                "SET s.version = $ver, s.identity_revision = $rev, "
                "s.applied = $applied, s.run_in_progress = false",
                ver=max(CURRENT_VERSION, *(m.number for m in migrations)),
                rev=IDENTITY_REVISION,
                applied=applied_all,
            )
            await res.consume()

        await ctx.write(f"schema.stamp[{ws}]", _stamp)

    after = await read_state(ws)
    return SchemaReport(
        workspace=ws,
        before=before,
        after=after,
        applied=applied,
        details=details,
        skipped=not applied and before.current,
    )
