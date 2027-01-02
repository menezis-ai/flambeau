# SPDX-License-Identifier: Apache-2.0
"""Offline removal of retired pre-v9 duplicated stores with fingerprint verification."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ..config import validate_identifier
from ..storage import unified
from . import runner


def legacy_store_targets(workspace: str) -> tuple[str, ...]:
    ws = validate_identifier(workspace, "workspace")
    return (
        f"Vec_{ws}_chunks",
        f"KV_{ws}_text_chunks",
        f"SourceGraphFact_{ws}",
        f"SourceGraphIndex_{ws}",
        f"KV_{ws}_source_graph",
    )


def _bytes(value: Any) -> int | None:
    match = re.fullmatch(r"([0-9.]+)([KMGT]?)i?B", str(value))
    if not match:
        return None
    return round(float(match[1]) * 1024 ** " KMGT".index(match[2] or " "))


async def storage_memory(ctx: runner.MigrationContext) -> dict[str, int | None]:
    rows = await ctx.read("SHOW STORAGE INFO")
    return {
        row["storage info"]: _bytes(row["value"])
        for row in rows
        if row["storage info"]
        in {"memory_tracked", "memory_res", "vector_index_memory_tracked"}
    }


async def _load_legacy_evidence(
    ctx: runner.MigrationContext, docs: list[dict[str, Any]], counts: dict[str, int]
) -> None:
    """Fetch only the legacy evidence needed by this page of published documents."""
    ws = ctx.workspace
    by_id = {doc["id"]: doc for doc in docs}
    for doc in docs:
        doc["external"] = []
        doc["has_legacy_vectors"] = False
        doc["marker_counts"] = []

    # A missing v9 vector is intentional only if a unique legacy copy of
    # that same chunk also stored its vector outside Memgraph.
    candidates = [
        doc["id"] for doc in docs if not doc["chunk_ids"] or doc["unembedded"]
    ]
    if candidates and counts[f"Vec_{ws}_chunks"]:
        rows = await ctx.read(
            f"MATCH (v:`Vec_{ws}_chunks`) WHERE v.full_doc_id IN $ids "
            "RETURN v.full_doc_id AS doc_id, v.id AS id, count(v) AS copies, "
            "count(v.embedding) AS vectors, head(collect(v.__native_generation)) AS gen",
            ids=candidates,
        )
        for row in rows:
            doc = by_id[row["doc_id"]]
            doc["has_legacy_vectors"] = True
            if (
                row["id"] is not None
                and row["copies"] == 1
                and not row["vectors"]
                and (doc["gen"] is None or row["gen"] in (None, doc["gen"]))
            ):
                doc["external"].append(row["id"])

    # Older graphless documents may have neither a deferral flag nor metadata.
    unknown = {
        doc["id"]
        for doc in docs
        if doc["deferred"] is None
        and doc["facts_gen"] is None
        and doc["facts_count"] is None
    }
    if counts[f"SourceGraphIndex_{ws}"]:
        rows = await ctx.read(
            f"MATCH (m:`SourceGraphIndex_{ws}`) WHERE m.id IN $ids "
            "RETURN m.id AS id, m.gen AS gen, m.facts AS facts",
            ids=list(by_id),
        )
        for row in rows:
            doc = by_id[row["id"]]
            unknown.discard(row["id"])
            if row["gen"] == doc["facts_gen"] and row["facts"] is not None:
                doc["marker_counts"].append(int(row["facts"]))

    for label, key in (
        (f"SourceGraphFact_{ws}", "doc_id"),
        (f"KV_{ws}_source_graph", "id"),
    ):
        if unknown and counts[label]:
            for row in await ctx.read(
                f"MATCH (n:`{label}`) WHERE n.{key} IN $ids RETURN DISTINCT n.{key} AS id",
                ids=list(unknown),
            ):
                unknown.discard(row["id"])
    for doc in docs:
        doc["graphless"] = doc["id"] in unknown


def _chunks_complete(doc: dict[str, Any], *, legacy_present: bool) -> bool:
    """Verify identity, multiplicity and usable data in the published generation."""
    expected = runner.legacy_chunk_ids(doc["chunks"])
    published = set(doc["chunk_ids"])
    if doc["copies"] != len(published) or doc["contents"] != doc["copies"]:
        return False
    if expected is not None and published != expected:
        return False
    if doc["expected_count"] is not None and len(published) != int(
        doc["expected_count"]
    ):
        return False
    if not published and doc["has_legacy_vectors"]:
        return False
    # A completed purge has no remaining legacy evidence or data to lose.
    return not legacy_present or set(doc["unembedded"]).issubset(doc["external"])


def _facts_complete(doc: dict[str, Any]) -> bool:
    if doc["deferred"] or doc["graphless"]:
        return True
    if doc["facts_gen"] is None or doc["facts_count"] is None:
        return False
    facts = doc["ent_n"] + doc["rel_n"]
    return facts == int(doc["facts_count"]) and all(
        count == facts for count in doc["marker_counts"]
    )


async def _plan(ctx: runner.MigrationContext) -> dict[str, Any]:
    ws = ctx.workspace
    state = await runner.read_state(ws)
    if not state.current:
        raise runner.SchemaOutOfDate(
            "Run `flambeau migrate` before purging legacy stores"
        )

    blocked: dict[str, int] = {}
    digest = hashlib.sha256()
    clabel = unified.chunk_label(ws)
    elabel = unified.fact_entity_label(ws)
    rlabel = unified.fact_relation_label(ws)

    for key, q in (
        (
            "busy_jobs",
            f"MATCH (j:`IngestionJob_{ws}`) WHERE j.state IN ['queued','leased'] RETURN count(j) AS n",
        ),
        (
            "busy_documents",
            f"MATCH (d:`DocStatus_{ws}`) WHERE d.__delete_claim IS NOT NULL RETURN count(d) AS n",
        ),
    ):
        (row,) = await ctx.read(q)
        if row["n"]:
            blocked[key] = int(row["n"])

    counts: dict[str, int] = {}
    for label in legacy_store_targets(ws):
        (row,) = await ctx.read(
            f"MATCH (n:`{label}`) RETURN count(n) AS n, sum(id(n)) AS sig"
        )
        counts[label] = int(row["n"])
        digest.update(str(row["sig"]).encode())

    legacy_present = any(counts.values())
    after = ""
    while True:
        docs = await ctx.read(
            f"MATCH (d:`DocStatus_{ws}`) WHERE d.id > $after AND d.status = 'processed' "
            "WITH d ORDER BY d.id LIMIT 128 "
            f"OPTIONAL MATCH (c:`{clabel}` {{doc_id: d.id}}) "
            "WHERE c.gen = coalesce(d.__native_generation, 'legacy-v8') "
            "WITH d, collect(c.id) AS chunk_ids, count(c) AS copies, "
            "count(c.content) AS contents, "
            "collect(CASE WHEN coalesce(size(c.embedding), 0) = 0 THEN c.id END) AS unembedded "
            f"OPTIONAL MATCH (e:`{elabel}` {{doc_id: d.id, gen: d.facts_gen}}) "
            "WITH d, chunk_ids, copies, contents, unembedded, count(e) AS ent_n "
            f"OPTIONAL MATCH (r:`{rlabel}` {{doc_id: d.id, gen: d.facts_gen}}) "
            "RETURN d.id AS id, d.chunks_list AS chunks, d.__graph_deferred AS deferred, "
            "d.__native_generation AS gen, d.facts_gen AS facts_gen, "
            "d.chunks_count AS expected_count, d.facts_count AS facts_count, "
            "chunk_ids, copies, contents, unembedded, ent_n, count(r) AS rel_n ORDER BY id",
            after=after,
        )
        if not docs:
            break
        after = docs[-1]["id"]
        await _load_legacy_evidence(ctx, docs, counts)
        for doc in docs:
            for key in ("chunk_ids", "unembedded", "external", "marker_counts"):
                doc[key].sort()
            digest.update(json.dumps(doc, sort_keys=True, default=str).encode())
            if not _chunks_complete(doc, legacy_present=legacy_present):
                blocked["missing_v9_chunks"] = blocked.get("missing_v9_chunks", 0) + 1
            if not _facts_complete(doc):
                blocked["missing_v9_facts"] = blocked.get("missing_v9_facts", 0) + 1

    vec_indexes = [
        str(row["index_name"])
        for row in await ctx.read("SHOW VECTOR INDEX INFO")
        if str(row["label"] or "").lstrip(":") == f"Vec_{ws}_chunks"
    ]

    report = {
        "workspace": ws,
        "targets": counts,
        "nodes": sum(counts.values()),
        "indexes": sorted(vec_indexes),
        "blocked": blocked,
    }
    digest.update(json.dumps(report, sort_keys=True).encode())
    return dict(report, fingerprint=digest.hexdigest())


async def purge_legacy_stores(
    workspace: str, *, apply: bool = False, confirm: str | None = None
) -> dict[str, Any]:
    ws = validate_identifier(workspace, "workspace")
    ctx = runner.MigrationContext(ws)
    before = await storage_memory(ctx)
    if not apply:
        return dict(
            await _plan(ctx),
            dry_run=True,
            nodes_freed=0,
            ram_before_bytes=before,
            ram_freed_bytes=None,
        )
    async with runner.schema_lease(ws) as owner:
        ctx = runner.MigrationContext(ws, owner=owner)
        report = await _plan(ctx)
        if report["blocked"]:
            return dict(
                report,
                dry_run=False,
                nodes_freed=0,
                ram_before_bytes=before,
                ram_freed_bytes=None,
            )
        if report["fingerprint"] != confirm:
            raise ValueError("Run --dry-run and pass the current --confirm fingerprint")
        freed = 0
        vec_label = f"Vec_{ws}_chunks"
        for label, count in report["targets"].items():
            unindex = f"REMOVE n:`{label}` WITH n " if label == vec_label else ""
            while count > 0:
                batch = min(count, 1024)

                async def remove(tx, lbl=label, unidx=unindex, b=batch):
                    res = await tx.run(
                        f"MATCH (n:`{lbl}`) WITH n LIMIT $batch "
                        f"{unidx}DETACH DELETE n RETURN count(*) AS n",
                        batch=b,
                    )
                    row = await res.single()
                    await res.consume()
                    if not row or row["n"] != b:
                        raise ValueError("Inventory changed during purge")

                await ctx.write("schema.purge_legacy_stores", remove)
                count -= batch
                freed += batch
        for name in report["indexes"]:
            await ctx.ddl(f"DROP VECTOR INDEX `{name}`")
        after = await storage_memory(ctx)
    delta = (
        before["memory_tracked"] - after["memory_tracked"]
        if before.get("memory_tracked") is not None
        and after.get("memory_tracked") is not None
        else None
    )
    return dict(
        report,
        dry_run=False,
        nodes_freed=freed,
        ram_before_bytes=before,
        ram_after_bytes=after,
        ram_freed_bytes=delta,
    )
