# SPDX-License-Identifier: Apache-2.0
"""Atomic, document-owned deletion on Memgraph with strict Bolt tx boundaries.

Every physical removal executes windowed ``REMOVE n:<Label> WITH n DETACH DELETE n``
on ``:Chunk_{ws}``, ``:FactEntity_{ws}``, and ``:FactRelation_{ws}`` inside a single
fenced snapshot. External vector backend deletions (``VectorBackendPlugin``) and
``DeletionHookPlugin.after_commit`` hooks execute strictly AFTER the Bolt write
transaction commits and closes (enforced by ``bolt_write_tx_guard``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from ..config import validate_identifier
from ..db import pool as _pool
from ..db.retry import with_conflict_retry
from ..spi import PluginRegistry, bolt_write_tx_guard
from ..storage import unified
from . import jobs


@dataclass(frozen=True)
class Removal:
    doc_id: str
    file_path: str | None
    remaining: list[str]
    claimed: bool

    @property
    def physical(self) -> bool:
        return not self.remaining and not self.claimed


async def remove_many(
    workspace: str,
    doc_ids: list[str],
    folder: str,
    *,
    plugins: PluginRegistry | None = None,
) -> dict[str, Removal]:
    """Remove folder membership; physically purge on last membership (0 LLM calls)."""
    ws = validate_identifier(workspace, "workspace")
    fld = validate_identifier(folder, "folder")
    ids = sorted(set(doc_ids))
    if not ids:
        return {}
    registry = plugins or PluginRegistry()

    async def _write_tx() -> tuple[dict[str, Removal], list[str]]:
        async with _pool.acquire_write_slot(), _pool.get_session() as session:
            async with await session.begin_transaction() as tx:
                with bolt_write_tx_guard():
                    await jobs.guard_workspace_tx(tx, ws)
                    res = await tx.run(
                        f"UNWIND $ids AS did MATCH (d:`DocStatus_{ws}` {{id: did}})"
                        f"-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
                        f"MATCH (d)-[:MEMBER_OF]->(f:`Folder_{ws}`) "
                        "RETURN d.id AS id, d.file_path AS path, "
                        "d.__delete_claim IS NOT NULL AS claimed, "
                        "collect(DISTINCT f.id) AS folders",
                        ids=ids,
                        folder=fld,
                    )
                    removals: dict[str, Removal] = {}
                    physical_ids: list[str] = []
                    unshare_ids: list[str] = []
                    async for row in res:
                        did = row["id"]
                        if row["claimed"]:
                            # Reject the entire request before revoking jobs or
                            # emitting callbacks for unchanged memberships.
                            raise jobs.JobBusy(did)
                        rem = sorted(set(row["folders"]) - {fld})
                        item = Removal(did, row["path"], rem, False)
                        removals[did] = item
                        if item.physical:
                            physical_ids.append(did)
                        else:
                            unshare_ids.append(did)
                    await res.consume()

                    purged_chunk_ids: list[str] = []
                    if physical_ids:
                        await jobs.revoke_many_tx(tx, ws, physical_ids)
                        cid_res = await tx.run(
                            f"UNWIND $ids AS did MATCH (c:`{unified.chunk_label(ws)}` {{doc_id: did}}) "
                            "RETURN c.id AS id",
                            ids=physical_ids,
                        )
                        purged_chunk_ids = [r["id"] async for r in cid_res]
                        await cid_res.consume()
                        await unified.delete_chunks_v9(ws, physical_ids, tx=tx)
                        await unified.delete_facts_v9(ws, physical_ids, tx=tx)
                        for hook in registry.deletion_hooks:
                            await hook.before_commit_tx(tx, ws, physical_ids, fld)
                        await (
                            await tx.run(
                                f"UNWIND $ids AS did MATCH (d:`DocStatus_{ws}` {{id: did}}) "
                                f"OPTIONAL MATCH (k:`KV_{ws}_full_docs` {{id: did}}) "
                                "DETACH DELETE d, k",
                                ids=physical_ids,
                            )
                        ).consume()

                    if unshare_ids:
                        now = datetime.now(timezone.utc).isoformat()
                        await (
                            await tx.run(
                                f"UNWIND $ids AS did MATCH (d:`DocStatus_{ws}` {{id: did}})"
                                f"-[r:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
                                "SET d.__membership_epoch = coalesce(d.__membership_epoch, 0) + 1, "
                                "d.folder_changed_at = $now DELETE r",
                                ids=unshare_ids,
                                folder=fld,
                                now=now,
                            )
                        ).consume()

                    await tx.commit()
                    return removals, sorted(set(purged_chunk_ids))

    removals, purged_chunk_ids = await with_conflict_retry(
        f"flambeau.delete[{ws}]", _write_tx, retry_unique_violation=True
    )
    if removals:
        # A failed external callback cannot undo the database commit.
        try:
            await registry.run_deletion_after_commit(
                ws, removals, chunk_ids=purged_chunk_ids
            )
        finally:
            await registry.emit_activity(
                "document-removed",
                {"workspace": ws, "folder": fld, "doc_ids": sorted(removals)},
            )
    return removals
