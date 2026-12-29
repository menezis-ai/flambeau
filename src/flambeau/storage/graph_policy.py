# SPDX-License-Identifier: Apache-2.0
"""Document-scoped graph corrections survive extraction-cache reconstruction.

Original extraction caches remain evidence. Rules transform their parsed facts,
including future ingestion of the same document.
They never alter documents, chunks, or another document's homonymous entity.
See ADR 013's administrative-maintenance amendment.

Policies and operation receipts use the existing KV backend, namespace
``maintenance``, with disjoint ``policy:`` / ``operation:`` key prefixes.
No initialization, DDL or schema migration is needed. The only writer is the
administrative transaction under the existing workspace maintenance lease;
uniqueness does not rely on a constraint on this lazily created namespace.
"""

from __future__ import annotations

import logging

from ..config import validate_identifier

logger = logging.getLogger(__name__)


def maintenance_store(workspace):
    """Construct a KV handle without touching the database."""
    from .kv import MemgraphKVStorage

    ws = validate_identifier(workspace, "workspace")
    return MemgraphKVStorage(
        namespace="maintenance", global_config={"workspace": ws}, embedding_func=None
    )


async def load_policy(workspace, doc_id):
    return (
        await maintenance_store(workspace).get_by_id_strict(f"policy:{doc_id}")
    ) or {}


def canonical_name(name, policy):
    aliases = policy.get("aliases", {})
    visited = set()
    while name in aliases:
        if name in visited:
            raise ValueError("Cyclic graph maintenance policy")
        visited.add(name)
        name = aliases[name]
    return None if name in policy.get("suppressed", []) else name


def transform_record(record, policy):
    if not policy:
        return record
    output = {**record, "nodes": [], "edges": []}
    for fact in record.get("nodes", []):
        name = canonical_name(fact["entity_name"], policy)
        if name is not None:
            updated = {**fact, "entity_name": name}
            if name != fact["entity_name"]:
                updated.pop("embedding", None)
            output["nodes"].append(updated)
    for fact in record.get("edges", []):
        src = canonical_name(fact["src_id"], policy)
        tgt = canonical_name(fact["tgt_id"], policy)
        if src is not None and tgt is not None and src != tgt:
            updated = {**fact, "src_id": src, "tgt_id": tgt}
            if (src, tgt) != (fact["src_id"], fact["tgt_id"]):
                updated.pop("embedding", None)
            output["edges"].append(updated)
    return output
