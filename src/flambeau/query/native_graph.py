# SPDX-License-Identifier: Apache-2.0
"""Rank and expand document-scoped projections for FlambeauQueryEngine."""

import asyncio
from itertools import zip_longest

from ..storage.source_graph import _fact_caps
from ..storage.traversal import _edge_metadata_from_paths, _graph_relation_sort_key


def entity_context(row):
    return {
        "entity": row["entity_name"],
        "type": row.get("entity_type", "UNKNOWN"),
        "description": row.get("description", "UNKNOWN"),
    }


def relation_context(row):
    return {
        "entity1": row["src_id"],
        "entity2": row["tgt_id"],
        "description": row.get("description", "UNKNOWN"),
    }


async def _parallel(*reads):
    # Drain sibling reads before the caller validates and releases its projection.
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(read) for read in reads]
    except ExceptionGroup as errors:
        if len(errors.exceptions) == 1:
            raise errors.exceptions[0] from None
        raise
    return [task.result() for task in tasks]


async def _rank(vdb, keywords, top_k, vector):
    if not keywords:
        return []
    hits = await vdb.query(keywords, top_k=top_k, query_embedding=vector)
    return [
        {
            k: v
            for k, v in hit.items()
            if k not in {"id", "content", "distance", "similarity"}
        }
        for hit in hits
    ]


async def _expand(keys, ranked, fetch):
    # Reusing a subset changes the per-key KEEP limit if either batch hits the cap.
    per_key, total = _fact_caps()
    if max(len(keys), len(ranked)) * per_key > total:
        return await fetch(keys)
    missing = [key for key in keys if key not in ranked]
    return ranked | await fetch(missing) if missing else ranked


async def _local(graph, nodes, edges):
    if not nodes:
        return [], []
    names = list(nodes)
    degrees, paths = await _parallel(
        graph.node_degrees_batch(names), graph.get_nodes_edges_paths_batch(names)
    )
    entities = [
        {**row, "rank": degrees.get(name, 0), "created_at": row.get("created_at")}
        for name, row in nodes.items()
    ]
    metadata = _edge_metadata_from_paths(names, paths)
    if not metadata:
        return entities, []

    async def fetch(pairs):
        return await graph.get_edges_batch([{"src": a, "tgt": b} for a, b in pairs])

    pairs = sorted(metadata)
    props, ranks = await _parallel(
        _expand(pairs, edges, fetch), graph.edge_degrees_batch(pairs)
    )
    relations = [
        {
            **props[pair],
            **metadata[pair],
            "src_tgt": pair,
            "src_id": pair[0],
            "tgt_id": pair[1],
            "rank": ranks.get(pair, 0),
            "weight": props[pair].get("weight", 1.0),
        }
        for pair in pairs
        if pair in props
    ]
    return entities, sorted(relations, key=_graph_relation_sort_key)


async def _global(graph, nodes, edges):
    if not edges:
        return [], []
    names = list(dict.fromkeys(name for pair in edges for name in pair))
    props = await _expand(names, nodes, graph.get_nodes_batch)
    entities = [{**props[name], "entity_name": name} for name in names if name in props]
    relations = [{**row, "created_at": row.get("created_at")} for row in edges.values()]
    return entities, relations


def _pair(row):
    return tuple(sorted((row["src_id"], row["tgt_id"])))


def _interleave(local, global_rows, key):
    rows = {}
    for pair in zip_longest(local, global_rows):
        for row in pair:
            if row is not None:
                rows.setdefault(key(row), row)
    return list(rows.values())


async def search_facts(
    graph,
    entities_vdb,
    relationships_vdb,
    param,
    low,
    high,
    low_vector,
    high_vector,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """Return original ranked evidence and counts before the separate token limits."""
    if param.mode == "local" and low:
        high = ""
    elif param.mode == "global" and high:
        low = ""
    node_hits, edge_hits = await _parallel(
        _rank(entities_vdb, low, param.top_k, low_vector),
        _rank(relationships_vdb, high, param.top_k, high_vector),
    )
    nodes = {row["entity_name"]: row for row in node_hits}
    edges = {_pair(row): row for row in edge_hits}
    local, global_rows = await _parallel(
        _local(graph, nodes, edges), _global(graph, nodes, edges)
    )
    entities = _interleave(local[0], global_rows[0], lambda row: row["entity_name"])
    relations = _interleave(local[1], global_rows[1], _pair)
    counts = {
        "total_entities_found": len(entities),
        "total_relations_found": len(relations),
    }
    return entities, relations, counts
