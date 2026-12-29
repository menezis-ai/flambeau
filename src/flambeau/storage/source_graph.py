# SPDX-License-Identifier: Apache-2.0
"""Document-owned graph contributions, never workspace-blended descriptions.

ADR 013: preserve extraction facts before native merging; project the graph
through current MEMBER_OF and document/tag filters at query time. The native
graph and its vectors remain unchanged for callers without a folder context.
Legacy documents are rebuilt from their original extraction cache; when that
cache is gone (it is disposable — Flambeau clears it freely), from the facts
the document owns ALONE in the persisted graph, never from a description that
merged another document's chunks. This module performs no extraction LLM call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from itertools import islice

import numpy as np

from ..config import (
    get_active_retrieval_filters,
    get_active_storage_folder,
    get_env as _get_env,
    tag_label as _resolve_tag_label,
    validate_identifier,
)
from ..db.pool import get_read_session
from .source_graph_index import (
    RECORD_VERSION,
    LegacyRecordUnusable,
    _entity_id,
    _relation_id,
    convert_legacy_record,
    current_markers,
    edge_facts_touching,
    hydrate,
    hydration_budget,
    incident_edges,
    index_record,
    neighbor_edges,
    node_degrees,
    read_record_facts,
    record_size,
)
from .kv import MemgraphKVStorage

logger = logging.getLogger(__name__)


def _timed_graph_read(method):
    """Report actual graph-call time without logging document content."""

    @wraps(method)
    async def measured(*args, **kwargs):
        started = time.perf_counter()
        try:
            return await method(*args, **kwargs)
        finally:
            logger.debug(
                "[source_graph] graph_read method=%s ms=%d",
                method.__name__,
                int((time.perf_counter() - started) * 1000),
            )

    return measured


def _timed_vector_search(method):
    @wraps(method)
    async def measured(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return await method(self, *args, **kwargs)
        finally:
            logger.info(
                "[source_graph] vector_search namespace=%s ms=%d",
                self.namespace,
                int((time.perf_counter() - started) * 1000),
            )

    return measured


GRAPH_FIELD_SEP = "<SEP>"


class SourceGraphUnavailable(RuntimeError):
    """Original extraction evidence is unavailable for this query."""


class SourceGraphPreparing(SourceGraphUnavailable):
    """Evidence can become available when a preparation slot finishes."""


class SourceGraphBusy(RuntimeError):
    """No graph-query slot became available within the admission budget."""


_query_failure: ContextVar[dict | None] = ContextVar(
    "flambeau_graph_query_failure", default=None
)


@contextmanager
def source_graph_query_scope():
    """Restore admission failures that Flambeau turns into failure envelopes."""
    failure = {}
    token = _query_failure.set(failure)
    try:
        yield failure
        if failure.get("error") is not None:
            raise failure["error"]
    finally:
        _query_failure.reset(token)


def contribution_store(config, workspace):
    return MemgraphKVStorage(
        namespace="source_graph",
        global_config={**config, "workspace": workspace},
        embedding_func=None,
    )


def pack_contributions(chunk_results):
    """Shallow copies of each extracted fact: values are immutable scalars.

    Taken before the native merge, which may augment its input dictionaries;
    this replaces the former deep copy of every chunk result.
    """
    nodes, edges = [], []
    for node_map, edge_map in chunk_results:
        for name, facts in node_map.items():
            nodes.extend({**fact, "entity_name": name} for fact in facts)
        for (src, tgt), facts in edge_map.items():
            edges.extend({**fact, "src_id": src, "tgt_id": tgt} for fact in facts)
    # Native merging creates UNKNOWN endpoints when extraction supplies only a
    # relation. Preserve that behavior with embeddings of these original facts,
    # never with descriptions fetched from an existing workspace-global node.
    declared = {fact["entity_name"] for fact in nodes}
    for fact in edges:
        for name in (fact["src_id"], fact["tgt_id"]):
            if name not in declared:
                nodes.append({**fact, "entity_name": name, "entity_type": "UNKNOWN"})
    return {"version": RECORD_VERSION, "nodes": nodes, "edges": edges}


def wants_contributions(bound) -> bool:
    """Folder-scoped ingestion of an identified document records its facts."""
    return bool(bound.arguments.get("doc_id")) and bool(get_active_storage_folder())


async def save_contributions(bound, record):
    """Index the facts packed before the native merge, window by window.

    Called only after a successful native merge, before PROCESSED is saved.
    """
    if not wants_contributions(bound):
        return
    args = bound.arguments
    await index_record(
        args["entity_vdb"].workspace,
        args["doc_id"],
        record,
        {"nodes": args["entity_vdb"], "edges": args["relationships_vdb"]},
    )


async def allowed_documents(workspace, folder, *, include_publication=False):
    """Resolve the candidate corpus before reading a single graph payload."""
    from .filters import (
        doc_conditions_single as _doc_conditions_single,
        tag_conditions as _tag_conditions,
    )

    workspace = validate_identifier(workspace, "workspace")
    folder = validate_identifier(folder, "folder")
    params = {"folder": folder}
    filters = get_active_retrieval_filters()
    # Chunk vectors can exist before extraction contributions are persisted.
    # Only PROCESSED publishes a document's graph (ADR 013); an unfinished
    # neighbor must not turn every folder-wide query into a recovery failure.
    clauses = ["d.status = 'processed'"]
    if include_publication:
        # ES serves private text, including deferred documents, only after
        # publication and until revocation. Graph reads still require facts.
        clauses += [
            "d.__delete_claim IS NULL",
            "coalesce(d.audience, 'private') = 'private'",
            "d.chunk_generation = d.chunk_published_generation",
        ]
    else:
        clauses.append("coalesce(d.__graph_deferred, false) = false")
    if filters:
        clauses += _doc_conditions_single(filters, params)
    tag_join = ""
    if filters and filters.has_tag:
        tag_join = (
            f" OPTIONAL MATCH (d)-[:TAGGED_WITH]->(t:`{_resolve_tag_label(folder)}`) "
            "WITH d, collect(toLower(t.id)) AS tags "
        )
        clauses += _tag_conditions(filters, params, "tags")
    query = (
        f"MATCH (d:`DocStatus_{workspace}`)-[:MEMBER_OF]->"
        f"(:`Folder_{workspace}` {{id: $folder}}) WITH DISTINCT d "
        + tag_join
        + "WHERE "
        + " AND ".join(clauses)
        + " "
        + f"OPTIONAL MATCH (c9:`Chunk_{workspace}` {{doc_id: d.id}}) "
        + "WITH d, collect(DISTINCT c9.id) AS c9_ids "
        + f"OPTIONAL MATCH (c8:`Vec_{workspace}_chunks` {{full_doc_id: d.id}}) "
        + "WITH d, c9_ids + collect(DISTINCT c8.id) AS chunks "
        + "WHERE size(chunks) > 0 "
        "RETURN d.id AS id, d.file_path AS path, chunks"
    )
    if include_publication:
        query += (
            ", d.chunk_generation AS generation, "
            "d.chunk_published_generation AS published_generation"
        )
    async with get_read_session() as session:
        result = await session.run(query, **params)
        rows = [dict(row) async for row in result]
        await result.consume()
        return rows


async def _recover_contributions(doc, chunks, cache):
    from ..ingest.extraction import parse_extraction

    from ..ingest.extraction_cache import read_cached_extractions

    if cache is None:
        raise SourceGraphUnavailable(
            "source_graph_reindex_required: extraction cache absent"
        )
    results, chunk_rows = await read_cached_extractions(
        cache, set(doc["chunks"]), chunks
    )
    if set(results) != set(doc["chunks"]):
        raise SourceGraphUnavailable(
            "source_graph_reindex_required: original chunk extraction is missing"
        )
    parsed = []
    for chunk_id in sorted(results):
        for raw, timestamp in results[chunk_id]:
            parsed.append(
                parse_extraction(
                    raw,
                    chunk_id,
                    timestamp,
                    chunk_rows[chunk_id].get("file_path", "unknown_source"),
                )
            )
    return pack_contributions(parsed)


def _owned_source_ids(row, owned):
    raw = str(row.get("source_id") or "")
    refs = {part for part in raw.split(GRAPH_FIELD_SEP) if part}
    return refs if refs and refs <= owned else set()


def _node_facts(row, owned):
    refs = _owned_source_ids(row, owned)
    name = row.get("name")
    if not refs or not name:
        return []
    return [
        {
            "entity_name": str(name),
            "source_id": chunk_id,
            "description": str(row.get("description") or ""),
            "entity_type": str(row.get("entity_type") or "UNKNOWN"),
        }
        for chunk_id in sorted(refs)
    ]


def _edge_facts(row, owned, seen):
    refs = _owned_source_ids(row, owned)
    src, tgt = str(row.get("src") or ""), str(row.get("tgt") or "")
    if not refs or not src or not tgt:
        return []
    pair = tuple(sorted((src, tgt)))
    # A stored edge weight already aggregates every contributing source
    # (Flambeau.operate._merge_edges_then_upsert). Fanning it out per chunk
    # unchanged would let _merge_facts sum it back len(refs) times and push
    # rebuilt documents to the top of every path ranking; share it instead.
    share = float(row.get("weight") or 1.0) / len(refs)
    facts = []
    for chunk_id in sorted(refs):
        if (pair, chunk_id) in seen:
            continue
        seen.add((pair, chunk_id))
        facts.append(
            {
                "src_id": pair[0],
                "tgt_id": pair[1],
                "source_id": chunk_id,
                "description": str(row.get("description") or ""),
                "keywords": str(row.get("keywords") or ""),
                "weight": share,
            }
        )
    return facts


def _single_document_facts(node_rows, edge_rows, chunk_ids):
    """Facts a document owns ALONE in the persisted graph.

    A graph node carries the description merged from every chunk that ever
    contributed to it, across documents and folders. Reading it for a document
    that shares the node would leak another folder's evidence — what this
    projection exists to prevent (see ``pack_contributions``, and the
    GLOBAL_POISON_SECRET sentinel of the API contract harness, whose node is
    shared by two folders). Only a node whose whole ``source_id`` set belongs
    to this document is usable: its description can then derive from nothing
    else.
    """
    owned = set(chunk_ids)
    nodes = [fact for row in node_rows for fact in _node_facts(row, owned)]
    seen = set()
    edges = [fact for row in edge_rows for fact in _edge_facts(row, owned, seen)]
    if not nodes and not edges:
        return None
    return {
        "version": RECORD_VERSION,
        "nodes": nodes,
        "edges": edges,
        "derived": "graph",
    }


async def _graph_rows_for_chunks(workspace, chunk_ids):
    """One scan of the workspace entities and DIRECTED edges for these chunks.

    ``CONTAINS`` is served by no index, so this is a label scan: run it ONCE
    for every document that needs rebuilding, never once per document — the
    projection runs on every query and its answer cache is disabled.
    """
    label = validate_identifier(workspace, "workspace")
    async with get_read_session() as session:
        result = await session.run(
            f"MATCH (n:`{label}`) "
            "WHERE any(c IN $chunks WHERE n.source_id CONTAINS c) "
            "RETURN n.entity_id AS name, n.source_id AS source_id, "
            "n.description AS description, n.entity_type AS entity_type",
            chunks=chunk_ids,
        )
        node_rows = [dict(row) async for row in result]
        await result.consume()
        result = await session.run(
            f"MATCH (a:`{label}`)-[r:DIRECTED]->(b:`{label}`) "
            "WHERE any(c IN $chunks WHERE r.source_id CONTAINS c) "
            "RETURN a.entity_id AS src, b.entity_id AS tgt, "
            "r.source_id AS source_id, r.description AS description, "
            "r.keywords AS keywords, r.weight AS weight",
            chunks=chunk_ids,
        )
        edge_rows = [dict(row) async for row in result]
        await result.consume()
    return node_rows, edge_rows


async def _structural_contributions(docs, workspace, *, strict=False):
    """Rebuild, from what Flambeau already persisted, the facts of documents
    whose original extraction is gone — one scan for all of them.

    Request-time rebuilds may degrade to "document left out" on a transient
    graph-read error. The operator backfill passes ``strict=True``: it must
    distinguish a failed read from a document with no safe source-owned facts.
    """
    chunk_ids = sorted({str(c) for doc in docs for c in doc.get("chunks") or []})
    if not chunk_ids:
        return {}
    try:
        node_rows, edge_rows = await _graph_rows_for_chunks(workspace, chunk_ids)
    except Exception:  # noqa: BLE001 - query path degrades; job path propagates
        if strict:
            raise
        logger.exception(
            "[source_graph] graph rebuild scan failed (ws=%s, %d document(s))",
            workspace,
            len(docs),
        )
        return {}
    return {
        doc["id"]: _single_document_facts(
            node_rows, edge_rows, [str(c) for c in doc.get("chunks") or []]
        )
        for doc in docs
    }


def _merge_facts(facts, path_by_chunk):
    """No summarizer: concatenate distinct authorized extraction statements."""
    ordered = sorted(facts, key=lambda f: (f["source_id"], f.get("description", "")))
    return {
        "description": "\n".join(
            dict.fromkeys(f.get("description", "") for f in ordered)
        ),
        "source_id": GRAPH_FIELD_SEP.join(sorted({f["source_id"] for f in ordered})),
        "file_path": GRAPH_FIELD_SEP.join(
            sorted({path_by_chunk[f["source_id"]] for f in ordered})
        ),
        "entity_type": next(
            (f["entity_type"] for f in ordered if f.get("entity_type")), "UNKNOWN"
        ),
        "keywords": ", ".join(sorted({f.get("keywords", "") for f in ordered} - {""})),
        "weight": sum(float(f.get("weight", 1.0)) for f in ordered),
    }


class _PathWalk:
    """Per-seed breadth-first walk shared by both scoped projections.

    Rank the next hop before spending its remaining slots. Only admitted
    paths are materialized and can trigger a read. A pending endpoint
    holds a weight and a reference to its existing parent, never a trail.
    """

    def __init__(self, seed, budget, max_hops, hop_penalty, paths_per_seed):
        self.budget = budget
        self.max_hops = max_hops
        self.hop_penalty = hop_penalty
        self.paths_per_seed = paths_per_seed
        self.seen = {seed}
        self.frontier = [([seed], 0.0)]
        self.candidates = []
        self.pending = {}
        self.slots = min(budget, paths_per_seed) if max_hops == 1 else budget

    def add_neighbors(self, path, total, rows):
        node = path[-1]
        for pair, weight in rows:
            neighbor = pair[1] if pair[0] == node else pair[0]
            if neighbor in self.seen:
                continue
            # At equal depth the penalty and divisor are identical.
            rank = (-(total + weight), path, neighbor)
            if neighbor not in self.pending or rank < self.pending[neighbor]:
                self.pending[neighbor] = rank
            # Compact periodically, independent of the number of parents.
            # An evicted endpoint may still return via a stronger path.
            if len(self.pending) >= 2 * self.slots:
                self.pending = {row[2]: row for row in self._best()}

    def _best(self):
        return sorted(self.pending.values())[: self.slots]

    def advance(self, hops):
        self.frontier = []
        for negative_total, path, neighbor in self._best():
            total = -negative_total
            score = total / hops - self.hop_penalty * (hops - 1)
            trail = path + [neighbor]
            self.candidates.append((score, trail))
            self.seen.add(neighbor)
            if hops < self.max_hops:
                self.frontier.append((trail, total))
        self.pending.clear()
        self.slots = self.budget - len(self.candidates)
        if not self.slots:
            self.frontier.clear()
        elif hops + 1 == self.max_hops:
            # No descendants on the last hop. Only the output limit can win.
            self.slots = min(self.slots, self.paths_per_seed)


class SourceGraph:
    """Immutable query-owned graph. No fallback to global graph reads exists."""

    def __init__(self, nodes, edges):
        self.nodes, self.edges = nodes, edges
        self._incident = defaultdict(list)
        self._strongest: dict = {}
        for pair in sorted(edges):
            self._incident[pair[0]].append(pair)
            if pair[1] != pair[0]:
                self._incident[pair[1]].append(pair)

    def _explore(self, seed, max_hops, hop_penalty, neighbors, budget, limit=None):
        """Breadth-first paths from ``seed``: ``(score, path)`` candidates.

        ``neighbors`` caps one node's fan-out, ``max_hops`` caps depth, and
        ``budget`` is the hard planner cap: at most that many trails are
        materialised per seed, however dense the reachable neighbourhood.
        """
        walk = _PathWalk(seed, budget, max_hops, hop_penalty, limit or budget)
        for hops in range(1, max_hops + 1):
            for path, total in walk.frontier:
                rows = (
                    (pair, self.edges[pair]["weight"])
                    for pair in self._neighbors(path[-1], neighbors)
                )
                walk.add_neighbors(path, total, rows)
            walk.advance(hops)
            if not walk.frontier:
                break
        return walk.candidates

    def _neighbors(self, node, limit):
        """The ``limit`` heaviest incident edges, for path exploration only.

        Degrees and incident lists stay complete. A hub (one manual made a
        node with 2 000 neighbors) no longer expands into the whole graph.
        """
        pairs = self._incident.get(node, ())
        if len(pairs) <= limit:
            return pairs
        cached = self._strongest.get((node, limit))
        if cached is None:
            cached = sorted(pairs, key=lambda pair: (-self.edges[pair]["weight"], pair))
            cached = self._strongest[(node, limit)] = cached[:limit]
        return cached

    @_timed_graph_read
    async def get_nodes_batch(self, ids):
        return {key: dict(self.nodes[key]) for key in ids if key in self.nodes}

    @_timed_graph_read
    async def get_edges_batch(self, pairs):
        result = {}
        for pair in pairs:
            key = (pair["src"], pair["tgt"])
            value = self.edges.get(tuple(sorted(key)))
            if value is not None:
                result[key] = dict(value)
        return result

    @_timed_graph_read
    async def node_degrees_batch(self, ids):
        return {key: len(self._incident[key]) for key in ids}

    @_timed_graph_read
    async def edge_degrees_batch(self, pairs):
        degrees = await self.node_degrees_batch(
            {node for pair in pairs for node in pair}
        )
        return {pair: sum(degrees[node] for node in pair) for pair in pairs}

    @_timed_graph_read
    async def get_nodes_edges_batch(self, ids):
        return {key: list(self._incident[key]) for key in ids}

    @_timed_graph_read
    async def get_nodes_with_degrees_batch(self, ids):
        return await self.get_nodes_batch(ids), await self.node_degrees_batch(ids)

    @_timed_graph_read
    async def get_edges_with_degrees_batch(self, pairs):
        return (
            await self.get_edges_batch(pairs),
            await self.edge_degrees_batch([(p["src"], p["tgt"]) for p in pairs]),
        )

    @_timed_graph_read
    async def get_nodes_edges_paths_batch(
        self, ids, *, max_hops=None, paths_per_seed=None, hop_penalty=None
    ):
        from .traversal import _graph_traversal_config

        max_hops, paths_per_seed, hop_penalty = _graph_traversal_config(
            max_hops=max_hops, paths_per_seed=paths_per_seed, hop_penalty=hop_penalty
        )
        neighbors = _max_neighbors()
        budget = _max_expansions()
        output = {}
        for seed in ids:
            candidates = self._explore(
                seed, max_hops, hop_penalty, neighbors, budget, paths_per_seed
            )
            output[seed] = _rank_paths(seed, candidates, paths_per_seed)
        return output


def _rank_paths(seed, candidates, paths_per_seed):
    candidates.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    return [
        {
            "seed": seed,
            "edge": [path[index], path[index + 1]],
            "discovery_hop": index + 1,
            "path_hops": len(path) - 1,
            "path_score": score,
            "path_key": "|".join(path),
        }
        for score, path in candidates[:paths_per_seed]
        for index in range(len(path) - 1)
    ]


def _retrieval_threshold(default):
    """An explicit filter sets candidate scope; its score cutoff is independent."""
    filters = get_active_retrieval_filters()
    if filters is None:
        return default
    if filters.min_score > 0:
        return filters.min_score
    if filters.has_doc or filters.has_tag or filters.has_property:
        return 0.0
    return default


class SourceVectors:
    """Exact cosine ranking of authorized, unblended graph payloads.

    The embedding provider is the instance's real provider. Query construction
    never copies a vector made from a workspace-global description.
    """

    def __init__(self, records, contributions, original):
        self.records = records
        self.contributions = contributions
        self.namespace = getattr(original, "namespace", "unknown")
        self.embedding_func = original.embedding_func
        self.cosine_better_than_threshold = original.cosine_better_than_threshold

    @_timed_vector_search
    async def query(self, query, top_k, query_embedding=None):
        if not self.records or not self.contributions:
            return []
        records = self.records
        vectors = np.asarray([vector for _, vector in self.contributions], dtype=float)
        q = np.asarray(
            (
                query_embedding
                if query_embedding is not None
                else (await self.embedding_func([query]))[0]
            ),
            dtype=float,
        )
        if not np.isfinite(vectors).all() or not np.isfinite(q).all():
            raise ValueError("source graph embedding contains non-finite values")
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q)
        scores = np.divide(
            vectors @ q, norms, out=np.zeros(len(vectors)), where=norms != 0
        )
        if not np.isfinite(scores).all():
            raise ValueError("source graph embedding contains non-finite values")
        threshold = _retrieval_threshold(self.cosine_better_than_threshold)
        best = {}
        for (key, _), score in zip(self.contributions, scores):
            best[key] = max(best.get(key, -1.0), float(score))
        ranked = sorted(
            ((row, best[row["id"]]) for row in records if row["id"] in best),
            key=lambda pair: (-pair[1], pair[0]["id"]),
        )
        return [
            {**row, "distance": 1.0 - float(score), "similarity": float(score)}
            for row, score in ranked
            if score >= threshold
        ][:top_k]


_MAX_FACTS_PER_KEY_ENV = "FLAMBEAU_GRAPH_MAX_FACTS_PER_KEY"
_MAX_FACTS_PER_READ_ENV = "FLAMBEAU_GRAPH_MAX_FACTS_PER_READ"
_MAX_NEIGHBORS_ENV = "FLAMBEAU_GRAPH_MAX_NEIGHBORS"
_MAX_EXPANSIONS_ENV = "FLAMBEAU_GRAPH_MAX_EXPANSIONS"
_QUERY_CONCURRENCY_ENV = "FLAMBEAU_GRAPH_QUERY_CONCURRENCY"
_QUERY_WAIT_SECONDS_ENV = "FLAMBEAU_GRAPH_QUERY_WAIT_SECONDS"
_PREPARE_SECONDS_ENV = "FLAMBEAU_SOURCE_GRAPH_PREPARE_SECONDS"
# Flambeau's own cap on source ids per entity and per relation (KEEP method).
_DEFAULT_MAX_FACTS_PER_KEY = 200
_DEFAULT_MAX_FACTS_PER_READ = 20_000
_DEFAULT_MAX_NEIGHBORS = 64
_DEFAULT_MAX_EXPANSIONS = 2048
_DEFAULT_QUERY_CONCURRENCY = 6
_DEFAULT_QUERY_WAIT_SECONDS = 20.0
_DEFAULT_PREPARE_SECONDS = 20.0
_FAILED_RETRY_SECONDS = 300.0
_MAX_FAILED_PREPARATIONS = 1024
_MAX_PREPARATIONS = 8
_MAX_BACKGROUND_PREPARATIONS = 4


def _bounded_env(name, default, low, high, cast=int):
    raw = _get_env(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %s", name, raw, default)
        return default
    return min(max(value, low), high)


def _fact_caps() -> tuple[int, int]:
    return (
        _bounded_env(_MAX_FACTS_PER_KEY_ENV, _DEFAULT_MAX_FACTS_PER_KEY, 1, 10_000),
        _bounded_env(
            _MAX_FACTS_PER_READ_ENV, _DEFAULT_MAX_FACTS_PER_READ, 100, 1_000_000
        ),
    )


def _max_neighbors() -> int:
    return _bounded_env(_MAX_NEIGHBORS_ENV, _DEFAULT_MAX_NEIGHBORS, 1, 100_000)


def _max_expansions() -> int:
    return _bounded_env(_MAX_EXPANSIONS_ENV, _DEFAULT_MAX_EXPANSIONS, 1, 1_000_000)


_HOP_FETCH_BATCH = 128
_HOP_CACHE = 2048


_hop_scopes = OrderedDict()


def _scope_reads(workspace, docs):
    """Reuse only bounded index rows. Never cache payloads or model answers."""
    capacity = _bounded_env("FLAMBEAU_GRAPH_TOPOLOGY_CACHE", 2, 0, 64)
    if not capacity or not docs or any(not doc.get("gen") for doc in docs):
        return None
    scope = hashlib.sha256()
    # Neither the document rows nor collect(DISTINCT c.id) have a stable
    # order. Canonicalize only the fingerprint, preserving retrieval order.
    for doc in sorted(docs, key=lambda row: row["id"]):
        scope.update(
            json.dumps(
                (doc["id"], doc["gen"], doc.get("revision"), sorted(doc["chunks"]))
            ).encode()
        )
    key = workspace, scope.digest()
    if key not in _hop_scopes:
        _hop_scopes[key] = OrderedDict()
    _hop_scopes.move_to_end(key)
    while len(_hop_scopes) > capacity:
        _hop_scopes.popitem(last=False)
    return _hop_scopes[key]


class LazySourceGraph:
    """Folder-scoped graph read one hop at a time from the fact index.

    Implements the graph surface the retrieval path uses without building the
    document topology in application memory: planner hops, exact degrees,
    one-hop incidence and payload hydration are batched reads on
    ``SourceGraphFact_{ws}``, each one filtered by the allowed-document
    predicate (generation and chunk ownership). Memory follows the requested
    front, the width cap and the planner budget, never ``|E|``.
    """

    def __init__(self, workspace, docs):
        self.workspace = workspace
        self.docs = docs
        self.keep_contributions = False
        self._reads = _scope_reads(workspace, docs)
        self._seed_degrees = {}
        self._paths = {
            chunk: str(doc.get("path") or "unknown_source")
            for doc in docs
            for chunk in doc["chunks"]
        }

    def _project_facts(self, facts):
        row = _merge_facts(facts, self._paths)
        if self.keep_contributions:
            # Retain this bounded batch until the query's chunk floor is known.
            row["_contributions"] = facts
        return row

    @_timed_graph_read
    async def get_nodes_batch(self, ids, *, strict=False):
        per_key, total = _fact_caps()
        names, per_key = hydration_budget(ids, per_key=per_key, total=total)
        if not names:
            return {}
        by_rank = await hydrate(
            self.workspace,
            self.docs,
            "node",
            [_entity_id(name) for name in names],
            per_key=per_key,
            total=total,
        )
        facts = {name: by_rank.get(_entity_id(name)) for name in names}
        if strict:
            # A ranked node fact that vanished mid-request means corrupt
            # evidence, never a relation description borrowed in its place.
            return {
                name: self._project_facts(facts[name])
                for name in names
                if facts.get(name)
            }
        # A rebuilt record may hold an endpoint only through its relations.
        orphans = [name for name in names if not facts.get(name)]
        if orphans:
            facts.update(
                await edge_facts_touching(
                    self.workspace, self.docs, orphans, per_key=per_key, total=total
                )
            )
        return {
            name: self._project_facts(facts[name]) for name in names if facts.get(name)
        }

    @_timed_graph_read
    async def get_edges_batch(self, pairs):
        wanted = {}
        for pair in pairs:
            key = (pair["src"], pair["tgt"])
            wanted[key] = tuple(sorted(key))
        if not wanted:
            return {}
        per_key, total = _fact_caps()
        selected, per_key = hydration_budget(wanted, per_key=per_key, total=total)
        wanted = {key: wanted[key] for key in selected}
        by_rank = await hydrate(
            self.workspace,
            self.docs,
            "edge",
            [_relation_id(key) for key in dict.fromkeys(wanted.values())],
            per_key=per_key,
            total=total,
        )
        result = {}
        for requested, key in wanted.items():
            facts = by_rank.get(_relation_id(key))
            if facts:
                result[requested] = self._project_facts(facts)
        return result

    async def _read_index(self, names, *, width=0):
        """Width zero denotes exact degrees. Copy hits before yielding to other requests."""
        cache = self._reads if width <= _DEFAULT_MAX_NEIGHBORS else None
        rows = (
            {}
            if cache is None
            else {n: cache[width, n] for n in names if (width, n) in cache}
        )
        missing = [n for n in names if n not in rows]
        if missing:
            if width:
                fresh = await neighbor_edges(
                    self.workspace, self.docs, missing, width=width
                )
            else:
                fresh = await node_degrees(self.workspace, self.docs, missing)
            rows.update(fresh)
            if cache is not None:
                for name, row in fresh.items():
                    cache[width, name] = row
                    if len(cache) > _HOP_FETCH_BATCH:
                        cache.popitem(last=False)
        return rows

    @_timed_graph_read
    async def node_degrees_batch(self, ids):
        # A dense frontier can evict the starting hubs from the shared hop
        # cache before Flambeau asks for the degrees of the selected edges.
        # Keep just the last seed batch within this projection.
        degrees = await self._read_index(list(dict.fromkeys(ids)))
        self._seed_degrees = degrees.copy()
        return degrees

    @_timed_graph_read
    async def edge_degrees_batch(self, pairs):
        unique = {node for pair in pairs for node in pair}
        degrees = self._seed_degrees.copy()
        degrees.update(await self._read_index(unique.difference(degrees)))
        return {
            pair: degrees.get(pair[0], 0) + degrees.get(pair[1], 0) for pair in pairs
        }

    @_timed_graph_read
    async def get_nodes_edges_batch(self, ids):
        rows = await incident_edges(self.workspace, self.docs, ids)
        return {key: rows.get(key, []) for key in ids}

    @_timed_graph_read
    async def get_nodes_with_degrees_batch(self, ids):
        return await self.get_nodes_batch(ids), await self.node_degrees_batch(ids)

    @_timed_graph_read
    async def get_edges_with_degrees_batch(self, pairs):
        return (
            await self.get_edges_batch(pairs),
            await self.edge_degrees_batch([(p["src"], p["tgt"]) for p in pairs]),
        )

    async def _expand_frontier(self, walks, cache, neighbors):
        frontier = (
            (walk, path, total)
            for walk in walks.values()
            for path, total in walk.frontier
        )
        while batch := list(islice(frontier, _HOP_FETCH_BATCH)):
            names = dict.fromkeys(path[-1] for _, path, _ in batch)
            missing = [name for name in names if name not in cache]
            if missing:
                cache.update(await self._read_index(missing, width=neighbors))
            for walk, path, total in batch:
                walk.add_neighbors(path, total, cache[path[-1]])
            # Consume the entire batch before evicting any of its rows.
            while len(cache) > _HOP_CACHE:
                cache.popitem(last=False)

    @_timed_graph_read
    async def get_nodes_edges_paths_batch(
        self, ids, *, max_hops=None, paths_per_seed=None, hop_penalty=None
    ):
        from .traversal import _graph_traversal_config

        max_hops, paths_per_seed, hop_penalty = _graph_traversal_config(
            max_hops=max_hops, paths_per_seed=paths_per_seed, hop_penalty=hop_penalty
        )
        neighbors = _max_neighbors()
        budget = _max_expansions()
        walks = {
            seed: _PathWalk(seed, budget, max_hops, hop_penalty, paths_per_seed)
            for seed in ids
        }
        cache = OrderedDict()
        for hops in range(1, max_hops + 1):
            await self._expand_frontier(walks, cache, neighbors)
            for walk in walks.values():
                walk.advance(hops)
            if not any(walk.frontier for walk in walks.values()):
                break
        return {
            seed: _rank_paths(seed, walk.candidates, paths_per_seed)
            for seed, walk in walks.items()
        }


class IndexedSourceVectors(SourceVectors):
    """Exact server-side rank, followed by targeted, capped hydration."""

    def __init__(self, graph, original, kind):
        super().__init__([], [], original)
        self.graph = graph
        self.kind = kind
        self._prefetched = None

    def prefetch(self, query, top_k, query_embedding):
        """Rank this branch while the other KG branch is still pending."""
        if self._prefetched is None:
            self._prefetched = (
                query,
                top_k,
                asyncio.create_task(self._rank(top_k, query_embedding)),
            )

    def cancel_prefetch(self):
        if self._prefetched is not None:
            task = self._prefetched[2]
            self._prefetched = None
            if not task.done():
                task.cancel()
            return task
        return None

    async def _rank(self, top_k, query_embedding):
        from .source_graph_index import rank_facts

        threshold = _retrieval_threshold(self.cosine_better_than_threshold)
        return await rank_facts(
            self.graph.workspace,
            self.graph.docs,
            self.kind,
            query_embedding,
            top_k=top_k,
            threshold=threshold,
        )

    @_timed_vector_search
    async def query(self, query, top_k, query_embedding=None):
        if not self.graph.docs:
            return []
        if self._prefetched and self._prefetched[:2] == (query, top_k):
            ranked = await self._prefetched[2]
            self._prefetched = None
        else:
            q = (
                query_embedding
                if query_embedding is not None
                else (await self.embedding_func([query]))[0]
            )
            ranked = await self._rank(top_k, q)
        return await self._hydrate_ranked(ranked)

    async def _hydrate_ranked(self, ranked):
        """Hydrate indexed facts and retain the document-owned score."""
        _, total = _fact_caps()
        if len(ranked) > total:
            logger.warning(
                "[source_graph] retaining %d of %d ranked keys within the "
                "hydration fact budget",
                total,
                len(ranked),
            )
            ranked = ranked[:total]
        if self.kind == "node":
            props = await self.graph.get_nodes_batch(
                [row["name"] for row in ranked], strict=True
            )
        else:
            props = await self.graph.get_edges_batch(
                [{"src": row["src"], "tgt": row["tgt"]} for row in ranked]
            )
        output = []
        for row in ranked:
            if self.kind == "node":
                name = row["name"]
                data = props.get(name)
                extra = {"entity_name": name}
            else:
                pair = (row["src"], row["tgt"])
                data = props.get(pair)
                extra = {"src_id": pair[0], "tgt_id": pair[1]}
            if not data:
                raise SourceGraphUnavailable(
                    "source_graph_reindex_required: indexed fact lost its source"
                )
            if self.kind == "node":
                content = f"{name}\n{data['description']}"
            else:
                content = (
                    f"{data['keywords']}\t{pair[0]}\n{pair[1]}\n{data['description']}"
                )
            score = float(row["similarity"])
            output.append(
                {
                    "id": row["id"],
                    "content": content,
                    **extra,
                    **data,
                    "distance": 1.0 - score,
                    "similarity": score,
                }
            )
        return output


def _loop_bound(factory):
    """One primitive per running event loop (tests and workers recreate loops)."""
    state = {"loop": None, "value": None}

    def get():
        # The loop object itself: an id() can be reused once a loop is gone.
        loop = asyncio.get_running_loop()
        if state["loop"] is not loop:
            state["loop"], state["value"] = loop, factory()
        return state["value"]

    return get


_query_slots = _loop_bound(
    lambda: asyncio.Semaphore(
        _bounded_env(_QUERY_CONCURRENCY_ENV, _DEFAULT_QUERY_CONCURRENCY, 1, 256)
    )
)
_prepare_slot = _loop_bound(lambda: asyncio.Semaphore(1))
_preparing: dict = {}
_failed_until: OrderedDict = OrderedDict()


@asynccontextmanager
async def _query_slot():
    slots = _query_slots()
    budget = _bounded_env(
        _QUERY_WAIT_SECONDS_ENV, _DEFAULT_QUERY_WAIT_SECONDS, 0.01, 3600.0, float
    )
    try:
        async with asyncio.timeout(budget):
            await slots.acquire()
    except TimeoutError as exc:
        error = SourceGraphBusy(
            "source_graph_busy: graph query capacity is full; retry shortly"
        )
        failure = _query_failure.get()
        if failure is not None:
            failure.setdefault("error", error)
        raise error from exc
    try:
        yield
    finally:
        slots.release()


def reset_source_graph_state() -> None:
    """Forget preparation outcomes (tests, workspaces)."""
    _hop_scopes.clear()
    _failed_until.clear()
    for task in _preparing.values():
        if not task.done():
            task.cancel()
    _preparing.clear()


async def prepare_document(
    workspace, doc, chunks, cache, backends, *, strict=False, concurrency=1
):
    """Make one document's fact index current, with bounded memory.

    A legacy record is converted without re-embedding; any other stored
    record is re-embedded from its facts; a document without a record is
    recovered from its original extraction cache, else from the facts it
    owns alone in the persisted graph. Never an extraction LLM call.
    """
    if doc["id"] in await current_markers(workspace, [doc["id"]]):
        return
    found = await record_size(workspace, doc["id"])
    if found is not None:
        try:
            if await convert_legacy_record(workspace, doc["id"]) is not None:
                return
        except LegacyRecordUnusable as exc:
            logger.info("[source_graph] %s re-embedded: %s", doc["id"], exc)
        record = await read_record_facts(workspace, doc["id"])
        if record is not None:
            await index_record(
                workspace,
                doc["id"],
                record,
                backends,
                concurrency=concurrency,
                expected_updated_at=found[1],
            )
            return
    try:
        record = await _recover_contributions(doc, chunks, cache)
    except SourceGraphUnavailable as missing:
        rebuilt = await _structural_contributions([doc], workspace, strict=strict)
        record = rebuilt.get(doc["id"])
        if record is None:
            raise missing
        logger.warning(
            "[source_graph] %s rebuilt from the persisted graph: its original "
            "extraction is gone (%s). Facts it shares with another document "
            "are left out; reindex it to restore the full evidence.",
            doc["id"],
            missing,
        )
    from .graph_policy import load_policy, transform_record

    record = transform_record(record, await load_policy(workspace, doc["id"]))
    await index_record(workspace, doc["id"], record, backends, concurrency=concurrency)


async def _prepare_serialized(workspace, doc, chunks, cache, backends):
    async with _prepare_slot():
        await prepare_document(workspace, doc, chunks, cache, backends)


def _prepared(key, task) -> None:
    if _preparing.get(key) is task:
        del _preparing[key]
    if task.cancelled():
        return
    error = task.exception()
    if error is None:
        _failed_until.pop(key, None)
        return
    now = time.monotonic()
    _prune_preparation_failures(now)
    _failed_until[key] = now + _FAILED_RETRY_SECONDS
    _failed_until.move_to_end(key)
    while len(_failed_until) > _MAX_FAILED_PREPARATIONS:
        _failed_until.popitem(last=False)
    logger.warning(
        "[source_graph] evidence preparation failed for %s: %s", key[1], error
    )


def _prune_preparation_failures(now):
    loop = asyncio.get_running_loop()
    for key, until in _failed_until.copy().items():
        if until <= now or key[2] is not loop:
            del _failed_until[key]


def _preparation_failures(waiting):
    reasons = {}
    for doc_id, task in waiting.items():
        if not task.done():
            reasons[doc_id] = SourceGraphPreparing(
                "source_graph_preparing: its evidence is being prepared; "
                "retry shortly"
            )
        elif task.cancelled():
            reasons[doc_id] = SourceGraphPreparing(
                "source_graph_preparing: its preparation was interrupted"
            )
        elif task.exception() is not None:
            error = task.exception()
            reasons[doc_id] = (
                error
                if isinstance(error, SourceGraphUnavailable)
                else SourceGraphUnavailable(f"source_graph_reindex_required: {error}")
            )
    return reasons


async def _prepare_missing(
    workspace, docs, chunks, cache, backends, *, mandatory=False
) -> dict:
    """Prepare documents one at a time, within a budget; never more than once.

    A preparation outlives the request that started it: a slow one keeps
    running and a later query finds the document indexed. Returns the reason
    for every document that is not ready yet.
    """
    reasons, waiting = {}, {}
    now = time.monotonic()
    _prune_preparation_failures(now)
    loop = asyncio.get_running_loop()
    capacity = _MAX_PREPARATIONS if mandatory else _MAX_BACKGROUND_PREPARATIONS
    for doc in docs:
        key = (workspace, doc["id"], loop)
        if _failed_until.get(key, 0.0) > now:
            reasons[doc["id"]] = SourceGraphUnavailable(
                "source_graph_reindex_required: its evidence could not be "
                "prepared recently; retried later"
            )
            continue
        task = _preparing.get(key)
        if task is None:
            if len(_preparing) >= capacity:
                reasons[doc["id"]] = SourceGraphPreparing(
                    "source_graph_preparing: preparation capacity is full; retry shortly"
                )
                continue
            task = loop.create_task(
                _prepare_serialized(workspace, doc, chunks, cache, backends)
            )
            _preparing[key] = task
            task.add_done_callback(partial(_prepared, key))
        waiting[doc["id"]] = task
    if waiting:
        budget = _bounded_env(
            _PREPARE_SECONDS_ENV, _DEFAULT_PREPARE_SECONDS, 0.0, 3600.0, float
        )
        await asyncio.wait(set(waiting.values()), timeout=budget)
    reasons.update(_preparation_failures(waiting))
    return reasons


async def _prepare_or_skip(workspace, missing, markers, sources, *, mandatory):
    """Prepare unindexed documents; return those left out of this answer.

    ``markers`` gains the documents prepared in time. One document without
    evidence must not take the whole answer down: Flambeau still retrieves
    from every other document of the folder (OVH recette, 2026-09-20). A
    document the operator named (``mandatory``) raises instead.
    """
    if not missing:
        return []
    chunks, cache, backends = sources
    reasons = await _prepare_missing(
        workspace, missing, chunks, cache, backends, mandatory=mandatory
    )
    markers.update(await current_markers(workspace, [doc["id"] for doc in missing]))
    skipped = []
    pending = None
    for doc in missing:
        if doc["id"] in markers:
            continue
        reason = reasons.get(doc["id"]) or SourceGraphUnavailable(
            "source_graph_reindex_required: no current fact index"
        )
        if mandatory:
            raise reason
        if not markers and isinstance(reason, SourceGraphPreparing):
            pending = reason
        skipped.append(doc["id"])
        logger.warning(
            "[source_graph] %s left out of this answer: %s", doc["id"], reason
        )
    if pending is not None:
        raise pending
    return skipped


async def project_source_graph(entities, relationships, chunks, cache):
    started = time.perf_counter()
    folder = get_active_storage_folder()
    workspace = chunks.workspace
    docs = await allowed_documents(workspace, folder)
    selection_ms = int((time.perf_counter() - started) * 1000)
    # An explicit doc_filter means the operator asked about THOSE documents:
    # answering without their evidence is forbidden (api_contract
    # test_missing_source_evidence_is_an_error_not_empty_success). A tag filter
    # narrows the corpus too, but only doc_filter names documents, so the
    # strict refusal stays on what the operator pointed at.
    filters = get_active_retrieval_filters()
    evidence_is_mandatory = bool(filters is not None and filters.has_doc)
    markers = await current_markers(workspace, [doc["id"] for doc in docs])
    skipped = await _prepare_or_skip(
        workspace,
        [doc for doc in docs if doc["id"] not in markers],
        markers,
        (chunks, cache, {"nodes": entities, "edges": relationships}),
        mandatory=evidence_is_mandatory,
    )
    usable = [
        {
            **doc,
            "gen": markers[doc["id"]]["gen"],
            "facts": markers[doc["id"]].get("facts"),
            "revision": markers[doc["id"]].get("revision"),
            "v9": bool(markers[doc["id"]].get("v9", False)),
        }
        for doc in docs
        if doc["id"] in markers
    ]
    if docs and not usable:
        # Nothing left to ground on: an empty success would be the "faux
        # grounding" the contract forbids.
        raise SourceGraphUnavailable(
            "source_graph_reindex_required: no document of this folder has "
            "its original extraction"
        )
    # Read on EVERY query: a degradation that only warns once would go
    # silent as soon as the rebuilt record is persisted.
    degraded = sorted(doc["id"] for doc in usable if markers[doc["id"]]["derived"])
    if skipped or degraded:
        logger.warning(
            "[source_graph] answer degraded over %d document(s): %d left out "
            "(%s), %d rebuilt from the graph (%s). Reindex them to restore "
            "their original evidence.",
            len(docs),
            len(skipped),
            ", ".join(sorted(skipped)) or "none",
            len(degraded),
            ", ".join(degraded) or "none",
        )
    projected = LazySourceGraph(workspace, usable)
    logger.info(
        "[source_graph] indexed projection timings selection=%dms "
        "projection=%dms docs=%d",
        selection_ms,
        int((time.perf_counter() - started) * 1000) - selection_ms,
        len(usable),
    )
    return (
        projected,
        IndexedSourceVectors(projected, entities, "node"),
        IndexedSourceVectors(projected, relationships, "edge"),
    )


@asynccontextmanager
async def scoped_query_projection(entities, relationships, chunks, cache):
    """Prepare legacy evidence before either reader, then guard its revision."""
    async with _query_slot():
        projection = await project_source_graph(entities, relationships, chunks, cache)
        try:
            yield projection
        finally:
            await _validate_projection_revision(projection[0])


async def _validate_projection_revision(graph):
    """Reject a query that straddled a maintenance commit.

    A KG request uses multiple short read sessions. Atomic writes alone cannot
    stop an already-running request from mixing an old topology with new fact
    payloads. Check its published revisions before releasing any answer.
    """
    markers = await current_markers(graph.workspace, [doc["id"] for doc in graph.docs])
    if any(
        (
            markers.get(doc["id"], {}).get("gen"),
            markers.get(doc["id"], {}).get("revision"),
        )
        != (doc["gen"], doc.get("revision"))
        for doc in graph.docs
    ):
        error = SourceGraphBusy(
            "source_graph_busy: graph changed during retrieval; retry shortly"
        )
        failure = _query_failure.get()
        if failure is not None:
            failure.setdefault("error", error)
        raise error
