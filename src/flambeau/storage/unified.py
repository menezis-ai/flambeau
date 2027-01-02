# SPDX-License-Identifier: Apache-2.0
"""Unified v9 Memgraph storage: single :Chunk_{ws} + :FactEntity_{ws} / :FactRelation_{ws}.

Verified empirically on memgraph/memgraph-mage:3.12.0 (default flags):
* ``CREATE TEXT INDEX txt_{ws}_chunks ON :Chunk_{ws}(content, folded_terms)``
  runs out-of-the-box with ACID rollback and exposes fields under ``data.content``
  and ``data.folded_terms``.
* ``CREATE VECTOR INDEX`` coexists on the same label and on separate
  ``:FactEntity_{ws}`` / ``:FactRelation_{ws}`` labels.
* Deleting any vector-indexed node MUST execute
  ``REMOVE n:<Label> WITH n DETACH DELETE n``; direct ``DETACH DELETE`` leaves
  dangling HNSW references in Memgraph 3.12.0.
"""

from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager, nullcontext
from itertools import batched
from typing import Any

import numpy as np

from ..query import lexical as _lexical
from ..db import pool as _pool
from ..config import (
    RetrievalFilters,
    resolve_vector_index_capacity,
    validate_identifier,
)
from ..db.retry import with_conflict_retry
from ..spi import PluginRegistry
from .filters import DocumentScope

logger = logging.getLogger(__name__)

FACT_EXACT_THRESHOLD = 15_000
MAX_EXACT_FALLBACK_FACTS = 64_000
DELETE_WINDOW = 2_048
WRITE_WINDOW = 512
_OVERFETCH_MIN = 32
_OVERFETCH_MAX = 4_096


def chunk_label(ws: str) -> str:
    return f"Chunk_{validate_identifier(ws, 'workspace')}"


def chunk_text_index(ws: str) -> str:
    return f"txt_{validate_identifier(ws, 'workspace')}_chunks"


def chunk_vector_index(ws: str) -> str:
    # Distinct from legacy vec_{ws}_chunks so v8 and v9 coexist during migration.
    return f"vec_{validate_identifier(ws, 'workspace')}_unified_chunks"


def fact_entity_label(ws: str) -> str:
    return f"FactEntity_{validate_identifier(ws, 'workspace')}"


def fact_relation_label(ws: str) -> str:
    return f"FactRelation_{validate_identifier(ws, 'workspace')}"


def fact_entity_vector_index(ws: str) -> str:
    return f"vec_{validate_identifier(ws, 'workspace')}_fact_entities"


def fact_relation_vector_index(ws: str) -> str:
    return f"vec_{validate_identifier(ws, 'workspace')}_fact_relations"


def compute_adaptive_overfetch(
    top_k: int,
    *,
    folder_chunks: int,
    workspace_chunks: int,
    min_floor: int = _OVERFETCH_MIN,
    max_cap: int = _OVERFETCH_MAX,
) -> int:
    """Scale post-filtered ANN / Tantivy candidate window with workspace/folder ratio."""
    if top_k <= 0 or folder_chunks <= 0:
        return 0
    ws_total = max(workspace_chunks, folder_chunks)
    ratio = ws_total / max(1, folder_chunks)
    raw = math.ceil(top_k * ratio * 2.0)
    floor = max(top_k * 4, min_floor)
    return min(max_cap, max(floor, raw))


async def _run_ddl(session, query: str) -> None:
    async def _once() -> None:
        try:
            res = await session.run(query)
            await res.consume()
        except Exception as exc:
            if "already exists" in str(exc).lower():
                return
            raise

    await with_conflict_retry("unified.ddl", _once)


async def ensure_unified_indexes(
    workspace: str, *, embedding_dim: int | None = None, session=None
) -> None:
    """Idempotently create label, text (Tantivy) and HNSW vector indexes for v9.

    Inspects existing indexes via read-only ``SHOW INDEX INFO`` / ``SHOW VECTOR
    INDEX INFO`` first so steady-state ingestion issues zero DDL and never
    acquires Memgraph's global exclusive storage lock.
    """
    ws = validate_identifier(workspace, "workspace")
    clabel = chunk_label(ws)
    elabel = fact_entity_label(ws)
    rlabel = fact_relation_label(ws)
    cap = resolve_vector_index_capacity()
    txt_name = chunk_text_index(ws)

    async def _apply(s) -> None:
        res_idx = await s.run("SHOW INDEX INFO")
        idx_rows = [dict(r) async for r in res_idx]
        await res_idx.consume()
        existing_props: set[tuple[str, str]] = set()
        existing_text: set[str] = set()
        for row in idx_rows:
            itype = str(row.get("index type") or "")
            lbl = str(row.get("label") or "").lstrip(":")
            if itype == "label+property":
                for prop in row.get("property") or ():
                    existing_props.add((lbl, str(prop)))
            elif itype.startswith("label_text (name: "):
                existing_text.add(itype.removeprefix("label_text (name: ").rstrip(")"))

        vector_indexes = {
            chunk_vector_index(ws): clabel,
            fact_entity_vector_index(ws): elabel,
            fact_relation_vector_index(ws): rlabel,
        }
        existing_vec = {}
        if embedding_dim and embedding_dim > 0:
            res_vec = await s.run("SHOW VECTOR INDEX INFO")
            existing_vec = {r["index_name"]: r["dimension"] async for r in res_vec}
            await res_vec.consume()
            for name in vector_indexes:
                if name in existing_vec and int(existing_vec[name]) != embedding_dim:
                    raise ValueError(
                        f"Index {name} has dimension {existing_vec[name]}, "
                        f"expected {embedding_dim}. Use a compatible workspace or model."
                    )

        for lbl, prop in (
            (clabel, "id"),
            (clabel, "doc_id"),
            (elabel, "id"),
            (elabel, "doc_id"),
            (elabel, "name"),
            (elabel, "rank_id"),
            (rlabel, "id"),
            (rlabel, "doc_id"),
            (rlabel, "src"),
            (rlabel, "tgt"),
            (rlabel, "rank_id"),
        ):
            if (lbl, prop) not in existing_props:
                await _run_ddl(s, f"CREATE INDEX ON :`{lbl}`({prop})")

        if txt_name not in existing_text:
            await _run_ddl(
                s,
                f"CREATE TEXT INDEX `{txt_name}` ON :`{clabel}`(content, folded_terms)",
            )

        if embedding_dim and embedding_dim > 0:
            for idx_name, lbl in vector_indexes.items():
                if idx_name not in existing_vec:
                    await _run_ddl(
                        s,
                        f"CREATE VECTOR INDEX `{idx_name}` ON :`{lbl}`(embedding) "
                        f'WITH CONFIG {{"dimension": {int(embedding_dim)}, '
                        f'"capacity": {cap}, "metric": "cos"}}',
                    )

    if session is not None:
        await _apply(session)
    else:
        async with _pool.get_session() as s:
            await _apply(s)


_CORE_CHUNK_KEYS = frozenset(
    {
        "id",
        "doc_id",
        "full_doc_id",
        "gen",
        "__native_generation",
        "generation",
        "order_idx",
        "chunk_order_index",
        "file_path",
        "content",
        "folded_terms",
        "tokens",
        "spans_json",
        "spans",
        "embedding",
        "llm_cache_list",
        "meta_json",
    }
)


class OwnershipConflict(ValueError):
    """An existing chunk or fact ID belongs to another document."""


async def _write_owned_batch(tx, label, rows, *, update="SET n = r"):
    # IDs are workspace-wide. Legacy rows and custom chunkers may generate
    # collisions even when the documents hold different fenced leases.
    result = await tx.run(
        f"UNWIND $rows AS r MERGE (n:`{label}` {{id: r.id}}) "
        "ON CREATE SET n.doc_id = r.doc_id "
        "WITH n, r WHERE n.doc_id = r.doc_id "
        f"{update} RETURN count(*) AS written",
        rows=rows,
    )
    record = await result.single()
    await result.consume()
    if not record or record["written"] != len(rows):
        raise OwnershipConflict("A chunk or fact ID belongs to another document")


async def upsert_chunks_v9(
    workspace: str,
    chunks: dict[str, dict[str, Any]],
    *,
    tx=None,
) -> int:
    """Upsert unified :Chunk_{ws} nodes with compact French folded_terms."""
    if not chunks:
        return 0
    ws = validate_identifier(workspace, "workspace")
    clabel = chunk_label(ws)
    rows = []
    for cid, item in chunks.items():
        content = str(item.get("content") or "")
        emb = item.get("embedding")
        if hasattr(emb, "tolist"):
            emb = emb.tolist()
        spans = item.get("spans_json")
        if spans is None and item.get("spans") is not None:
            spans = json.dumps(item["spans"], ensure_ascii=False)
        extras = {
            k: v for k, v in item.items() if k not in _CORE_CHUNK_KEYS and v is not None
        }
        meta_json = (
            json.dumps(extras, ensure_ascii=False, default=str) if extras else None
        )
        rows.append(
            {
                "id": str(cid),
                "doc_id": str(item.get("doc_id") or item.get("full_doc_id") or ""),
                "gen": item.get("gen")
                or item.get("__native_generation")
                or "legacy-v8",
                "order_idx": int(
                    item.get("order_idx", item.get("chunk_order_index", 0)) or 0
                ),
                "file_path": str(item.get("file_path") or "unknown_source"),
                "content": content,
                "folded_terms": _lexical.folded_terms(content),
                "tokens": int(item.get("tokens") or 0),
                "spans_json": spans,
                "meta_json": meta_json,
                "embedding": [float(x) for x in emb] if emb is not None else None,
            }
        )

    update = (
        "SET n.gen = r.gen, n.order_idx = r.order_idx, "
        "n.file_path = r.file_path, n.content = r.content, "
        "n.folded_terms = r.folded_terms, n.tokens = r.tokens, "
        "n.spans_json = r.spans_json, n.meta_json = r.meta_json, "
        "n.embedding = r.embedding"
    )

    if tx is not None:
        for batch_rows in batched(rows, WRITE_WINDOW):
            await _write_owned_batch(tx, clabel, list(batch_rows), update=update)
        return len(rows)

    for batch_rows in batched(rows, WRITE_WINDOW):
        batch = list(batch_rows)

        async def _attempt(b=batch):
            async with _pool.acquire_write_slot(), _pool.get_session() as s:
                async with await s.begin_transaction() as t:
                    await _write_owned_batch(t, clabel, b, update=update)
                    await t.commit()

        await with_conflict_retry(
            f"unified.upsert_chunks[{ws}]", _attempt, retry_unique_violation=True
        )
    return len(rows)


async def delete_chunks_v9(
    workspace: str, doc_ids: list[str], *, tx=None, except_gen: str | None = None
) -> int:
    """Remove :Chunk_{ws} nodes safely (REMOVE label before DETACH DELETE for HNSW 3.12)."""
    if not doc_ids:
        return 0
    ws = validate_identifier(workspace, "workspace")
    clabel = chunk_label(ws)
    ids = sorted(set(doc_ids))
    query = (
        f"MATCH (c:`{clabel}`) WHERE c.doc_id IN $ids "
        "AND ($keep IS NULL OR c.gen IS NULL OR c.gen <> $keep) "
        f"WITH c LIMIT $limit REMOVE c:`{clabel}` WITH c DETACH DELETE c "
        "RETURN count(*) AS n"
    )
    deleted = 0
    if tx is not None:
        while True:
            res = await tx.run(query, ids=ids, limit=DELETE_WINDOW, keep=except_gen)
            row = await res.single()
            await res.consume()
            n = int(row["n"]) if row else 0
            deleted += n
            if n < DELETE_WINDOW:
                return deleted

    while True:

        async def _attempt():
            async with _pool.acquire_write_slot(), _pool.get_session() as s:
                async with await s.begin_transaction() as t:
                    res = await t.run(
                        query, ids=ids, limit=DELETE_WINDOW, keep=except_gen
                    )
                    row = await res.single()
                    await res.consume()
                    await t.commit()
                    return int(row["n"]) if row else 0

        n = await with_conflict_retry(f"unified.delete_chunks[{ws}]", _attempt)
        deleted += n
        if n < DELETE_WINDOW:
            return deleted


async def write_facts_v9(
    workspace: str,
    doc_id: str,
    gen: str,
    *,
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    derived: bool = False,
    version: int = 2,
    tx=None,
) -> int:
    """Write :FactEntity_{ws} and :FactRelation_{ws} and stamp DocStatus_{ws}."""
    ws = validate_identifier(workspace, "workspace")
    elabel = fact_entity_label(ws)
    rlabel = fact_relation_label(ws)
    total = len(entities) + len(relations)

    def _norm_vec(item):
        emb = item.get("embedding")
        arr = np.asarray(emb, dtype=np.float32) if emb is not None else None
        norm = item.get("norm")
        if norm is None:
            norm = np.linalg.norm(arr) if arr is not None else 0.0
        return (arr.tolist() if arr is not None else None), float(norm)

    erows = []
    for idx, e in enumerate(entities):
        vec, norm = _norm_vec(e)
        erows.append(
            {
                "id": str(e.get("id") or f"fe:{doc_id}:{gen}:{idx}"),
                "doc_id": doc_id,
                "gen": gen,
                "source_id": str(e.get("source_id") or ""),
                "rank_id": str(e.get("rank_id") or e.get("name") or ""),
                "name": str(e.get("name") or ""),
                "entity_type": str(e.get("entity_type") or ""),
                "description": str(e.get("description") or ""),
                "weight": float(e.get("weight", 1.0) or 1.0),
                "hide_description": bool(e.get("hide_description", False)),
                "norm": norm,
                "embedding": vec,
            }
        )

    rrows = []
    for idx, r in enumerate(relations):
        vec, norm = _norm_vec(r)
        rrows.append(
            {
                "id": str(r.get("id") or f"fr:{doc_id}:{gen}:{idx}"),
                "doc_id": doc_id,
                "gen": gen,
                "source_id": str(r.get("source_id") or ""),
                "rank_id": str(
                    r.get("rank_id") or f"{r.get('src', '')}|{r.get('tgt', '')}"
                ),
                "src": str(r.get("src") or ""),
                "tgt": str(r.get("tgt") or ""),
                "directed_src": str(r.get("directed_src") or r.get("src") or ""),
                "directed_tgt": str(r.get("directed_tgt") or r.get("tgt") or ""),
                "keywords": str(r.get("keywords") or ""),
                "description": str(r.get("description") or ""),
                "weight": float(r.get("weight", 1.0) or 1.0),
                "hide_description": bool(r.get("hide_description", False)),
                "norm": norm,
                "embedding": vec,
            }
        )

    stamp_q = (
        f"MATCH (d:`DocStatus_{ws}` {{id: $doc_id}}) "
        "SET d.facts_gen = $gen, d.facts_count = $total, "
        "d.facts_version = $version, d.facts_derived = $derived"
    )

    async def _run_all(runner):
        for label, rows in ((elabel, erows), (rlabel, rrows)):
            for batch_rows in batched(rows, WRITE_WINDOW):
                await _write_owned_batch(runner, label, list(batch_rows))
        res = await runner.run(
            stamp_q,
            doc_id=doc_id,
            gen=gen,
            total=total,
            version=version,
            derived=derived,
        )
        await res.consume()

    if tx is not None:
        await _run_all(tx)
        return total

    async def _attempt():
        async with _pool.acquire_write_slot(), _pool.get_session() as s:
            async with await s.begin_transaction() as t:
                await _run_all(t)
                await t.commit()

    await with_conflict_retry(
        f"unified.write_facts[{ws}]", _attempt, retry_unique_violation=True
    )
    return total


async def delete_facts_v9(workspace: str, doc_ids: list[str], *, tx=None) -> int:
    """Remove :FactEntity_{ws} and :FactRelation_{ws} safely (REMOVE before DETACH DELETE)."""
    if not doc_ids:
        return 0
    ws = validate_identifier(workspace, "workspace")
    ids = sorted(set(doc_ids))
    deleted = 0
    for label in (fact_entity_label(ws), fact_relation_label(ws)):
        query = (
            f"MATCH (f:`{label}`) WHERE f.doc_id IN $ids "
            f"WITH f LIMIT $limit REMOVE f:`{label}` WITH f DETACH DELETE f "
            "RETURN count(*) AS n"
        )
        if tx is not None:
            while True:
                res = await tx.run(query, ids=ids, limit=DELETE_WINDOW)
                row = await res.single()
                await res.consume()
                n = int(row["n"]) if row else 0
                deleted += n
                if n < DELETE_WINDOW:
                    break
        else:
            while True:

                async def _attempt(q=query):
                    async with _pool.acquire_write_slot(), _pool.get_session() as s:
                        async with await s.begin_transaction() as t:
                            res = await t.run(q, ids=ids, limit=DELETE_WINDOW)
                            row = await res.single()
                            await res.consume()
                            await t.commit()
                            return int(row["n"]) if row else 0

                n = await with_conflict_retry(f"unified.delete_facts[{ws}]", _attempt)
                deleted += n
                if n < DELETE_WINDOW:
                    break
    return deleted


@asynccontextmanager
async def read_snapshot():
    """Share a Memgraph snapshot across search, ranking and evidence hydration."""
    async with _pool.get_read_session() as session:
        async with await session.begin_transaction() as tx:
            yield tx


_ACTIVE_CHUNK = "(node.gen = d.__native_generation OR (d.__native_generation IS NULL AND node.gen = 'legacy-v8'))"
_COSINE = (
    "CASE WHEN $qnorm = 0.0 OR node.embedding IS NULL "
    "OR size(node.embedding) <> size($embedding) "
    "OR none(__v IN node.embedding WHERE __v <> 0.0) THEN 0.0 "
    "ELSE vector_search.cosine_similarity(node.embedding, $embedding) END"
)


async def fast_snapshot_search(
    workspace: str,
    folder: str,
    query: str,
    query_embedding: list[float],
    *,
    top_k: int,
    filters: RetrievalFilters | None = None,
    min_score: float = 0.0,
    scope: DocumentScope | None = None,
    tx=None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Single-snapshot dense (HNSW) + lexical (Tantivy) search on :Chunk_{ws}.

    Uses adaptive overfetch scaled by ``workspace_chunks / folder_chunks`` and
    falls back to a bounded folder-scoped scan when a small folder inside a
    large workspace yields fewer than ``top_k`` hits.
    """
    ws = validate_identifier(workspace, "workspace")
    clabel = chunk_label(ws)
    vec_idx = chunk_vector_index(ws)
    txt_idx = chunk_text_index(ws)
    q_vec = [float(v) for v in query_embedding]
    q_norm = math.sqrt(sum(v * v for v in q_vec))
    tantivy_q, q_terms, _ = _lexical.compile_tantivy_query(query)

    scope = scope or DocumentScope.compile(folder, filters)
    if scope.params["folder"] != folder:
        raise ValueError("Snapshot folder does not match document scope")
    params = scope.bind(
        embedding=q_vec,
        qnorm=q_norm,
        min_score=float(min_score),
        top_k=int(top_k),
        vec_idx=vec_idx,
        txt_idx=txt_idx,
        tantivy_q=tantivy_q,
        vec_overfetch=0,
        txt_overfetch=0,
    )
    doc_where, tag_clause = scope.where, scope.tags("node, d, score")

    stats: dict[str, Any] = {
        "folder_chunks": 0,
        "workspace_chunks": 0,
        "overfetch_vec": 0,
        "overfetch_txt": 0,
        "fallback_dense": False,
        "fallback_lexical": False,
    }

    async with read_snapshot() if tx is None else nullcontext(tx) as tx:
        # Cardinality probe inside the same snapshot for adaptive overfetch.
        cnt_res = await tx.run(
            f"MATCH (d:`DocStatus_{ws}`)-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
            f"WHERE {doc_where} {scope.tags()} "
            f"OPTIONAL MATCH (c:`{clabel}` {{doc_id: d.id}}) "
            "WHERE (c.gen = d.__native_generation OR (d.__native_generation IS NULL AND c.gen = 'legacy-v8')) "
            "WITH count(c) AS f_cnt "
            f"MATCH (all_c:`{clabel}`) RETURN f_cnt, count(all_c) AS ws_cnt",
            **params,
        )
        cnt_row = await cnt_res.single()
        await cnt_res.consume()
        folder_chunks = int(cnt_row["f_cnt"]) if cnt_row else 0
        ws_chunks = int(cnt_row["ws_cnt"]) if cnt_row else 0
        stats["folder_chunks"] = folder_chunks
        stats["workspace_chunks"] = ws_chunks
        if folder_chunks == 0:
            return [], [], stats

        overfetch = compute_adaptive_overfetch(
            top_k, folder_chunks=folder_chunks, workspace_chunks=ws_chunks
        )
        params["vec_overfetch"] = overfetch
        params["txt_overfetch"] = overfetch
        stats["overfetch_vec"] = overfetch
        stats["overfetch_txt"] = overfetch

        dense_branch = (
            "CALL vector_search.search($vec_idx, $vec_overfetch, $embedding) "
            "YIELD node, similarity "
            "WITH node, similarity AS score WHERE score >= $min_score "
            f"MATCH (d:`DocStatus_{ws}` {{id: node.doc_id}})-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
            f"WHERE {doc_where} AND {_ACTIVE_CHUNK} "
            f"{tag_clause} "
            "RETURN 'dense' AS arm, node.id AS id, node.doc_id AS doc_id, "
            "node.gen AS gen, node.file_path AS file_path, node.content AS content, "
            "score AS score, score AS similarity "
            "ORDER BY score DESC, id ASC LIMIT $top_k"
        )
        if tantivy_q:
            lex_branch = (
                "CALL text_search.search($txt_idx, $tantivy_q, {limit: $txt_overfetch}) "
                "YIELD node, score "
                f"MATCH (d:`DocStatus_{ws}` {{id: node.doc_id}})-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
                f"WHERE {doc_where} AND {_ACTIVE_CHUNK} "
                f"{tag_clause} "
                f"WITH node, score, {_COSINE} AS similarity "
                "WHERE ($min_score <= 0.0 OR similarity >= $min_score) "
                "RETURN 'lexical' AS arm, node.id AS id, node.doc_id AS doc_id, "
                "node.gen AS gen, node.file_path AS file_path, node.content AS content, "
                "score AS score, similarity AS similarity "
                "ORDER BY score DESC, id ASC LIMIT $top_k"
            )
            union_q = (
                f"CALL {{ {dense_branch} UNION ALL {lex_branch} }} "
                "RETURN arm, id, doc_id, gen, file_path, content, score, similarity"
            )
        else:
            union_q = dense_branch

        res = await tx.run(union_q, **params)
        dense_hits: list[dict[str, Any]] = []
        lex_hits: list[dict[str, Any]] = []
        async for row in res:
            entry = {
                "id": row["id"],
                "doc_id": row["doc_id"],
                "full_doc_id": row["doc_id"],
                "gen": row["gen"],
                "__native_generation": row["gen"],
                "file_path": row["file_path"] or "unknown_source",
                "content": row["content"] or "",
                "similarity": float(row["similarity"]),
                "distance": 1.0 - float(row["similarity"]),
            }
            if row["arm"] == "dense":
                dense_hits.append(entry)
            else:
                entry["bm25"] = float(row["score"])
                toks = set(_lexical.tokenize(entry["content"]))
                ftoks = {_lexical.fold_token(t) for t in toks}
                entry["matched_terms"] = [
                    t for t in q_terms if t in toks or _lexical.fold_token(t) in ftoks
                ]
                lex_hits.append(entry)
        await res.consume()

        # Bounded scoped-by-folder fallback when a small folder inside a large
        # workspace didn't fill top_k through global HNSW / Tantivy overfetch.
        if (
            len(dense_hits) < min(top_k, folder_chunks)
            and folder_chunks <= 20_000
            and ws_chunks > overfetch
        ):
            stats["fallback_dense"] = True
            fb_q = (
                f"MATCH (d:`DocStatus_{ws}`)-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
                f"WHERE {doc_where} "
                f"MATCH (node:`{clabel}` {{doc_id: d.id}}) WHERE {_ACTIVE_CHUNK} "
                f"WITH node, d, 0.0 AS score {tag_clause} "
                f"WITH node, {_COSINE} AS similarity WHERE similarity >= $min_score "
                "RETURN node.id AS id, node.doc_id AS doc_id, node.gen AS gen, "
                "node.file_path AS file_path, node.content AS content, similarity "
                "ORDER BY similarity DESC, id ASC LIMIT $top_k"
            )
            fb_res = await tx.run(fb_q, **params)
            dense_hits = [
                {
                    "id": r["id"],
                    "doc_id": r["doc_id"],
                    "full_doc_id": r["doc_id"],
                    "gen": r["gen"],
                    "__native_generation": r["gen"],
                    "file_path": r["file_path"] or "unknown_source",
                    "content": r["content"] or "",
                    "similarity": float(r["similarity"]),
                    "distance": 1.0 - float(r["similarity"]),
                }
                async for r in fb_res
            ]
            await fb_res.consume()

        if (
            tantivy_q
            and len(lex_hits) < min(top_k, folder_chunks)
            and folder_chunks <= 2_000
            and ws_chunks > overfetch
        ):
            stats["fallback_lexical"] = True
            fb_lex_q = (
                f"MATCH (d:`DocStatus_{ws}`)-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
                f"WHERE {doc_where} "
                f"MATCH (node:`{clabel}` {{doc_id: d.id}}) WHERE {_ACTIVE_CHUNK} "
                f"WITH node, d, 0.0 AS score {tag_clause} "
                "RETURN id(node) AS nid, node.id AS id, node.doc_id AS doc_id, "
                "node.gen AS gen, node.file_path AS file_path, node.content AS content, "
                f"{_COSINE} AS similarity"
            )
            fb_res = await tx.run(fb_lex_q, **params)
            candidates = []
            async for r in fb_res:
                if min_score > 0.0 and float(r["similarity"]) < min_score:
                    continue
                toks = set(_lexical.tokenize(r["content"] or ""))
                ftoks = {_lexical.fold_token(t) for t in toks}
                matched = [
                    t for t in q_terms if t in toks or _lexical.fold_token(t) in ftoks
                ]
                if matched:
                    candidates.append(
                        {
                            "id": r["id"],
                            "doc_id": r["doc_id"],
                            "full_doc_id": r["doc_id"],
                            "gen": r["gen"],
                            "__native_generation": r["gen"],
                            "file_path": r["file_path"] or "unknown_source",
                            "content": r["content"] or "",
                            "similarity": float(r["similarity"]),
                            "distance": 1.0 - float(r["similarity"]),
                            "bm25": float(len(matched)),
                            "matched_terms": matched,
                        }
                    )
            await fb_res.consume()
            candidates.sort(key=lambda x: (-x["bm25"], -x["similarity"], x["id"]))
            lex_hits = candidates[:top_k]

    return dense_hits, lex_hits, stats


async def revalidate_doc_generations(
    workspace: str,
    folder: str,
    doc_generations: dict[str, str],
    *,
    filters: RetrievalFilters | None = None,
    plugins: PluginRegistry | None = None,
) -> bool:
    """Lightweight pre-LLM / pre-emit revalidation on (doc_id, gen) without re-reading chunk text."""
    if not doc_generations:
        return True
    ws = validate_identifier(workspace, "workspace")
    pairs = [{"doc_id": did, "gen": gen} for did, gen in doc_generations.items()]
    scope = DocumentScope.compile(folder, filters, plugins)
    params = scope.bind(pairs=pairs)
    query = (
        "UNWIND $pairs AS pair "
        f"MATCH (d:`DocStatus_{ws}` {{id: pair.doc_id}})-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
        f"WHERE {scope.where} "
        "AND (d.__native_generation = pair.gen OR (d.__native_generation IS NULL AND pair.gen = 'legacy-v8')) "
        f"{scope.tags()} "
        "RETURN count(DISTINCT d.id) AS valid_count"
    )
    async with _pool.get_read_session() as session:
        res = await session.run(query, **params)
        row = await res.single()
        await res.consume()
    return bool(row and int(row["valid_count"]) == len(doc_generations))


async def _walk_relations(tx, ws, docs, seeds, stats):
    """Run the scoped path planner with one expansion budget shared by the seeds."""
    from . import source_graph as sg, source_graph_index as sgi, traversal

    max_hops, paths_per_seed, penalty = traversal._graph_traversal_config()
    budget = sg._max_expansions()
    neighbors = sg._max_neighbors()
    seeds = list(dict.fromkeys(seeds))[:budget]
    walks = {
        seed: sg._PathWalk(
            seed, budget // len(seeds), max_hops, penalty, paths_per_seed
        )
        for seed in seeds
    }
    for hop in range(1, max_hops + 1):
        names = {path[-1] for walk in walks.values() for path, _ in walk.frontier}
        if not names:
            break
        adjacency = await neighbor_edges_v9(
            ws, docs, sorted(names), width=min(neighbors, budget // len(names)), tx=tx
        )
        for walk in walks.values():
            for path, total in walk.frontier:
                walk.add_neighbors(path, total, adjacency[path[-1]])
            if walk.pending:
                stats["hops"] = hop
            walk.advance(hop)
    paths = {
        seed: sg._rank_paths(seed, walk.candidates, paths_per_seed)
        for seed, walk in walks.items()
    }
    edges = traversal._edge_metadata_from_paths(seeds, paths)
    ordered = sorted(
        edges, key=lambda pair: traversal._graph_candidate_key(edges[pair])
    )
    return [sgi._relation_id(pair) for pair in ordered]


async def graph_snapshot_search(
    tx,
    workspace: str,
    scope: DocumentScope,
    query_embedding,
    *,
    top_k: int,
    min_score: float,
    stats: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Return scoped graph evidence, or None when no ranking could take place."""
    from .source_graph import _fact_caps

    ws = validate_identifier(workspace, "workspace")
    per_key, limit = _fact_caps()
    # Bound the metadata sent over Bolt independently of the size of the
    # indexed corpus. A large facts_count can still use the HNSW branch.
    result = await tx.run(
        f"MATCH (d:`DocStatus_{ws}`)-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
        f"WHERE {scope.where} AND NOT coalesce(d.__graph_deferred, false) "
        f"AND d.facts_gen IS NOT NULL AND d.facts_count > 0 {scope.tags()} "
        "RETURN d.id AS id, d.facts_gen AS gen, d.facts_count AS facts LIMIT $doc_limit",
        **scope.bind(doc_limit=limit + 1),
    )
    docs = [dict(row) async for row in result]
    await result.consume()
    if not docs or len(docs) > limit:
        stats["limited"] = bool(docs)
        return None

    entities = await rank_facts_v9(
        ws, docs, "node", query_embedding, top_k=top_k, tx=tx
    )
    relations = await rank_facts_v9(
        ws, docs, "edge", query_embedding, top_k=top_k, tx=tx
    )
    stats["entity_keys"] = len(entities)
    stats["relation_keys"] = len(relations)
    nearby = await _walk_relations(tx, ws, docs, (e["name"] for e in entities), stats)
    relation_ids = list(dict.fromkeys([r["id"] for r in relations] + nearby))
    entity_ids = [e["id"] for e in entities]
    owners: dict[tuple[str, str], dict[str, str]] = {}
    generations = {d["id"]: d["gen"] for d in docs}
    for kind, keys in (("edge", relation_ids), ("node", entity_ids)):
        grouped = await hydrate_v9(
            ws,
            docs,
            kind,
            keys,
            per_key=min(4, per_key),
            total=min(top_k * 2, limit // 2),
            tx=tx,
        )
        for key in keys:
            for fact in grouped.get(key, ()):
                stats["facts_hydrated"] += 1
                did, cid = fact["doc_id"], fact["source_id"]
                if cid and did in generations:
                    owners[did, cid] = {
                        "doc_id": did,
                        "chunk_id": cid,
                        "facts_gen": generations[did],
                    }
    if not owners:
        return []

    # A fact source ID alone is insufficient. Verify both the publication of
    # the fact and the current owner/generation of the underlying text. Older
    # documents may have separate fact and text generation identifiers.
    vec = [float(v) for v in query_embedding]
    result = await tx.run(
        "UNWIND $owners AS owner "
        f"MATCH (d:`DocStatus_{ws}` {{id: owner.doc_id}})-[:MEMBER_OF]->(:`Folder_{ws}` {{id: $folder}}) "
        f"WHERE {scope.where} AND d.facts_gen = owner.facts_gen "
        f"MATCH (node:`{chunk_label(ws)}` {{id: owner.chunk_id}}) "
        f"WHERE node.doc_id = d.id AND {_ACTIVE_CHUNK} "
        f"AND ($min_score <= 0.0 OR {_COSINE} >= $min_score) {scope.tags('d, node')} "
        "RETURN node.id AS chunk_id, d.id AS doc_id, node.gen AS gen, "
        "node.file_path AS file_path, node.content AS content",
        **scope.bind(
            owners=list(owners.values()),
            embedding=vec,
            qnorm=math.sqrt(sum(v * v for v in vec)),
            min_score=float(min_score),
        ),
    )
    found = {(r["doc_id"], r["chunk_id"]): dict(r) async for r in result}
    await result.consume()
    return [found[key] for key in owners if key in found]


async def rank_facts_v9(
    workspace: str,
    docs: list[dict[str, Any]],
    kind: str,
    query_embedding,
    *,
    top_k: int,
    threshold: float = 0.0,
    exact_threshold: int = FACT_EXACT_THRESHOLD,
    tx=None,
) -> list[dict[str, Any]]:
    """Rank :FactEntity_{ws} or :FactRelation_{ws} with conditional HNSW (> 15k facts)."""
    if not docs or top_k <= 0:
        return []
    ws = validate_identifier(workspace, "workspace")
    is_node = kind == "node"
    label = fact_entity_label(ws) if is_node else fact_relation_label(ws)
    vec_idx = (
        fact_entity_vector_index(ws) if is_node else fact_relation_vector_index(ws)
    )
    q = np.asarray(query_embedding, dtype=float)
    if q.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("fact query embedding contains non-finite values")
    qnorm = float(np.linalg.norm(q))
    q_list = q.tolist()

    folder_facts = sum(int(d.get("facts") or 0) for d in docs)
    allowed_map = {
        d["id"]: {
            "gen": d["gen"],
            "chunks": dict.fromkeys(d.get("chunks") or (), True),
        }
        for d in docs
    }

    async with _pool.get_read_session() if tx is None else nullcontext(tx) as session:
        if folder_facts <= exact_threshold:
            return await _rank_facts_exact(
                session, label, allowed_map, is_node, q_list, qnorm, threshold, top_k
            )

        # HNSW path (> 15k eligible facts): adaptive overfetch + (doc_id, gen) filter.
        cnt_res = await session.run(f"MATCH (f:`{label}`) RETURN count(f) AS n")
        cnt_row = await cnt_res.single()
        await cnt_res.consume()
        ws_facts = int(cnt_row["n"]) if cnt_row else folder_facts
        overfetch = compute_adaptive_overfetch(
            top_k, folder_chunks=max(1, folder_facts), workspace_chunks=max(1, ws_facts)
        )
        key_cols = (
            "node.rank_id AS id, node.name AS name, null AS src, null AS tgt"
            if is_node
            else "node.rank_id AS id, null AS name, node.src AS src, node.tgt AS tgt"
        )
        hnsw_q = (
            "WITH $allowed AS allowed "
            f'CALL vector_search.search("{vec_idx}", $overfetch, $q) '
            "YIELD node, similarity "
            "WHERE similarity >= $threshold "
            "WITH node, similarity, allowed[node.doc_id] AS doc "
            "WHERE doc IS NOT NULL AND node.gen = doc.gen "
            "AND (size(keys(doc.chunks)) = 0 OR doc.chunks[node.source_id] = true) "
            f"WITH {key_cols}, max(similarity) AS similarity "
            "RETURN id, name, src, tgt, similarity "
            "ORDER BY similarity DESC, id ASC LIMIT $top_k"
        )
        res = await session.run(
            hnsw_q,
            allowed=allowed_map,
            overfetch=overfetch,
            q=q_list,
            threshold=float(threshold),
            top_k=int(top_k),
        )
        rows = [dict(r) async for r in res]
        await res.consume()
        if len(rows) < top_k and folder_facts <= MAX_EXACT_FALLBACK_FACTS:
            return await _rank_facts_exact(
                session, label, allowed_map, is_node, q_list, qnorm, threshold, top_k
            )
        return rows


async def _rank_facts_exact(
    session,
    label: str,
    allowed_map: dict[str, dict[str, Any]],
    is_node: bool,
    q_list: list[float],
    qnorm: float,
    threshold: float,
    top_k: int,
) -> list[dict[str, Any]]:
    docs_list = [
        {"id": did, "gen": info["gen"], "chunks": info["chunks"]}
        for did, info in allowed_map.items()
    ]
    key_cols = (
        "f.rank_id AS id, f.name AS name, null AS src, null AS tgt"
        if is_node
        else "f.rank_id AS id, null AS name, f.src AS src, f.tgt AS tgt"
    )
    exact_q = (
        "UNWIND $docs AS doc "
        "CALL { WITH doc "
        f"MATCH (f:`{label}` {{doc_id: doc.id}}) "
        "WHERE f.gen = doc.gen "
        "AND (size(keys(doc.chunks)) = 0 OR doc.chunks[f.source_id] = true) "
        "WITH f, CASE WHEN f.norm = 0.0 OR $qnorm = 0.0 OR f.embedding IS NULL THEN 0.0 "
        "ELSE vector_search.cosine_similarity(f.embedding, $q) END AS score "
        f"WITH {key_cols}, max(score) AS similarity "
        "WHERE similarity >= $threshold "
        "RETURN id, name, src, tgt, similarity "
        "ORDER BY similarity DESC, id ASC LIMIT $top_k } "
        "WITH id, name, src, tgt, max(similarity) AS similarity "
        "RETURN id, name, src, tgt, similarity "
        "ORDER BY similarity DESC, id ASC LIMIT $top_k"
    )
    res = await session.run(
        exact_q,
        docs=docs_list,
        q=q_list,
        qnorm=qnorm,
        threshold=float(threshold),
        top_k=int(top_k),
    )
    rows = [dict(r) async for r in res]
    await res.consume()
    return rows


# ── v9 workspace detection, staging, publication & graph-projection reads ─


async def is_v9_workspace(workspace: str) -> bool:
    """True when the workspace schema stamp is at version >= 9."""
    ws = validate_identifier(workspace, "workspace")
    async with _pool.get_read_session() as session:
        res = await session.run(
            f"MATCH (s:`SchemaVersion_{ws}` {{id: 'schema'}}) "
            "RETURN s.version AS version LIMIT 1"
        )
        row = await res.single()
        await res.consume()
    return bool(row and row["version"] is not None and int(row["version"]) >= 9)


async def get_chunks_by_ids_v9(
    workspace: str, ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Hydrate chunk dicts from unified :Chunk_{ws} in Flambeau shape."""
    if not ids:
        return {}
    ws = validate_identifier(workspace, "workspace")
    clabel = chunk_label(ws)
    out: dict[str, dict[str, Any]] = {}
    async with _pool.get_read_session() as session:
        for batch_ids in batched(dict.fromkeys(ids), 256):
            res = await session.run(
                "UNWIND $ids AS cid "
                f"MATCH (c:`{clabel}` {{id: cid}}) "
                "RETURN c.id AS id, c.doc_id AS doc_id, c.gen AS gen, "
                "c.order_idx AS order_idx, c.file_path AS file_path, "
                "c.content AS content, c.tokens AS tokens, "
                "c.spans_json AS spans_json, c.meta_json AS meta_json, "
                "c.llm_cache_list AS llm_cache_list, c.embedding AS embedding",
                ids=list(batch_ids),
            )
            async for r in res:
                entry: dict[str, Any] = {
                    "id": r["id"],
                    "full_doc_id": r["doc_id"],
                    "doc_id": r["doc_id"],
                    "__native_generation": r["gen"],
                    "generation": r["gen"],
                    "chunk_order_index": int(r["order_idx"] or 0),
                    "file_path": r["file_path"] or "unknown_source",
                    "content": r["content"] or "",
                    "tokens": int(r["tokens"] or 0),
                }
                if r["meta_json"]:
                    extra = json.loads(r["meta_json"])
                    if isinstance(extra, dict):
                        entry.update(extra)
                if r["spans_json"] is not None:
                    entry["spans_json"] = r["spans_json"]
                if r["llm_cache_list"] is not None:
                    entry["llm_cache_list"] = list(r["llm_cache_list"])
                if r["embedding"] is not None:
                    entry["embedding"] = r["embedding"]
                out[r["id"]] = entry
            await res.consume()
    return out


async def cleanup_unreferenced_facts_v9(workspace: str, doc_id: str, *, tx=None) -> int:
    """Collect abandoned :FactEntity/:FactRelation generations with REMOVE before DETACH DELETE."""
    ws = validate_identifier(workspace, "workspace")
    total = 0
    for label in (fact_entity_label(ws), fact_relation_label(ws)):
        query = (
            f"MATCH (f:`{label}` {{doc_id: $doc}}) "
            f"WHERE NOT EXISTS {{ MATCH (d:`DocStatus_{ws}` {{id: $doc, facts_gen: f.gen}}) }} "
            f"WITH f LIMIT $limit REMOVE f:`{label}` WITH f DETACH DELETE f "
            "RETURN count(*) AS n"
        )
        while True:
            if tx is not None:
                res = await tx.run(query, doc=doc_id, limit=DELETE_WINDOW)
                row = await res.single()
                await res.consume()
                n = int(row["n"]) if row else 0
            else:

                async def _attempt(q=query):
                    async with _pool.acquire_write_slot(), _pool.get_session() as s:
                        async with await s.begin_transaction() as t:
                            res = await t.run(q, doc=doc_id, limit=DELETE_WINDOW)
                            row = await res.single()
                            await res.consume()
                            await t.commit()
                            return int(row["n"]) if row else 0

                n = await with_conflict_retry(f"unified.cleanup_facts[{ws}]", _attempt)
            total += n
            if n < DELETE_WINDOW:
                break
    return total


async def prepare_facts_v9(
    doc_id: str,
    gen: str,
    record: dict[str, Any],
    embed,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build generation-owned fact rows without opening a database transaction."""
    from . import source_graph_index as sgi

    nodes = record.get("nodes") or []
    edges = record.get("edges") or []
    node_texts = [sgi.embedding_text("nodes", f) for f in nodes]
    edge_texts = [sgi.embedding_text("edges", f) for f in edges]
    all_vectors = await embed(node_texts + edge_texts)
    node_vecs = all_vectors[: len(nodes)]
    edge_vecs = all_vectors[len(nodes) :]

    erows = []
    for idx, (fact, vec) in enumerate(zip(nodes, node_vecs, strict=True)):
        arr = np.asarray(vec, dtype=np.float32)
        name = str(fact["entity_name"])
        erows.append(
            {
                "id": f"fe:{doc_id}:{gen}:{idx}",
                "doc_id": doc_id,
                "gen": gen,
                "source_id": str(fact["source_id"]),
                "rank_id": sgi._entity_id(name),
                "name": name,
                "entity_type": str(fact.get("entity_type") or "UNKNOWN"),
                "description": str(fact.get("description") or ""),
                "weight": float(fact.get("weight", 1.0) or 1.0),
                "hide_description": bool(fact.get("hide_description", False)),
                "norm": float(np.linalg.norm(arr)),
                "embedding": arr.tolist(),
            }
        )

    rrows = []
    for idx, (fact, vec) in enumerate(zip(edges, edge_vecs, strict=True)):
        arr = np.asarray(vec, dtype=np.float32)
        dsrc = str(fact["src_id"])
        dtgt = str(fact["tgt_id"])
        src, tgt = sorted((dsrc, dtgt))
        rrows.append(
            {
                "id": f"fr:{doc_id}:{gen}:{idx}",
                "doc_id": doc_id,
                "gen": gen,
                "source_id": str(fact["source_id"]),
                "rank_id": sgi._relation_id((src, tgt)),
                "src": src,
                "tgt": tgt,
                "directed_src": dsrc,
                "directed_tgt": dtgt,
                "keywords": str(fact.get("keywords") or ""),
                "description": str(fact.get("description") or ""),
                "weight": float(fact.get("weight", 1.0) or 1.0),
                "hide_description": bool(fact.get("hide_description", False)),
                "norm": float(np.linalg.norm(arr)),
                "embedding": arr.tolist(),
            }
        )

    return erows, rrows


async def stage_facts_v9(
    workspace: str,
    doc_id: str,
    record: dict[str, Any],
    embed_backend,
    *,
    write_window_tx=None,
) -> tuple[str, int]:
    """Compute embeddings and stage :FactEntity_{ws} and :FactRelation_{ws} only."""
    from uuid import uuid4

    from . import source_graph_index as sgi

    ws = validate_identifier(workspace, "workspace")
    gen = uuid4().hex
    erows, rrows = await prepare_facts_v9(
        doc_id,
        gen,
        record,
        lambda texts: sgi.embed_texts(embed_backend, texts, concurrency=1),
    )
    elabel = fact_entity_label(ws)
    rlabel = fact_relation_label(ws)
    for label, rows in ((elabel, erows), (rlabel, rrows)):
        q = f"UNWIND $rows AS r CREATE (f:`{label}`) SET f = r RETURN count(*) AS n"
        for batch_rows in batched(rows, WRITE_WINDOW):
            b = list(batch_rows)
            if write_window_tx is not None:
                await write_window_tx(f"unified.stage_facts[{ws}]", q, rows=b)
            else:

                async def _attempt(query=q, batch=b):
                    async with _pool.acquire_write_slot(), _pool.get_session() as s:
                        async with await s.begin_transaction() as t:
                            res = await t.run(query, rows=batch)
                            await res.consume()
                            await t.commit()

                await with_conflict_retry(f"unified.stage_facts[{ws}]", _attempt)

    return gen, len(erows) + len(rrows)


async def publish_facts_v9_tx(
    tx,
    workspace: str,
    doc_id: str,
    gen: str,
    total: int,
    *,
    derived: bool = False,
    version: int = 2,
) -> None:
    """Atomically stamp v9 fact generation on DocStatus_{ws} (no KV_source_graph)."""
    ws = validate_identifier(workspace, "workspace")
    res = await tx.run(
        f"MATCH (d:`DocStatus_{ws}` {{id: $doc_id}}) "
        "SET d.facts_gen = $gen, d.facts_count = $total, "
        "d.facts_version = $version, d.facts_derived = $derived",
        doc_id=doc_id,
        gen=gen,
        total=int(total),
        version=int(version),
        derived=bool(derived),
    )
    await res.consume()


def _v9_fact_scope(docs: list[dict[str, Any]]) -> tuple[dict, str]:
    allowed = {
        d["id"]: {
            "gen": d["gen"],
            "chunks": dict.fromkeys(d.get("chunks") or (), True),
        }
        for d in docs
    }
    return (
        allowed,
        "allowed[f.doc_id] AS doc WHERE doc IS NOT NULL "
        "AND f.gen = doc.gen "
        "AND (size(keys(doc.chunks)) = 0 OR doc.chunks[f.source_id] = true) ",
    )


async def hydrate_v9(
    workspace: str,
    docs: list[dict[str, Any]],
    kind: str,
    rank_ids,
    *,
    per_key: int,
    total: int,
    tx=None,
) -> dict[str, list[dict[str, Any]]]:
    """Hydrate selected keys from :FactEntity_{ws} or :FactRelation_{ws}."""
    from . import source_graph_index as sgi

    ids, per_key = sgi.hydration_budget(
        (str(rid) for rid in rank_ids), per_key=per_key, total=total
    )
    if not ids or not docs:
        return {}
    ws = validate_identifier(workspace, "workspace")
    label = fact_entity_label(ws) if kind == "node" else fact_relation_label(ws)
    allowed, scope = _v9_fact_scope(docs)
    if kind == "node":
        proj = (
            "{doc_id: f.doc_id, kind: 'node', source_id: f.source_id, "
            "description: f.description, name: f.name, entity_type: f.entity_type, "
            "src: null, tgt: null, directed_src: null, directed_tgt: null, "
            "keywords: '', weight: f.weight, hide_description: f.hide_description}"
        )
    else:
        proj = (
            "{doc_id: f.doc_id, kind: 'edge', source_id: f.source_id, "
            "description: f.description, name: null, entity_type: null, "
            "src: f.src, tgt: f.tgt, directed_src: f.directed_src, "
            "directed_tgt: f.directed_tgt, keywords: f.keywords, "
            "weight: f.weight, hide_description: f.hide_description}"
        )
    facts: dict[str, list[dict[str, Any]]] = {}
    async with _pool.get_read_session() if tx is None else nullcontext(tx) as session:
        res = await session.run(
            "WITH $allowed AS allowed UNWIND $ids AS rid "
            "CALL { WITH rid, allowed "
            f"MATCH (f:`{label}` {{rank_id: rid}}) "
            f"WITH f, {scope}"
            "WITH f ORDER BY f.source_id, f.doc_id, f.description LIMIT $per_key "
            f"RETURN {proj} AS fact }} "
            "RETURN rid AS id, collect(fact) AS facts ORDER BY id",
            ids=ids,
            allowed=allowed,
            per_key=per_key,
        )
        async for row in res:
            facts[row["id"]] = row["facts"]
        await res.consume()
    return facts


async def topology_v9(
    workspace: str, docs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Read small graph keys & weights from :FactEntity_{ws} and :FactRelation_{ws}."""
    if not docs:
        return []
    ws = validate_identifier(workspace, "workspace")
    elabel = fact_entity_label(ws)
    rlabel = fact_relation_label(ws)
    allowed = [
        {"id": d["id"], "gen": d["gen"], "chunks": list(d.get("chunks") or ())}
        for d in docs
    ]
    rows: list[dict[str, Any]] = []
    async with _pool.get_read_session() as session:
        res_e = await session.run(
            "UNWIND $allowed AS doc "
            f"MATCH (f:`{elabel}` {{doc_id: doc.id}}) "
            "WHERE f.gen = doc.gen AND f.source_id IN doc.chunks "
            "RETURN f.doc_id AS doc_id, 'node' AS kind, f.name AS name, "
            "null AS src, null AS tgt, sum(f.weight) AS weight",
            allowed=allowed,
        )
        async for row in res_e:
            rows.append(dict(row))
        await res_e.consume()
        res_r = await session.run(
            "UNWIND $allowed AS doc "
            f"MATCH (f:`{rlabel}` {{doc_id: doc.id}}) "
            "WHERE f.gen = doc.gen AND f.source_id IN doc.chunks "
            "RETURN f.doc_id AS doc_id, 'edge' AS kind, null AS name, "
            "f.src AS src, f.tgt AS tgt, sum(f.weight) AS weight",
            allowed=allowed,
        )
        async for row in res_r:
            rows.append(dict(row))
        await res_r.consume()
    return rows


def _v9_hop_query(rlabel: str, scope: str, body: str, columns: str) -> str:
    def branch(side: str, other: str, skip_self: bool) -> str:
        loop = "AND f.src <> name " if skip_self else ""
        return (
            "WITH $allowed AS allowed UNWIND $names AS name "
            "CALL { WITH name, allowed "
            f"MATCH (f:`{rlabel}` {{{side}: name}}) "
            f"WITH name, f, {scope}"
            f"{loop}"
            f"{body.format(other=other)}"
            f" }} RETURN name, {columns}"
        )

    return branch("src", "tgt", False) + " UNION ALL " + branch("tgt", "src", True)


async def neighbor_edges_v9(
    workspace: str,
    docs: list[dict[str, Any]],
    names,
    *,
    width: int,
    tx=None,
) -> dict[str, list[tuple[tuple[str, str], float]]]:
    wanted = list(dict.fromkeys(str(n) for n in names))
    adjacency: dict[str, dict[tuple[str, str], float]] = {n: {} for n in wanted}
    if not wanted or width <= 0 or not docs:
        return {n: [] for n in wanted}
    ws = validate_identifier(workspace, "workspace")
    rlabel = fact_relation_label(ws)
    allowed, scope = _v9_fact_scope(docs)
    async with _pool.get_read_session() if tx is None else nullcontext(tx) as session:
        res = await session.run(
            _v9_hop_query(
                rlabel,
                scope,
                "RETURN f.{other} AS neighbor, sum(f.weight) AS weight "
                "ORDER BY weight DESC, neighbor ASC LIMIT $width",
                "neighbor, weight",
            ),
            names=wanted,
            allowed=allowed,
            width=int(width) + 1,
        )
        async for row in res:
            name = row["name"]
            pair = tuple(sorted((name, str(row["neighbor"]))))
            adjacency[name][pair] = adjacency[name].get(pair, 0.0) + float(
                row["weight"]
            )
        await res.consume()
    return {
        n: (
            sorted(pairs.items())
            if len(pairs) <= width
            else sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:width]
        )
        for n, pairs in adjacency.items()
    }


async def node_degrees_v9(
    workspace: str, docs: list[dict[str, Any]], names
) -> dict[str, int]:
    wanted = list(dict.fromkeys(str(n) for n in names))
    degrees = dict.fromkeys(wanted, 0)
    if not wanted or not docs:
        return degrees
    ws = validate_identifier(workspace, "workspace")
    rlabel = fact_relation_label(ws)
    allowed, scope = _v9_fact_scope(docs)
    async with _pool.get_read_session() as session:
        res = await session.run(
            _v9_hop_query(
                rlabel,
                scope,
                "RETURN count(DISTINCT f.{other}) AS degree",
                "degree",
            ),
            names=wanted,
            allowed=allowed,
        )
        async for row in res:
            degrees[row["name"]] += int(row["degree"])
        await res.consume()
    return degrees


async def incident_edges_v9(
    workspace: str, docs: list[dict[str, Any]], names
) -> dict[str, list[tuple[str, str]]]:
    wanted = list(dict.fromkeys(str(n) for n in names))
    adjacency: dict[str, set[tuple[str, str]]] = {n: set() for n in wanted}
    if not wanted or not docs:
        return {n: [] for n in wanted}
    ws = validate_identifier(workspace, "workspace")
    rlabel = fact_relation_label(ws)
    allowed, scope = _v9_fact_scope(docs)
    async with _pool.get_read_session() as session:
        res = await session.run(
            _v9_hop_query(
                rlabel,
                scope,
                "RETURN DISTINCT f.{other} AS neighbor",
                "neighbor",
            ),
            names=wanted,
            allowed=allowed,
        )
        async for row in res:
            name = row["name"]
            adjacency[name].add(tuple(sorted((name, str(row["neighbor"])))))
        await res.consume()
    return {n: sorted(pairs) for n, pairs in adjacency.items()}


async def edge_facts_touching_v9(
    workspace: str, docs: list[dict[str, Any]], names, *, per_key: int, total: int
) -> dict[str, list[dict[str, Any]]]:
    from . import source_graph_index as sgi

    wanted, per_key = sgi.hydration_budget(
        (str(n) for n in names), per_key=per_key, total=total
    )
    if not wanted or not docs:
        return {}
    ws = validate_identifier(workspace, "workspace")
    rlabel = fact_relation_label(ws)
    allowed, scope = _v9_fact_scope(docs)
    proj = (
        "{doc_id: f.doc_id, kind: 'edge', source_id: f.source_id, "
        "description: f.description, name: null, entity_type: null, "
        "src: f.src, tgt: f.tgt, directed_src: f.directed_src, "
        "directed_tgt: f.directed_tgt, keywords: f.keywords, "
        "weight: f.weight, hide_description: f.hide_description}"
    )
    found: dict[str, list[dict[str, Any]]] = {}
    async with _pool.get_read_session() as session:
        for side in ("src", "tgt"):
            skip_self = "AND f.src <> name " if side == "tgt" else ""
            res = await session.run(
                "WITH $allowed AS allowed UNWIND $names AS name "
                "CALL { WITH name, allowed "
                f"MATCH (f:`{rlabel}` {{{side}: name}}) "
                f"WITH name, f, {scope}{skip_self}"
                "WITH f ORDER BY f.rank_id, f.source_id, f.doc_id LIMIT $per_key "
                f"RETURN {proj} AS fact }} "
                "RETURN name, collect(fact) AS facts ORDER BY name",
                names=wanted,
                allowed=allowed,
                per_key=per_key,
            )
            async for row in res:
                merged = found.setdefault(row["name"], [])
                merged.extend(row["facts"][: max(per_key - len(merged), 0)])
            await res.consume()
    return {n: found[n] for n in wanted if n in found}
