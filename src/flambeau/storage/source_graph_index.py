# SPDX-License-Identifier: Apache-2.0
"""Exact, document-owned fact index for scoped graph retrieval (ADR 013).

Index version 2 (2026-10-15, enterprise field OOM). Each fact node carries its
extraction payload (description, entity type, keywords) beside its original
embedding, so a query hydrates only the keys it selected, from Memgraph, and
never decodes a document's source-graph KV record. That record keeps the
facts without embeddings and remains the document's evidence of record.

Memory is bounded by construction. Version 1 kept one 1024-float vector per
extracted fact inside one JSON string per document, serialized it twice and
wrote the whole index in one transaction; one large manual took a pod down at
ingestion, and every graph query decoded the same string again. Here every
writer works window by window, and no structure grows with facts × embedding
dimension, neither in Python nor in a single Memgraph transaction.

A document's facts belong to one generation (``gen``). The marker names the
current generation and readers filter on it, so a partial or concurrent write
is never read. The final transaction writes the KV record and the marker
together; each writer then deletes the generation it replaced.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import uuid
from time import monotonic
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone

import numpy as np
from ..identity import compute_mdhash_id

from ..db import pool as _pool
from ..config import get_env as _get_env, validate_identifier
from ..db.retry import with_conflict_retry

logger = logging.getLogger(__name__)

INDEX_VERSION = 2
RECORD_VERSION = 2
LEGACY_RECORD_VERSION = 1
# Ranking groups all keys of a partition before its LIMIT. A large document
# may need several partitions. Each repeats the indexed document scan, so
# keep a hard ceiling on scans even if the marker count is wrong.
_RANK_TARGET_FACTS = 16_000
_MAX_RANK_PARTITIONS = 8
_MAX_CHUNKS_PER_LOOKUP = 256

WRITE_WINDOW_ENV = "FLAMBEAU_SOURCE_GRAPH_WRITE_WINDOW"
DEFAULT_WRITE_WINDOW = 256
_WRITE_WINDOW_BOUNDS = (16, 4096)
DELETE_WINDOW = 5000
# A writer that crashed leaves a generation no marker names. Another writer
# may still be filling a fresh generation, so only stale ones are collected.
ORPHAN_AGE = timedelta(hours=1)
# Legacy records are read in byte windows (see _legacy_slices).
LEGACY_SLICE_BYTES = 4 * 1024 * 1024
# A huge legacy record (hundreds of MB of reused embeddings) converts one
# fact at a time; progress is logged at most this often during that loop.
_PROGRESS_LOG_SECONDS = 30.0
_PAYLOAD_FIELDS = (
    "doc_id",
    "source_id",
    "description",
    "entity_type",
    "keywords",
    "weight",
    "name",
    "src",
    "tgt",
)


class LegacyRecordUnusable(ValueError):
    """A version 1 record cannot be converted without re-embedding."""


def _labels(workspace: str) -> tuple[str, str, str]:
    ws = validate_identifier(workspace, "workspace")
    return f"SourceGraphFact_{ws}", f"SourceGraphIndex_{ws}", f"KV_{ws}_source_graph"


def _entity_id(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _relation_id(pair: tuple[str, str]) -> str:
    return hashlib.sha256(json.dumps(pair).encode()).hexdigest()


def write_window() -> int:
    """Facts per write transaction (and per embedding window)."""
    raw = _get_env(WRITE_WINDOW_ENV, "").strip()
    try:
        value = int(raw) if raw else DEFAULT_WRITE_WINDOW
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; using %d",
            WRITE_WINDOW_ENV,
            raw,
            DEFAULT_WRITE_WINDOW,
        )
        return DEFAULT_WRITE_WINDOW
    low, high = _WRITE_WINDOW_BOUNDS
    return min(max(value, low), high)


def embedding_text(kind: str, fact: dict) -> str:
    """The exact text a contribution is embedded from (``nodes``/``edges``)."""
    if kind == "nodes":
        return f"{fact['entity_name']}\n{fact['description']}"
    return (
        f"{fact.get('keywords', '')}\t{fact['src_id']}\n"
        f"{fact['tgt_id']}\n{fact['description']}"
    )


def without_embedding(fact: dict) -> dict:
    return {key: value for key, value in fact.items() if key != "embedding"}


def _checked_vector(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("source graph embedding shape or values invalid")
    return array


def _fact_row(doc_id: str, gen: str, kind: str, fact: dict, vector, at: str) -> dict:
    array = _checked_vector(vector)
    if kind == "nodes":
        name = str(fact["entity_name"])
        keys = {"kind": "node", "rank_id": _entity_id(name), "name": name}
        keys |= {"src": None, "tgt": None, "keywords": ""}
        keys["entity_type"] = str(fact.get("entity_type") or "")
        # A reviewed consolidation may retain the alias as evidence but
        # display only the canonical description, also after a KV rebuild.
        if fact.get("hide_description") is True:
            keys["hide_description"] = True
    else:
        pair = tuple(sorted((str(fact["src_id"]), str(fact["tgt_id"]))))
        keys = {"kind": "edge", "rank_id": _relation_id(pair), "name": None}
        keys |= {"src": pair[0], "tgt": pair[1], "entity_type": ""}
        # ADR 013 ranking is undirected. Graph UI must also know the
        # extraction direction, without changing either rank_id or src/tgt.
        keys["directed_src"] = str(fact["src_id"])
        keys["directed_tgt"] = str(fact["tgt_id"])
        keys["keywords"] = str(fact.get("keywords") or "")
    return {
        "doc_id": doc_id,
        "gen": gen,
        "written_at": at,
        **keys,
        "source_id": str(fact["source_id"]),
        "description": str(fact.get("description") or ""),
        "weight": float(fact.get("weight", 1.0)),
        "embedding": array.tolist(),
        "norm": float(np.linalg.norm(array)),
    }


async def _write(name: str, query: str, **params):
    async def attempt():
        async with _pool.acquire_write_slot(), _pool.get_session() as session:
            result = await session.run(query, **params)
            record = await result.single()
            await result.consume()
            return record

    return await with_conflict_retry(name, attempt)


async def _delete_facts(workspace: str, doc_id: str, condition: str, **params) -> int:
    """Delete one document's facts matching ``condition``, one window at a time."""
    fact_label, _, _ = _labels(workspace)
    total = 0
    while True:
        record = await _write(
            f"source_graph_index.delete[{workspace}]",
            f"MATCH (f:`{fact_label}` {{doc_id: $doc_id}}) WHERE {condition} "
            "WITH f LIMIT $limit DETACH DELETE f RETURN count(*) AS n",
            doc_id=doc_id,
            limit=DELETE_WINDOW,
            **params,
        )
        deleted = int(record["n"]) if record else 0
        total += deleted
        if deleted < DELETE_WINDOW:
            return total


async def delete_document_index(workspace: str, doc_ids) -> None:
    """Unpublish then delete documents' index, window by window.

    The marker goes first: from then on no reader selects the document, and
    its facts can be removed in bounded transactions.
    """
    _, marker_label, _ = _labels(workspace)
    ids = sorted({str(doc_id) for doc_id in doc_ids})
    if not ids:
        return
    await _write(
        f"source_graph_index.unpublish[{workspace}]",
        f"UNWIND $ids AS id MATCH (m:`{marker_label}` {{id: id}}) "
        "DETACH DELETE m RETURN count(*) AS n",
        ids=ids,
    )
    for doc_id in ids:
        await _delete_facts(workspace, doc_id, "true")


async def drop_workspace_index(workspace: str) -> None:
    """Delete every fact and marker of a workspace in bounded transactions."""
    fact_label, marker_label, _ = _labels(workspace)
    for label in (marker_label, fact_label):
        while True:
            record = await _write(
                f"source_graph_index.drop[{workspace}]",
                f"MATCH (f:`{label}`) WITH f LIMIT $limit "
                "DETACH DELETE f RETURN count(*) AS n",
                limit=DELETE_WINDOW,
            )
            if not record or int(record["n"]) < DELETE_WINDOW:
                break


class IndexWriter:
    """Write one document's facts as a new generation, window by window."""

    def __init__(
        self,
        workspace: str,
        doc_id: str,
        *,
        window: int | None = None,
        write_window_tx=None,
    ):
        self._write_window_tx = write_window_tx
        self.workspace = validate_identifier(workspace, "workspace")
        self.doc_id = str(doc_id)
        self.gen = uuid.uuid4().hex
        self.window = window or write_window()
        self.count = 0
        self._at = datetime.now(timezone.utc).isoformat()
        self._rows: list[dict] = []
        self._publication_started = False

    async def add(self, kind: str, fact: dict, vector) -> None:
        self._rows.append(
            _fact_row(self.doc_id, self.gen, kind, fact, vector, self._at)
        )
        self.count += 1
        if len(self._rows) >= self.window:
            await self.flush()

    async def flush(self) -> None:
        rows, self._rows = self._rows, []
        if not rows:
            return
        fact_label, _, _ = _labels(self.workspace)
        await (self._write_window_tx or _write)(
            f"source_graph_index.facts[{self.workspace}]",
            f"UNWIND $rows AS row CREATE (f:`{fact_label}`) SET f = row "
            "RETURN count(*) AS n",
            rows=rows,
        )

    async def commit(
        self, record: dict, *, expected_updated_at=None, collect=True
    ) -> None:
        """Publish the generation with its KV record, then collect the old one.

        ``expected_updated_at`` makes the publication conditional: a rewrite of
        an existing record refuses to overwrite one that changed meanwhile.
        """
        await self.flush()
        _, marker_label, kv_label = _labels(self.workspace)
        now = datetime.now(timezone.utc).isoformat()
        if expected_updated_at is None:
            target = (
                f"MERGE (k:`{kv_label}` {{id: $id}}) "
                "ON CREATE SET k.__created_at = $now "
            )
        else:
            target = (
                f"MATCH (k:`{kv_label}` {{id: $id}}) "
                "WHERE k.__updated_at = $expected "
            )
        serialized_record = json.dumps(record, ensure_ascii=False, default=str)
        # A cancelled Bolt call can still commit. Once publication starts,
        # discard must leave the generation alone unless the DB confirms
        # that the conditional publication did not match.
        self._publication_started = True
        published = await _write(
            f"source_graph_index.publish[{self.workspace}]",
            target + "SET k.data = $data, k.__updated_at = $now "
            f"MERGE (m:`{marker_label}` {{id: $id}}) "
            "WITH k, m, m.gen AS previous "
            "SET m.version = $version, m.gen = $gen, "
            "m.source_updated_at = k.__updated_at, m.derived = $derived, "
            "m.facts = $facts "
            "RETURN previous",
            id=self.doc_id,
            now=now,
            data=serialized_record,
            version=INDEX_VERSION,
            gen=self.gen,
            derived=record.get("derived") == "graph",
            facts=self.count,
            expected=expected_updated_at,
        )
        if published is None:
            self._publication_started = False
            raise RuntimeError(
                f"source graph contribution changed while indexing {self.doc_id}"
            )
        # A fenced publisher owns collection separately: this transaction
        # only switches the generation, never deletes unbounded fact sets.
        if not collect:
            return
        previous = published["previous"]
        cutoff = (datetime.now(timezone.utc) - ORPHAN_AGE).isoformat()
        # Version 1 facts carry no generation. A concurrent writer's fresh
        # generation is neither the replaced one nor stale, so it survives.
        try:
            await _delete_facts(
                self.workspace,
                self.doc_id,
                "f.gen IS NULL OR (f.gen <> $gen AND "
                "(f.gen = $previous OR f.written_at IS NULL OR f.written_at < $cutoff))",
                gen=self.gen,
                previous=previous,
                cutoff=cutoff,
            )
        except Exception:  # noqa: BLE001 - stale generations are collected later
            logger.warning(
                "[source_graph] generation %s of %s published; old facts "
                "could not be collected; collection requires a later "
                "publication of this document",
                self.gen,
                self.doc_id,
                exc_info=True,
            )

    async def discard(self) -> None:
        """Remove an unpublished generation; retain uncertain publications."""
        self._rows = []
        if self._publication_started:
            return
        _, marker_label, _ = _labels(self.workspace)
        try:
            await _delete_facts(
                self.workspace,
                self.doc_id,
                "f.gen = $gen AND NOT EXISTS { "
                f"MATCH (m:`{marker_label}` {{id: $doc_id, gen: $gen}}) }}",
                gen=self.gen,
            )
        except (
            Exception
        ):  # noqa: BLE001 - collected on this document's next publication
            logger.warning(
                "[source_graph] could not discard generation %s of %s",
                self.gen,
                self.doc_id,
                exc_info=True,
            )


Embedder = Callable[[list[str]], Awaitable[list]]


def _checked_batch(backend, texts: list[str], vectors) -> list[np.ndarray]:
    if len(vectors) != len(texts):
        raise ValueError("source graph embedding cardinality mismatch")
    dim = getattr(backend.embedding_func, "embedding_dim", None)
    checked = [_checked_vector(vector) for vector in vectors]
    if dim and any(array.size != dim for array in checked):
        raise ValueError("source graph embedding shape or values invalid")
    return checked


async def embed_texts(backend, texts: list[str], *, concurrency: int = 1) -> list:
    """Embed in the backend's batch size, with at most ``concurrency`` calls."""
    if not texts:
        return []
    size = max(1, int(backend._embedding_batch_size()))
    batches = [texts[i : i + size] for i in range(0, len(texts), size)]
    results: list = [None] * len(batches)
    pending = iter(range(len(batches)))

    async def worker() -> None:
        for index in pending:
            vectors = await backend._embed_with_retry(batches[index])
            results[index] = _checked_batch(backend, batches[index], vectors)

    workers = [
        asyncio.create_task(worker())
        for _ in range(max(1, min(concurrency, len(batches))))
    ]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    return [vector for batch in results for vector in batch]


async def index_record(
    workspace: str,
    doc_id: str,
    record: dict,
    backends: dict,
    *,
    concurrency: int = 1,
    window: int | None = None,
    expected_updated_at=None,
) -> dict:
    """Embed and index one record window by window; return the stored record.

    ``record`` holds facts without (or with ignored) embeddings. Each distinct
    text is embedded once: facts are visited in text order and the last
    vector carries over a window boundary. Every fact row gets its own list.
    """
    writer = IndexWriter(workspace, doc_id, window=window)
    stored = {"version": RECORD_VERSION, "nodes": [], "edges": []}
    if record.get("derived"):
        stored["derived"] = record["derived"]
    try:
        for kind in ("nodes", "edges"):
            facts = record.get(kind) or []
            stored[kind] = [without_embedding(fact) for fact in facts]
            if facts:
                await _index_kind(writer, kind, facts, backends[kind], concurrency)
        await writer.commit(stored, expected_updated_at=expected_updated_at)
    except BaseException:
        await asyncio.shield(writer.discard())
        raise
    return stored


def _vdb_id(kind: str, fact: dict) -> str:
    """Flambeau VDB node id for an entity or relationship contribution."""
    if kind == "nodes":
        return compute_mdhash_id(str(fact["entity_name"]), prefix="ent-")
    src, tgt = str(fact["src_id"]), str(fact["tgt_id"])
    raw = f"{tgt}{src}" if src > tgt else f"{src}{tgt}"
    return compute_mdhash_id(raw, prefix="rel-")


def _vdb_text(kind: str, fact: dict) -> str:
    """Producer-shaped VDB content string (canonical ascending edge endpoints)."""
    if kind == "nodes":
        return embedding_text("nodes", fact)
    src, tgt = str(fact["src_id"]), str(fact["tgt_id"])
    vdb_src, vdb_tgt = (tgt, src) if src > tgt else (src, tgt)
    return f"{fact.get('keywords', '')}\t{vdb_src}\n{vdb_tgt}\n{fact['description']}"


def _vdb_label(backend) -> str | None:
    """Return the live Memgraph VDB label for ``backend``, or None for doubles."""
    # _LazyBackend in _source_graph_backfill instantiates the provider on any
    # attribute lookup; skip uninitialized lazy proxies without waking them.
    if (
        type(backend).__name__ == "_LazyBackend"
        and getattr(backend, "__dict__", {}).get("_backend") is None
    ):
        return None
    if not callable(getattr(backend, "_label", None)):
        return None
    if (
        not getattr(backend, "workspace", None)
        or not getattr(backend, "namespace", None)
        or getattr(backend, "_es_strategy", None) is not None
    ):
        return None
    return backend._label()


async def _read_vdb_vectors(label: str, items: list[dict]) -> dict[str, list]:
    """Read persisted VDB vectors whose stored content matches the fact text."""
    async with _pool.get_read_session() as session:
        result = await session.run(
            f"UNWIND $items AS item MATCH (n:`{label}` {{id: item.id}}) "
            "WHERE n.content = item.vdb_text AND n.embedding IS NOT NULL "
            "RETURN item.text AS text, n.embedding AS embedding",
            items=items,
        )
        rows = {
            str(row["text"]): row["embedding"]
            async for row in result
            if row["text"] is not None and row["embedding"] is not None
        }
        await result.consume()
        return rows


async def _reusable_vdb_vectors(
    backend, kind: str, missing_facts: dict[str, dict]
) -> dict[str, np.ndarray]:
    """Reuse vectors already persisted in the global VDB when content is identical.

    Flambeau canonicalizes relationship VDB rows by sorting ``(src_id, tgt_id)``
    ascending before computing both the ``rel-`` hash id and ``n.content``
    (``operate.py:_merge_edges_then_upsert``). ``_vdb_text`` applies the same
    endpoint ordering so an unblended edge extracted in descending order
    (``src_id > tgt_id``) still matches its persisted VDB vector (100% hit rate
    across unblended single-document entities and relationships).

    Accepted residuals:
    - Compatibility is checked via ``embedding_dim`` and finiteness; model
      identity is invariant because ``save_contributions`` passes the same
      ``entity_vdb`` / ``relationships_vdb`` instances that just wrote the rows.
    - A Bolt read failure logs at ``DEBUG`` and falls back to ``embed_texts``
      so a transient read error never aborts document ingestion.
    """
    label = _vdb_label(backend)
    if not label or not missing_facts:
        return {}
    items = [
        {
            "id": _vdb_id(kind, fact),
            "text": text,
            "vdb_text": _vdb_text(kind, fact),
        }
        for text, fact in missing_facts.items()
    ]
    try:
        stored = await _read_vdb_vectors(label, items)
    except Exception:  # noqa: BLE001 - fall back to embedding provider on read error
        logger.debug(
            "[source_graph] could not read reusable VDB vectors from %s",
            label,
            exc_info=True,
        )
        return {}
    dim = getattr(getattr(backend, "embedding_func", None), "embedding_dim", None)
    reused: dict[str, np.ndarray] = {}
    for text, vector in stored.items():
        if text not in missing_facts:
            continue
        try:
            array = _checked_vector(vector)
        except ValueError:
            continue
        if dim and array.size != dim:
            continue
        reused[text] = array
    return reused


async def index_unmerged(writer: IndexWriter, record: dict, backend) -> None:
    """Embed a native document in mixed, deduplicated windows without global VDB reads."""
    by_text: dict[str, list[tuple[str, dict]]] = {}
    for kind in ("nodes", "edges"):
        for fact in record[kind]:
            by_text.setdefault(embedding_text(kind, fact), []).append((kind, fact))
    texts = list(by_text)
    for start in range(0, len(texts), writer.window):
        batch = texts[start : start + writer.window]
        vectors = await embed_texts(backend, batch)
        for text, vector in zip(batch, vectors, strict=True):
            for kind, fact in by_text[text]:
                await writer.add(kind, fact, vector)
    await writer.flush()


async def _index_kind(writer, kind: str, facts: list, backend, concurrency: int):
    """Write one kind's facts window by window, each distinct text embedded once."""
    texts = [embedding_text(kind, fact) for fact in facts]
    order = sorted(range(len(facts)), key=texts.__getitem__)
    carried: dict = {}
    for start in range(0, len(order), writer.window):
        window_ids = order[start : start + writer.window]
        vectors = dict(carried)
        missing_facts: dict[str, dict] = {}
        for i in window_ids:
            text = texts[i]
            if text not in vectors and text not in missing_facts:
                missing_facts[text] = facts[i]
        if missing_facts:
            vectors.update(await _reusable_vdb_vectors(backend, kind, missing_facts))
        missing = [text for text in missing_facts if text not in vectors]
        if missing:
            computed = await embed_texts(backend, missing, concurrency=concurrency)
            vectors.update(zip(missing, computed))
        for i in window_ids:
            await writer.add(kind, facts[i], vectors[texts[i]])
        last = texts[window_ids[-1]]
        carried = {last: vectors[last]}


async def record_size(workspace: str, doc_id: str) -> tuple[int, str] | None:
    """A KV record's byte size and update stamp, without transferring it."""
    _, _, kv_label = _labels(workspace)
    async with _pool.get_read_session() as session:
        result = await session.run(
            f"MATCH (k:`{kv_label}` {{id: $id}}) WHERE k.data IS NOT NULL "
            "RETURN size(k.data) AS n, k.__updated_at AS updated_at",
            id=doc_id,
        )
        record = await result.single()
        await result.consume()
    if not record:
        return None
    return int(record["n"]), record["updated_at"]


async def _legacy_slices(
    workspace: str, doc_id: str, total: int, window: int
) -> AsyncIterator[str]:
    """Yield a KV string in pieces of at most ``window`` bytes.

    Memgraph's ``substring`` and ``size`` count bytes, so an arbitrary cut can
    split a UTF-8 character and the driver then fails to decode the piece.
    Each cut is computed server-side, right after the window's last ``"``
    (always ASCII, always present in a JSON record), and only that integer
    crosses the wire before the piece itself.
    """
    _, _, kv_label = _labels(workspace)
    position = 0
    while position < total:
        async with _pool.get_read_session() as session:
            if total - position <= window:
                cut = total - position
            else:
                result = await session.run(
                    f"MATCH (k:`{kv_label}` {{id: $id}}) "
                    "WITH substring(k.data, $at, $window) AS piece "
                    "RETURN size(piece) - size(last(split(piece, '\"'))) AS cut",
                    id=doc_id,
                    at=position,
                    window=window,
                )
                record = await result.single()
                await result.consume()
                cut = int(record["cut"]) if record else 0
                if cut <= 0:
                    raise LegacyRecordUnusable(
                        f"source graph record of {doc_id} has no safe cut"
                    )
            result = await session.run(
                f"MATCH (k:`{kv_label}` {{id: $id}}) "
                "RETURN substring(k.data, $at, $length) AS piece",
                id=doc_id,
                at=position,
                length=cut,
            )
            record = await result.single()
            await result.consume()
        if not record or record["piece"] is None:
            raise LegacyRecordUnusable(f"source graph record of {doc_id} changed")
        position += cut
        yield record["piece"]


class _RecordStream:
    """Incremental JSON reading over pieces of one record string.

    Only the unparsed tail of the current piece is kept in memory.
    """

    # A number at the very end of the buffer could still be cut.
    _LOOKAHEAD = 64

    def __init__(self, pieces: AsyncIterator[str]):
        self._pieces = pieces
        self._decoder = json.JSONDecoder()
        self.buffer, self.at, self.exhausted = "", 0, False

    async def need(self, minimum: int = 1) -> None:
        while not self.exhausted and len(self.buffer) - self.at < minimum:
            try:
                piece = await anext(self._pieces)
            except StopAsyncIteration:
                self.exhausted = True
                return
            self.buffer, self.at = self.buffer[self.at :] + piece, 0

    async def peek(self) -> str:
        """The next non-blank character, consumed by nothing ("" at the end)."""
        while True:
            await self.need()
            while self.at < len(self.buffer) and self.buffer[self.at].isspace():
                self.at += 1
            if self.at < len(self.buffer) or self.exhausted:
                return self.buffer[self.at] if self.at < len(self.buffer) else ""

    async def value(self):
        await self.peek()
        while True:
            await self.need(self._LOOKAHEAD)
            try:
                parsed, end = self._decoder.raw_decode(self.buffer, self.at)
            except json.JSONDecodeError:
                if self.exhausted:
                    raise
                await self.need(len(self.buffer) - self.at + 1)
                continue
            if end == len(self.buffer) and not self.exhausted:
                await self.need(len(self.buffer) - self.at + 1)
                continue
            self.at = end
            return parsed

    async def expect(self, char: str) -> None:
        if await self.peek() != char:
            raise LegacyRecordUnusable(f"malformed source graph record near {char!r}")
        self.at += 1

    async def separator(self, closing: str) -> bool:
        """Consume ``,`` (True: another item follows) or ``closing`` (False)."""
        if await self.peek() == ",":
            self.at += 1
            return True
        await self.expect(closing)
        return False


async def _array_items(stream: _RecordStream) -> AsyncIterator[object]:
    await stream.expect("[")
    if await stream.peek() == "]":
        stream.at += 1
        return
    while True:
        yield await stream.value()
        if not await stream.separator("]"):
            return


async def _legacy_items(
    pieces: AsyncIterator[str],
) -> AsyncIterator[tuple[str, object]]:
    """Stream ``(key, value)`` pairs of a record, one fact at a time.

    Top-level scalars are yielded once; ``nodes``/``edges`` yield each fact.
    """
    stream = _RecordStream(pieces)
    await stream.expect("{")
    if await stream.peek() == "}":
        return
    while True:
        key = await stream.value()
        await stream.expect(":")
        if key in ("nodes", "edges"):
            async for item in _array_items(stream):
                yield key, item
        else:
            yield key, await stream.value()
        if not await stream.separator("}"):
            return


async def convert_legacy_record(
    workspace: str,
    doc_id: str,
    *,
    slice_bytes: int = LEGACY_SLICE_BYTES,
    window: int | None = None,
) -> dict | None:
    """Rewrite one version 1 record and its index without re-embedding.

    Reads the record in byte windows and keeps one fact at a time: the
    largest legacy record never has to fit in memory. Progress is logged at
    most every ``_PROGRESS_LOG_SECONDS`` so a huge record (hundreds of MB)
    never stays silent for minutes. Returns the stored version 2 record, or
    None when the document has no KV record.
    """
    found = await record_size(workspace, doc_id)
    if found is None:
        return None
    total, updated_at = found
    writer = IndexWriter(workspace, doc_id, window=window)
    stored: dict = {"version": RECORD_VERSION, "nodes": [], "edges": []}
    versioned = False
    facts = 0
    record_started = monotonic()
    next_progress = record_started + _PROGRESS_LOG_SECONDS
    try:
        items = _legacy_items(_legacy_slices(workspace, doc_id, total, slice_bytes))
        async for key, item in items:
            if key == "version":
                versioned = True
                if item != LEGACY_RECORD_VERSION:
                    raise LegacyRecordUnusable(
                        f"source graph record of {doc_id} has version {item!r}"
                    )
            elif key == "derived":
                stored["derived"] = item
            elif key in ("nodes", "edges"):
                vector = item.pop("embedding", None)
                if vector is None:
                    raise LegacyRecordUnusable(
                        f"source graph record of {doc_id} has a fact without "
                        "its embedding"
                    )
                await writer.add(key, item, vector)
                stored[key].append(item)
                facts += 1
                if monotonic() >= next_progress:
                    logger.info(
                        "Source graph conversion of %s: %d facts so far out "
                        "of a ~%d KB record, %.0fs elapsed",
                        doc_id,
                        facts,
                        total // 1024,
                        monotonic() - record_started,
                    )
                    next_progress = monotonic() + _PROGRESS_LOG_SECONDS
        if not versioned:
            raise LegacyRecordUnusable(
                f"source graph record of {doc_id} has no version"
            )
        await writer.commit(stored, expected_updated_at=updated_at)
    except BaseException:
        await asyncio.shield(writer.discard())
        raise
    return stored


async def iter_record_edges(
    workspace: str, doc_id: str, total: int
) -> AsyncIterator[dict]:
    """Recover source directions during migration without loading a whole KV."""
    slices = _legacy_slices(workspace, doc_id, total, LEGACY_SLICE_BYTES)
    async for key, item in _legacy_items(slices):
        if key == "edges":
            yield item


async def read_record_facts(
    workspace: str, doc_id: str, *, slice_bytes: int = LEGACY_SLICE_BYTES
) -> dict | None:
    """Stream a stored record (any version) into memory without embeddings."""
    found = await record_size(workspace, doc_id)
    if found is None:
        return None
    total, _ = found
    record: dict = {"version": RECORD_VERSION, "nodes": [], "edges": []}
    items = _legacy_items(_legacy_slices(workspace, doc_id, total, slice_bytes))
    async for key, item in items:
        if key in ("nodes", "edges"):
            item.pop("embedding", None)
            record[key].append(item)
        elif key == "derived":
            record["derived"] = item
    return record


async def legacy_document_count(workspace: str) -> int:
    """Documents whose marker is missing or older than this index version."""
    _, marker_label, kv_label = _labels(workspace)
    async with _pool.get_read_session() as session:
        result = await session.run(
            f"MATCH (k:`{kv_label}`) WHERE k.data IS NOT NULL "
            f"OPTIONAL MATCH (m:`{marker_label}` {{id: k.id}}) "
            "WITH k, m WHERE m IS NULL OR m.version IS NULL OR m.version < $version "
            "RETURN count(k) AS total",
            version=INDEX_VERSION,
        )
        row = await result.single()
        await result.consume()
    return int(row["total"]) if row else 0


async def legacy_documents(
    workspace: str, *, after: str = "", limit: int = 50
) -> list[str]:
    """Documents whose marker is missing or older than this index version."""
    _, marker_label, kv_label = _labels(workspace)
    async with _pool.get_read_session() as session:
        result = await session.run(
            f"MATCH (k:`{kv_label}`) WHERE k.id > $after AND k.data IS NOT NULL "
            f"OPTIONAL MATCH (m:`{marker_label}` {{id: k.id}}) "
            "WITH k, m WHERE m IS NULL OR m.version IS NULL OR m.version < $version "
            "RETURN k.id AS id ORDER BY id LIMIT $limit",
            after=after,
            version=INDEX_VERSION,
            limit=limit,
        )
        ids = [row["id"] async for row in result]
        await result.consume()
    return ids


async def current_markers(workspace: str, ids: list[str]) -> dict[str, dict]:
    """Publication metadata for documents with a current v9 or legacy index."""
    if not ids:
        return {}
    ws = validate_identifier(workspace, "workspace")
    _, marker_label, kv_label = _labels(ws)
    markers: dict[str, dict] = {}
    async with _pool.get_read_session() as session:
        # 1. Unified v9 documents carry their fact generation on DocStatus_{ws}.
        v9_res = await session.run(
            "UNWIND $ids AS id "
            f"MATCH (d:`DocStatus_{ws}` {{id: id}}) "
            "WHERE d.facts_gen IS NOT NULL AND coalesce(d.facts_version, 2) = $version "
            "RETURN id, d.facts_gen AS gen, coalesce(d.facts_derived, false) AS derived, "
            "d.facts_count AS facts, d.facts_revision AS revision",
            ids=ids,
            version=INDEX_VERSION,
        )
        async for row in v9_res:
            markers[row["id"]] = {
                "gen": row["gen"],
                "derived": bool(row["derived"]),
                "facts": row.get("facts"),
                "v9": True,
                **({"revision": row["revision"]} if row.get("revision") else {}),
            }
        await v9_res.consume()
        remaining = [doc_id for doc_id in ids if doc_id not in markers]
        if not remaining:
            return markers
        result = await session.run(
            "UNWIND $ids AS id "
            f"OPTIONAL MATCH (k:`{kv_label}` {{id: id}}) "
            f"OPTIONAL MATCH (m:`{marker_label}` {{id: id}}) "
            "RETURN id, k.__updated_at AS updated_at, "
            "k.data IS NOT NULL AS has_data, "
            "m.source_updated_at AS indexed_at, m.version AS version, "
            "m.derived AS derived, m.gen AS gen, m.revision AS revision, "
            "m.facts AS facts",
            ids=remaining,
        )
        rows = [dict(row) async for row in result]
        await result.consume()
    for row in rows:
        if (
            row["has_data"]
            and row["updated_at"] is not None
            and row["updated_at"] == row["indexed_at"]
            and row["version"] == INDEX_VERSION
            and row["gen"]
        ):
            markers[row["id"]] = {
                "gen": row["gen"],
                "derived": bool(row["derived"]),
                "facts": row.get("facts"),
                "v9": False,
                **({"revision": row["revision"]} if row.get("revision") else {}),
            }
    return markers


async def indexed_documents(workspace: str, ids: list[str]) -> dict[str, bool]:
    """Return ids whose marker is current, mapped to their ``derived`` flag."""
    markers = await current_markers(workspace, ids)
    return {doc_id: marker["derived"] for doc_id, marker in markers.items()}


async def pending_source_index(ctx) -> int:
    """Count processed documents whose exact fact index is not current."""
    ws = validate_identifier(ctx.workspace, "workspace")
    _, marker_label, kv_label = _labels(ws)
    rows = await ctx.read(
        f"MATCH (d:`DocStatus_{ws}`) WHERE d.status = 'processed' "
        f"MATCH (c:`Vec_{ws}_chunks` {{full_doc_id: d.id}}) "
        "WITH DISTINCT d "
        f"OPTIONAL MATCH (k:`{kv_label}` {{id: d.id}}) "
        f"OPTIONAL MATCH (m:`{marker_label}` {{id: d.id}}) "
        "WITH d, k, m WHERE k IS NULL OR k.data IS NULL OR "
        "k.__updated_at IS NULL OR m IS NULL OR m.version IS NULL OR "
        "m.version <> $version OR m.source_updated_at IS NULL OR "
        "m.source_updated_at <> k.__updated_at OR m.gen IS NULL "
        "RETURN count(DISTINCT d) AS pending",
        version=INDEX_VERSION,
    )
    return int(rows[0]["pending"]) if rows else 0


def _allowed(docs: list[dict]) -> list[dict]:
    return [
        {"id": doc["id"], "gen": doc["gen"], "chunks": doc["chunks"]} for doc in docs
    ]


def _split_v9(docs: list[dict]) -> tuple[list[dict], list[dict]]:
    v9 = [d for d in docs if d.get("v9")]
    legacy = [d for d in docs if not d.get("v9")]
    return v9, legacy


async def topology(workspace: str, docs: list[dict]) -> list[dict]:
    """Read small graph keys and weights, never descriptions or embeddings."""
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    rows: list[dict] = []
    if v9_docs:
        rows.extend(await unified.topology_v9(workspace, v9_docs))
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        async with _pool.get_read_session() as session:
            result = await session.run(
                "UNWIND $allowed AS doc "
                f"MATCH (f:`{fact_label}` {{doc_id: doc.id}}) "
                "WHERE f.gen = doc.gen AND f.source_id IN doc.chunks "
                "WITH f.doc_id AS doc_id, f.kind AS kind, f.name AS name, "
                "f.src AS src, f.tgt AS tgt, sum(f.weight) AS weight "
                "RETURN doc_id, kind, name, src, tgt, weight",
                allowed=_allowed(legacy_docs),
            )
            async for row in result:
                rows.append(dict(row))
            await result.consume()
    return rows


def _fact_scope(docs: list[dict]) -> tuple[dict, str]:
    """Bind the same (document, generation, chunk) triples in either layout.

    Small documents share one generation per chunk list on the wire. For
    large manuals invert the lookup to avoid copying thousands of chunks for
    each incident fact. A chunk can have several authorized owners. Checking
    the generation under its document id is mandatory in both layouts.
    """
    if all(len(doc["chunks"]) <= _MAX_CHUNKS_PER_LOOKUP for doc in docs):
        return (
            {d["id"]: {"gen": d["gen"], "chunks": d["chunks"]} for d in docs},
            "allowed[f.doc_id] AS doc WHERE doc IS NOT NULL "
            "AND f.gen = doc.gen AND f.source_id IN doc.chunks ",
        )
    owners: dict[str, dict[str, str]] = {}
    for doc in docs:
        for chunk in doc["chunks"]:
            owners.setdefault(chunk, {})[doc["id"]] = doc["gen"]
    return (
        owners,
        "allowed[f.source_id] AS owners WHERE owners IS NOT NULL "
        "AND f.gen = owners[f.doc_id] ",
    )


def _hop_query(fact_label: str, scope: str, body: str, columns: str) -> str:
    """Both endpoint sides of a hop read, in one round trip.

    Each side enters through its own index (``src`` or ``tgt``); an ``OR``
    across both would scan the label. ``UNION ALL`` keeps the sides separate
    server-side, so the allowed-document map — the parameter that dominates a
    hop's cost on a folder of hundreds of documents — travels once per hop
    instead of twice. The ``tgt`` side drops self-loops (``f.src <> name``):
    they ride the ``src`` side, so every pair and every degree is counted
    exactly once. Bind the parameter before expanding: subscripting
    ``$allowed`` directly makes Memgraph evaluate the whole scope per fact.
    A subquery groups and orders one endpoint at a time, so a batch of hubs
    never requires a list of all their neighbours before cutting the width.
    """

    def branch(side: str, other: str, skip_self: bool) -> str:
        loop = "AND f.src <> name " if skip_self else ""
        return (
            "WITH $allowed AS allowed UNWIND $names AS name "
            "CALL { WITH name, allowed "
            f"MATCH (f:`{fact_label}` {{{side}: name}}) "
            f"WITH name, f, {scope}AND f.kind = 'edge' "
            f"{loop}"
            f"{body.format(other=other)}"
            f" }} RETURN name, {columns}"
        )

    return branch("src", "tgt", False) + " UNION ALL " + branch("tgt", "src", True)


async def neighbor_edges(
    workspace: str, docs: list[dict], names, *, width: int
) -> dict[str, list[tuple[tuple[str, str], float]]]:
    """The ``width`` heaviest incident edges per node, over the fact index only.

    Reads one hop, never the whole topology. Weight is the sum of the
    document-owned fact weights, exactly as the eager topology summed them, so
    a post-dedup merged edge (a merged ``DIRECTED`` weight) cannot leak into a
    path. Self-loops ride the src side only, so each pair is reported once.

    The returned order matches the eager ``SourceGraph._neighbors`` exactly:
    pairs in lexicographic order when the node's degree fits the width, and
    only the ``width`` heaviest by ``(-weight, pair)`` — in that order — when
    it does not. The planner ranks the complete hop before admitting
    paths, so the order of parents no longer decides a budget cut.
    """
    wanted = list(dict.fromkeys(str(name) for name in names))
    adjacency: dict[str, dict[tuple[str, str], float]] = {name: {} for name in wanted}
    if not wanted or width <= 0:
        return {name: [] for name in wanted}
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    if v9_docs:
        v9_edges = await unified.neighbor_edges_v9(
            workspace, v9_docs, wanted, width=width
        )
        for name, pairs in v9_edges.items():
            for pair, w in pairs:
                adjacency[name][pair] = adjacency[name].get(pair, 0.0) + w
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        allowed, scope = _fact_scope(legacy_docs)
        async with _pool.get_read_session() as session:
            result = await session.run(
                _hop_query(
                    fact_label,
                    scope,
                    "RETURN f.{other} AS neighbor, sum(f.weight) AS weight "
                    "ORDER BY weight DESC, neighbor ASC LIMIT $width",
                    "neighbor, weight",
                ),
                names=wanted,
                allowed=allowed,
                # One extra per side distinguishes an exact fit from a cut.
                width=int(width) + 1,
            )
            async for row in result:
                name = row["name"]
                pair = tuple(sorted((name, str(row["neighbor"]))))
                adjacency[name][pair] = adjacency[name].get(pair, 0.0) + float(
                    row["weight"]
                )
            await result.consume()
    output = {}
    for name, pairs in adjacency.items():
        if len(pairs) <= width:
            # Uncut, like the eager incidence list built from sorted pairs.
            output[name] = sorted(pairs.items())
        else:
            output[name] = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[
                :width
            ]
    return output


async def node_degrees(workspace: str, docs: list[dict], names) -> dict[str, int]:
    """Exact folder-scoped degree (distinct incident pairs) per node, batched.

    One query returns counts, never rows: a hub's degree stays a number instead
    of a neighbour list. Self-loops count once.
    """
    wanted = list(dict.fromkeys(str(name) for name in names))
    degrees = dict.fromkeys(wanted, 0)
    if not wanted:
        return degrees
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    if v9_docs and legacy_docs:
        inc = await incident_edges(workspace, docs, wanted)
        return {name: len(inc[name]) for name in wanted}
    if v9_docs:
        return await unified.node_degrees_v9(workspace, v9_docs, wanted)
    fact_label, _, _ = _labels(workspace)
    allowed, scope = _fact_scope(legacy_docs)
    async with _pool.get_read_session() as session:
        result = await session.run(
            _hop_query(
                fact_label,
                scope,
                "RETURN count(DISTINCT f.{other}) AS degree",
                "degree",
            ),
            names=wanted,
            allowed=allowed,
        )
        async for row in result:
            degrees[row["name"]] += int(row["degree"])
        await result.consume()
    return degrees


async def incident_edges(
    workspace: str, docs: list[dict], names
) -> dict[str, list[tuple[str, str]]]:
    """All incident pairs per node, in the eager projection's sorted order.

    Bounded by each node's degree (the caller's exact one-hop API); still one
    batched, authorization-filtered read instead of a full topology.
    """
    wanted = list(dict.fromkeys(str(name) for name in names))
    adjacency: dict[str, set[tuple[str, str]]] = {name: set() for name in wanted}
    if not wanted:
        return {name: [] for name in wanted}
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    if v9_docs:
        v9_inc = await unified.incident_edges_v9(workspace, v9_docs, wanted)
        for name, pairs in v9_inc.items():
            adjacency[name].update(pairs)
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        allowed, scope = _fact_scope(legacy_docs)
        async with _pool.get_read_session() as session:
            result = await session.run(
                _hop_query(
                    fact_label,
                    scope,
                    "RETURN DISTINCT f.{other} AS neighbor",
                    "neighbor",
                ),
                names=wanted,
                allowed=allowed,
            )
            async for row in result:
                name = row["name"]
                adjacency[name].add(tuple(sorted((name, str(row["neighbor"])))))
            await result.consume()
    return {name: sorted(pairs) for name, pairs in adjacency.items()}


def _rank_partitions(docs: list[dict]) -> list[dict]:
    """Split large documents by owned chunks without excluding any facts.

    The published count only guides partition sizing. Uneven chunk density
    and stale counts can affect cost, never eligibility. Bind a map once per
    partition to avoid copying and scanning a chunk list for each fact.
    """
    partitions = []
    for doc in docs:
        chunks = doc["chunks"]
        count = doc.get("facts")
        parts = 1
        if isinstance(count, int) and count > _RANK_TARGET_FACTS:
            parts = min(
                _MAX_RANK_PARTITIONS,
                (count + _RANK_TARGET_FACTS - 1) // _RANK_TARGET_FACTS,
            )
        for offset in range(min(parts, len(chunks))):
            partitions.append(
                {
                    "id": doc["id"],
                    "gen": doc["gen"],
                    "chunks": dict.fromkeys(chunks[offset::parts], True),
                }
            )
    return partitions


async def rank_facts(
    workspace: str,
    docs: list[dict],
    kind: str,
    query_embedding,
    *,
    top_k: int,
    threshold: float,
) -> list[dict]:
    """Exact (or conditional HNSW >15k on v9) max cosine per key over current selection."""
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    merged: dict[str, dict] = {}
    if v9_docs:
        for row in await unified.rank_facts_v9(
            workspace,
            v9_docs,
            kind,
            query_embedding,
            top_k=top_k,
            threshold=threshold,
        ):
            merged[row["id"]] = row
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        q = np.asarray(query_embedding, dtype=float)
        if q.ndim != 1 or not np.isfinite(q).all():
            raise ValueError("source graph embedding contains non-finite values")
        qnorm = float(np.linalg.norm(q))
        async with _pool.get_read_session() as session:
            result = await session.run(
                "UNWIND $allowed AS doc "
                "CALL { WITH doc "
                "WITH doc.id AS did, doc.gen AS gen, doc.chunks AS chunks "
                f"MATCH (f:`{fact_label}` {{doc_id: did}}) "
                "WHERE f.gen = gen AND f.kind = $kind AND chunks[f.source_id] = true "
                "WITH f, CASE WHEN f.norm = 0.0 OR $qnorm = 0.0 THEN 0.0 "
                "ELSE vector_search.cosine_similarity(f.embedding, $q) END AS score "
                "WITH f.rank_id AS id, f.name AS name, f.src AS src, f.tgt AS tgt, "
                "max(score) AS similarity "
                "WHERE similarity >= $threshold "
                "RETURN id, name, src, tgt, similarity "
                "ORDER BY similarity DESC, id ASC LIMIT $top_k } "
                "WITH id, name, src, tgt, max(similarity) AS similarity "
                "RETURN id, name, src, tgt, similarity "
                "ORDER BY similarity DESC, id ASC LIMIT $top_k",
                allowed=_rank_partitions(legacy_docs),
                kind=kind,
                q=q.tolist(),
                qnorm=qnorm,
                threshold=threshold,
                top_k=top_k,
            )
            legacy_rows = [dict(row) async for row in result]
            await result.consume()
        for row in legacy_rows:
            if not math.isfinite(row["similarity"]):
                raise ValueError("source graph embedding contains non-finite values")
            prev = merged.get(row["id"])
            if prev is None or row["similarity"] > prev["similarity"]:
                merged[row["id"]] = row
    return sorted(
        merged.values(), key=lambda r: (-float(r["similarity"]), str(r["id"]))
    )[:top_k]


def hydration_budget(keys, *, per_key: int, total: int) -> tuple[list, int]:
    """Reserve facts for every retained key, in the caller's priority order.

    A key needs at least one fact. If there are more keys than facts allowed,
    retain the first ``total`` keys; otherwise share the budget evenly, up to
    ``per_key`` each. No healthy selected key is mistaken for missing evidence.
    """
    if per_key <= 0 or total <= 0:
        return [], 0
    selected = list(dict.fromkeys(keys))[:total]
    return selected, min(per_key, total // len(selected)) if selected else 0


async def hydrate(
    workspace: str,
    docs: list[dict],
    kind: str,
    rank_ids,
    *,
    per_key: int,
    total: int,
) -> dict[str, list[dict]]:
    """Facts of the selected keys only, at most ``per_key`` each and ``total``.

    Facts are taken in source chunk order (Flambeau's KEEP limit method) and
    never carry an embedding.
    """
    ids, per_key = hydration_budget(
        (str(rank_id) for rank_id in rank_ids), per_key=per_key, total=total
    )
    if not ids:
        return {}
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    facts: dict[str, list[dict]] = {}
    if v9_docs:
        v9_facts = await unified.hydrate_v9(
            workspace, v9_docs, kind, ids, per_key=per_key, total=total
        )
        for rid, items in v9_facts.items():
            facts.setdefault(rid, []).extend(items)
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        allowed, scope = _fact_scope(legacy_docs)
        projection = ", ".join(f".{field}" for field in _PAYLOAD_FIELDS)
        async with _pool.get_read_session() as session:
            result = await session.run(
                "WITH $allowed AS allowed UNWIND $ids AS rid "
                "CALL { WITH rid, allowed "
                f"MATCH (f:`{fact_label}` {{rank_id: rid}}) "
                "WHERE f.kind = $kind "
                f"WITH f, {scope}"
                "WITH f ORDER BY f.source_id, f.doc_id, f.description LIMIT $per_key "
                f"RETURN f {{{projection}}} AS fact }} "
                "RETURN rid AS id, collect(fact) AS facts ORDER BY id",
                ids=ids,
                kind=kind,
                allowed=allowed,
                per_key=per_key,
            )
            async for row in result:
                merged = facts.setdefault(row["id"], [])
                merged.extend(row["facts"][: max(per_key - len(merged), 0)])
            await result.consume()
    return facts


async def edge_facts_touching(
    workspace: str, docs: list[dict], names, *, per_key: int, total: int
) -> dict[str, list[dict]]:
    """Edge facts touching each name, for names with no node fact of their own.

    One indexed lookup per endpoint side: an ``OR`` across both would scan
    the label.
    """
    wanted, per_key = hydration_budget(
        (str(name) for name in names), per_key=per_key, total=total
    )
    if not wanted:
        return {}
    from . import unified

    v9_docs, legacy_docs = _split_v9(docs)
    found: dict[str, list[dict]] = {}
    if v9_docs:
        v9_found = await unified.edge_facts_touching_v9(
            workspace, v9_docs, wanted, per_key=per_key, total=total
        )
        for name, items in v9_found.items():
            found.setdefault(name, []).extend(items)
    if legacy_docs:
        fact_label, _, _ = _labels(workspace)
        allowed, scope = _fact_scope(legacy_docs)
        projection = ", ".join(f".{field}" for field in _PAYLOAD_FIELDS)
        async with _pool.get_read_session() as session:
            for side in ("src", "tgt"):
                skip_self = "AND f.src <> name " if side == "tgt" else ""
                result = await session.run(
                    "WITH $allowed AS allowed UNWIND $names AS name "
                    "CALL { WITH name, allowed "
                    f"MATCH (f:`{fact_label}` {{{side}: name}}) "
                    f"WITH name, f, {scope}AND f.kind = 'edge' {skip_self}"
                    "WITH f ORDER BY f.rank_id, f.source_id, f.doc_id LIMIT $per_key "
                    f"RETURN f {{{projection}}} AS fact }} "
                    "RETURN name, collect(fact) AS facts ORDER BY name",
                    names=wanted,
                    allowed=allowed,
                    per_key=per_key,
                )
                async for row in result:
                    merged = found.setdefault(row["name"], [])
                    merged.extend(row["facts"][: max(per_key - len(merged), 0)])
                await result.consume()
    return {name: found[name] for name in wanted if name in found}
