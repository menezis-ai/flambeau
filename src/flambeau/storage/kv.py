# SPDX-License-Identifier: Apache-2.0
"""
KV Storage backend using Memgraph nodes as key-value pairs.

Each KV entry is a Cypher node:
  Label: :KV_{workspace}_{namespace}
  Properties: id (key), data (JSON string), __created_at, __updated_at

Index: CREATE INDEX ON :KV_{workspace}_{namespace}(id)
"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import logging
from ..types import Store, StorageControlPlaneError
from neo4j import AsyncSession, AsyncTransaction
from ..db import pool as _pool
from ..config import resolve_workspace, validate_identifier
from ..query.prompt_security import neutralize_chunk_payloads
from ..db.retry import with_conflict_retry
from ..lifecycle.recovery import retry_closed_read

# Flambeau's text-chunks KV namespace (``Flambeau.namespace.NameSpace``);
# duplicated as a literal so this backend stays importable even if upstream
# renames the constant holder — the namespace string itself is the storage
# contract and cannot change without a data migration anyway.
_KV_TEXT_CHUNKS_NAMESPACE = "text_chunks"


def _encode_kv_value(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


logger = logging.getLogger(__name__)


@dataclass
class MemgraphKVStorage(Store):
    def __init__(self, namespace, global_config, embedding_func, **kwargs):
        workspace = validate_identifier(
            str(global_config.get("workspace") or resolve_workspace()), "workspace"
        )
        validate_identifier(namespace, "namespace")
        super().__init__(
            namespace=namespace,
            workspace=workspace,
            global_config=global_config,
            embedding_func=embedding_func,
        )

    def _label(self) -> str:
        """Cypher label unique to this workspace + namespace."""
        return f"KV_{self.workspace}_{self.namespace}"

    async def initialize(self):
        label = self._label()
        _, database = await _pool.get_driver()
        logger.info(
            "[MemgraphKV:%s] Initializing KV storage on Memgraph (db=%s, label=%s)",
            self.workspace,
            database,
            label,
        )
        async with _pool.get_session() as session:
            try:
                result = await session.run(f"CREATE INDEX ON :`{label}`(id)")
                await result.consume()
                logger.info(f"[MemgraphKV:{self.workspace}] Index on :{label}(id)")
            except Exception as e:
                if "already exists" in str(e).lower():
                    logger.debug(
                        "[MemgraphKV:%s] Index already exists on :%s(id)",
                        self.workspace,
                        label,
                    )
                else:
                    logger.warning(
                        "[MemgraphKV:%s] Index creation failed: %s", self.workspace, e
                    )

    async def finalize(self):  # NOSONAR - async contract.
        pass  # shared driver, closed globally

    async def index_done_callback(self):  # NOSONAR - async contract.
        pass  # Memgraph persists automatically

    # Flambeau 1.5.5 strict point reads: the manual FAILED-retry protocol
    # gates on this to distinguish "content really absent" from "storage
    # failure" — without it every retry leaves FAILED docs untouched. This
    # read is one indexed query whose errors propagate, so the strict
    # contract (miss = confirmed absence, failure = raise) already holds.
    supports_strict_point_reads = True

    @retry_closed_read
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        label = self._label()
        async with _pool.get_read_session() as session:
            result = await session.run(
                f"MATCH (n:`{label}` {{id: $id}}) RETURN n.data AS data",
                id=id,
            )
            record = await result.single()
            await result.consume()
            if record and record["data"]:
                return json.loads(record["data"])
        if self.namespace == _KV_TEXT_CHUNKS_NAMESPACE:
            from . import unified

            found = await unified.get_chunks_by_ids_v9(self.workspace, [id])
            if id in found:
                return found[id]
        return None

    @retry_closed_read
    async def get_by_id_strict(self, id: str) -> dict[str, Any] | None:
        """Point read, complete-or-raise (Flambeau 1.5.5 base contract).

        Unlike the lenient ``get_by_id`` (which reports a miss for an
        existing node whose ``data`` payload is empty or JSON null), the
        strict path distinguishes the two: ``None`` ONLY for a confirmed
        missing node; an existing node with an unusable payload raises —
        the manual FAILED-retry protocol treats ``None`` as "content really
        absent" and would silently drop the doc otherwise.
        """
        label = self._label()
        async with _pool.get_read_session() as session:
            result = await session.run(
                f"""
                OPTIONAL MATCH (n:`{label}` {{id: $id}})
                RETURN n IS NOT NULL AS found, n.data AS data
                """,
                id=id,
            )
            record = await result.single()
            await result.consume()
        if not record or not record["found"]:
            if self.namespace == _KV_TEXT_CHUNKS_NAMESPACE:
                from . import unified

                found = await unified.get_chunks_by_ids_v9(self.workspace, [id])
                if id in found:
                    return found[id]
            return None  # confirmed absent
        data = record["data"]
        if not data:
            raise StorageControlPlaneError(
                f"[MemgraphKV:{self.workspace}] strict read of {id!r}: node "
                "exists but its data payload is empty — unusable, not absent"
            )
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise StorageControlPlaneError(
                f"[MemgraphKV:{self.workspace}] strict read of {id!r}: node "
                f"exists but its data payload does not decode: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise StorageControlPlaneError(
                f"[MemgraphKV:{self.workspace}] strict read of {id!r}: node "
                f"exists but its payload decodes to {type(parsed).__name__}, "
                "not an object"
            )
        return parsed

    @retry_closed_read
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        label = self._label()
        async with _pool.get_read_session() as session:
            result = await session.run(
                f"""
                UNWIND $ids AS target_id
                OPTIONAL MATCH (n:`{label}` {{id: target_id}})
                RETURN target_id, n.data AS data
                """,
                ids=ids,
            )
            # Preserve ordering + return None for missing keys
            records = {r["target_id"]: r["data"] async for r in result}
            await result.consume()
        v9_chunks: dict[str, dict[str, Any]] = {}
        if self.namespace == _KV_TEXT_CHUNKS_NAMESPACE:
            missing = [k for k in ids if not records.get(k)]
            if missing:
                from . import unified

                v9_chunks = await unified.get_chunks_by_ids_v9(self.workspace, missing)
        out = []
        for key in ids:
            raw = records.get(key)
            if raw:
                out.append(json.loads(raw))
            elif key in v9_chunks:
                out.append(v9_chunks[key])
            else:
                out.append(None)
        return out

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Return keys that do NOT exist in storage."""
        label = self._label()
        async with _pool.get_read_session() as session:
            result = await session.run(
                f"""
                UNWIND $keys AS k
                OPTIONAL MATCH (n:`{label}` {{id: k}})
                WITH k, n WHERE n IS NULL
                RETURN k
                """,
                keys=list(keys),
            )
            missing = set()
            async for record in result:
                missing.add(record["k"])
            await result.consume()
            return missing

    def _upsert_entries(self, data: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
        now = datetime.now(timezone.utc).isoformat()
        if self.namespace == _KV_TEXT_CHUNKS_NAMESPACE:
            # Audit 2026-08-06, R-06: chunk text is untrusted, stored content
            # that lands verbatim in LLM prompts — neutralize reserved prompt
            # delimiters at the storage boundary (see _prompt_security).
            data = neutralize_chunk_payloads(data)
        return [
            {"id": key, "data": _encode_kv_value(value), "ts": now}
            for key, value in data.items()
        ]

    async def _merge_entries(
        self,
        runner: AsyncSession | AsyncTransaction,
        entries: list[dict[str, str]],
    ) -> None:
        """Write prepared KV entries in the caller's session or transaction."""
        label = self._label()
        result = await runner.run(
            f"""
            UNWIND $entries AS e
            MERGE (n:`{label}` {{id: e.id}})
            ON CREATE SET n.__created_at = e.ts
            SET n.data = e.data, n.__updated_at = e.ts
            """,
            entries=entries,
        )
        await result.consume()

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        label = self._label()
        entries = self._upsert_entries(data)

        async def _write() -> None:
            async with _pool.acquire_write_slot(), _pool.get_session() as session:
                await self._merge_entries(session, entries)

        # Re-runnable: MERGE + SET, and ON CREATE only fires on insert. Two
        # chunk tasks caching the same key lose the create race under the
        # unique constraint (ADR 014); the loser's re-run matches the node.
        await with_conflict_retry(
            f"MemgraphKV.upsert[{label}]", _write, retry_unique_violation=True
        )

    async def delete(self, ids: list[str]) -> None:
        label = self._label()

        async def _write() -> None:
            async with _pool.acquire_write_slot():
                async with _pool.get_session() as session:
                    result = await session.run(
                        f"""
                        UNWIND $ids AS target_id
                        MATCH (n:`{label}` {{id: target_id}})
                        DETACH DELETE n
                        """,
                        ids=list(ids),
                    )
                    await result.consume()

        # Re-runnable: deleting an already-deleted node matches nothing.
        await with_conflict_retry(f"MemgraphKV.delete[{label}]", _write)

    async def is_empty(self) -> bool:
        label = self._label()
        async with _pool.get_read_session() as session:
            result = await session.run(
                f"MATCH (n:`{label}`) RETURN count(n) AS cnt LIMIT 1"
            )
            record = await result.single()
            await result.consume()
            return record["cnt"] == 0 if record else True

    async def delete_query_cache(self) -> None:
        """Invalidate answers without destroying extraction/rebuild inputs.

        Flambeau's flattened key contract is ``mode:cache_type:hash``. Only
        ``query`` entries depend on the retrieved corpus; extraction, summary
        and keyword entries must survive document deletion. Never apply this
        namespace-specific operation to arbitrary document KV data.
        """
        if self.namespace != "llm_response_cache":
            raise ValueError("Query-cache invalidation requires llm_response_cache")
        label = self._label()

        async def _write() -> None:
            async with _pool.acquire_write_slot(), _pool.get_session() as session:
                result = await session.run(
                    f"MATCH (n:`{label}`) "
                    "WHERE size(split(n.id, ':')) = 3 "
                    "AND split(n.id, ':')[1] = $cache_type DETACH DELETE n",
                    cache_type="query",
                )
                await result.consume()

        await with_conflict_retry(f"MemgraphKV.delete_query_cache[{label}]", _write)

    async def drop(self) -> dict[str, str]:
        label = self._label()

        async def _write() -> None:
            async with _pool.acquire_write_slot():
                async with _pool.get_session() as session:
                    result = await session.run(f"MATCH (n:`{label}`) DETACH DELETE n")
                    await result.consume()

        # Re-runnable: a second pass matches an empty label set.
        await with_conflict_retry(f"MemgraphKV.drop[{label}]", _write)
        return {"status": "success", "message": f"KV namespace {label} dropped"}
