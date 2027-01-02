# SPDX-License-Identifier: Apache-2.0
"""Headless Flambeau runtime: unified Memgraph engine + SPI plugins."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from .config import FlambeauConfig, RetrievalFilters, validate_identifier
from .db import pool as _pool
from .ingest.chunking import build_chunks
from .ingest.errors import ProviderError, provider_errors
from .ingest.extraction import extract_batch
from .ingest.parse import content_hash
from .ingest.tokenizer import load_tokenizer
from .lifecycle import deletion as deletion_mod
from .lifecycle import jobs
from .query import cascade
from .query.citations import ANSWER_PROMPT, PassageEvidence, verify_claim_citations
from .query.lexical import tokenize
from .schema import runner as schema_runner
from .spi import PluginRegistry
from .storage import source_graph, unified


class FlambeauRuntime:
    """Headless Memgraph document lifecycle and hybrid retrieval engine."""

    def __init__(
        self,
        config: FlambeauConfig | None = None,
        *,
        plugins: PluginRegistry | None = None,
        embed: Callable | None = None,
        llm: Callable | None = None,
        tokenizer: Any = None,
    ) -> None:
        self.config = config or FlambeauConfig.from_env()
        self._requested_dim = self.config.embedding_dim
        self.workspace = validate_identifier(self.config.workspace, "workspace")
        self.plugins = plugins or PluginRegistry()
        self._embed_fn = embed
        self._llm_fn = llm
        self._clients: dict[str, Any] = {}
        self._closers = AsyncExitStack()
        self._lifecycle_lock = asyncio.Lock()
        self._initialized = False
        self.tokenizer = tokenizer or load_tokenizer(self.config.tokenizer_path)
        self.chunk_token_size = self.config.chunk_token_size
        self.chunk_overlap_token_size = self.config.chunk_overlap_token_size
        self.chunking_func = None
        self.cosine_better_than_threshold = self.config.cosine_threshold
        self.embedding_token_limit = self.config.max_embed_tokens
        self.entity_extract_max_records = self.config.entity_extract_max_records
        self.entity_extract_max_entities = self.config.entity_extract_max_entities
        self.entity_extract_max_gleaning = self.config.max_gleaning
        self.entity_extraction_use_json = False
        self.llm_model_max_async = 4
        self.llm_model_name = self.config.llm_model
        self.llm_response_cache = None
        self.enable_llm_cache_for_entity_extract = False
        self.addon_params = {
            "language": "English",
            "entity_types": list(self.config.entity_types),
        }

    async def __aenter__(self) -> FlambeauRuntime:
        await self.initialize()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Migrate once per lifetime and share the Bolt pools until final close."""
        async with self._lifecycle_lock:
            if self._initialized:
                return
            await self._closers.enter_async_context(_pool.runtime_owner())
            try:
                report = await schema_runner.run_migration(
                    self.workspace,
                    default_folder=self.config.default_folder,
                    plugins=self.plugins,
                    embedding_dim=self._requested_dim,
                )
                self.config = replace(self.config, embedding_dim=report.embedding_dim)
            except BaseException:
                self._clients.clear()
                await self._closers.aclose()
                raise
            self._initialized = True

    async def close(self) -> None:
        """Release model clients and this runtime's share of the database pools."""
        async with self._lifecycle_lock:
            self._initialized = False
            self._clients.clear()
            await self._closers.aclose()

    async def check_ready(self) -> None:
        """Check storage and embedding configuration without sending user data."""
        if not self._initialized:
            raise RuntimeError("Runtime has not been initialized")
        if self._embed_fn is None and not (
            self.config.embedding_base_url or self.config.embedding_api_key
        ):
            raise RuntimeError("Embedding provider is not configured")
        async with _pool.get_read_session() as session:
            await (await session.run("RETURN 1")).consume()

    def _openai_client(self, role: str):
        from openai import AsyncOpenAI

        if role not in self._clients:
            if role == "embedding":
                base = self.config.embedding_base_url
                key = self.config.embedding_api_key
            else:
                base = self.config.llm_base_url
                key = self.config.llm_api_key
            if not base and not key:
                raise ProviderError(f"No {role} provider configured")
            client = AsyncOpenAI(base_url=base, api_key=key or "unused")
            self._closers.push_async_callback(client.close)
            self._clients[role] = client
        return self._clients[role]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Bound each request and reject incomplete or incompatible embeddings."""
        if any(
            len(self.tokenizer.encode(t)) > self.embedding_token_limit for t in texts
        ):
            raise ValueError("An embedding input exceeds MAX_EMBED_TOKENS")
        vectors = []
        size = self.config.embedding_batch_num
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            with provider_errors("Embedding provider"):
                if self._embed_fn is not None:
                    raw = await self._embed_fn(batch)
                else:
                    client = self._openai_client("embedding")
                    model = self.config.embedding_model
                    options = {}
                    # Third-party servers may reject this OpenAI-specific option,
                    # even when publishing a familiar model name.
                    if (
                        model in ("text-embedding-3-small", "text-embedding-3-large")
                        and str(getattr(client, "base_url", "")).rstrip("/")
                        == "https://api.openai.com/v1"
                    ):
                        options["dimensions"] = self.config.embedding_dim
                    reply = await client.embeddings.create(
                        model=model, input=batch, **options
                    )
                    ordered = sorted(reply.data, key=lambda row: row.index)
                    if [row.index for row in ordered] != list(range(len(batch))):
                        raise ProviderError("Invalid embedding indices")
                    raw = [row.embedding for row in ordered]
                matrix = np.asarray(raw, dtype=np.float32)
            if matrix.shape != (len(batch), self.config.embedding_dim):
                raise ProviderError(
                    f"Expected {len(batch)} embeddings of dimension "
                    f"{self.config.embedding_dim}, received shape {matrix.shape}"
                )
            if not np.isfinite(matrix).all():
                raise ProviderError("Embedding provider returned non-finite values")
            vectors.extend(matrix.tolist())
        return vectors

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        with provider_errors("Chat provider"):
            if self._llm_fn is not None:
                resp = await self._llm_fn(
                    prompt, system_prompt=system_prompt, stream=stream, **kwargs
                )
                if not stream or isinstance(resp, str):
                    return resp
            else:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.extend(kwargs.pop("history_messages", None) or [])
                messages.append({"role": "user", "content": prompt})
                if kwargs.get("response_format") is None:
                    kwargs.pop("response_format", None)
                resp = await self._openai_client("query").chat.completions.create(
                    model=self.config.llm_model,
                    messages=messages,
                    stream=stream,
                    **kwargs,
                )
                if not stream:
                    return resp.choices[0].message.content or ""

        async def chunks():
            with provider_errors("Chat stream"):
                if self._llm_fn is not None:
                    async for part in resp:
                        yield part
                else:
                    async with resp:
                        async for part in resp:
                            if part.choices and (txt := part.choices[0].delta.content):
                                yield txt

        return chunks()

    async def ingest_text(
        self,
        text: str,
        *,
        doc_id: str | None = None,
        file_path: str = "document.md",
        folder: str | None = None,
        allocation: str = "deferred",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare all provider output before replacing one document atomically."""
        if not text.strip() or allocation not in {"now", "deferred"}:
            raise ValueError(
                "Expected non-empty text and allocation 'now' or 'deferred'"
            )
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        did = doc_id or f"doc-{uuid4().hex[:16]}"
        meta = dict(metadata or {})

        for policy in self.plugins.admission_policies:
            decision = await policy.evaluate(did, file_path, meta, text)
            if decision == "park":
                return {"document_id": did, "status": "parked", "folder": fld}
            if decision != "allow":
                raise RuntimeError("Invalid admission policy decision")

        gen = uuid4().hex
        deferred = allocation == "deferred"
        metadata_json = json.dumps(meta, ensure_ascii=False, allow_nan=False)
        digest = content_hash(text)

        async def prepare():
            chunks, _ = await build_chunks(
                self, did, file_path, {"content": text, "file_path": file_path}
            )
            vectors = await self.embed_texts([c["content"] for c in chunks.values()])
            for chunk, vector in zip(chunks.values(), vectors, strict=True):
                chunk.update(doc_id=did, gen=gen, embedding=vector)
            if deferred:
                return chunks, [], []
            self.role_llm_funcs = {"extract": self.complete}
            with provider_errors("Fact extraction"):
                raw = await extract_batch(self, chunks, {}, {})
                record = source_graph.pack_contributions(raw)
            entities, relations = await unified.prepare_facts_v9(
                did, gen, record, self.embed_texts
            )
            return chunks, entities, relations

        async def publish(tx, prepared):
            chunks, entities, relations = prepared
            await (
                await tx.run(
                    f"MERGE (f:`Folder_{self.workspace}` {{id: $fld}}) "
                    f"MERGE (d:`DocStatus_{self.workspace}` {{id: $did}}) "
                    "SET d.status = 'processed', d.file_path = $fp, "
                    "d.content_hash = $chash, d.chunks_list = $clist, "
                    "d.chunks_count = $ccnt, d.__native_generation = $gen, "
                    "d.__graph_deferred = $deferred, d.updated_at = $now, "
                    "d.metadata = $meta, d.facts_gen = null, d.facts_count = 0, "
                    "d.facts_version = null, d.facts_derived = null, "
                    "d.__failed_ingestion_job = null, d.error_msg = null "
                    "MERGE (d)-[:MEMBER_OF]->(f)",
                    fld=fld,
                    did=did,
                    fp=file_path,
                    chash=digest,
                    clist=json.dumps(list(chunks)),
                    ccnt=len(chunks),
                    gen=gen,
                    deferred=deferred,
                    now=datetime.now(timezone.utc).isoformat(),
                    meta=metadata_json,
                )
            ).consume()
            await unified.upsert_chunks_v9(self.workspace, chunks, tx=tx)
            await unified.delete_chunks_v9(self.workspace, [did], tx=tx, except_gen=gen)
            await unified.delete_facts_v9(self.workspace, [did], tx=tx)
            facts_count = 0
            if not deferred:
                facts_count = await unified.write_facts_v9(
                    self.workspace,
                    did,
                    gen,
                    entities=entities,
                    relations=relations,
                    tx=tx,
                )
            return len(chunks), facts_count

        try:
            chunks_count, facts_count = await jobs.publish_inline(
                self.workspace, did, prepare, publish
            )
        except unified.OwnershipConflict as exc:
            raise jobs.JobBusy(did) from exc
        result = {
            "document_id": did,
            "folder": fld,
            "chunks": chunks_count,
            "facts": facts_count,
        }
        await self.plugins.emit_activity(
            "document-ingested", {"workspace": self.workspace, **result}
        )
        return {**result, "status": "processed", "generation": gen}

    async def delete_documents(
        self, doc_ids: list[str], *, folder: str | None = None
    ) -> dict[str, deletion_mod.Removal]:
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        return await deletion_mod.remove_many(
            self.workspace, doc_ids, fld, plugins=self.plugins
        )

    async def retrieve(
        self,
        query: str,
        *,
        folder: str | None = None,
        strategy: str = "auto",
        top_k: int = 8,
        filters: RetrievalFilters | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        """Rank eligible chunks and optional graph evidence in one read snapshot."""
        start = perf_counter()
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        q_clean = query.strip()
        if not q_clean or strategy not in ("auto", "fast", "deep"):
            raise ValueError("Invalid query or strategy")
        if not isinstance(include_trace, bool):
            raise ValueError("include_trace must be a boolean")
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 4096
        ):
            raise ValueError("top_k must be an integer between 1 and 4096")
        filters = filters or RetrievalFilters()
        for plugin in self.plugins.scope_predicates:
            await plugin.prepare_scope(fld, filters, self)
        scope = unified.DocumentScope.compile(fld, filters, self.plugins)
        min_score = (
            filters.min_score if filters.min_score > 0 else self.config.cosine_threshold
        )
        vec = (await self.embed_texts([q_clean]))[0]
        t_emb = perf_counter()

        graph = {
            "entity_keys": 0,
            "relation_keys": 0,
            "hops": 0,
            "facts_hydrated": 0,
            "passages_added": 0,
            "limited": False,
        }
        graph_chunks = None
        async with unified.read_snapshot() as tx:
            dense, lexical, stats = await unified.fast_snapshot_search(
                self.workspace,
                fld,
                q_clean,
                vec,
                top_k=top_k,
                scope=scope,
                min_score=min_score,
                tx=tx,
            )
            ids = cascade.extract_identifiers(tokenize(q_clean))
            fused = cascade.fuse_rrf(dense, lexical, ids, include_scores=include_trace)
            if stats["folder_chunks"] and (
                strategy == "deep"
                or (
                    strategy == "auto"
                    and cascade.should_escalate_to_graph(q_clean, ids, dense, lexical)
                )
            ):
                graph_chunks = await unified.graph_snapshot_search(
                    tx,
                    self.workspace,
                    scope,
                    vec,
                    top_k=top_k,
                    min_score=min_score,
                    stats=graph,
                )

        deep = graph_chunks is not None
        selected = fused[:top_k]
        if graph_chunks:
            baseline = {row["chunk_id"] for row in selected}
            selected = cascade.augment_with_graph(
                selected, graph_chunks, top_k=top_k, identifiers=ids
            )
            graph["passages_added"] = sum(
                row["chunk_id"] not in baseline for row in selected
            )
        passages = [
            {"n": i, "text": row["content"]} for i, row in enumerate(selected, 1)
        ]
        sources = [
            {
                "n": i,
                "document_id": row["doc_id"],
                "generation": row["gen"],
                "chunk_id": row["chunk_id"],
                "file_path": row["file_path"],
            }
            for i, row in enumerate(selected, 1)
        ]
        doc_gens = {row["doc_id"]: row["gen"] for row in selected if row.get("doc_id")}
        if not await self._revalidate_scope(fld, doc_gens, filters):
            raise RuntimeError("conflict: evidence changed during retrieval")
        if include_trace:
            trace = cascade.passage_trace(selected, fused, dense, lexical, ids, top_k)
        ctx_json = json.dumps(passages, ensure_ascii=False)
        tokens = len(self.tokenizer.encode(ctx_json)) if passages else 0
        t_end = perf_counter()
        result = {
            "passages": passages,
            "sources": sources,
            "doc_generations": doc_gens,
            "meta": {
                "strategy_requested": strategy,
                "strategy_used": "deep" if deep else "fast",
                "escalated": strategy == "auto" and deep,
                "graph": graph,
                "latency_ms": {
                    "total": round((t_end - start) * 1000, 3),
                    "embedding": round((t_emb - start) * 1000, 3),
                    "search": round((t_end - t_emb) * 1000, 3),
                    "llm": 0.0,
                },
                "context_tokens": tokens,
            },
            "stats": stats,
        }
        if include_trace:
            result["trace"] = trace
        return result

    async def _revalidate_scope(
        self, folder: str, doc_gens: dict[str, str], filters: RetrievalFilters
    ) -> bool:
        """Refresh external permissions before checking document generations."""
        if not doc_gens:
            return True
        for plugin in self.plugins.scope_predicates:
            await plugin.prepare_scope(folder, filters, self)
        return await unified.revalidate_doc_generations(
            self.workspace, folder, doc_gens, filters=filters, plugins=self.plugins
        )

    async def answer(
        self,
        query: str,
        *,
        folder: str | None = None,
        strategy: str = "auto",
        top_k: int = 8,
        filters: RetrievalFilters | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Buffer the answer and check citation anchors and literals, not entailment."""
        started = perf_counter()
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        filters = filters or RetrievalFilters()
        sel = await self.retrieve(
            query, folder=fld, strategy=strategy, top_k=top_k, filters=filters
        )
        passages = sel["passages"]
        if not passages:
            sel["meta"]["latency_ms"]["total"] = round(
                (perf_counter() - started) * 1000, 3
            )
            return {
                "status": "insufficient_information",
                "answer": "",
                "sources": [],
                "meta": sel["meta"],
                "deltas": [],
            }
        doc_gens = sel["doc_generations"]
        if not await self._revalidate_scope(fld, doc_gens, filters):
            raise RuntimeError("conflict: evidence changed before dispatch")

        evidence = {p["n"]: PassageEvidence.read(p["text"]) for p in passages}
        ctx = json.dumps(passages, ensure_ascii=False)
        t_llm = perf_counter()
        raw = await self.complete(
            query, system_prompt=ANSWER_PROMPT + ctx, stream=stream
        )
        lines: list[str] = []
        if isinstance(raw, str):
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        else:
            pending = ""
            async for part in raw:
                *ready, pending = (pending + part).split("\n")
                lines.extend(ln.strip() for ln in ready if ln.strip())
            if pending.strip():
                lines.append(pending.strip())
        sel["meta"]["latency_ms"]["llm"] = round((perf_counter() - t_llm) * 1000, 3)

        status = "insufficient_information"
        cited: set[int] = set()
        buffered: list[str] = []
        for line in lines:
            if line == "[no-context]" and not cited:
                break
            refs = verify_claim_citations(line, evidence)
            if not refs:
                status = "citation_validation_failed"
                buffered.clear()
                break
            buffered.append(line)
            cited.update(refs)
            status = "grounded"

        if status == "grounded":
            if not await self._revalidate_scope(fld, doc_gens, filters):
                buffered.clear()
                raise RuntimeError("conflict: evidence revoked before emission")

        sources = [
            s for s in sel["sources"] if status == "grounded" and s["n"] in cited
        ]
        deltas = [
            {"type": "delta", "text": ("\n" if i else "") + txt}
            for i, txt in enumerate(buffered)
        ]
        sel["meta"]["latency_ms"]["total"] = round((perf_counter() - started) * 1000, 3)
        return {
            "status": status,
            "answer": "\n".join(buffered) if status == "grounded" else "",
            "sources": sources,
            "meta": sel["meta"],
            "deltas": deltas,
        }
