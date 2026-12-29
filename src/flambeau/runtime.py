# SPDX-License-Identifier: Apache-2.0
"""Headless Flambeau runtime: unified Memgraph engine + SPI plugins."""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from .config import FlambeauConfig, RetrievalFilters, validate_identifier
from .db import pool as _pool
from .ingest.chunking import build_chunks
from .ingest.extraction import extract_batch
from .ingest.parse import content_hash
from .ingest.tokenizer import load_tokenizer
from .lifecycle import deletion as deletion_mod
from .query import cascade
from .query.citations import ANSWER_PROMPT, PassageEvidence, verify_claim_citations
from .query.lexical import tokenize
from .query.prompt_security import neutralize_chunk_payloads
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
        self.workspace = validate_identifier(self.config.workspace, "workspace")
        self.plugins = plugins or PluginRegistry()
        self._embed_fn = embed
        self._llm_fn = llm
        self._clients: dict[str, Any] = {}
        self._closers = AsyncExitStack()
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

    async def initialize(self) -> None:
        await schema_runner.run_migration(
            self.workspace,
            default_folder=self.config.default_folder,
            plugins=self.plugins,
        )
        await unified.ensure_unified_indexes(
            self.workspace, embedding_dim=self.config.embedding_dim
        )

    async def close(self) -> None:
        await self._closers.aclose()

    def _openai_client(self, role: str):
        from openai import AsyncOpenAI

        if role not in self._clients:
            if role == "embedding":
                base = self.config.embedding_base_url
                key = self.config.embedding_api_key or "unused"
            else:
                base = self.config.llm_base_url
                key = self.config.llm_api_key or "unused"
            client = AsyncOpenAI(base_url=base, api_key=key)
            self._closers.push_async_callback(client.close)
            self._clients[role] = client
        return self._clients[role]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._embed_fn is not None:
            raw = await self._embed_fn(texts)
            return [
                v.tolist() if hasattr(v, "tolist") else [float(x) for x in v]
                for v in raw
            ]
        reply = await self._openai_client("embedding").embeddings.create(
            model=self.config.embedding_model, input=texts
        )
        ordered = sorted(reply.data, key=lambda r: r.index)
        return [[float(x) for x in r.embedding] for r in ordered]

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        if self._llm_fn is not None:
            return await self._llm_fn(
                prompt, system_prompt=system_prompt, stream=stream, **kwargs
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = await self._openai_client("query").chat.completions.create(
            model=self.config.llm_model,
            messages=messages,
            stream=stream,
            **kwargs,
        )
        if stream:

            async def _gen():
                async with resp:
                    async for part in resp:
                        if part.choices and (txt := part.choices[0].delta.content):
                            yield txt

            return _gen()
        return resp.choices[0].message.content or ""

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
        """Ingest a document directly into unified :Chunk_{ws} (+ optional v9 facts)."""
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        did = doc_id or f"doc-{uuid4().hex[:16]}"
        meta = dict(metadata or {})

        for policy in self.plugins.admission_policies:
            decision = await policy.evaluate(did, file_path, meta, text)
            if decision == "park":
                return {"document_id": did, "status": "parked", "folder": fld}

        gen = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        chunks_map, _ = await build_chunks(
            self, did, file_path, {"content": text, "file_path": file_path}
        )
        chunks_map = neutralize_chunk_payloads(chunks_map)
        cids = list(chunks_map)
        vectors = await self.embed_texts([chunks_map[cid]["content"] for cid in cids])
        entries = {
            cid: {
                **chunks_map[cid],
                "doc_id": did,
                "gen": gen,
                "embedding": vec,
            }
            for cid, vec in zip(cids, vectors, strict=True)
        }

        async with _pool.acquire_write_slot(), _pool.get_session() as session:
            async with await session.begin_transaction() as tx:
                await (
                    await tx.run(
                        f"MERGE (f:`Folder_{self.workspace}` {{id: $fld}}) "
                        f"MERGE (d:`DocStatus_{self.workspace}` {{id: $did}}) "
                        "SET d.status = 'processed', d.file_path = $fp, "
                        "d.content_hash = $chash, d.chunks_list = $clist, "
                        "d.chunks_count = $ccnt, d.__native_generation = $gen, "
                        "d.__graph_deferred = $deferred, d.updated_at = $now, "
                        "d.metadata = $meta "
                        "MERGE (d)-[:MEMBER_OF]->(f)",
                        fld=fld,
                        did=did,
                        fp=file_path,
                        chash=content_hash(text),
                        clist=json.dumps(cids),
                        ccnt=len(cids),
                        gen=gen,
                        deferred=allocation == "deferred",
                        now=now,
                        meta=json.dumps(meta, ensure_ascii=False),
                    )
                ).consume()
                await unified.upsert_chunks_v9(self.workspace, entries, tx=tx)
                await tx.commit()

        facts_count = 0
        if allocation == "now":
            facts_count = await self._extract_and_publish_facts(did, entries)

        await self.plugins.emit_activity(
            "document-ingested",
            {
                "workspace": self.workspace,
                "folder": fld,
                "document_id": did,
                "chunks": len(cids),
                "facts": facts_count,
            },
        )
        return {
            "document_id": did,
            "status": "processed",
            "folder": fld,
            "chunks": len(cids),
            "facts": facts_count,
            "generation": gen,
        }

    async def _extract_and_publish_facts(
        self, doc_id: str, chunks: dict[str, dict[str, Any]]
    ) -> int:
        class _EmbedAdapter:
            def __init__(self, rt: FlambeauRuntime) -> None:
                self._rt = rt
                self.embedding_func = type(
                    "EF", (), {"embedding_dim": rt.config.embedding_dim}
                )()

            def _embedding_batch_size(self) -> int:
                return self._rt.config.embedding_batch_num

            async def _embed_with_retry(self, texts: list[str]):
                return np.asarray(await self._rt.embed_texts(texts), dtype=np.float32)

        self.role_llm_funcs = {"extract": self.complete}
        raw = await extract_batch(self, chunks, {}, {})
        record = source_graph.pack_contributions(raw)
        fgen, total = await unified.stage_facts_v9(
            self.workspace, doc_id, record, _EmbedAdapter(self)
        )
        async with _pool.acquire_write_slot(), _pool.get_session() as session:
            async with await session.begin_transaction() as tx:
                await unified.publish_facts_v9_tx(
                    tx, self.workspace, doc_id, fgen, total
                )
                await (
                    await tx.run(
                        f"MATCH (d:`DocStatus_{self.workspace}` {{id: $did}}) "
                        "SET d.__graph_deferred = false",
                        did=doc_id,
                    )
                ).consume()
                await tx.commit()
        return total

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
    ) -> dict[str, Any]:
        """1-snapshot fast hybrid search with optional selective graph escalation."""
        start = perf_counter()
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        q_clean = query.strip()
        if not q_clean or strategy not in ("auto", "fast", "deep"):
            raise ValueError("Invalid query or strategy")
        for plugin in self.plugins.scope_predicates:
            await plugin.prepare_scope(fld, filters, self)

        vec = (await self.embed_texts([q_clean]))[0]
        t_emb = perf_counter()

        dense, lexical, stats = await unified.fast_snapshot_search(
            self.workspace,
            fld,
            q_clean,
            vec,
            top_k=top_k,
            filters=filters,
            min_score=filters.min_score if filters and filters.min_score > 0 else 0.0,
        )
        ids = cascade.extract_identifiers(tokenize(q_clean))
        fused = cascade.fuse_rrf(dense, lexical, ids)

        # Check whether the folder has any non-deferred graph facts.
        folder_has_graph = False
        if strategy in ("auto", "deep"):
            async with _pool.get_read_session() as session:
                res = await session.run(
                    f"MATCH (d:`DocStatus_{self.workspace}`)-[:MEMBER_OF]->(:`Folder_{self.workspace}` {{id: $fld}}) "
                    "WHERE d.status = 'processed' AND d.facts_gen IS NOT NULL "
                    "RETURN d.id AS id, d.facts_gen AS gen, d.chunks_list AS chunks, d.facts_count AS facts",
                    fld=fld,
                )
                graph_docs = [
                    {
                        "id": r["id"],
                        "gen": r["gen"],
                        "chunks": json.loads(r["chunks"] or "[]"),
                        "facts": int(r["facts"] or 0),
                    }
                    async for r in res
                ]
                await res.consume()
            folder_has_graph = bool(graph_docs)
        else:
            graph_docs = []

        escalated = strategy == "auto" and cascade.should_escalate_to_graph(
            q_clean, ids, dense, lexical, folder_has_graph=folder_has_graph
        )
        deep = strategy == "deep" or escalated
        if deep and graph_docs:
            ents = await unified.rank_facts_v9(
                self.workspace, graph_docs, "node", vec, top_k=top_k, threshold=0.0
            )
            hydrated = await unified.hydrate_v9(
                self.workspace,
                graph_docs,
                "node",
                [e["id"] for e in ents],
                per_key=4,
                total=top_k * 2,
            )
            extra_cids = [
                f["source_id"]
                for items in hydrated.values()
                for f in items
                if f.get("source_id")
            ]
            extra_map = await unified.get_chunks_by_ids_v9(self.workspace, extra_cids)
            graph_chunks = [
                {
                    "chunk_id": cid,
                    "doc_id": extra_map[cid]["doc_id"],
                    "gen": extra_map[cid]["__native_generation"],
                    "content": extra_map[cid]["content"],
                    "file_path": extra_map[cid]["file_path"],
                }
                for cid in extra_cids
                if cid in extra_map
            ]
            fused = cascade.augment_with_graph(fused, graph_chunks)

        selected = fused[:top_k]
        passages = [
            {"n": i, "text": row["content"]} for i, row in enumerate(selected, 1)
        ]
        sources = [
            {
                "n": i,
                "document_id": row["doc_id"],
                "chunk_id": row["chunk_id"],
                "file_path": row["file_path"],
            }
            for i, row in enumerate(selected, 1)
        ]
        doc_gens = {row["doc_id"]: row["gen"] for row in selected if row.get("doc_id")}
        ctx_json = json.dumps(passages, ensure_ascii=False)
        tokens = len(self.tokenizer.encode(ctx_json)) if passages else 0
        t_end = perf_counter()
        return {
            "passages": passages,
            "sources": sources,
            "doc_generations": doc_gens,
            "meta": {
                "strategy_requested": strategy,
                "strategy_used": "deep" if deep else "fast",
                "escalated": escalated,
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
        """Generate a strictly verified, citation-checked answer (buffered on stream)."""
        fld = validate_identifier(folder or self.config.default_folder, "folder")
        sel = await self.retrieve(
            query, folder=fld, strategy=strategy, top_k=top_k, filters=filters
        )
        passages = sel["passages"]
        if not passages:
            return {
                "status": "insufficient_information",
                "answer": "",
                "sources": [],
                "meta": sel["meta"],
                "deltas": [],
            }
        doc_gens = sel["doc_generations"]
        if not await unified.revalidate_doc_generations(
            self.workspace, fld, doc_gens, filters=filters
        ):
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
            if not await unified.revalidate_doc_generations(
                self.workspace, fld, doc_gens, filters=filters
            ):
                buffered.clear()
                raise RuntimeError("conflict: evidence revoked before emission")

        sources = [
            s for s in sel["sources"] if status == "grounded" and s["n"] in cited
        ]
        deltas = [
            {"type": "delta", "text": ("\n" if i else "") + txt}
            for i, txt in enumerate(buffered)
        ]
        return {
            "status": status,
            "answer": "\n".join(buffered) if status == "grounded" else "",
            "sources": sources,
            "meta": sel["meta"],
            "deltas": deltas,
        }
