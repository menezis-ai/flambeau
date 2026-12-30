# SPDX-License-Identifier: Apache-2.0
"""Compatibility query engine for hosts supplying their own storage and model adapters.

Its naive, local, global, hybrid and mix modes belong to FlambeauQueryEngine.
The HTTP v2 API calls FlambeauRuntime.retrieve and the cascade module.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from itertools import batched, zip_longest
import json
import logging
import math
import re

import numpy as np

from ..ingest.prompts import TEMPLATES
from .prompt_security import _UNTRUSTED_CONTEXT_BLOCK
from . import prompt_compression as compression
from ..storage import source_graph as source
from ..config import (
    get_active_chunk_retrieval_scores,
    get_active_retrieval_filters,
    get_active_storage_folder,
)
from ..types import QueryBudgetExceeded
from .context import fit_chunks, fit_prefix, render_chunks, response_data
from .native_graph import entity_context, relation_context, search_facts


class _NoopExternalSearch:
    """Default adapter for callers without an external search provider."""

    @staticmethod
    def current_search_status():
        return None

    @staticmethod
    def _rank_fusion(branches):
        seen = {}
        scores = {}
        for branch in branches:
            for rank, row in enumerate(branch or (), 1):
                key = row.get("id") or row.get("chunk_id") or id(row)
                seen.setdefault(key, row)
                scores[key] = scores.get(key, 0.0) + 1.0 / (60.0 + rank)
        return [seen[k] for k in sorted(scores, key=scores.get, reverse=True)]

    @staticmethod
    def _mark_rerank_fallback(state):
        if isinstance(state, dict):
            state["rerank_fallback"] = True

    @staticmethod
    async def _es_candidates(query, chunks_vdb, param, vector):
        return []


es = _NoopExternalSearch()


def set_external_search_adapter(adapter) -> None:
    """Install a process-wide search adapter for FlambeauQueryEngine."""
    global es
    es = adapter if adapter is not None else _NoopExternalSearch()


logger = logging.getLogger(__name__)


def _terms(value):
    if isinstance(value, str):
        value = re.split(r"[,;\n]+", value)
    if not isinstance(value, list):
        return []
    return [v.strip() for v in value if isinstance(v, str) and v.strip()]


async def _keywords(query, param, rag):
    if param.ll_keywords or param.hl_keywords:
        return param.ll_keywords, param.hl_keywords
    prompt = TEMPLATES["keywords_extraction"].format(
        query=query,
        examples='{"high_level_keywords":[],"low_level_keywords":[]}',
        language=rag.addon_params.get("language") or "English",
    )
    reply = await rag.role_llm_funcs["keyword"](
        prompt,
        response_format={"type": "json_object"},
        _priority=5,
    )
    if isinstance(reply, str):
        clean = re.sub(
            r"<think>.*?</think>", "", reply, flags=re.DOTALL | re.IGNORECASE
        )
        reply, _ = json.JSONDecoder().raw_decode(clean[clean.index("{") :])
    elif hasattr(reply, "model_dump"):
        reply = reply.model_dump()
    if not isinstance(reply, dict):
        raise ValueError("Invalid keyword response")
    low = _terms(reply.get("low_level_keywords"))
    high = _terms(reply.get("high_level_keywords"))
    if not low and not high and len(query) < 50:
        low = [query]
    return low, high


async def _vectors(rag, query, mode, low, high):
    texts = [query]
    if low and (mode != "global" or not high):
        texts.append(low)
    if high and (mode != "local" or not low):
        texts.append(high)
    texts = list(dict.fromkeys(texts))
    vectors = await rag.text_chunks.embedding_func(texts, context="query", _priority=5)
    return dict(zip(texts, vectors, strict=True))


async def _vector_chunks(rag, query, param, vector):
    state = es.current_search_status()
    if param.mode not in ("naive", "mix") or (state and state["mode"] == "only"):
        return []
    rows = await rag.chunks_vdb.query(
        query, param.chunk_top_k or param.top_k, query_embedding=vector
    )
    return [
        {
            "chunk_id": r["id"],
            "content": r["content"],
            "file_path": r.get("file_path", "unknown_source"),
        }
        for r in rows
        if "content" in r
    ]


def _sources(facts):
    return [
        [cid for cid in f["source_id"].split(source.GRAPH_FIELD_SEP) if cid]
        for f in facts
        if f.get("source_id")
    ]


def _pick(groups, scores, count, exclude=None):
    seen = set(exclude or ())
    frequency = Counter()
    choices = []
    for group in groups:
        frequency.update(group)
        fresh = [cid for cid in dict.fromkeys(group) if cid not in seen]
        if fresh or exclude is None:
            choices.append(fresh)
            seen.update(fresh)
    ids = [cid for group in choices for cid in group]
    limit = count * len(choices) // 2
    if limit and ids and scores.keys() >= set(ids):
        return sorted(ids, key=scores.get, reverse=True)[:limit]
    if not choices or count <= 0:
        return []
    # Allocate a decreasing quota, then spend unused slots in rank order.
    selected, reserve = [], []
    budget = 0
    for i, group in enumerate(choices):
        group.sort(key=frequency.get, reverse=True)
        quota = round(count - i / max(1, len(choices) - 1) * (count - 1))
        selected.extend(group[:quota])
        reserve.extend(group[quota:])
        budget += quota
    return selected + reserve[: budget - len(selected)]


def _apply_chunk_floor(rows, paths, scores, floor):
    # Rebuild descriptions and provenance together, including mixed-source keys.
    accepted = []
    for row in rows:
        facts = [
            f
            for f in row.pop("_contributions")
            if scores.get(f["source_id"], 0.0) >= floor
        ]
        if facts:
            row.update(source._merge_facts(facts, paths))
            accepted.append(row)
    rows[:] = accepted


def _cosine(left, right):
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if not denom or not np.isfinite(denom):
        return 0.0
    score = float(np.dot(left, right) / denom)
    return min(1.0, score) if math.isfinite(score) else 0.0


async def _score_sources(rag, entities, relations, vector, graph, floor):
    groups, links = _sources(entities), _sources(relations)
    scores = {}
    by_vector = rag.kg_chunk_pick_method == "VECTOR"
    if by_vector or floor > 0:
        # Score both branches in one pass without materializing all dense vectors.
        ids = dict.fromkeys(cid for group in groups + links for cid in group)
        try:
            for window in batched(ids, 256):
                stored = await rag.chunks_vdb.get_vectors_by_ids(list(window))
                scores.update({key: _cosine(vector, v) for key, v in stored.items()})
        except Exception as exc:
            if floor > 0:
                raise source.SourceGraphBusy(
                    "source_graph_busy: cannot verify chunk scores; retry shortly"
                ) from exc
            # A late failure must not mix two ranking methods across branches.
            scores.clear()
            logger.warning(
                "Vector chunk ranking failed (%s), using weighted selection",
                type(exc).__name__,
            )
    if floor > 0:
        for rows in (entities, relations):
            _apply_chunk_floor(rows, graph._paths, scores, floor)
    measured = get_active_chunk_retrieval_scores()
    if measured is not None:
        for key, score in scores.items():
            if score >= floor:
                measured[key] = max(measured.get(key, score), score)
    return scores if by_vector else {}


async def _related(rag, entities, relations, scores, graph):
    groups, links = _sources(entities), _sources(relations)
    count = rag.related_chunk_number
    nodes = _pick(groups, scores, count)
    edges = _pick(links, scores, count, nodes)
    chunks = {}
    allowed = {doc["id"] for doc in graph.docs}
    for window in batched(nodes + edges, 128):
        records = await rag.text_chunks.get_by_ids(list(window))
        for key, row in zip(window, records, strict=True):
            if row and row.get("full_doc_id") in allowed and "content" in row:
                chunks[key] = {
                    "chunk_id": key,
                    "full_doc_id": row["full_doc_id"],
                    "content": row["content"],
                    "file_path": row.get("file_path", "unknown_source"),
                }
    return [[chunks[key] for key in group if key in chunks] for group in (nodes, edges)]


def _merge(local, external, nodes, edges, param, info):
    if external:
        state = es.current_search_status()
        merged = es._rank_fusion([local, external, nodes, edges])
        state["provenances"] = {r["chunk_id"]: r["provenance_ids"] for r in merged}
        if not param.enable_rerank:
            es._mark_rerank_fallback(state)
        if (
            param.mode in ("local", "global", "hybrid")
            and not info["total_entities_found"]
            and not info["total_relations_found"]
        ):
            state["fallback_mode"] = "es_chunks"
        return merged
    by_id = {}
    for group in zip_longest(local, nodes, edges):
        for chunk in group:
            if chunk:
                by_id.setdefault(chunk["chunk_id"], chunk)
    return list(by_id.values())


async def _headings(rag, chunks):
    records = await rag.text_chunks.get_by_ids([c["chunk_id"] for c in chunks])

    def attach():
        for chunk, record in zip(chunks, records, strict=True):
            if not record:
                continue
            heading_data = record.get("heading")
            parents = (heading_data if isinstance(heading_data, dict) else record).get(
                "parent_headings"
            )
            if not isinstance(parents, list):
                continue
            heading = " → ".join(
                " ".join(text.split())[:80]
                for text in parents
                if isinstance(text, str) and text.strip()
            )
            if heading:
                tokens = rag.tokenizer.encode(heading)
                chunk["content_headings"] = rag.tokenizer.decode(tokens[:256])

    await asyncio.to_thread(attach)


def _fit_prompt(tokenizer, param, query, entities, relations):
    """Fit whole ranked facts after scope and score filtering, before KV reads."""
    naive = param.mode == "naive"
    template = "---Document Chunks---\n{text_chunks_str}\n---Reference Document List---\n{reference_list_str}"
    if not naive:
        template = (
            "---Entities---\n{entities_str}\n---Relationships---\n{relations_str}\n"
            + template
        )
    system = TEMPLATES["naive_rag_response" if naive else "rag_response"].replace(
        "---Context---", _UNTRUSTED_CONTEXT_BLOCK + "\n---Context---", 1
    )
    style = {
        "response_type": param.response_type or "Multiple Paragraphs",
        "user_prompt": "\n\n" + param.user_prompt if param.user_prompt else "n/a",
    }
    graph = {"entities_str": "", "relations_str": ""}

    def render(cited, references):
        context = template.format(
            **graph,
            text_chunks_str=render_chunks(cited),
            reference_list_str="\n".join(
                f"[{r['reference_id']}] {r['file_path']}" for r in references
            ),
        )
        prompt = system.format(**style, context_data=context, content_data=context)
        return context, prompt

    def size(text):
        return len(tokenizer.encode(text))

    limit = (
        param.max_total_tokens
        - size(query)
        - sum(size(turn["content"]) for turn in param.conversation_history)
    )
    available = limit - size(render([], [])[1])
    if available < 0:
        raise QueryBudgetExceeded()
    for rows, key, context, cap in (
        (entities, "entities_str", entity_context, param.max_entity_tokens),
        (relations, "relations_str", relation_context, param.max_relation_tokens),
    ):
        if rows:
            lines = [json.dumps(context(row), ensure_ascii=False) for row in rows]
            kept = fit_prefix(lines, tokenizer.encode, min(cap, available))
            del rows[len(kept) :]
            graph[key] = "\n".join(kept)
            available -= size(graph[key])

    def checked_render(cited, references):
        context, prompt = render(cited, references)
        if size(prompt) > limit:
            raise QueryBudgetExceeded()
        return context if param.only_need_context else prompt

    # As in the host, reserve 200 for references. Check the actual final rendering too.
    return max(0, available - 200), checked_render


def valid_rerank_scores(results, size):
    """Keep good rows even when a provider returns a partially malformed list."""
    for item in results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        score = item.get("relevance_score")
        if type(index) is not int or not 0 <= index < size or isinstance(score, bool):
            continue
        try:
            score = float(score)
        except (ValueError, TypeError, OverflowError):
            continue
        if math.isfinite(score):
            yield index, score


async def _rerank(rag, query, chunks, limit):
    if rag.rerank_model_func:
        try:
            ranked = await rag.rerank_model_func(
                query=query,
                documents=[c["content"] for c in chunks],
                top_n=limit or len(chunks),
            )
            valid = []
            seen = set()
            for index, score in valid_rerank_scores(ranked, len(chunks)):
                if index not in seen:
                    seen.add(index)
                    valid.append((index, score))
            if valid:
                return [
                    chunks[index]
                    for index, score in valid
                    if not rag.min_rerank_score or score >= rag.min_rerank_score
                ]
        except Exception as exc:
            logger.warning(
                "Reranking unavailable (%s), using retrieval order", type(exc).__name__
            )
    state = es.current_search_status()
    if state and state["mode"] != "off":
        es._mark_rerank_fallback(state)
    return chunks


async def _assemble(
    rag, query, param, entities, relations, chunks, info, keywords, answer, fit
):
    if not (entities or relations or chunks):
        return None
    naive = param.mode == "naive"
    budget, render = fit
    if rag.enable_content_headings and chunks:
        await _headings(rag, chunks)
    config = {
        "tokenizer": rag.tokenizer,
        "role_llm_funcs": rag.role_llm_funcs,
    }
    if chunks and param.enable_rerank:
        chunks = await _rerank(rag, query, chunks, param.chunk_top_k)
    if param.chunk_top_k and param.chunk_top_k > 0:
        chunks = chunks[: param.chunk_top_k]
    references, cited = await asyncio.to_thread(
        fit_chunks, rag.tokenizer, chunks, budget
    )
    if not (entities or relations or cited):
        return None
    result = {
        "status": "success",
        "message": "Query processed successfully",
        "data": response_data(entities, relations, cited, references),
        "metadata": {"query_mode": param.mode},
    }
    measured = get_active_chunk_retrieval_scores() or {}
    for row in result["data"]["chunks"]:
        if row["chunk_id"] in measured:
            row["score"] = measured[row["chunk_id"]]
    if naive:
        info["total_chunks_found"] = len(chunks)
    else:
        info.update(
            entities_after_truncation=len(entities),
            relations_after_truncation=len(relations),
            merged_chunks_count=len(chunks),
        )
    info["final_chunks_count"] = len(cited)
    meta = result["metadata"]
    meta["processing_info"] = info
    meta["keywords"] = {"low_level": keywords[0], "high_level": keywords[1]}
    state = es.current_search_status()
    if state and state.get("fallback_mode"):
        meta.update(fallback_mode=state["fallback_mode"], requested_mode=param.mode)
    if not answer:
        return result, None
    if not param.only_need_context and compression.compression_enabled():
        projected = await compression._compress_selected(cited, config)
        cited = [
            {**c, "content": c.get(compression._PROMPT_CONTENT, c["content"])}
            for c in projected
        ]
    return result, await asyncio.to_thread(render, cited, references)


class FlambeauQueryEngine:
    """One scoped projection and one grounding for data, context or answer."""

    def __init__(self, rag, *, fallback_to_mix=False):
        self.rag = rag
        self.fallback_to_mix = fallback_to_mix
        self._mix_inputs = None

    async def aquery_data(self, query, param):
        return await self._query(query.strip(), param, answer=False)

    async def aquery_llm(self, query, param):
        return await self._query(query.strip(), param, answer=True)

    async def aquery(self, query, param):
        """Return only the content of a non-streaming response."""
        result = await self.aquery_llm(query, param)
        return result["llm_response"]["content"]

    async def _query(self, query, param, *, answer):
        if not get_active_storage_folder():
            raise PermissionError("Flambeau native retrieval requires a bound folder")
        if param.only_need_prompt or param.mode not in {
            "naive",
            "local",
            "global",
            "hybrid",
            "mix",
        }:
            raise ValueError("Unsupported native query parameters")
        rag = self.rag
        if param.mode == "naive":
            state = es.current_search_status()
            vector = None
            if state and state["mode"] != "off":
                vector = (await _vectors(rag, query, param.mode, "", ""))[query]
            external = await es._es_candidates(query, rag.chunks_vdb, param, vector)
            local = await _vector_chunks(rag, query, param, vector)
            chunks = _merge(local, external, [], [], param, {})
            fit = await asyncio.to_thread(
                _fit_prompt, rag.tokenizer, param, query, [], []
            )
            built = await _assemble(
                rag, query, param, [], [], chunks, {}, ([], []), answer, fit
            )
            return await self._respond(query, param, built, answer)

        async with source.scoped_query_projection(
            rag.chunks_vdb,
            rag.chunks_vdb,
            rag.text_chunks,
            rag.llm_response_cache,
        ) as projection:
            built = await self._graph(query, param, projection, answer)
            if built and answer and not param.only_need_context:
                await source._validate_projection_revision(projection[0])
            return await self._respond(query, param, built, answer)

    async def _respond(self, query, param, built, answer):
        if built is None:
            result = {
                "status": "failure",
                "message": "Query returned no results",
                "data": {},
                "metadata": {"failure_reason": "no_results", "mode": param.mode},
            }
            response = "No relevant evidence was found. [no-context]"
        else:
            result, response = built
            if answer and not param.only_need_context:
                response = await self.rag.role_llm_funcs["query"](
                    query,
                    system_prompt=response,
                    history_messages=param.conversation_history,
                    enable_cot=True,
                    stream=param.stream,
                    _priority=5,
                )
        if answer:
            streaming = not isinstance(response, str)
            result["llm_response"] = {
                "content": None if streaming else response,
                "response_iterator": response if streaming else None,
                "is_streaming": streaming,
            }
        return result

    async def _graph(self, query, param, projection, answer):
        rag = self.rag
        # A filtered retry reuses only query inputs, never retrieved evidence.
        if param.mode == "mix" and self._mix_inputs and self._mix_inputs[0] == query:
            _, low, high, vectors = self._mix_inputs
        else:
            low, high = await _keywords(query, param, rag)
            if not low and not high:
                return None
            mode = "mix" if self.fallback_to_mix else param.mode
            vectors = await _vectors(rag, query, mode, ", ".join(low), ", ".join(high))
            if self.fallback_to_mix:
                self._mix_inputs = query, low, high, vectors
        ll, hl = ", ".join(low), ", ".join(high)
        vector = vectors[query]
        filters = get_active_retrieval_filters()
        floor = filters.min_score if filters else 0.0
        projection[0].keep_contributions = floor > 0
        facts = asyncio.create_task(
            search_facts(
                *projection,
                param,
                ll,
                hl,
                vectors.get(ll),
                vectors.get(hl),
            )
        )
        try:
            external = await es._es_candidates(query, rag.chunks_vdb, param, vector)
            local = await _vector_chunks(rag, query, param, vector)
            entities, relations, info = await facts
        finally:
            if not facts.done():
                facts.cancel()
            await asyncio.gather(facts, return_exceptions=True)
        scores = await _score_sources(
            rag, entities, relations, vector, projection[0], floor
        )
        fit = await asyncio.to_thread(
            _fit_prompt, rag.tokenizer, param, query, entities, relations
        )
        nodes, edges = await _related(rag, entities, relations, scores, projection[0])
        chunks = _merge(local, external, nodes, edges, param, info)
        return await _assemble(
            rag,
            query,
            param,
            entities,
            relations,
            chunks,
            info,
            (low, high),
            answer,
            fit,
        )
