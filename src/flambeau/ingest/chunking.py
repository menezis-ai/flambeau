# SPDX-License-Identifier: Apache-2.0
"""Reproduce the portable F/R/V/P plan and ADR 008 offsets from a parse checkpoint."""

import asyncio
from bisect import bisect_right
from copy import deepcopy
import inspect
import json
import os
import re

import numpy as np

from . import pdf_structure as pdf
from ..config import get_metadata_key as _get_metadata_key
from ..identity import compute_mdhash_id
from .markdown_tables import chunk_tables, markdown_tables as _markdown_tables
from ..query.prompt_security import neutralize_chunk_payloads, neutralize_reserved_tags

METHODS = {
    "F": "fixed_token",
    "R": "recursive_character",
    "V": "semantic_vector",
    "P": "paragraph_semantic",
}
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " "]
_SENTENCES = r"(?<=[.?!])\s+|(?<=[。？！])"
_KEYS = dict(
    chunk_overlap_token_size="overlap",
    breakpoint_threshold_type="break",
    breakpoint_threshold_amount="amount",
    buffer_size="buf",
    split_by_character="split_by",
    split_by_character_only="split_only",
    separators="seps",
    drop_references="drop_rf",
)


def _value(key, default=None):
    raw = os.getenv("CHUNK_" + key, "")
    return raw if raw.strip().lower() not in ("", "none") else default


def _paragraph_defaults(params):
    if not params.get("chunk_token_size"):
        params["chunk_token_size"] = int(_value("P_SIZE", 2000))
    flag = _value("P_DROP_REFERENCES")
    if flag is not None:
        params.setdefault("drop_references", flag.lower() in {"1", "true", "on", "yes"})


def chunker_config(size, overlap):
    """Apply deployment defaults before the first admission snapshot."""
    config = {"chunk_token_size": size}
    for code, method in METHODS.items():
        options = {}
        limit = _value(code + "_SIZE")
        if limit is not None:
            options["chunk_token_size"] = int(limit)
        if code != "V":
            options["chunk_overlap_token_size"] = int(
                _value(code + "_OVERLAP_SIZE", overlap)
            )
        config[method] = options
    config["fixed_token"].update(
        split_by_character=_value("F_SPLIT_BY_CHARACTER"),
        split_by_character_only=_value("F_SPLIT_BY_CHARACTER_ONLY", "").lower()
        in {"1", "true", "on", "yes"},
    )
    if _value("R_SEPARATORS"):
        try:
            separators = json.loads(_value("R_SEPARATORS"))
        except ValueError:
            separators = None
        if isinstance(separators, list) and all(isinstance(s, str) for s in separators):
            config["recursive_character"]["separators"] = [
                s for s in separators[:64] if len(s) <= 256
            ]
    _paragraph_defaults(config["paragraph_semantic"])
    amount = _value("V_BREAKPOINT_THRESHOLD_AMOUNT")
    config["semantic_vector"].update(
        breakpoint_threshold_type=_value("V_BREAKPOINT_THRESHOLD_TYPE", "percentile"),
        breakpoint_threshold_amount=float(amount) if amount else None,
        buffer_size=int(_value("V_BUFFER_SIZE", 1)),
        sentence_split_regex=_value("V_SENTENCE_SPLIT_REGEX", _SENTENCES),
    )
    return config


def _selector(options):
    return next((char for char in options or "" if char in METHODS), None)


def chunk_options(addon_params, process_options):
    """Snapshot only the selected strategy. Never persist an executable pattern."""
    config = addon_params.get("chunker") or {}
    strategy = _selector(process_options) or "F"
    method = METHODS[strategy]
    params = deepcopy(dict(config.get(method) or {}))
    if strategy == "P":
        _paragraph_defaults(params)
    if strategy == "V":
        params.pop("sentence_split_regex", None)
    snapshot = {method: params}
    if "chunk_token_size" in config:
        snapshot["chunk_token_size"] = config["chunk_token_size"]
    return snapshot


def heading_metadata(row):
    """Read both historical flat and nested heading metadata."""
    data = row.get("heading")
    data = data if isinstance(data, dict) else row
    title = data.get("heading")
    parents = data.get("parent_headings")
    title = title if isinstance(title, str) else ""
    parents = (
        [h for h in parents if isinstance(h, str)] if isinstance(parents, list) else []
    )
    if not title and not parents:
        return None
    return {"heading": title, "parent_headings": parents, "level": data.get("level", 1)}


def _sidecar(jsonl, text):
    spans, outline = [], None
    cursor = 0
    for line in (jsonl or "").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") == "meta" and row.get("document_format") == "pdf":
            outline = (row.get("split_option") or {}).get(pdf.OUTLINE_KEY)
        if row.get("type") != "content":
            continue
        body = neutralize_reserved_tags(row["content"])
        if not text.startswith(body, cursor):
            raise ValueError("Block checkpoint does not match document text")
        end = cursor + len(body)
        if body.strip():
            spans.append((cursor, end, row["blockid"], heading_metadata(row)))
        cursor = end + 2
    return spans, outline


def _attach_spans(chunks, text, spans):
    from .blocks import derive_block_boundaries

    by_id = {key: (start, end) for start, end, key, _ in spans}
    ends = [end for _, end, _, _ in spans]
    for chunk in chunks:
        span = chunk.get("_source_span")
        if not span or not chunk.get("content"):
            continue
        start, end = span["start"], span["end"]
        header = chunk.get("_header_span")
        prefix = text[slice(*header)] if header else ""
        if prefix + text[start:end] != chunk["content"]:
            raise ValueError("Chunk span does not match source text")
        first = bisect_right(ends, start)
        ids = []
        for i in range(first, len(spans)):
            if spans[i][0] >= end:
                break
            ids.append(spans[i][2])
        if not ids:
            raise ValueError("Chunk has no matching block")
        chunk["sidecar"] = {
            "type": "block",
            "id": ids[0],
            "refs": [{"type": "block", "id": bid} for bid in ids],
        }
        bb_key = _get_metadata_key("block_boundaries_key")
        chunk[bb_key] = derive_block_boundaries(
            text[start:end], (start, end), ids, by_id
        )
        if prefix:
            # The repeated header is context. Only original row offsets are
            # citation evidence in a continuation window (ADR 008).
            for boundary in chunk[bb_key]:
                boundary["start"] += len(prefix)
                boundary["end"] += len(prefix)


def _fixed(tokenizer, text, cap, overlap, params):
    """Use positional token windows, falling back to exact Unicode slices."""
    split = params.get("split_by_character")
    chunks = []
    offset = 0
    for section in text.split(split) if split else [text]:
        tokens = tokenizer.encode(section)
        if split and params.get("split_by_character_only") and len(tokens) > cap:
            raise ValueError("Split exceeds chunk token limit")
        step = cap - overlap if not split or len(tokens) > cap else cap
        cursor = offset
        count = len(chunks)
        for pos in range(0, len(tokens), step):
            window = tokens[pos : pos + cap]
            raw = tokenizer.decode(window)
            body = raw.strip()
            start = cursor + len(raw) - len(raw.lstrip())
            if not text.startswith(raw, cursor) or len(tokenizer.encode(body)) > cap:
                # A UTF-8 character may straddle a token boundary.
                del chunks[count:]
                pdf._append_section_chunks(
                    chunks,
                    tokenizer,
                    text,
                    (offset, offset + len(section)),
                    cap,
                    overlap,
                    None,
                )
                break
            chunks.append(
                dict(
                    content=body,
                    tokens=len(window),
                    chunk_order_index=len(chunks),
                    _source_span={"start": start, "end": start + len(body)},
                )
            )
            if pos + cap >= len(tokens):
                break
            cursor += len(tokenizer.decode(window[:step]))
        offset += len(section) + len(split or "")
    return chunks


def _fixed_document(tokenizer, text, cap, overlap, params):
    if not params.get("split_by_character"):
        tables = _markdown_tables(text)
        if tables:
            return chunk_tables(tokenizer, text, tables, cap, min(overlap, cap - 1))
    return _fixed(tokenizer, text, cap, min(overlap, cap - 1), params)


def _without_references(text, spans):
    """Honor the live heading/tail policy without erasing a whole document."""
    limit = max(int(_value("P_REFERENCES_TAIL_N", 0)), 0)
    names = _value("P_REFERENCES_HEADINGS", "References|Bibliography|参考文献")
    prefixes = [name.strip().casefold() for name in names.split("|") if name.strip()]
    kept = []
    for i, span in enumerate(spans):
        start, end, _, heading = span
        if limit and i < len(spans) - limit:
            kept.append(span)
            continue
        title = heading.get("heading") if isinstance(heading, dict) else heading
        title = title or text[start:end].lstrip().partition("\n")[0]
        title = title.lstrip("# ").casefold()
        if not any(
            title.startswith(prefix)
            and (
                not prefix.isascii()
                or not title[len(prefix) : len(prefix) + 1].isalnum()
            )
            for prefix in prefixes
        ):
            kept.append(span)
    return kept or spans


def _split_sections(tokenizer, text, cap, overlap, spans, params, strategy):
    """Break on the first fitting separator, retaining offsets even for repeats."""
    chunks = []
    separators = params.get("separators") or _SEPARATORS
    if not isinstance(separators, (tuple, list)):
        raise ValueError("Invalid separators")
    separators = [
        s for s in separators[:64] if isinstance(s, str) and 0 < len(s) <= 256
    ]
    if strategy == "P" and not spans:
        spans = [
            (m.start(), m.end(), "", None)
            for m in re.finditer(r".+?(?=\n\n|\Z)", text, re.S)
        ]
    if strategy != "P":
        spans = [(0, len(text), "", None)]
    elif params.get("drop_references"):
        spans = _without_references(text, spans)
    for cursor, stop, _, heading in spans:
        while cursor < stop:
            end = pdf._fitting_end(tokenizer, text, cursor, stop, cap)
            if end < stop:
                for sep in separators:
                    cut = text.rfind(sep, cursor, end)
                    if cut > cursor:
                        end = cut + len(sep)
                        break
            chunk, end = pdf._source_chunk(
                tokenizer, text, cursor, end, cap, len(chunks), None
            )
            if chunk:
                if isinstance(heading, dict):
                    chunk["heading"] = heading
                chunks.append(chunk)
            if end >= stop:
                break
            cursor = pdf._overlap_cursor(tokenizer, text, cursor, end, overlap)
    return chunks


async def _semantic(rag, text, cap, params):
    # Only deployment settings may provide regexes. Snapshots are untrusted.
    configured = (rag.addon_params.get("chunker") or {}).get("semantic_vector") or {}
    pattern = configured.get("sentence_split_regex") or _SENTENCES
    starts = [
        0,
        *(m.end() for m in re.finditer(pattern, text) if 0 < m.end() < len(text)),
        len(text),
    ]
    n = len(starts) - 1
    bounds = [0]
    if n > 1:
        radius = min(max(int(params.get("buffer_size", 1)), 0), n)
        batch_size = max(1, getattr(rag, "embedding_batch_num", 32))
        previous = None
        distances = np.empty(n - 1)
        for start in range(0, n, batch_size):
            texts = []
            for i in range(start, min(start + batch_size, n)):
                lo, hi = starts[max(0, i - radius)], starts[min(n, i + radius + 1)]
                if rag.embedding_token_limit and rag.embedding_token_limit > 0:
                    hi = pdf._fitting_end(
                        rag.tokenizer, text, lo, hi, rag.embedding_token_limit
                    )
                texts.append(text[lo:hi])
            matrix = np.asarray(await rag.embedding_func(texts), dtype=float)
            if (
                matrix.ndim != 2
                or len(matrix) != len(texts)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError("Invalid semantic sentence embeddings")
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            if previous is not None:
                distances[start - 1] = 1 - previous @ matrix[0]
            distances[start : start + len(matrix) - 1] = 1 - np.sum(
                matrix[:-1] * matrix[1:], axis=1
            )
            previous = matrix[-1]
        mode = params.get("breakpoint_threshold_type", "percentile")
        amount = params.get("breakpoint_threshold_amount")
        if mode == "standard_deviation":
            threshold = distances.mean() + (amount or 3) * distances.std()
        elif mode == "interquartile":
            q1, q3 = np.percentile(distances, [25, 75])
            threshold = distances.mean() + (amount or 1.5) * (q3 - q1)
        elif mode in ("percentile", "gradient"):
            if mode == "gradient" and n > 2:
                distances = np.gradient(distances)
            threshold = np.percentile(distances, amount or 95)
        else:
            raise ValueError("Invalid semantic breakpoint type")
        bounds.extend(starts[i + 1] for i, d in enumerate(distances) if d > threshold)
    chunks = []
    for lo, hi in zip(bounds, [*bounds[1:], len(text)]):
        pdf._append_section_chunks(chunks, rag.tokenizer, text, (lo, hi), cap, 0, None)
    return chunks


def _manifest(chunks, doc_id, file_path):
    result = {}
    for chunk in chunks:
        if not chunk.get("content"):
            continue
        order = chunk.get("chunk_order_index")
        explicit = chunk.get("chunk_id")
        if isinstance(explicit, str) and explicit.strip():
            key = (
                explicit
                if explicit.startswith(doc_id + "-")
                else f"{doc_id}-{explicit}"
            )
        elif isinstance(order, int):
            key = f"{doc_id}-chunk-{order:03d}"
        else:
            key = compute_mdhash_id(f"{doc_id}:{chunk['content']}", "chunk-")
        if key in result:
            key = compute_mdhash_id(f"{doc_id}:{order}:{chunk['content']}", "chunk-")
            if key in result:
                raise ValueError("Duplicate chunk id")
        row = dict(chunk, full_doc_id=doc_id, file_path=file_path)
        row.pop("_source_span", None)
        row.pop("_header_span", None)
        row.setdefault("llm_cache_list", [])
        result[key] = row
    if not result:
        raise ValueError("No document chunks to process")
    return neutralize_chunk_payloads(result)


async def build_chunks(rag, doc_id, file_path, full):
    """Build chunks without reopening the receiving pod's original input."""
    fmt = full.get("parse_format") or "raw"
    text = full.get("content") or ""
    if text.startswith("{{LRdoc}}"):
        text = text.removeprefix("{{LRdoc}}")
    # Offsets and embedding limits must describe the exact text stored in KV.
    text = neutralize_reserved_tags(text)
    process = full.get("process_options")
    strategy = _selector(process)
    method = METHODS[strategy or "F"]
    options = full.get("chunk_options") or chunk_options(rag.addon_params, process)
    params = dict(options.get(method) or {})
    params.pop("sentence_split_regex", None)
    size = int(
        params.pop("chunk_token_size", None)
        or options.get("chunk_token_size")
        or rag.chunk_token_size
    )
    overlap = (
        int(params.get("chunk_overlap_token_size", rag.chunk_overlap_token_size))
        if strategy != "V"
        else 0
    )
    if not 0 <= overlap < size:
        raise ValueError("Invalid chunk token budget")
    cap = (
        min(size, rag.embedding_token_limit)
        if rag.embedding_token_limit and rag.embedding_token_limit > 0
        else size
    )
    pieces = [
        f"size={size}",
        *(
            f"{_KEYS.get(k,k)}={v!r}"
            for k, v in params.items()
            if v is not None and v != ""
        ),
    ]
    metadata = dict(
        parse_format=fmt,
        parse_engine=full.get("parse_engine")
        or ("native" if fmt != "raw" else "legacy"),
        chunk_method=method if strategy else "legacy_chunking_func",
        chunk_opts=", ".join(pieces),
    )
    spans, outline = await asyncio.to_thread(
        _sidecar, full.get(_get_metadata_key("blocks_jsonl_key")), text
    )
    custom = (
        not strategy
        and rag.chunking_func
        and getattr(rag.chunking_func, "__name__", "") != "chunking_by_token_size"
    )
    chunks = []
    if custom:
        chunks = await asyncio.to_thread(
            rag.chunking_func,
            rag.tokenizer,
            text,
            params.get("split_by_character"),
            params.get("split_by_character_only", False),
            overlap,
            size,
        )
        if inspect.isawaitable(chunks):
            chunks = await chunks
        if not isinstance(chunks, (list, tuple)):
            raise TypeError("Chunker must return a list or tuple of chunks")
    elif strategy == "V":
        chunks = await _semantic(rag, text, cap, params)
    elif strategy in {"R", "P"}:
        chunks = await asyncio.to_thread(
            _split_sections,
            rag.tokenizer,
            text,
            cap,
            min(overlap, cap - 1),
            spans,
            params,
            strategy,
        )
    else:
        if outline and pdf.enabled() and not params.get("split_by_character"):
            chunks = await asyncio.to_thread(
                pdf.chunk_sections,
                rag.tokenizer,
                text,
                outline,
                cap,
                min(overlap, cap - 1),
            )
        if not chunks:
            chunks = await asyncio.to_thread(
                _fixed_document, rag.tokenizer, text, cap, overlap, params
            )
    if rag.embedding_token_limit and rag.embedding_token_limit > 0:
        final = []
        for chunk in chunks:
            count = len(rag.tokenizer.encode(chunk["content"]))
            if count <= rag.embedding_token_limit:
                final.append(dict(chunk, tokens=count))
                continue
            start = (chunk.get("_source_span") or {}).get("start", 0)
            parts = []
            await asyncio.to_thread(
                pdf._append_section_chunks,
                parts,
                rag.tokenizer,
                chunk["content"],
                (0, len(chunk["content"])),
                rag.embedding_token_limit,
                min(overlap, rag.embedding_token_limit - 1),
                None,
            )
            for part in parts:
                span = part["_source_span"]
                span["start"] += start
                span["end"] += start
                final.append({**chunk, **part})
        if len(final) != len(chunks):
            metadata["hard_fallback_split"] = f"{len(chunks)} -> {len(final)}"
            final = [{**chunk, "chunk_order_index": i} for i, chunk in enumerate(final)]
        chunks = final
    if spans and not custom:
        await asyncio.to_thread(_attach_spans, chunks, text, spans)
    return _manifest(chunks, doc_id, file_path), metadata
