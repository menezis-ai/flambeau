# SPDX-License-Identifier: Apache-2.0
"""Chunk-local extraction. Only the fenced caller writes evidence or cache rows."""

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .prompts import TEMPLATES, enabled as gemma_enabled
from ..config import get_metadata_key as _get_metadata_key
from ..identity import sanitize_text_for_encoding
from .chunking import heading_metadata

_DELIMITER = "<|#|>"
_COMPLETE = "<|COMPLETE|>"
_ROW = re.compile(r"(?im)^(?:entity|relation(?:ship)?)<\|#\|>")
_EXAMPLE = (
    "entity<|#|>Name<|#|>Type<|#|>Description\n"
    "relation<|#|>Source<|#|>Target<|#|>Keywords<|#|>Description"
)
_JSON_EXAMPLE = (
    '{"entities":[{"name":"Name","type":"Type","description":"Description"}],'
    '"relationships":[{"source":"Source","target":"Target","keywords":"Keywords",'
    '"description":"Description"}]}'
)


def extraction_config(settings, use_json):
    """Resolve operator guidance and examples once, before accepting uploads."""
    guidance = "entity_types_guidance"
    config = {guidance: settings.entity_types_guidance}
    filename = os.getenv("ENTITY_TYPE_PROMPT_FILE", "").strip()
    if not filename:
        return config

    import yaml

    directory = (
        Path(os.getenv("PROMPT_DIR") or "./prompts").expanduser() / "entity_type"
    ).resolve()
    path = directory / filename
    if (
        path.name != filename
        or "\\" in filename
        or path.suffix.lower() not in {".yml", ".yaml"}
        or path.resolve().parent != directory
    ):
        raise ValueError("Invalid ENTITY_TYPE_PROMPT_FILE")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ENTITY_TYPE_PROMPT_FILE requires a YAML mapping")
    if data.get(guidance) is not None:
        if not isinstance(data[guidance], str) or not data[guidance].strip():
            raise ValueError("entity_types_guidance must be a non-empty string")
        if guidance not in settings.model_fields_set:
            config[guidance] = data[guidance].rstrip()
    key = (
        "entity_extraction_json_examples" if use_json else "entity_extraction_examples"
    )
    examples = data.get(key)
    if (
        not isinstance(examples, list)
        or not examples
        or not all(isinstance(ex, str) and ex.strip() for ex in examples)
    ):
        raise ValueError(f"{key} must be a non-empty list of strings")
    config[key] = examples
    return config


def _records(raw):
    text = raw.strip().removeprefix("```json").removesuffix("```").strip()
    if text.startswith("{"):
        data = json.loads(text)
        for obj in data.get("entities", []):
            if isinstance(obj, dict):
                yield "entity", obj.get("name"), obj.get("type"), obj.get("description")
        for obj in data.get("relationships", []):
            if isinstance(obj, dict):
                keywords = obj.get("keywords")
                if isinstance(keywords, list):
                    keywords = ", ".join(str(k) for k in keywords)
                yield (
                    "relation",
                    obj.get("source"),
                    obj.get("target"),
                    keywords,
                    obj.get("description"),
                )
        return
    text = text.partition(_COMPLETE)[0]
    starts = [match.start() for match in _ROW.finditer(text)]
    starts.append(len(text))
    for start, end in zip(starts, starts[1:]):
        yield text[start:end].strip().split(_DELIMITER)


def parse_extraction(
    raw, chunk_id, timestamp, file_path, *, max_records=None, max_entities=None
):
    """Preserve directed endpoints even when only a relation was returned."""
    nodes, edges = {}, {}
    total = entities = 0
    for row in _records(raw):
        if max_records is not None and total >= max_records:
            break
        if len(row) not in (4, 5) or not all(isinstance(s, str) for s in row):
            continue
        kind, first, second, *rest = [
            sanitize_text_for_encoding(s).strip('"').strip() for s in row
        ]
        if not first or not second or not rest[-1] or "<SEP>" in first:
            continue
        fact = dict(
            source_id=chunk_id,
            timestamp=timestamp,
            file_path=file_path,
            description=rest[-1],
        )
        if len(row) == 4 and kind.lower() == "entity":
            if max_entities is not None and entities >= max_entities:
                continue
            category = next(
                (t.replace(" ", "").lower() for t in second.split(",") if t.strip()), ""
            )
            if not category or any(c in category for c in "'()<>|/\\"):
                continue
            nodes.setdefault(first, []).append(
                dict(fact, entity_name=first, entity_type=category)
            )
            entities += 1
        elif len(row) == 5 and first != second and "<SEP>" not in second:
            # Some models prefix the five-field relation row with "entity".
            edges.setdefault((first, second), []).append(
                dict(
                    fact,
                    src_id=first,
                    tgt_id=second,
                    keywords=rest[0].replace("，", ","),
                    weight=1.0,
                )
            )
        else:
            continue
        total += 1
    return nodes, edges


def _prompts(rag):
    config = rag.addon_params
    profile = getattr(rag, "_entity_extraction_prompt_profile", {}) or {}
    mode = "_json" if rag.entity_extraction_use_json else ""
    examples = profile.get(f"entity_extraction{mode}_examples") or config.get(
        f"entity_extraction{mode}_examples"
    )
    options = dict(
        language=config.get("language", "English"),
        entity_types_guidance=config.get("entity_types_guidance")
        or profile.get("entity_types_guidance")
        or ", ".join(config.get("entity_types", ())),
        tuple_delimiter=_DELIMITER,
        completion_delimiter=_COMPLETE,
        max_total_records=rag.entity_extract_max_records,
        max_entity_records=rag.entity_extract_max_entities,
    )
    sample = "\n".join(examples) if examples else (_JSON_EXAMPLE if mode else _EXAMPLE)
    if not mode:
        sample = sample.format(**options)
    system = TEMPLATES[f"entity_extraction{mode}_system_prompt"].format(
        **options, examples=sample
    )
    followup = TEMPLATES[f"entity_continue_extraction{mode}_user_prompt"].format(
        **options
    )
    if not gemma_enabled():
        system = (
            "Knowledge Graph Specialist\nPreserve the exact source to target direction "
            "for each directed relationship. Never infer a reverse link.\n" + system
        )
    return system, followup, options["language"]


def _prompt(rag, chunk, language):
    title = (chunk.get(_get_metadata_key("section_key")) or {}).get("title")
    if not title and (data := heading_metadata(chunk)):
        path = [*data["parent_headings"], data["heading"]]
        title = " → ".join(" ".join(part.split())[:80] for part in path if part.strip())
    heading = ""
    if title:
        title = rag.tokenizer.decode(rag.tokenizer.encode(str(title)[:1024])[:256])
        heading = f"---Section Context---\n{title}\n"
    return TEMPLATES["entity_extraction_user_prompt"].format(
        language=language, heading_context_block=heading, input_text=chunk["content"]
    )


async def extract_batch(rag, chunks, cache, references):
    """Limit in-flight LLM calls and stage cache manifests for one commit."""
    system, followup, language = _prompts(rag)
    budget = int(os.getenv("MAX_EXTRACT_INPUT_TOKENS", "20480"))
    provider = rag.role_llm_funcs["extract"]
    store = rag.llm_response_cache if rag.enable_llm_cache_for_entity_extract else None
    concurrency = max(1, rag.llm_model_max_async)

    async def one(chunk_id, chunk):
        keys = list(chunk.get("llm_cache_list") or [])

        async def request(prompt, history):
            if store is not None:
                # The chunk's own key prevents aliasing across document owners.
                identity = json.dumps(
                    [chunk_id, rag.llm_model_name, system, prompt, history]
                )
                key = "default:extract:" + hashlib.sha256(identity.encode()).hexdigest()
                if key not in keys:
                    keys.append(key)
                hit = await store.get_by_id(key)
                if (
                    hit
                    and hit.get("chunk_id") == chunk_id
                    and hit.get("cache_type") == "extract"
                    and isinstance(hit.get("return"), str)
                    and isinstance(hit.get("create_time"), int)
                ):
                    return hit["return"], hit["create_time"]
            response = await provider(
                prompt,
                system_prompt=system,
                history_messages=history,
                response_format=(
                    {"type": "json_object"} if rag.entity_extraction_use_json else None
                ),
            )
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Invalid extraction response")
            now = int(time.time())
            if store is not None:
                cache[key] = {
                    "cache_type": "extract",
                    "chunk_id": chunk_id,
                    "return": response,
                    "create_time": now,
                }
            return response, now

        def parse(result):
            raw, timestamp = result
            return parse_extraction(
                raw,
                chunk_id,
                timestamp,
                chunk.get("file_path", "unknown_source"),
                max_records=rag.entity_extract_max_records,
                max_entities=rag.entity_extract_max_entities,
            )

        prompt = _prompt(rag, chunk, language)
        first = await request(prompt, [])
        facts = parse(first)
        if rag.entity_extract_max_gleaning > 0 and (
            budget <= 0
            or sum(
                len(rag.tokenizer.encode(part))
                for part in (system, prompt, first[0], followup)
            )
            <= budget
        ):
            history = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": first[0]},
            ]
            more = parse(await request(followup, history))
            for current, extra in zip(facts, more, strict=True):
                for key, rows in extra.items():
                    if key not in current or len(rows[0]["description"]) > len(
                        current[key][0]["description"]
                    ):
                        current[key] = rows
        if keys != chunk.get("llm_cache_list", []):
            references[chunk_id] = {**chunk, "llm_cache_list": keys}
        return facts

    results = []
    items = list(chunks.items())
    for start in range(0, len(items), concurrency):
        tasks = [
            asyncio.create_task(one(*item))
            for item in items[start : start + concurrency]
        ]
        try:
            results.extend(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return results
