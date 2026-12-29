# SPDX-License-Identifier: Apache-2.0
"""Shared query parameters for the Flambeau API and retrieval engines."""

from __future__ import annotations

import dataclasses
import os
from typing import Any

from .answer_language import (
    answer_language_instruction,
    compose_user_prompt,
    resolve_answer_language,
)


def answer_language_code(body: Any) -> str | None:
    """Language the answer to ``body`` must use; ``None`` keeps the native rule.

    ``None`` too when no answer is generated (``only_need_context``).
    """
    if body.only_need_context:
        return None
    return resolve_answer_language(
        getattr(body, "answer_language", None),
        body.query,
        body.conversation_history,
    )


def _query_param_kwargs(
    body: Any, *, stream: bool = False, answer: bool = False
) -> dict[str, Any]:
    """``QueryParam`` kwargs for ``body``.

    ``answer=True`` marks a call whose Flambeau result is a generated answer:
    the answer-language rule (issue #665) is then appended to the prompt's
    additional instructions. Structured-data and L3 retrieval calls leave it
    out, so their ``QueryParam`` stays byte-identical to the native one.
    """
    param_kwargs: dict[str, Any] = {
        "mode": body.mode,
        "top_k": body.top_k,
        "only_need_context": body.only_need_context,
        # The external model rejects prompt disclosure. Keep the downstream
        # control pinned off as defense in depth for any internally constructed
        # body that bypassed Pydantic validation.
        "only_need_prompt": False,
        "stream": stream,
    }
    if body.response_type is not None:
        param_kwargs["response_type"] = body.response_type
    if body.chunk_top_k is not None:
        param_kwargs["chunk_top_k"] = body.chunk_top_k
    if body.max_entity_tokens is not None:
        param_kwargs["max_entity_tokens"] = body.max_entity_tokens
    if body.max_relation_tokens is not None:
        param_kwargs["max_relation_tokens"] = body.max_relation_tokens
    if body.max_total_tokens is not None:
        param_kwargs["max_total_tokens"] = body.max_total_tokens
    if body.hl_keywords:
        param_kwargs["hl_keywords"] = body.hl_keywords
    if body.ll_keywords:
        param_kwargs["ll_keywords"] = body.ll_keywords
    if body.conversation_history:
        param_kwargs["conversation_history"] = [
            message.model_dump() for message in body.conversation_history
        ]
    if body.history_turns is not None:
        param_kwargs["history_turns"] = body.history_turns
    if body.enable_rerank is not None:
        param_kwargs["enable_rerank"] = body.enable_rerank
    if body.tag_filter_payload is not None:
        param_kwargs["tag_filter"] = body.tag_filter_payload
    if body.doc_filter is not None:
        param_kwargs["doc_filter"] = body.doc_filter
    if answer:
        user_prompt = compose_user_prompt(
            getattr(body, "user_prompt", None),
            answer_language_instruction(answer_language_code(body)),
        )
        if user_prompt is not None:
            param_kwargs["user_prompt"] = user_prompt
    return param_kwargs


def _query_param_ctor_fields(query_param_cls: Any) -> set[str] | None:
    """Constructor-accepted field names for the installed ``QueryParam``.

    Returns ``None`` when the fields cannot be introspected (non-dataclass),
    in which case callers fall back to passing every kwarg through.
    """
    try:
        return {f.name for f in dataclasses.fields(query_param_cls)}
    except TypeError:
        return None


def _make_query_param(query_param_cls: Any, param_kwargs: dict[str, Any]) -> Any:
    """Build a ``QueryParam`` that is resilient to upstream field churn.

    Flambeau renames/removes ``QueryParam`` fields between minor releases
    (e.g. ``history_turns`` was dropped, and ``tag_filter`` is an engine
    extension never present upstream). Passing such a kwarg straight to the
    constructor raises ``TypeError`` and 500s the whole query endpoint. We
    instead route only constructor-known kwargs through ``__init__`` and apply
    the rest as runtime attributes, so downstream code that understands them
    still sees them and the request never crashes.
    """
    fields = _query_param_ctor_fields(query_param_cls)
    if fields is None:
        return query_param_cls(**param_kwargs)

    ctor_kwargs = {k: v for k, v in param_kwargs.items() if k in fields}
    extra_kwargs = {k: v for k, v in param_kwargs.items() if k not in fields}
    param = query_param_cls(**ctor_kwargs)
    for key, value in extra_kwargs.items():
        setattr(param, key, value)
    return param


__all__ = [
    "answer_language_code",
    "_make_query_param",
    "_query_param_ctor_fields",
    "_query_param_kwargs",
]


@dataclasses.dataclass
class QueryParam:
    """Inputs consumed by the Flambeau retrieval and answer stages."""

    mode: str = "mix"
    only_need_context: bool = False
    only_need_prompt: bool = False
    response_type: str = "Multiple Paragraphs"
    stream: bool = False
    top_k: int = int(os.getenv("TOP_K", 40))
    chunk_top_k: int = int(os.getenv("CHUNK_TOP_K", 20))
    max_entity_tokens: int = int(os.getenv("MAX_ENTITY_TOKENS", 6000))
    max_relation_tokens: int = int(os.getenv("MAX_RELATION_TOKENS", 8000))
    max_total_tokens: int = int(os.getenv("MAX_TOTAL_TOKENS", 30000))
    hl_keywords: list[str] = dataclasses.field(default_factory=list)
    ll_keywords: list[str] = dataclasses.field(default_factory=list)
    conversation_history: list[dict[str, str]] = dataclasses.field(default_factory=list)
    user_prompt: str | None = None
    enable_rerank: bool = os.getenv("RERANK_BY_DEFAULT", "true").lower() == "true"
    include_references: bool = False
