# SPDX-License-Identifier: Apache-2.0
"""Selective 0-LLM hybrid retrieval cascade (fast 1-snapshot -> deep scoped graph)."""

from __future__ import annotations

import re
from typing import Any

from .lexical import tokenize

_STRICT_RELATIONAL = re.compile(
    r"\b(?:impact\w*|dépend\w*|depend\w*|relations?\w*|liens?|reli[ée]\w*|"
    r"compar(?:e[rz]?|ons|aison\w*|atif\w*|er)|synth[èe]\w*|interaction\w*|"
    r"corr[ée]l\w*|amont|aval|upstream|downstream|propagat\w*|affect\w*)\b",
    re.I,
)
_STOPWORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "de",
        "des",
        "du",
        "un",
        "une",
        "et",
        "ou",
        "en",
        "au",
        "aux",
        "par",
        "pour",
        "sur",
        "dans",
        "avec",
        "sans",
        "est",
        "sont",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "qui",
        "que",
        "quoi",
        "comment",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "how",
        "are",
        "was",
        "were",
        "into",
        "about",
        "entre",
        "between",
    }
)


def extract_identifiers(terms: list[str]) -> set[str]:
    return {
        t for t in terms if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    }


def _single_chunk_covers_query(lexical: list[dict[str, Any]], query: str) -> bool:
    rare = {t for t in tokenize(query) if len(t) >= 4 and t not in _STOPWORDS}
    if len(rare) < 2:
        return False
    for row in lexical[:3]:
        matched = set(row.get("matched_terms") or ())
        if len(rare.intersection(matched)) >= 2:
            return True
    return False


def should_escalate_to_graph(
    query: str,
    ids: set[str],
    dense: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
    *,
    folder_has_graph: bool = True,
) -> bool:
    """Deterministic 0-LLM gate preventing spurious graph hops."""
    if not folder_has_graph:
        return False
    if len(ids) == 1 and any(
        ids.issubset(row.get("matched_terms") or ()) for row in lexical[:3]
    ):
        return False
    if len(ids) >= 2:
        return True
    if _STRICT_RELATIONAL.search(query) and not _single_chunk_covers_query(
        lexical, query
    ):
        return True
    if ids:
        return True
    best_dense = (dense[0].get("similarity") or 0.0) if dense else 0.0
    lexical_strong = bool(lexical and len(lexical[0].get("matched_terms") or ()) >= 2)
    return not lexical_strong and best_dense < 0.30


def fuse_rrf(
    dense: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
    identifiers: set[str],
) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    ranks: dict[str, float] = {}
    for branch in (dense, lexical):
        for rank, row in enumerate(branch, 1):
            key = row["id"]
            rows.setdefault(key, row)
            ranks[key] = ranks.get(key, 0.0) + 1.0 / (10.0 + rank)
    for row in lexical:
        ranks[row["id"]] = ranks.get(row["id"], 0.0) + len(
            identifiers.intersection(row.get("matched_terms") or ())
        )
    return [
        {
            "chunk_id": key,
            "doc_id": rows[key].get("doc_id") or rows[key].get("full_doc_id"),
            "gen": rows[key].get("gen") or rows[key].get("__native_generation"),
            "content": rows[key].get("content") or "",
            "file_path": rows[key].get("file_path") or "unknown_source",
        }
        for key in sorted(rows, key=lambda k: ranks[k], reverse=True)
    ]


def augment_with_graph(
    fast_chunks: list[dict[str, Any]],
    graph_chunks: list[dict[str, Any]],
    *,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Keep the RRF winner and reserve up to a third of a full page for new evidence."""
    seen: set[str] = set()

    def novel(rows):
        for row in rows:
            if row["chunk_id"] not in seen:
                seen.add(row["chunk_id"])
                yield row

    fast = list(novel(fast_chunks[:top_k]))
    graph = list(novel(graph_chunks))
    if top_k is None:
        return fast + graph
    available = max(top_k - len(fast), max(1, top_k // 3) if top_k > 1 else 0)
    graph = graph[:available]
    return fast[: top_k - len(graph)] + graph
