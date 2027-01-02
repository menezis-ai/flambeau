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
    *,
    include_scores: bool = False,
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
    fused = [
        {
            "chunk_id": key,
            "doc_id": rows[key].get("doc_id") or rows[key].get("full_doc_id"),
            "gen": rows[key].get("gen") or rows[key].get("__native_generation"),
            "content": rows[key].get("content") or "",
            "file_path": rows[key].get("file_path") or "unknown_source",
        }
        for key in sorted(rows, key=lambda k: ranks[k], reverse=True)
    ]
    if include_scores:
        for row in fused:
            row["rrf_score"] = ranks[row["chunk_id"]]
    return fused


def passage_trace(
    selected: list[dict[str, Any]],
    fused: list[dict[str, Any]],
    dense: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
    identifiers: set[str],
    top_k: int,
) -> list[dict[str, Any]]:
    """Explain revalidated evidence only. Graph hits may be below the RRF cut."""
    dense_ranks = {r["id"]: i for i, r in enumerate(dense, 1)}
    lexical_ranks = {r["id"]: i for i, r in enumerate(lexical, 1)}
    rrf_ranks = {r["chunk_id"]: i for i, r in enumerate(fused, 1)}
    trace = []
    for n, row in enumerate(selected, 1):
        key = row["chunk_id"]
        lex = lexical_ranks.get(key)
        rank = rrf_ranks.get(key)
        terms = lexical[lex - 1].get("matched_terms") if lex else None
        trace.append(
            {
                "n": n,
                "dense_rank": dense_ranks.get(key),
                "lexical_rank": lex,
                "rrf_rank": rank,
                "rrf_score": fused[rank - 1]["rrf_score"] if rank else None,
                "matched_identifiers": sorted(identifiers.intersection(terms or ())),
                "selected_by": "fast" if rank and rank <= top_k else "graph",
            }
        )
    return trace


def augment_with_graph(
    fast_chunks: list[dict[str, Any]],
    graph_chunks: list[dict[str, Any]],
    *,
    top_k: int | None = None,
    identifiers: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Reserve graph slots without losing the winner or a query reference."""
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
    keep = top_k - len(graph)
    if not identifiers or keep >= len(fast):
        return fast[:keep] + graph

    # Protect the first occurrence of each reference, including dense-only
    # hits without matched_terms. Exact normalized tokens avoid A-1 vs A-10.
    missing = identifiers.copy()
    protected = {0}
    for i, row in enumerate(fast):
        found = missing.intersection(tokenize(row["content"]))
        if found:
            protected.add(i)
            missing.difference_update(found)
            if not missing:
                break

    # Drop lowest-ranked replaceable rows first. A fully protected page
    # can leave fewer graph slots than the nominal quota.
    drop = set()
    for i in reversed(range(len(fast))):
        if i not in protected:
            drop.add(i)
            if len(fast) - len(drop) == keep:
                break
    retained = [row for i, row in enumerate(fast) if i not in drop]
    return retained + graph[: top_k - len(retained)]
