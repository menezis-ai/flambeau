# SPDX-License-Identifier: Apache-2.0
"""Tokenization, Tantivy queries and a separate streaming BM25 helper.

The runtime sends the compiled text query to Memgraph. Callers of the Python
BM25 helper supply a repeatable stream of eligible chunks. Its second pass
is needed only when matching postings exceed the in-memory budget.
"""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import insort
from collections import Counter
from dataclasses import dataclass

_K1 = 1.2
_B = 0.75
_POSTING_BUDGET = 4096  # (matching chunk, distinct query term) pairs
FETCH_SIZE = 64
_DASHES = re.compile("[‐‑‒–—―−﹘﹣－]")


def _token_pattern(word):
    # Punctuation is part of an identifier only between alphanumeric runs.
    return re.compile(rf"{word}+(?:[./_:@+#-]+{word}+)*")


_TOKEN = _token_pattern(r"[^\W_]")
_ASCII_TOKEN = _token_pattern("[a-z0-9]")
_LIGATURES = str.maketrans(
    {
        "œ": "oe",
        "æ": "ae",
        "ß": "ss",
        "ø": "o",
        "ł": "l",
        "đ": "d",
    }
)
_SAFE_TANTIVY_TERM = re.compile(r"^[0-9a-zA-Z\u00C0-\u024F_-]+$")
_SAFE_TANTIVY_PHRASE = re.compile(r"^[0-9a-zA-Z\u00C0-\u024F._/@+#-]+$")


def normalize(text: str) -> str:
    """Apply the same Unicode and case normalization to queries and chunks."""
    if text.isascii():
        return text.casefold()
    return _DASHES.sub("-", unicodedata.normalize("NFKC", text).casefold())


def fold_token(token: str) -> str:
    """ASCII-fold a normalized token (diacritics + European ligatures)."""
    if token.isascii():
        return token
    expanded = token.translate(_LIGATURES)
    decomposed = unicodedata.normalize("NFKD", expanded)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    """Preserve repetitions, order and reference boundaries (AB‑4821 → ab-4821)."""
    normalized = normalize(text)
    return (_ASCII_TOKEN if normalized.isascii() else _TOKEN).findall(normalized)


def folded_terms(text: str) -> str:
    """Return deduplicated ASCII forms of non-ASCII tokens for text indexing."""
    if not text or text.isascii():
        return ""
    # Use lower() (not casefold()) to detect non-ASCII tokens such as 'ß' that
    # Tantivy's default lowercase tokenizer preserves as non-ASCII while Python's
    # casefold() expands to ASCII ('ss').
    nfkc_lower = _DASHES.sub("-", unicodedata.normalize("NFKC", text).lower())
    folded = {
        fold_token(tok) for tok in _TOKEN.findall(nfkc_lower) if not tok.isascii()
    }
    folded.discard("")
    return " ".join(sorted(folded))


def _is_identifier(token: str) -> bool:
    return any(c.isdigit() for c in token) and any(c.isalpha() for c in token)


def compile_tantivy_query(
    query: str, *, max_terms: int = 24
) -> tuple[str, list[str], set[str]]:
    """Build a field-qualified Tantivy query from validated tokens.

    Memgraph exposes node properties under the data object in Tantivy.
    Punctuation outside the supported identifier syntax is discarded.
    """
    raw_terms = list(dict.fromkeys(tokenize(query)))
    clauses: list[str] = []
    terms: list[str] = []
    identifiers: set[str] = set()
    for tok in raw_terms:
        if len(clauses) >= max_terms:
            break
        # Reject tokens containing Lucene/Tantivy syntax metacharacters unless
        # handled safely: strip unsafe symbols by splitting on non-safe chars.
        if _is_identifier(tok):
            # Split away characters like '/' that would leak raw path syntax
            # (e.g. 'http/500' is not a clean reference code).
            if "/" in tok or ":" in tok:
                continue
            if not _SAFE_TANTIVY_PHRASE.fullmatch(tok):
                continue
            identifiers.add(tok)
            terms.append(tok)
            folded = fold_token(tok)
            if folded != tok:
                clauses.append(
                    f'(data.content:"{tok}" OR data.folded_terms:"{folded}")'
                )
            else:
                clauses.append(f'data.content:"{tok}"')
            continue
        if not _SAFE_TANTIVY_TERM.fullmatch(tok):
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        terms.append(tok)
        folded = fold_token(tok)
        if "-" in tok:
            clauses.append(f'(data.content:"{tok}" OR data.folded_terms:"{folded}")')
        else:
            clauses.append(f"(data.content:{tok} OR data.folded_terms:{folded})")
    return " OR ".join(clauses), terms, identifiers


@dataclass(slots=True)
class Posting:
    node: int
    chunk_id: str
    length: int
    frequencies: dict[str, int]
    bm25: float = 0.0


def _posting(row, terms):
    words = tokenize(row["content"])
    freq = Counter(w for w in words if w in terms)
    return Posting(row["nid"], row["id"], len(words), freq)


def _length_order(hit):
    return hit.length, hit.chunk_id, hit.node


def _retain(groups, hit, top_k):
    """Equal term counts imply shorter chunks always score at least as high.

    The IDF and average length are still unknown. No value either can take
    will put a longer chunk ahead of the best k with identical frequencies.
    Keep the usual stable ID tie-break and count only newly retained pairs.
    """
    group = groups.setdefault(frozenset(hit.frequencies.items()), [])
    insort(group, hit, key=_length_order)
    if len(group) > top_k:
        group.pop()
        return 0
    return len(hit.frequencies)


async def rank(tx, cypher, params, terms: dict[str, None], top_k: int) -> list[Posting]:
    """Read at most two passes. Rank in bounded batches by BM25, then stable ID."""
    frequencies = Counter()
    count = tokens = used = 0
    pending = {}
    result = await tx.run(cypher, **params)
    async for row in result:
        hit = _posting(row, terms)
        count += 1
        tokens += hit.length
        if not hit.frequencies:
            continue
        frequencies.update(hit.frequencies.keys())
        if pending is not None:
            used += _retain(pending, hit, top_k)
            if used > _POSTING_BUDGET:
                pending = None
    await result.consume()
    if not frequencies:
        return []

    avg_length = tokens / count
    weights = {
        term: math.log1p((count - df + 0.5) / (df + 0.5))
        for term, df in frequencies.items()
    }
    winners = []

    def order(hit):
        return (-hit.bm25, hit.chunk_id, hit.node)

    def consider(hit):
        penalty = _K1 * (1.0 - _B + _B * hit.length / avg_length)
        hit.bm25 = math.fsum(
            weights[term] * (1.0 + _K1) * tf / (tf + penalty)
            for term, tf in hit.frequencies.items()
        )
        winners.append(hit)
        if len(winners) >= 2 * top_k:
            winners.sort(key=order)
            del winners[top_k:]

    if pending is None:
        result = await tx.run(cypher, **params)
        async for row in result:
            hit = _posting(row, terms)
            if hit.frequencies:
                consider(hit)
        await result.consume()
    else:
        for group in pending.values():
            for hit in group:
                consider(hit)
    return sorted(winners, key=order)[:top_k]
