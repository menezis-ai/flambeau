# SPDX-License-Identifier: Apache-2.0
"""Verified passage citations including exact signed numeric literals."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .lexical import normalize, tokenize
from .prompt_security import _UNTRUSTED_CONTEXT_BLOCK

ANSWER_PROMPT = (
    """Answer in the language of the question using only the supplied passages.
Give one short claim per line. End every line with the supporting passage
numbers as separate [n] markers, using the exact n values from the data.
Keep identifiers and quantities verbatim. Omit headings and bibliography.
When evidence is insufficient, output only [no-context].
""" + _UNTRUSTED_CONTEXT_BLOCK + "\n---Context---\n"
)

_MARKER = re.compile(r"\[([1-9][0-9]?)\]")
_NUMBER = re.compile(
    r"(?:[+-][ \t]*)?\d+(?:[.,]\d+|[ \t]\d{3}(?!\d))*(?:e[+-]?\d+)?(?:[ \t]*[%‰])?"
)


@dataclass(frozen=True)
class PassageEvidence:
    terms: set[str]
    numbers: set[str]

    @classmethod
    def read(cls, text: str) -> PassageEvidence:
        numbers = {"".join(value.split()) for value in _NUMBER.findall(normalize(text))}
        return cls(set(tokenize(text)), numbers)


def verify_claim_citations(line: str, evidence: dict[int, PassageEvidence]) -> set[int]:
    """Verify attribution, alphanumeric identifiers, and signed numeric literals."""
    claim, _, suffix = line.partition("[")
    suffix = "[" + suffix
    refs = {int(n) for n in _MARKER.findall(suffix)}
    if not refs or not refs <= evidence.keys():
        return set()
    if _MARKER.sub("", suffix).strip() not in ("", ".", "!", "?", "。"):
        return set()
    if "]" in claim or re.search(r"[.!?。]\s+\S", claim):
        return set()
    observed = PassageEvidence.read(claim)
    tokens = observed.terms
    anchors = {t for t in tokens if len(t) >= 3 or any(c.isdigit() for c in t)}
    if any(not anchors.intersection(evidence[n].terms) for n in refs):
        return set()
    if not observed.numbers <= set().union(*(evidence[n].numbers for n in refs)):
        return set()
    supported = set().union(*(evidence[n].terms for n in refs))
    if any(t not in supported and any(c.isdigit() for c in t) for t in tokens):
        return set()
    return refs
