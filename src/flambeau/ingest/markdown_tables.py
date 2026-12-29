# SPDX-License-Identifier: Apache-2.0
"""Whole-row windows for Markdown tables, including MarkItDown worksheets."""

from itertools import chain, pairwise
import re
from typing import NamedTuple

from . import pdf_structure as pdf


class _Line(NamedTuple):
    start: int
    end: int
    columns: int
    rule: bool
    framed: bool


class _Table(NamedTuple):
    start: int
    body: int
    end: int
    width: int


_LINES = re.compile(r"[^\n]*\n|[^\n]+$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_PIPE_OR_ESCAPE = re.compile(r"\\.|[|]")


def _line_shapes(text):
    """Scan once, keeping only one line of lookahead, and skip fenced code."""
    fence = None
    for match in _LINES.finditer(text):
        line = match[0].rstrip("\r\n")
        marker = _FENCE.match(line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not line[marker.end() :].strip():
                fence = None
        if marker or fence or "|" not in line or line.startswith(("    ", "\t")):
            yield None
            continue
        line = line.strip()
        # A backslash escapes the next character, including a second backslash.
        count = 0
        last = -1
        for token in _PIPE_OR_ESCAPE.finditer(line):
            if token[0] == "|":
                count += 1
                last = token.start()
        if not count:
            yield None
            continue
        left = line.startswith("|")
        right = last == len(line) - 1
        columns = count + 1 - left - right
        rule = "-" in line and all(
            re.fullmatch(r":?-+:?", cell.strip())
            for cell in line.removeprefix("|").removesuffix("|").split("|")
        )
        yield _Line(match.start(), match.end(), columns, rule, left and right)


def markdown_tables(text):
    """A header and matching alignment row must precede at least one data row."""
    if "|" not in text or "-" not in text or "\n" not in text:
        return []
    tables = []
    active = None
    for line, following in pairwise(chain(_line_shapes(text), [None])):
        header = (
            line
            and not line.rule
            and line.columns
            and following
            and following.rule
            and following.columns == line.columns
        )
        if active:
            if line and line.end == active.body:  # alignment row
                continue
            # MarkItDown can leave a literal '|' inside a framed Excel cell.
            if (
                not header
                and line
                and not line.rule
                and (
                    line.columns == active.width
                    or (line.framed and line.columns > active.width)
                )
            ):
                active = active._replace(end=line.end)
                continue
            if active.end > active.body:
                tables.append(active)
            active = None
        if header:
            active = _Table(line.start, following.end, following.end, line.columns)
    if active and active.end > active.body:
        tables.append(active)
    return tables


def _append(chunks, text, start, end, tokens, header=None):
    """Only the first window has a contiguous header and body in the document."""
    chunk = {
        "chunk_order_index": len(chunks),
        "content": text[start:end],
        "tokens": tokens,
        "_source_span": {"start": start, "end": end},
    }
    if header:
        chunk["_header_span"] = (header.start, header.body)
        chunk["content"] = text[header.start : header.body] + chunk["content"]
    chunks.append(chunk)


def _append_unprefixed(chunks, tokenizer, text, start, end, cap):
    """Preserve even intra-cell whitespace when a single row needs splitting."""
    tokens = len(tokenizer.encode(text[start:end]))
    if tokens <= cap:
        _append(chunks, text, start, end, tokens)
        return
    while start < end:
        stop = pdf._fitting_end(tokenizer, text, start, end, cap)
        part = text[start:stop]
        if part.strip():
            _append(chunks, text, start, stop, len(tokenizer.encode(part)))
        start = stop


def _append_table(chunks, tokenizer, text, table, cap):
    header = text[table.start : table.body]
    if len(tokenizer.encode(header)) >= cap:
        # The two header lines may still fit individually. An oversized
        # prefix is indexed only once and never consumes every row's budget.
        for line in _LINES.finditer(text, table.start, table.body):
            end = line.start() + len(line[0].rstrip("\r\n"))
            _append_unprefixed(chunks, tokenizer, text, line.start(), end, cap)
        header = ""

    def flush():
        # Keep the first header as original evidence. Any repeated prefix is
        # context only and must not shift the citation onto a different row.
        if header and start == table.body:
            _append(chunks, text, table.start, end, tokens)
        else:
            _append(chunks, text, start, end, tokens, table if header else None)

    start = end = table.body
    for match in _LINES.finditer(text, table.body, table.end):
        stop = match.start() + len(match[0].rstrip("\r\n"))
        # BPE merges across boundaries. Count the exact candidate, including
        # the header, rather than adding token estimates for its parts.
        count = len(tokenizer.encode(header + text[start:stop]))
        if count > cap and end > start:
            flush()
            start = end = match.start()
            count = len(tokenizer.encode(header + text[start:stop]))
        if count <= cap:
            end, tokens = stop, count
        else:
            if header and start == table.body:
                _append_unprefixed(
                    chunks, tokenizer, text, table.start, table.body, cap
                )
            _append_unprefixed(chunks, tokenizer, text, start, stop, cap)
            start = end = match.end()
    if end > start:
        flush()


def chunk_tables(tokenizer, text, tables, cap, overlap):
    """Preserve prose between worksheets. Only headers overlap inside a table."""
    chunks = []
    cursor = 0
    for table in tables:
        pdf._append_section_chunks(
            chunks, tokenizer, text, (cursor, table.start), cap, overlap, None
        )
        _append_table(chunks, tokenizer, text, table, cap)
        cursor = table.end
    pdf._append_section_chunks(
        chunks, tokenizer, text, (cursor, len(text)), cap, overlap, None
    )
    return chunks
