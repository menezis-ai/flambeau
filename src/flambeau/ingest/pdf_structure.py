# SPDX-License-Identifier: Apache-2.0
"""Optional PDF section boundaries over original indexed text (ADR 008).

Flash supplies untrusted heading candidates, never replacement text. Only
unique, whole-line matches in the actual chunker input become boundaries.
The native fixed-token dispatcher and sidecar backfill remain in charge;
custom chunkers and explicit R/V/P strategies are untouched.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from ..config import get_env as _get_env
from ..config import get_metadata_key as _get_metadata_key

logger = logging.getLogger("flambeau.pdf_structure")

OUTLINE_KEY = "flambeau_pdf_outline"
MAX_BYTES = 50 * 1024**2
MAX_PAGES = 400
TIMEOUT_SECONDS = 45
MAX_OUTLINE_BYTES = 1024 * 1024
MAX_CONTENT_CHARS = 10_000_000
OUTLINE_WORKER_PATH: Path | None = None
_parse_slot = threading.Lock()


def enabled() -> bool:
    return _get_env("FLAMBEAU_PDF_STRUCTURE", "off").strip().lower() in {
        "on",
        "1",
        "true",
        "yes",
    }


def extract_outline(source: Path) -> dict | None:
    """Bound parsing independently of the server's memory and native queues."""
    if not enabled() or source.suffix.lower() != ".pdf":
        return None
    try:
        if not 0 < source.stat().st_size <= MAX_BYTES:
            raise ValueError("PDF byte budget exceeded")
        if not _parse_slot.acquire(blocking=False):
            raise ValueError("PDF structure parser busy")
        try:
            # A file-backed stdout avoids unbounded PIPE buffering even if an
            # upstream regression writes diagnostic output. The child normally
            # emits only its bounded outline; no source body is transported.
            with tempfile.TemporaryFile() as output:
                subprocess.run(
                    [
                        sys.executable,
                        str(
                            OUTLINE_WORKER_PATH
                            or Path(__file__).with_name("_pdf_outline_worker.py")
                        ),
                        str(source.resolve()),
                        str(MAX_PAGES),
                    ],
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    timeout=TIMEOUT_SECONDS,
                    check=True,
                )
                output.seek(0)
                payload = output.read(MAX_OUTLINE_BYTES + 1)
            if len(payload) > MAX_OUTLINE_BYTES:
                raise ValueError("PDF outline byte budget exceeded")
            outline = json.loads(payload)
            if not _valid_outline(outline):
                raise ValueError("no usable PDF hierarchy")
            return outline
        finally:
            _parse_slot.release()
    except (OSError, ValueError, subprocess.SubprocessError):
        logger.warning("PDF structure unavailable; retaining native chunking")
        return None


def _valid_outline(outline: Any) -> bool:
    if not isinstance(outline, dict) or outline.get("version") != 1:
        return False
    headings = outline.get("headings")
    if not isinstance(headings, list) or not 0 < len(headings) <= 2048:
        return False
    for heading in headings:
        if not isinstance(heading, dict):
            return False
        title, parents = heading.get("title"), heading.get("parents")
        first, last = heading.get("page_start"), heading.get("page_end")
        if (
            not isinstance(title, str)
            or not title.strip()
            or len(title) > 256
            or not isinstance(parents, list)
            or len(parents) > 16
            or any(
                not isinstance(parent, str) or len(parent) > 256 for parent in parents
            )
            or type(first) is not int
            or type(last) is not int
            or not 1 <= first <= last <= MAX_PAGES
        ):
            return False
    return True


def load_outline(blocks_path: str) -> dict | None:
    """Read only the bounded sidecar header, never a whole document payload."""
    try:
        with Path(blocks_path).open(encoding="utf-8") as stream:
            header = stream.readline(MAX_OUTLINE_BYTES + 1)
        if len(header) > MAX_OUTLINE_BYTES:
            return None
        meta = json.loads(header)
        if meta.get("type") != "meta" or meta.get("document_format") != "pdf":
            return None
        split_opt = meta.get("split_option", {})
        outline = split_opt.get(_get_metadata_key("outline_key")) or split_opt.get(
            OUTLINE_KEY
        )
        if not _valid_outline(outline):
            return None
        return outline
    except (OSError, ValueError, TypeError, AttributeError):
        logger.warning("PDF outline sidecar unavailable; retaining native chunking")
        return None


def _line_key(line: str) -> str:
    # Whitespace normalization is for matching only; offsets always index the
    # untouched input. Do not fold case or punctuation in technical headings.
    return " ".join(re.sub(r"^#{1,6}[ \t]+", "", line.strip()).split())


def _heading_positions(content: str, keys: Counter) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {key: [] for key in keys}
    cursor = 0
    fence: str | None = None
    for line in content.splitlines(keepends=True):
        stripped = line.lstrip()
        marker = re.match(r"(`{3,}|~{3,})", stripped)
        if marker:
            if fence is None:
                fence = marker[1]
            elif marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = None
            cursor += len(line)
            continue
        key = _line_key(line)
        if fence is None and key in positions and len(positions[key]) < 2:
            positions[key].append(cursor)
        cursor += len(line)
    return positions


def section_starts(content: str, outline: dict) -> list[tuple[int, dict]]:
    """Locate unique headings monotonically, refusing ambiguous TOC matches."""
    headings = outline["headings"]
    keys = Counter(_line_key(h["title"]) for h in headings)
    positions = _heading_positions(content, keys)
    starts: list[tuple[int, dict]] = []
    previous = -1
    for heading in headings:
        key = _line_key(heading["title"])
        matches = positions[key]
        if keys[key] != 1 or len(matches) != 1:
            continue
        position = matches[0]
        if position <= previous:
            # An outline whose titles contradict actual reading order cannot
            # safely provide section boundaries, even if each title is unique.
            return []
        starts.append((position, heading))
        previous = position
    return starts


def _fitting_end(tokenizer: Any, content: str, start: int, end: int, cap: int) -> int:
    """Find an exact character slice that fits, including multi-byte Unicode."""
    lower, upper = start, min(end, start + cap * 4)
    while lower < upper:
        candidate = (lower + upper + 1) // 2
        if len(tokenizer.encode(content[start:candidate])) <= cap:
            lower = candidate
        else:
            upper = candidate - 1
    if lower == start:
        raise ValueError("one source character exceeds the embedding token ceiling")
    return lower


def _source_chunk(tokenizer, content, cursor, section_end, cap, order, heading):
    end = _fitting_end(tokenizer, content, cursor, section_end, cap)
    start = cursor
    while start < end and content[start].isspace():
        start += 1
    trimmed_end = end
    while trimmed_end > start and content[trimmed_end - 1].isspace():
        trimmed_end -= 1
    if start == trimmed_end:
        return None, end
    body = content[start:trimmed_end]
    # Trimming can change BPE merges. Recheck the exact stored body.
    if len(tokenizer.encode(body)) > cap:
        end = trimmed_end = _fitting_end(tokenizer, content, start, trimmed_end, cap)
        body = content[start:trimmed_end]
    chunk = {
        "content": body,
        "tokens": len(tokenizer.encode(body)),
        "chunk_order_index": order,
        "_source_span": {"start": start, "end": trimmed_end},
    }
    if heading:
        chunk[_get_metadata_key("section_key")] = dict(heading)
    return chunk, end


def _overlap_cursor(tokenizer, content, cursor, end, overlap):
    if not overlap:
        return end
    # Limit overlap to at most half the previous window so progress is
    # guaranteed even for unusual tokenizers and whitespace-heavy text.
    low = max(cursor + (end - cursor + 1) // 2, end - overlap * 4)
    high = end
    while low < high:
        mid = (low + high) // 2
        if len(tokenizer.encode(content[mid:end])) <= overlap:
            high = mid
        else:
            low = mid + 1
    return low


def _append_section_chunks(chunks, tokenizer, content, bounds, cap, overlap, heading):
    cursor, section_end = bounds
    while cursor < section_end:
        chunk, end = _source_chunk(
            tokenizer, content, cursor, section_end, cap, len(chunks), heading
        )
        if chunk is not None:
            chunks.append(chunk)
        if end >= section_end:
            break
        cursor = _overlap_cursor(tokenizer, content, cursor, end, overlap)


def chunk_sections(tokenizer, content, outline, cap, overlap) -> list[dict] | None:
    """Split exact source slices; overlap stays inside the current section."""
    if not isinstance(cap, int) or cap <= 0 or not 0 <= overlap < cap:
        raise ValueError("invalid structural token budget")
    if len(content) > MAX_CONTENT_CHARS or not _valid_outline(outline):
        return None
    starts = section_starts(content, outline)
    if not starts:
        return None
    if starts[0][0] > 0:
        starts.insert(0, (0, {}))
    chunks = []
    for index, (section_start, heading) in enumerate(starts):
        section_end = starts[index + 1][0] if index + 1 < len(starts) else len(content)
        _append_section_chunks(
            chunks,
            tokenizer,
            content,
            (section_start, section_end),
            cap,
            overlap,
            heading,
        )
    return chunks
