# SPDX-License-Identifier: Apache-2.0
"""Unicode-offset block boundary intersection for structured document chunks."""

from __future__ import annotations

from typing import Any


def derive_block_boundaries(
    content: str,
    source_span: tuple[int, int],
    ref_ids: list[str],
    block_spans: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    source_start, source_end = source_span
    if not (0 <= source_start < source_end):
        return []
    boundaries: list[dict[str, Any]] = []
    for block_id in dict.fromkeys(ref_ids):
        span = block_spans.get(block_id)
        if span is None:
            continue
        block_start, block_end = span
        overlap_start = max(source_start, block_start)
        overlap_end = min(source_end, block_end)
        if overlap_start >= overlap_end:
            continue
        local_start = overlap_start - source_start
        local_end = overlap_end - source_start
        if not (0 <= local_start < local_end <= len(content)):
            continue
        boundaries.append(
            {"block_id": block_id, "start": local_start, "end": local_end}
        )
    return boundaries
