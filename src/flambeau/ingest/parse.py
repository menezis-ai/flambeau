# SPDX-License-Identifier: Apache-2.0
"""Native UTF-8 / Markdown document parser with DocumentParserPlugin SPI."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..spi import PluginRegistry

NATIVE_TEXT_EXTENSIONS = frozenset(
    {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".rst"}
)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def parse_document(
    source_path: str | Path,
    *,
    mime: str | None = None,
    context: dict[str, Any] | None = None,
    plugins: PluginRegistry | None = None,
) -> tuple[dict[str, Any], str]:
    """Parse a document via registered DocumentParserPlugin or built-in UTF-8 reader."""
    path = Path(source_path)
    ctx = dict(context or {})
    if plugins is not None:
        for parser in plugins.parsers:
            if parser.supports(str(path), mime):
                return await parser.parse(str(path), ctx)
    text = path.read_text(encoding="utf-8")
    record = {
        "content": text,
        "content_hash": content_hash(text),
        "file_path": ctx.get("file_path") or path.name,
        "parse_format": "native_text",
    }
    return record, text
