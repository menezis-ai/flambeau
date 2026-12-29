# SPDX-License-Identifier: Apache-2.0
"""Wire identifiers shared by admission, extraction and persisted evidence."""

import hashlib
import html
import re
from datetime import datetime
from uuid import uuid4

_INVALID = re.compile(r"[\ud800-\udfff\ufffe\uffff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    # Preserve the existing storage keys across upgrades.
    data = content.encode("utf-8", errors="replace")
    return prefix + hashlib.md5(data, usedforsecurity=False).hexdigest()


def sanitize_text_for_encoding(text: str, replacement_char: str = "") -> str:
    if not text:
        return text
    return _INVALID.sub(replacement_char, html.unescape(text.strip())).strip()


def generate_track_id(prefix: str = "upload") -> str:
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"


GRAPH_FIELD_SEP = "<SEP>"


def make_relation_chunk_key(src: str, tgt: str) -> str:
    """Legacy chunk lookup only. Directed evidence keeps both endpoints."""
    return GRAPH_FIELD_SEP.join(sorted((src, tgt)))


def normalize_entity_name(input_text: str) -> str:
    return sanitize_text_for_encoding(input_text).strip('"').strip()


def strip_control_characters(text: str, replacement_char: str = "") -> str:
    return _INVALID.sub(replacement_char, text) if text else text
