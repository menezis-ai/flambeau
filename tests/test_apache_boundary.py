# SPDX-License-Identifier: Apache-2.0
"""Blocking IP & Apache-2.0 cleanliness firewall over 100% of git-tracked files."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Encoded to prevent self-matching while enforcing exact case-insensitive checks.
STRICT_FORBIDDEN_TERMS = tuple(
    "".join(parts)
    for parts in (
        ("b", "np"),
        ("pari", "bas"),
        ("echo", "net"),
        ("api", "gee"),
        ("rq", "h"),
        ("cross", "point"),
        ("service", "now"),
        ("my", "access"),
        ("bp", "2i"),
        ("it", "ga"),
        ("sigi", "lum"),
        ("bun", "ker"),
        ("tw", "in"),
        ("ses", "hat"),
    )
)
# Competitor name allowed ONLY in top-level comparative SEO/LLM docs, never in src/ or tests/.
COMPARATIVE_COMPETITOR_TERM = "".join(("light", "rag"))
COMPARATIVE_SEO_DOCS = frozenset({"README.md", "llms.txt"})

FORBIDDEN_TERMS = (*STRICT_FORBIDDEN_TERMS, COMPARATIVE_COMPETITOR_TERM)
FORBIDDEN_TERM_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    + "|".join(re.escape(t) for t in FORBIDDEN_TERMS)
    + r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
# Substring scan for compound identifiers (e.g. my_bnp_var, LightRAGClient).
FORBIDDEN_SUBSTRINGS = FORBIDDEN_TERMS

FRONTEND_SUFFIXES = frozenset({".tsx", ".ts", ".jsx", ".css"})
RESERVED_SEGMENTS = tuple(
    "".join(parts)
    for parts in (
        ("intel", "ligence"),
        ("ds", "ep"),
        ("proce", "dure"),
        ("mi", "p"),
        ("classi", "fication"),
        ("porta", "bility"),
        ("es_", "backend"),
        ("web", "ui"),
    )
)
SPDX_HEADER = "# SPDX-License-Identifier: Apache-2.0"


def _tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return [ROOT / line for line in out.splitlines() if line.strip()]


def test_license_and_notice_present():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0" in lic
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Flambeau" in notice and "Copyright 2026 Menezis AI" in notice


def test_every_src_python_file_has_spdx_header_and_parses():
    py_files = sorted((ROOT / "src" / "flambeau").rglob("*.py"))
    assert py_files, "No Python files found under src/flambeau"
    missing_spdx = []
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        if not text.startswith(SPDX_HEADER):
            missing_spdx.append(str(path.relative_to(ROOT)))
        ast.parse(text, filename=str(path))
    assert not missing_spdx, f"Missing SPDX header in: {missing_spdx}"


def test_zero_frontend_or_reserved_modules():
    violations = []
    for path in _tracked_files():
        rel = str(path.relative_to(ROOT))
        low = rel.lower()
        if path.suffix.lower() in FRONTEND_SUFFIXES:
            violations.append(f"frontend file: {rel}")
        for seg in RESERVED_SEGMENTS:
            if seg in low:
                violations.append(f"reserved path ({seg}): {rel}")
    assert not violations, "\n".join(violations)


def test_zero_forbidden_internal_or_client_terms_in_all_tracked_files():
    violations = []
    self_path = Path(__file__).resolve()
    for path in _tracked_files():
        if path.resolve() == self_path:
            continue
        if path.suffix in {".gz", ".png", ".jpg", ".whl"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        low = text.lower()
        rel = str(path.relative_to(ROOT))
        terms = (
            STRICT_FORBIDDEN_TERMS
            if rel in COMPARATIVE_SEO_DOCS
            else FORBIDDEN_SUBSTRINGS
        )
        for term in terms:
            if term in low:
                for lineno, line in enumerate(text.splitlines(), 1):
                    if term in line.lower():
                        violations.append(
                            f"{rel}:{lineno} contains {term!r}: {line.strip()[:100]}"
                        )
                        break
    assert not violations, "IP boundary leak detected:\n" + "\n".join(violations)


def test_llms_txt_present_and_uses_absolute_links():
    llms = (ROOT / "llms.txt").read_text(encoding="utf-8")
    assert "# Flambeau" in llms
    assert "https://flambeau.dev" in llms
    assert "https://github.com/menezis-ai/flambeau" in llms
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # Ensure PyPI-safe rendering: no relative markdown links like ](LICENSE) or ](./...)
    rel_links = re.findall(r"\]\((?!https?://|#|mailto:)[^)]+\)", readme)
    assert not rel_links, f"Relative links found in README.md: {rel_links}"
