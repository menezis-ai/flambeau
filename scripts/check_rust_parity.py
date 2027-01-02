# SPDX-License-Identifier: Apache-2.0
"""Compare the checkout's lexical primitives with Rust in a single batched run."""

import importlib.util
import io
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_reference():
    # Avoid an installed release or loading the server and its dependencies.
    path = ROOT / "src/flambeau/query/lexical.py"
    spec = importlib.util.spec_from_file_location("lexical", path)
    lexical = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lexical
    spec.loader.exec_module(lexical)
    return lexical


def corpus():
    for text in (
        "",
        " \t\n",
        "Straße",
        "ＡＢ-４８２１",
        "Cafe\u0301",
        "Café",
        "AB‑4821 ORA-01555 v1.2.5 A:B HTTP/500",
        "cœur ŒUVRE Straße STRASSE ẞ Ægir Æsir Łódź Đà Nẵng",
        "東京 ひらがな 서울 서울",
        "ΕΛΛΗΝΙΚΌΣ Ὀδυσσεύς Σςσ ΐ",
        "العَرَبِيَّة العربية ٠١٢ مرحبا",
        "किताब पंजाब ไทย",
        "① ﬂower oﬃce K Ⅳ ﬁn ᵃ ABC²",
        "¡Hola! 🚀 İstanbul I ı İ ✈️",
        "X-1/2 or:a abc/123 x--y __ v1.2.3 K2+C3 B4#D5",
        'quoted "price" $100 (urgency:high) ? + [2] key* ^',
        "a a 0 42 23 alpha Alpha alpha β BETA β",
        " - ".join(f"AB{dash}4821" for dash in "‐‑‒–—―−﹘﹣－"),
    ):
        yield text, 24
    # Cover the full non-ASCII range of the field-qualified query allowlist.
    for code in range(0xC0, 0x250):
        ch = chr(code)
        yield f"{ch}7 {unicodedata.normalize('NFD', ch)}7 A{ch}B", 24
    text = "a / X:3 alpha alpha AB‑4821 ß " + " ".join(f"réf{i}" for i in range(30))
    for limit in (0, 1, 2, 24, 50):
        yield text, limit


def reference(lexical, text, limit):
    query, terms, identifiers = lexical.compile_tantivy_query(text, max_terms=limit)
    tokens = lexical.tokenize(text)
    return {
        "normalize": lexical.normalize(text),
        "tokenize": tokens,
        "fold_token": [lexical.fold_token(t) for t in tokens],
        "folded_terms": lexical.folded_terms(text),
        "query": query,
        "terms": terms,
        "identifiers": sorted(identifiers),
    }


def main():
    lexical = load_reference()
    cases = list(corpus())
    rust = subprocess.run(
        ["cargo", "run", "--quiet", "--example", "lexical_parity"],
        cwd=ROOT / "crates/flambeau",
        input=json.dumps(cases),
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=True,
    )
    failures = 0
    for (text, limit), row in zip(cases, io.StringIO(rust.stdout), strict=True):
        actual = json.loads(row)
        expected = reference(lexical, text, limit)
        if actual != expected:
            failures += 1
            if failures <= 10:
                print(f"{text!r} (max_terms={limit})", file=sys.stderr)
                for key, value in expected.items():
                    if actual[key] != value:
                        print(
                            f"  {key}: Python {value!r} != Rust {actual[key]!r}",
                            file=sys.stderr,
                        )
    if failures:
        raise SystemExit(
            f"Python/Rust lexical parity failed for {failures}/{len(cases)} cases"
        )
    print(f"Python/Rust lexical parity passed for {len(cases)} cases")


if __name__ == "__main__":
    main()
