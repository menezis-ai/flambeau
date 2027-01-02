# Flambeau (Rust Core)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/menezis-ai/flambeau/blob/main/LICENSE)
[![Website](https://img.shields.io/badge/site-flambeau.dev-f97316)](https://flambeau.dev)

Standalone Rust primitives for [**Flambeau**](https://flambeau.dev), a document-owned knowledge graph and hybrid retrieval engine on Memgraph. Rust 1.75 or later is required.

This preview crate normalizes text, preserves identifiers during tokenization and compiles field-qualified Tantivy queries for Memgraph 3.12+. The full runtime and HTTP server ship in Python ([`pip install flambeau`](https://pypi.org/project/flambeau/) or `brew install menezis-ai/tap/flambeau`). Rust releases are versioned separately.

## Usage

```rust
use flambeau::{compile_tantivy_query, folded_terms, tokenize};

assert_eq!(folded_terms("Pure ASCII text"), "");
assert_eq!(folded_terms("Procédure d'évolution réseau œuvre"), "evolution oeuvre procedure reseau");

let tokens = tokenize("See ticket AB‑4821 and ORA-01555.");
assert!(tokens.contains(&"ab-4821".to_string()));
assert!(tokens.contains(&"ora-01555".to_string()));

let compiled = compile_tantivy_query("Procédure AB-4821 (urgent:check)", 24);
assert!(compiled.identifiers.contains("ab-4821"));
assert!(compiled.query.contains("data.content:\"ab-4821\""));
assert!(compiled.query.contains("data.folded_terms:procedure"));
```

## Unicode behavior and parity checks

Queries go through NFKC, full Unicode case folding and dash normalization. For example, `ＡＢ-４８２１` becomes `ab-4821` and `Straße` becomes `strasse`. Indexing uses lowercase before selecting non-ASCII terms, so `Straße` still contributes `strasse` to `folded_terms`. If you persist folded terms computed with an earlier Rust implementation, regenerate them when upgrading. Python indexing is unchanged.

From the repository root, run `python scripts/check_rust_parity.py` with Python 3.12 or 3.13 and Cargo. The CI check compares normalization, tokens, folding, query text, terms and identifier sets against the Python source. It covers composed and decomposed accents, compatibility forms, multilingual text, punctuation, query limits and every code point from U+00C0 through U+024F. Python and the Rust dependencies can use different Unicode table versions. Results for newly assigned characters outside this corpus can differ.

The crate uses pure Rust libraries for [normalization](https://crates.io/crates/unicode-normalization) (MIT or Apache-2.0, plus Unicode-3.0), [case folding](https://crates.io/crates/caseless) (MIT) and [general categories](https://crates.io/crates/unicode-general-category) (Apache-2.0). The differential test driver uses `serde_json` as a development dependency. Using the library requires no Python runtime.

## Links

- Website: <https://flambeau.dev>
- Repository: <https://github.com/menezis-ai/flambeau>
- Python Package (PyPI): <https://pypi.org/project/flambeau/>
- License: Apache-2.0 (Copyright 2026 Menezis AI)
