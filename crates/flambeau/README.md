# Flambeau (Rust Core)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/menezis-ai/flambeau/blob/main/LICENSE)
[![Website](https://img.shields.io/badge/site-flambeau.dev-f97316)](https://flambeau.dev)

Zero-dependency Rust primitives for [**Flambeau**](https://flambeau.dev) — the headless, Apache-2.0 **document-owned knowledge graph** and hybrid retrieval engine on Memgraph.

> **Early preview (`0.0.1`):** This crate ships the first native Rust building blocks of Flambeau (Unicode dash normalization, European diacritic/ligature folding for compact `folded_terms`, identifier-preserving tokenization, and injection-proof Tantivy query compilation for Memgraph 3.12+). The full production runtime and HTTP server currently ship in Python ([`pip install flambeau`](https://pypi.org/project/flambeau/) / `brew install menezis-ai/tap/flambeau`), and additional engine internals will migrate into this crate in upcoming `0.x` releases.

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

## Links

- Website: <https://flambeau.dev>
- Repository: <https://github.com/menezis-ai/flambeau>
- Python Package (PyPI): <https://pypi.org/project/flambeau/>
- License: Apache-2.0 (Copyright 2026 Menezis AI)
