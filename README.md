# Flambeau

[![CI](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml/badge.svg)](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flambeau.svg)](https://pypi.org/project/flambeau/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Document-Owned Graph & Hybrid Retrieval Engine on Memgraph (Apache-2.0).**

- **Website & Docs:** https://flambeau.dev
- **Repository:** https://github.com/menezis-ai/flambeau

Flambeau stores every chunk and every extracted graph fact under its owning document and publication generation. Deleting a document removes its evidence atomically without global graph merges, survivor rebuilds, or LLM calls.

## Installation

```bash
pip install flambeau
```

Or via the official Homebrew tap (macOS / Linux):

```bash
brew install menezis-ai/tap/flambeau
```

## Core Architecture

- **Unified `:Chunk_{ws}` node:** Single source of truth for chunk text, metadata, dense HNSW vector (`vec_{ws}_unified_chunks`), and native Memgraph Tantivy full-text index (`txt_{ws}_chunks` on `(content, folded_terms)` for compact diacritic recall without duplicating text).
- **Document-owned `:FactEntity_{ws}` and `:FactRelation_{ws}`:** Directed per-source facts stamped via `DocStatus_{ws}.facts_gen`. Exact cosine search below 15,000 eligible facts; adaptive-overfetch HNSW above 15,000 facts with bounded fallback.
- **1-Snapshot `fast` Hybrid Retrieval:** Single-roundtrip `CALL { vector_search.search UNION ALL text_search.search }` scoped by folder, document generation, and tags, with adaptive overfetch for small folders inside large workspaces.
- **Selective 0-LLM `auto` Escalation:** Deterministic cascade that stays on `fast` for exact identifiers and strong lexical hits, escalating to scoped graph hops only for multi-entity or genuinely relational queries without demoting `fast` rank-1 winners.
- **Strict Verified Citations (`/v2/retrieve`, `/v2/answer`):** Revalidates evidence before dispatch and before emission; `stream=true` buffers all lines until every citation (including signed numeric literals) and final revocation check pass.
- **Multi-Pod Fenced Leases:** Monotonic `fence` on `DocumentLock_{ws}` using Memgraph's database clock (`timestamp()`). Every vector-indexed delete executes windowed `REMOVE n:<Label> WITH n DETACH DELETE n`.

## CLI

```bash
flambeau migrate --workspace default
flambeau serve --host 0.0.0.0 --port 8000
flambeau purge-legacy-stores --workspace default --dry-run
```

## Extension SPI (`flambeau.spi`)

Flambeau exposes seven strict `Protocol` interfaces discoverable via `PluginRegistry` or `importlib.metadata.entry_points(group="flambeau.plugins")`:

1. `ScopePredicatePlugin` — parameterized Cypher filter predicates (validated against raw interpolation and DML/DDL keywords).
2. `DocumentParserPlugin` — custom binary/structured document parsers on top of the built-in UTF-8 / Markdown parser.
3. `AdmissionPolicyPlugin` — pre-extraction admission gates.
4. `VectorBackendPlugin` — optional external vector backend (remote I/O strictly enforced outside open Bolt write transactions).
5. `DeletionHookPlugin` — transactional `before_commit_tx` and strictly post-commit `after_commit` hooks.
6. `SchemaPlugin` — additional label identities and migrations registered with the schema runner.
7. `ActivitySinkPlugin` — structured telemetry and audit event sink.

## License

Apache License, Version 2.0 — Copyright 2026 Menezis AI. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
