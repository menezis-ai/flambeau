# Security Policy

## Supported Versions

Security fixes are released on the latest `1.x` minor/patch version of `flambeau` (Python) and the latest `0.x` version of `flambeau` (Rust crate).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:
- https://github.com/menezis-ai/flambeau/security/advisories/new

Include reproduction steps, affected version(s), and any relevant Cypher/API payload. We aim to acknowledge reports within 48 hours and publish fixes with clear advisory notes.

## Security Design Invariants

- **Parameterized Cypher only:** `ScopePredicatePlugin.doc_predicates()` validates that every predicate references only declared `$param` bindings and rejects raw string interpolation or unsafe Cypher keywords.
- **No external I/O inside Bolt write transactions:** `VectorBackendPlugin` and `DeletionHookPlugin` guard against remote calls while a Memgraph write transaction is open (`after_commit` hooks only).
- **Buffered citation verification:** `POST /v2/answer` (`stream=true`) buffers output until citation and signed numeric literal validation succeed and verifies document generation freshness before emission.
