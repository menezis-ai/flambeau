# Flambeau

[![CI](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml/badge.svg)](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flambeau.svg)](https://pypi.org/project/flambeau/)
[![crates.io](https://img.shields.io/crates/v/flambeau.svg)](https://crates.io/crates/flambeau)
[![Homebrew](https://img.shields.io/badge/Homebrew-menezis--ai%2Ftap-FBB040?logo=homebrew&logoColor=white)](https://github.com/menezis-ai/homebrew-tap)
[![Coverage](https://img.shields.io/badge/coverage-84%25-brightgreen.svg)](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://pypi.org/project/flambeau/)
[![Memgraph](https://img.shields.io/badge/Memgraph-3.12%2B-8C0082.svg)](https://memgraph.com)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/menezis-ai/flambeau/blob/main/LICENSE)
[![Website](https://img.shields.io/badge/docs-flambeau.dev-111827.svg)](https://flambeau.dev)

> **Light up your documents without burning tokens — and stop rebuilding your entire knowledge graph every time one file changes.**
>
> Flambeau is a headless, Apache-2.0 hybrid retrieval and **document-owned knowledge graph** engine for Python and Memgraph. It fuses native Rust **Tantivy BM25**, **HNSW dense vectors**, and **scoped graph projection** in a single Bolt snapshot — with **~15 ms atomic zero-LLM document deletion** and **fenced multi-pod ingestion**.

- **Website & Docs:** https://flambeau.dev
- **LLM / Agent Reference:** [llms.txt](https://github.com/menezis-ai/flambeau/blob/main/llms.txt)
- **PyPI:** https://pypi.org/project/flambeau/
- **Rust Crate (crates.io):** https://crates.io/crates/flambeau
- **Homebrew Tap:** https://github.com/menezis-ai/homebrew-tap

```bash
uvx flambeau --help                        # Zero-install instant CLI
brew install menezis-ai/tap/flambeau       # macOS & Linux (Homebrew)
pipx install flambeau                      # Isolated CLI
pip install flambeau                       # Python SDK & Server
```

---

## 60-Second Quickstart

### 1. Start Memgraph 3.12+ (default flags — native HNSW + Rust Tantivy included)

```bash
docker run -d --name flambeau-memgraph -p 7687:7687 memgraph/memgraph-mage:3.12.0
```

### 2. Run the headless server, ingest a document, and query

```bash
export MEMGRAPH_URI=bolt://127.0.0.1:7687
export OPENAI_API_KEY=sk-...               # Or any OpenAI-compatible endpoint via *_BINDING_HOST
export EMBEDDING_DIM=1536                  # Match your embedding model (e.g. 1024 for BGE/E5, 1536 for OpenAI)

flambeau serve --host 127.0.0.1 --port 8000
```

```bash
# Ingest a Markdown document into folder "ops"
curl -s http://127.0.0.1:8000/v2/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "document_id": "runbook-42",
    "file_path": "oracle-errors.md",
    "folder": "ops",
    "text": "| Code | Action |\n|---|---|\n| ORA-01555 | Increase UNDO_RETENTION to 3600s and check active snapshots. |"
  }'

# Retrieve ranked passages (0 LLM calls — ideal for AI agents & MCP tools)
curl -s http://127.0.0.1:8000/v2/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query": "ORA-01555", "folder": "ops", "strategy": "auto", "budget": "standard"}'
```

### 3. Or use the Python SDK (`FlambeauClient`)

```python
from flambeau import FlambeauClient

with FlambeauClient("http://127.0.0.1:8000") as client:
    client.ingest_text(
        "| Code | Action |\n|---|---|\n| AB-4821 | Rotate TLS cert on ingress-02. |",
        document_id="net-01",
        file_path="tls-codes.md",
        folder="ops",
    )
    hits = client.retrieve("AB-4821", folder="ops", strategy="auto")
    print(hits["meta"]["strategy_used"], hits["meta"]["latency_ms"], hits["passages"][0]["text"])
```

Want zero HTTP hops? Embed `FlambeauRuntime` directly inside your async Python service or MCP server with custom `embed` / `llm` callables (see [llms.txt](https://github.com/menezis-ai/flambeau/blob/main/llms.txt)).

---

## Why Flambeau Exists

Most production RAG systems hit two architectural walls the moment they leave a notebook:

### Wall 1 — The "Global-Merge Soup" (LightRAG, Microsoft GraphRAG)
Traditional GraphRAG pipelines irreversibly merge entities and relations from every document into one global graph. The moment you need folder-level access isolation, document versioning, or compliance deletion, the abstraction collapses:
- Deleting or updating **one** file forces expensive survivor graph rebuilds, LLM re-summarization, and re-embedding of untouched documents.
- Scoped queries leak cross-folder descriptions and degrees because entity payloads were blended at write time.

### Wall 2 — "Tabular Blindness" in Vector-Only RAG (and 30–45s Keyword LLM Calls)
Dense embeddings average semantics across a chunk. Drop a 50-row Excel/Markdown table into a vector-only store and an exact identifier (`AB-4821`, `ORA-01555`, `INV-2026-091`) gets buried in noise. The usual workaround — running an LLM keyword extractor + global graph query on every request — blows latency up to **30–45 seconds** even for a trivial code lookup.

### The Flambeau Answer: `publish` · `select` · `remove`
Flambeau treats the knowledge graph as a **read-time projection over document-owned generations**:
- Every document owns its immutable `:Chunk_{ws}`, `:FactEntity_{ws}`, and `:FactRelation_{ws}` nodes stamped with its active generation on `:DocStatus_{ws}`.
- **Tables stay intact and searchable:** Markdown tables are split cleanly with repeated headers and indexed jointly in Memgraph's native Rust Tantivy BM25 index + HNSW vector index.
- **Deletion is a graph primitive, not an LLM job:** Deleting 22 documents executes in **~20 ms of pure windowed Cypher** (`REMOVE n:<Label> WITH n DETACH DELETE n`) — **0 LLM calls, 0 embedding calls, 0 survivor rebuilds**.

---

## When to Use Flambeau (Honest Comparison)

| Capability | **Flambeau** | Global-Merge GraphRAG (e.g. LightRAG) | Vector-Only RAG | DIY Postgres / pgvector |
|---|---|---|---|---|
| **Single-document delete / update cost** | **~15 ms pure Cypher** (0 LLM, 0 re-embed) | High (survivor rebuilds + LLM/re-embed) | Fast (row delete) | Fast (row delete) |
| **Exact table & code lookup (`AB-4821`, `ORA-01555`)** | **Native Rust Tantivy BM25 + repeated Markdown headers** | Diluted without custom lexical layer | Weak (dense averaging) | `tsvector` + custom table chunker |
| **1-Snapshot Dense + Lexical fusion** | **Single Memgraph Bolt query** (HNSW + Tantivy + `folded_terms`) | Multi-roundtrip / separate stores | Dense only | 2 indexes + manual RRF & scoping |
| **Multi-pod ingestion & crash fencing** | **Built-in monotonic `fence` leases on Memgraph** (no Redis) | External locking required | External locking required | Custom advisory locks / job table |
| **Default per-query LLM keyword calls** | **0** (deterministic cascade escalates only when relational) | 1+ LLM call per query | 0 | 0 |
| **Footprint** | **Headless engine (0 UI, Apache-2.0)** | Bundled app + global graph | Varies | You build & maintain the engine |

**When NOT to use Flambeau:** If you only need pure semantic search over static text with zero folders, zero deletions, and zero graph relations, a plain vector store is simpler. If you specifically want pre-computed global community summaries across an immutable corpus (Microsoft GraphRAG "global sensemaking"), Flambeau intentionally does not run offline community-summary LLM passes.

---

## Architecture & Real Measured Benchmarks

```text
                       Query + Scope (folder / docs / tags)
                                        │
                                        ▼
         ┌──────────────────────────────────────────────────────────────┐
         │  1-SNAPSHOT FAST RETRIEVAL (Single Memgraph Bolt Roundtrip)  │
         │                                                              │
         │  CALL { vector_search.search(:Chunk_{ws}, HNSW)              │
         │         UNION ALL                                            │
         │         text_search.search(txt_{ws}_chunks:                  │
         │           content + folded_terms diacritics) }               │
         │                                                              │
         │  • Adaptive overfetch (workspace_chunks / folder_chunks)     │
         │  • Scoped fallback for small folders (1% selectivity)        │
         │  • Strict active generation check on :DocStatus_{ws}         │
         └──────────────────────────────┬───────────────────────────────┘
                                        │
                                        ▼
         ┌──────────────────────────────────────────────────────────────┐
         │  ZERO-LLM SELECTIVE CASCADE (strategy="auto")                │
         │  • Exact IDs / strong lexical hits ──▶ Return FAST (0 hops)  │
         │  • Multi-entity / relational cues  ──▶ Escalate to DEEP      │
         │    (never demotes verified fast rank-1 winners)              │
         └──────────────────────────────┬───────────────────────────────┘
                                        │ (only when deep / escalated)
                                        ▼
         ┌──────────────────────────────────────────────────────────────┐
         │  SCOPED GRAPH PROJECTION (:FactEntity_{ws} / :FactRelation)  │
         │  • Exact cosine < 15,000 eligible facts                      │
         │  • Adaptive-overfetch HNSW >= 15,000 facts + bounded caps    │
         │  • Hydrates owning :Chunk_{ws} evidence only                 │
         └──────────────────────────────────────────────────────────────┘
```

### Real Measured Numbers (`memgraph/memgraph-mage:3.12.0`, 1024-dim vectors)

Every figure below was measured against a live `memgraph/memgraph-mage:3.12.0` container (default flags, no experimental arguments) on a **10,000-chunk / 20,000-fact corpus @ 1024d**:

| Benchmark | Measured Result | Notes |
|---|---|---|
| **Concurrent `fast` hybrid retrieval (`20 req/s`)** | **`p50 = 14.4 ms` · `p95 = 17.4 ms`** | 1-snapshot HNSW + Tantivy BM25 |
| **Small-folder scoped query (`1%` selectivity in 10k workspace)** | **`p95 = 32.5 ms`** | Adaptive overfetch + scoped fallback |
| **Memory footprint (Unified `:Chunk` vs legacy KV + Vec duplication)** | **`-58%` ContainerRSS** | After `flambeau purge-legacy-stores --apply` |
| **Markdown table identifier recall (codes & references)** | **`240 / 240` Rank-1 (100%)** | Repeated headers + Tantivy `(content, folded_terms)` |
| **Atomic multi-document deletion (22 documents)** | **`~20 ms` (0 LLM / 0 embed)** | Windowed `REMOVE n:<Label> WITH n DETACH DELETE n` |

---

## LLM-Friendly API & SPI Reference

### `POST /v2/retrieve` — Zero-LLM Grounded Retrieval (Built for AI Agents & MCP)

Returns ranked passages and document-generation provenance with **zero LLM synthesis** (`meta.latency_ms.llm == 0.0`):

```json
// Request
{
  "query": "Which service handles ORA-01555 undo retention?",
  "folder": "ops",
  "strategy": "auto",           // "auto" | "fast" | "deep"
  "budget": "standard",         // "compact" (4) | "standard" (8) | "extended" (16)
  "scope": { "docs": [], "tags": [] }
}

// Response
{
  "passages": [{ "n": 1, "text": "| Code | Action |\n|---|---|\n| ORA-01555 | Increase UNDO_RETENTION to 3600s... |" }],
  "sources": [{ "n": 1, "document_id": "runbook-42", "chunk_id": "chunk-...", "file_path": "oracle-errors.md" }],
  "meta": {
    "strategy_requested": "auto",
    "strategy_used": "fast",
    "escalated": false,
    "latency_ms": { "total": 14.8, "embedding": 4.1, "search": 10.7, "llm": 0.0 },
    "context_tokens": 92
  }
}
```

### `POST /v2/answer` — Verified Citations & Strictly Buffered Streaming

Generates a cited answer (`status`: `"grounded"` | `"insufficient_information"` | `"citation_validation_failed"`). Every claim line is checked against retrieved passages (including signed numeric/literal verification), and document generations are revalidated **before dispatch** and **before emission** (`409 Conflict` on revocation). When `"stream": true`, NDJSON deltas (`application/x-ndjson`) are strictly buffered until all lines and the final revocation check succeed — unverified tokens never leak to the client.

### Extension SPI (`flambeau.spi`)

Attach enterprise or domain logic without forking the core via `PluginRegistry` or Python entry points (`group="flambeau.plugins"`):

```python
from flambeau import FlambeauRuntime, PluginRegistry
from flambeau.spi import AdmissionRejected

class TenantScopePlugin:
    def doc_predicates(self, folder: str, scope, params: dict) -> list[str]:
        params["tenant_id"] = getattr(scope, "tenant_id", "public")
        return ["d.tenant_id = $tenant_id"]      # Raw literals & Cypher DML are rejected at runtime

    async def prepare_scope(self, folder: str, scope, runtime) -> None:
        return None

class SizeGuardPolicy:
    async def evaluate(self, doc_id: str, file_path: str, metadata: dict, text: str) -> str:
        if len(text) > 5_000_000:
            raise AdmissionRejected("TOO_LARGE", "Document exceeds 5 MB limit")
        return "allow"

plugins = PluginRegistry()
plugins.register(TenantScopePlugin())
plugins.register(SizeGuardPolicy())
runtime = FlambeauRuntime(plugins=plugins)
```

| SPI Protocol | Purpose | Enforced Security Invariant |
|---|---|---|
| `ScopePredicatePlugin` | Injects Cypher filter clauses into read snapshots | `validate_scope_predicates()` blocks raw string literals, missing `$param`, and Cypher DML/DDL |
| `DocumentParserPlugin` | Custom PDF / Office / binary parsers over built-in UTF-8 & Markdown | — |
| `AdmissionPolicyPlugin` | Pre-extraction gate (`"allow"`, `"park"`, or `AdmissionRejected`) | Runs before remote embedding / LLM calls |
| `VectorBackendPlugin` | Optional external dense vector store | `bolt_write_tx_guard()` forbids remote I/O inside open Bolt write transactions |
| `DeletionHookPlugin` | `before_commit_tx` + post-commit `after_commit` hooks | `after_commit` strictly executes outside open Bolt write transactions |
| `SchemaPlugin` | Additional Memgraph label identities & idempotent migrations | Executed under fenced migration lease |
| `ActivitySinkPlugin` | Structured telemetry & audit event sink | — |

### Key Environment Variables & CLI

| Variable | Default | Purpose |
|---|---|---|
| `MEMGRAPH_URI` | `bolt://localhost:7687` | Memgraph Bolt endpoint (`MEMGRAPH_USERNAME`, `MEMGRAPH_PASSWORD`, `MEMGRAPH_ENCRYPTED`) |
| `FLAMBEAU_WORKSPACE` | `default` | Isolated Memgraph label namespace (`:Chunk_{ws}`, `:DocStatus_{ws}`, `:FactEntity_{ws}`) |
| `FLAMBEAU_DEFAULT_FOLDER` | `default` | Default folder scope when omitted in API calls |
| `FLAMBEAU_VECTOR_INDEX_CAPACITY` | `100000` | Initial Memgraph HNSW index capacity |
| `EMBEDDING_DIM` / `EMBEDDING_MODEL` | `1024` / `text-embedding-3-small` | Dense vector dimension and embedding model (`EMBEDDING_BINDING_HOST`, `EMBEDDING_BINDING_API_KEY`) |
| `LLM_MODEL` | `gpt-4o-mini` | Synthesis/extraction model (`LLM_BINDING_HOST`, `LLM_BINDING_API_KEY`, `OPENAI_API_KEY`) |
| `FLAMBEAU_GRAPH_MAX_HOPS` / `FLAMBEAU_GRAPH_MAX_FACTS_PER_READ` | bounded | Hard latency/memory caps on scoped graph traversal |

```bash
flambeau serve --host 0.0.0.0 --port 8000                              # Start headless FastAPI server
flambeau migrate --workspace default --default-folder default          # Apply idempotent v9 schema migration
flambeau purge-legacy-stores --workspace default --dry-run             # Inspect / reclaim pre-v9 stores offline
```

---

## License

Apache License, Version 2.0 — Copyright 2026 Menezis AI.
See [LICENSE](https://github.com/menezis-ai/flambeau/blob/main/LICENSE) and [NOTICE](https://github.com/menezis-ai/flambeau/blob/main/NOTICE).
