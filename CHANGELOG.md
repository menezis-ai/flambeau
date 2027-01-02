# Changelog

## 1.2.1 — 2027-01-02

- Fixed graph topology reads across legacy, v9 and mixed document sets.
  Migration now computes missing entity and relation norms from stored
  embeddings, preserving explicit zeroes ([#2](https://github.com/menezis-ai/flambeau/issues/2)).
- Both preview and apply now block legacy cleanup when published chunks
  are incomplete or graph metadata cannot account for the migrated facts.
  Run a fresh preview before applying cleanup. See the
  [recovery guide](docs/operations.md#preview-and-apply-legacy-cleanup)
  ([#5](https://github.com/menezis-ai/flambeau/issues/5)).
- Added regression coverage for concurrent publication during hybrid
  retrieval and for HTTP 503 responses on index or Bolt failures
  ([#4](https://github.com/menezis-ai/flambeau/issues/4)).

The HTTP contract and core schema v9 are unchanged. If a v8 migration
stopped on a missing norm, resume the pending migration before cleanup.

## 1.2.0 — 2027-01-02

### Retrieval

- Graph expansion keeps the RRF winner and the highest-ranked passage on
  the initial page containing each exact normalized query identifier. This
  includes dense-only matches. A full page can admit fewer graph passages,
  even zero. The change also applies to the evidence used by `answer`.
- Request `include_trace: true` on `POST /v2/retrieve` or pass
  `include_trace=True` to the Python SDK or runtime. The optional `trace`
  list explains each selected passage's dense, lexical and fusion ranks,
  fusion score, identifier bonus and final selection stage. Join by `n`.
  The default response keeps its previous shape. Omit the option when
  talking to a 1.1 server. The answer endpoint does not accept it.

### Agents

- [`flambeau mcp`](docs/mcp.md) exposes the read-only `retrieve` and
  `answer` tools over stdio. Configure `FLAMBEAU_BASE_URL` and
  `FLAMBEAU_MCP_FOLDER` in the host. A protected service also requires
  `FLAMBEAU_API_KEY`. The standard Python installation includes the MCP
  SDK. If you pin dependencies, check your environment before upgrading.
  MCP 2.4.1 requires Pydantic 2.12 or later on Python 3.12 and 3.13.
  The adapter needs an existing HTTP service and enforces a fixed
  folder. Keep authorization at the gateway.

### Rust lexical primitives

- Fixed Unicode compatibility forms, decomposed accents and full case
  folding. CI compares the Rust crate with Python before building the wheel.
  The separately versioned Rust crate now uses Unicode libraries. Regenerate
  persisted folded terms produced by older Rust versions when upgrading.
  Python indexing and the Memgraph v9 schema are unchanged.

## 1.1.0 — 2026-12-30

Flambeau 1.1.0 adds atomic document publication, scoped retrieval and typed
HTTP responses. The core storage schema remains v9.

### Upgrade first

**Keep the original embedding model and endpoint.** When no dimension is
configured, startup and migration adopt the workspace's stored dimension.
An existing 1,024-dimensional workspace keeps 1,024 without an environment
change. A new workspace defaults to 1,536. An explicit `EMBEDDING_DIM` or
Python `embedding_dim` must match the workspace. Conflicting indexes or an
incompatible provider response cause an error.

The native OpenAI endpoint receives `dimensions` for `text-embedding-3-small`
and `text-embedding-3-large`. Custom endpoints and injected providers must
return the expected vector width directly. To change the model, create a
fresh workspace and re-index from trusted originals.

Back up the database, drain writers and rehearse the upgrade on an isolated
copy. Check all folder memberships before replacing a document. Older versions
could publish unrelated text and facts during concurrent writes or leave stale
facts after a deferred update. Re-ingest affected documents under their stable
IDs. Use `allocation="now"` if graph facts are needed. See the
[operations and recovery guide](docs/operations.md).

### Compatibility and input validation

- **Document IDs.** Existing IDs such as `doc 1` remain valid. Spaces are
  significant, including repeated, leading and trailing spaces. Pass the
  original string to the SDK and in JSON, including `scope.docs`. In a
  DELETE URL, percent-encode it once, for example `/v2/documents/doc%201`.
- **HTTP inputs.** IDs must fit one nonblank URL segment. Forward slashes,
  control characters, line separators, `.` and `..` are rejected. Blank
  text and file paths also fail validation. Folders accept ASCII letters,
  digits and underscores. Check for these invalid inputs before upgrading.
- **Writes and deletion.** The first admitted writer reserves the document.
  Concurrent writes, lost leases, ownership conflicts and stale evidence can
  return 409. Provider failures before publication preserve the previous
  generation. Deferred replacement clears old facts and schedules no background
  extraction. A deletion can succeed with `hooks_status="failed"`. Reconcile
  external cleanup without deleting the same ID again.
- **Results.** Strict response decoders need to accept `generation` on sources,
  `doc_generations` on retrieval, `meta.graph` on query responses and
  `hooks_status` on deletion. Check HTTP status codes rather than parsing
  human-readable error messages. Low-level injected runtimes must supply the
  fields required by the [response models](src/flambeau/contracts.py).
- **Filtering and ranking.** Scope predicates, document IDs or paths and all
  requested tags now constrain every strategy and evidence check. Rankings
  can change. A requested deep search can report `fast` when graph evidence
  is unavailable. The configured cosine threshold changes from 0.2 to 0.0,
  matching the previous effective default of the main retrieval path. A
  positive configured threshold now also filters lexical and graph passages.
  Python `top_k` must be an integer from 1 through 4,096.
- **SDK and credentials.** When `FLAMBEAU_API_KEY` is set, all `/v2` calls
  require the matching `X-API-Key`. An empty key, an invalid header value
  or leading or trailing whitespace prevents startup. Unset the variable
  to disable this check. A shared key leaves user authorization to the
  host. The SDK now forwards an explicit key through an injected client
  and raises `httpx.RemoteProtocolError` on a truncated stream. A model role
  without an injected implementation, configured endpoint or key fails before
  a provider call. Configuration now requires positive embedding dimensions,
  batch sizes and token limits, a chunk overlap from zero up to but excluding
  the chunk size, and a cosine threshold in the inclusive range [0, 1].
- **Extensions.** Register initialized instances. Discovery accepts instances,
  zero-argument classes and synchronous factories through `--discover-plugins`.
  Admission policies must return `allow` or `park`, or raise `AdmissionRejected`.
  Scope callbacks can run multiple times and must bind unique parameters.
  Use stable, unique migration names. Activity sink errors are logged.
  Embedded callers receive `PostCommitError` for incomplete external deletion
  callbacks after a successful database commit.
- **Packaging.** Building from source requires setuptools 77.0.3 or later.
  Package version lookup uses installed distribution metadata. Install the
  package, including for editable development.

### Added and fixed

- Publication replaces passages, facts and generation in one transaction
  after model work. Obsolete evidence is removed. Inline job history is
  bounded to 50 records per document ID.
- Immediate extraction now passes chat history through the standard OpenAI
  messages field. Embedding batches, dimensions, ordering and finite values
  are checked before publication.
- Graph search ranks entity and relation evidence and can add passages to
  a full result page while keeping the first fast result. Answer timing
  includes synthesis and final validation.
- `GET /ready` checks database access and local embedding settings.
  `GET /health` reports process liveness. Neither verifies provider quota.
- The Python SDK adds `ready()`, `delete_document()` and ingestion metadata.
  The service publishes typed responses, errors and NDJSON event schemas.
  In a stream, a conflict can still yield only `done` with `query_failed`
  and HTTP 200. Require the terminal event before using any text.
- The migration journal preserves completed extension steps when a plugin
  is absent. Offline lease recovery requires the stopped owner's exact ID.
- The [local example](examples/local.py), [HTTP walkthrough](docs/http.md),
  [extension guide](docs/extensions.md) and [agent reference](llms.txt)
  describe the supported paths and error handling.

A `grounded` answer passes citation, lexical and literal checks. Negation
or a reversed relationship can pass these checks. Review the cited passages
before relying on the meaning of an answer.
