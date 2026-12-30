# Changelog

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
