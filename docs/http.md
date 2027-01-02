# HTTP and Python guide · 1.2.1

## Run a local service

Complete the [source installation and disposable database setup](../README.md#first-search-without-model-credentials). Keep Memgraph running in A and the virtual environment active in B. For an offline example, stop at `python examples/local.py`. The HTTP example below uses the default models and requires a funded provider key. Use synthetic data. Provider requests can cost money.

In terminal B, start the foreground server from a clean environment with no overrides for service keys or model endpoints. The prompt reads the model key without displaying it in shell history. Keep it out of source control and logs.

```sh
export MEMGRAPH_URI=bolt://127.0.0.1:7687
export FLAMBEAU_WORKSPACE=demo_http
export FLAMBEAU_VECTOR_INDEX_CAPACITY=256
export OPENAI_API_KEY="$(python -c 'from getpass import getpass; print(getpass("Model API key: "))')"
flambeau serve --host 127.0.0.1 --port 8000
```

In terminal C, wait for startup and run the following commands with curl 7.76 or later. Look for `ok`, then `processed` and a passage with the same generation. Stop at any error. The API has no built-in queue for deferred extraction.

```sh
curl --fail-with-body -sS http://127.0.0.1:8000/ready
curl --fail-with-body -sS http://127.0.0.1:8000/v2/documents \
  -H 'Content-Type: application/json' \
  -d '{"document_id":"runbook-42","file_path":"oracle-errors.md","folder":"ops","text":"ORA-01555 is a snapshot error.","allocation":"deferred"}'
curl --fail-with-body -sS http://127.0.0.1:8000/v2/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"ORA-01555","folder":"ops","scope":{"docs":["runbook-42"]}}'
```

For the Python SDK, run this code with the same virtual environment's Python from the checkout. `FlambeauClient` owns clients it creates and leaves injected HTTP clients open. Its default timeout is 60 seconds. Catch `httpx.HTTPStatusError` for non-success responses and `httpx.TransportError` for a connection failure or missing stream terminator. An application timeout does not guarantee rollback.

```python
from flambeau import FlambeauClient

with FlambeauClient("http://127.0.0.1:8000") as client:
    hits = client.retrieve("ORA-01555", folder="ops", docs=["runbook-42"])
    if not hits["passages"]:
        print("No matching passages")
    sources = {s["n"]: s for s in hits["sources"]}
    for passage in hits["passages"]:
        source = sources[passage["n"]]
        print(source["file_path"], source["generation"], passage["text"])
```

Stop the service with Ctrl+C in B, then run `unset OPENAI_API_KEY`. Stop the disposable database in A. To keep indexed data between sessions, use a managed database and a backup policy.

## Choose a trust boundary

| Mode | Who enforces access | What to configure |
| --- | --- | --- |
| Local demo | The operating system and a trusted user | Bind HTTP and Bolt to loopback. Anyone with local access can use unkeyed routes. |
| Shared service | An authenticated gateway or host application | Use TLS, isolate Bolt, set `FLAMBEAU_API_KEY` from a secret store and send `X-API-Key` from the gateway. Set `api_key` on the SDK for the same header. |
| Embedded Python | The caller of `FlambeauRuntime` | Check access before each read, update and deletion. Use `async with` around its lifetime. `create_app(runtime=rt)` leaves initialization and shutdown to you. |

A shared key gates all `/v2` operations together. It provides no per-user rights. Bind identity to an authorized workspace at the gateway, verify folder membership and constrain document selection server-side. Check write permission across all memberships before replacing an ID. Check deletion rights separately. Enforce request byte limits, rate limits, timeouts and concurrency at the gateway before buffering text. Restrict access to the unkeyed probes and schema. The service reads environment variables at startup. Rotate keys by restarting.

| Operation | Data crossing the service boundary |
| --- | --- |
| Write or update | Memgraph stores text chunks, vectors, paths, metadata and IDs. The embedder receives chunk text. With `now` the chat model receives passages for extraction and the embedder receives fact text. |
| Retrieve | The embedder receives the query. The database supplies candidates and evidence. |
| Answer | Same retrieval, then the chat model receives the question and selected passages if any. |
| Delete | No built-in model calls. Database writes and [application hooks](extensions.md) can have external effects. |

Review provider retention and the code of every installed extension. Treat passages as untrusted text, even when a model quotes them.

## Requests and evidence

Use [OpenAPI](openapi-1.2.1.json) and the [illustrative JSON examples](examples-1.2.1.json) for this release. For a released 1.1 service use the [1.1 schema](openapi-1.1.0.json). The running service exposes `/openapi.json`. `GET /health` reports process status and package version. `GET /ready` also checks an initialized runtime, a database read and local embedding settings. It cannot confirm provider credentials, quota, actual response dimensions or chat availability. For a read-only agent, see the [MCP guide](mcp.md).

- `POST /v2/documents` accepts nonblank text, optional JSON metadata, file path, folder, document ID and allocation. The ID must be one URL segment. Omitting it creates a fresh ID. `file_path` labels the input and never causes an HTTP file read. `parked` leaves existing content untouched and stores no pending text. `processed` includes a generation and chunk and fact counts. `deferred` replaces text and removes any previous facts. Use `now` on a new submission to extract facts. It can return zero facts.
- `POST /v2/retrieve` and `POST /v2/answer` accept nonblank queries up to 4,096 characters. Workspace and folder names use ASCII letters, digits and underscores. HTTP folders, document IDs and scope entries are limited to 512 characters. The default folder is `default`. Omitted or empty scope lists select the whole authorized folder. Do not translate an empty permission set into an empty filter.
- `scope.docs` matches any exact ID or path. `scope.tags` requires all supplied tags after lowercasing. Each list has a maximum of 100 entries. Tag matching requires host-provisioned `TAGGED_WITH` relations to folder tag nodes. JSON metadata cannot create those relations. Conditions across fields and plugin predicates intersect.
- Budgets `compact`, `standard` and `extended` cap results at 4, 8 and 16 passages. The default is `standard`. Results may be empty. Join by `n` and use `doc_generations` to track the selected revisions. Detailed storage `stats` remain internal to the runtime.
- `DELETE /v2/documents/{doc_id}?folder=ops` removes one membership. `physically_deleted` is true on final removal. Handle `hooks_status=failed` as committed with outstanding cleanup. Never retry by deleting a possibly reused ID.

### IDs with spaces

Document IDs are exact, including repeated spaces and spaces at either end. Use the same raw string in JSON, in `scope.docs` and in SDK methods. For example, `"Guide 2025"` and `" Guide 2025 "` refer to distinct documents. To update an existing document, send its original ID to `POST /v2/documents` again. Omitting the ID creates a separate document.

For a direct HTTP deletion, percent-encode the UTF-8 bytes of the ID once as a single path segment. For example, `client.delete_document("Guide 2025", folder="ops")` sends `DELETE /v2/documents/Guide%202025?folder=ops`. A plus sign in the path is a literal plus. Avoid decoding the path again in a proxy. The service rejects an ambiguous ID when the raw and decoded paths disagree.

IDs must contain 1–512 characters, including at least one non-whitespace character. The exact values `.` and `..`, forward slashes, control characters and line separators are invalid. The SDK validates the ID before sending a deletion and raises `ValueError` on invalid input.

## Ranking and timing

`fast` combines lexical and dense candidates by reciprocal rank fusion. `auto` starts there and can escalate on identifiers, relationship cues or weak matches. `deep` requests graph evidence even for strong lexical hits. The graph path uses eligible facts and can follow relations for up to two hops by default. Without usable facts or when the graph document limit is exceeded the engine can report `fast`. Check `meta.strategy_used`, `escalated` and `graph` for keys, hops, facts read, passages added and the limit flag.

Within one retrieval, dense search, lexical search, scoped fallback scans and graph expansion share one Bolt read transaction. On Memgraph 3.12.0, replacing a document with different chunk IDs during that read can cause an index error. `POST /v2/retrieve` returns HTTP 503 on a storage failure. Retry the read with a fresh request. Only a successful response can establish that no passages matched.

On a full page, graph evidence can replace up to 1, 2 or 5 passages for compact, standard or extended budgets. The engine keeps the first result and the first passage on the fast page containing each exact normalized query identifier, including dense-only matches. For example, if only the eighth passage mentions `ORA-01555`, graph expansion replaces a lower-priority unprotected passage instead. If every passage is protected, none is replaced. An identifier must contain both a letter and a digit. `A-1` and `A-10` are distinct. A passage outside both candidate lists cannot be recovered by fusion alone.

Fact ranking uses exact scoring up to 15,000 facts. Above that size it tries HNSW and can fall back to exact scoring for incomplete results up to 64,000 facts. A large selective search can return fewer than the requested budget. All three strategies recheck selected documents after the snapshot. Answers recheck before sending context and before emitting a grounded result. The host still needs to enforce access at request time.

`latency_ms.total` measures elapsed engine time including answer generation and checks. It excludes HTTP transport and the client's own processing. `embedding` includes request preparation, `search` includes selection and context assembly and `llm` tracks answer generation. Rounding and validation time can prevent the fields from adding up exactly.

### Explain a selected passage

For a 1.2 service, send this body to `POST /v2/retrieve` or call `client.retrieve("ORA-01555", folder="ops", include_trace=True)`.

```json
{"query":"ORA-01555","folder":"ops","include_trace":true}
```

Match each `trace` entry to `passages` and `sources` by `n`. The list contains only selected, revalidated passages. An empty search returns `trace: []`. By default the engine skips trace construction and omits the field. Omit the request option for a 1.1 server and for all `answer` calls.

| Field | Meaning |
|---|---|
| `dense_rank`, `lexical_rank` | One-based rank in each eligible branch, or `null` if absent. |
| `rrf_rank`, `rrf_score` | Position and score before graph expansion. Add `1 / (10 + rank)` for each matching branch and 1 for each credited identifier. Both fields are `null` for a graph-only hit. |
| `matched_identifiers` | Normalized query identifiers credited by the lexical branch. A protected dense-only passage can have an empty list. |
| `selected_by` | `fast` for initial page members or `graph` for additions. A graph addition may also have a fusion rank below the page cutoff. |

These are ranking signals. The score is not a probability. Graph hop counts describe the whole query. No additional database or model request is made to explain the ranking.

## Responses and errors

A JSON answer returns `grounded`, `insufficient_information` or `citation_validation_failed`. Only use the answer on `grounded`. For each line the checker requires valid passage markers, lexical overlap with every cited passage, and numeric and alphanumeric literals supported by their union. It cannot establish meaning. “Orion controls Atlas” can pass for “Atlas controls Orion”. Keep the cited passages for independent review.

For `stream=true`, parse `application/x-ndjson` one line at a time. The server buffers the model output before sending deltas. Accumulate deltas locally and require a final `done` with status `grounded` before using them. Discard incomplete output. Some generated JSON methods expect a single object for any 200 response. Use `stream=false` with those methods, or use `FlambeauClient.answer(..., stream=True)` or a line reader with the OpenAPI `x-ndjson-event` schema. A conflict can yield HTTP 200 with only this line, without `meta`.

```ndjson
{"type":"done","status":"query_failed","sources":[]}
```

| HTTP status | Next step |
| --- | --- |
| 401 | Verify the configured service key and header. |
| 403 | Review the admission policy. |
| 404 | Verify the ID and folder on removal. |
| 409 | A write is in progress, its lease was lost or evidence changed. Drop stale results, verify permissions and read again before retrying. |
| 422 | Inspect `detail` for invalid inputs or an embedding token limit. |
| 503 | Check `/ready`, provider connectivity, model dimensions and storage. Confirm write outcomes before retrying. |

## Configuration

- `MEMGRAPH_URI` defaults to `bolt://localhost:7687`. `FLAMBEAU_WORKSPACE` overrides `MEMGRAPH_WORKSPACE`. Both default to `default`. See [operations](operations.md) for credentials, migration and recovery.
- `EMBEDDING_MODEL` defaults to `text-embedding-3-small`. If you omit `EMBEDDING_DIM`, Flambeau adopts the existing workspace’s dimension or uses 1536 for a new workspace. An explicit dimension must match the workspace.
- To request shorter vectors from `text-embedding-3-small` or `text-embedding-3-large`, Flambeau sends `dimensions` to the native OpenAI endpoint (`https://api.openai.com/v1`). It omits this parameter for custom endpoints and other models. The provider must return the expected vector length. Flambeau rejects mismatches without padding or truncating vectors.
- `LLM_MODEL` defaults to `gpt-4o-mini`. Configure OpenAI-compatible base URLs with `EMBEDDING_BINDING_HOST` and `LLM_BINDING_HOST`, including the API prefix. Each role's `*_BINDING_API_KEY` takes precedence over `OPENAI_API_KEY`. Use role-specific credentials with separate providers.
- `CHUNK_SIZE` and `CHUNK_OVERLAP_SIZE` default to 1200 and 100 tokens. `MAX_EMBED_TOKENS` defaults to 8192 per input, counted with the configured tokenizer. Text is split to fit. Oversized query or fact input is rejected. `EMBEDDING_BATCH_NUM` defaults to 10 inputs per request, so the upper bound per request is their product. Set both to fit the provider's limits.
- `COSINE_THRESHOLD` defaults to 0.0 for dense search. A positive per-request `RetrievalFilters.min_score` in Python overrides it. A positive threshold also filters lexical and graph passages by cosine. At zero, a lexical or graph candidate can survive even if its cosine is negative. Keep runtimes sharing the process Bolt pools on one event loop. Closing the final initialized runtime releases the pools.
