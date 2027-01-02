# Contributing to Flambeau

Start with the checked-out revision. The installed release and this branch
can have different contracts. For a first run see the [README](README.md).
For client use see [HTTP and SDK behavior](docs/http.md) and the
[agent task reference](llms.txt). This guide covers engine changes.

## Set up and test without a database

Use Python 3.12 or 3.13 in a fresh virtual environment. Run commands from the
repository root. Repeat the editable install after changing package metadata.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q -m 'not integration'
ruff check src tests scripts examples
black --check src tests scripts examples
python scripts/export_contract.py --check
```

Include the Apache-2.0 SPDX header in new Python files. The boundary tests
also check tracked paths, license notices and content. Keep examples and
fixtures synthetic. Never include credentials or private document data.
Use absolute URLs in the root README so links work on PyPI. Include a test
for each behavior change. Contributions are licensed under the
[Apache License 2.0](LICENSE). Report vulnerabilities privately as described
in [SECURITY.md](SECURITY.md).

## Test the Rust crate

The [Rust crate](crates/flambeau/README.md) provides standalone text and
query primitives. It has its own version and build. Run these checks from
the repository root when changing it.

```sh
cargo fmt --manifest-path crates/flambeau/Cargo.toml --check
cargo test --manifest-path crates/flambeau/Cargo.toml
python scripts/check_rust_parity.py
cargo clippy --manifest-path crates/flambeau/Cargo.toml --all-targets -- -D warnings
cargo doc --manifest-path crates/flambeau/Cargo.toml --no-deps
```

The differential check runs the checkout’s Python and Rust implementations
on the same Unicode and identifier corpus. A mismatch fails CI and blocks
the wheel job. Extend the corpus when changing normalization or tokenization.

## Test with disposable Memgraph

The live tests create indexes and constraints, insert records and delete test
data. Use a dedicated empty instance. This example binds a separate loopback
port and discards the container on exit.

In terminal A run

```sh
docker run --rm -p 127.0.0.1:17687:7687 memgraph/memgraph-mage:3.12.0
```

Wait for Bolt to accept connections. In terminal B run

```sh
. .venv/bin/activate
export MEMGRAPH_URI=bolt://127.0.0.1:17687
export MEMGRAPH_DATABASE=memgraph
python examples/local.py
python -m pytest -q -m integration
python -m pytest -q --cov=flambeau --cov-fail-under=80
```

The [local example](examples/local.py) uses a four-dimensional test embedder
and its own workspace. No external model key is needed. The last command runs
both suites and measures combined coverage. Stop the container with Ctrl+C
in terminal A. For maintenance on existing data, read the
[operations guide](docs/operations.md) before making changes.

## Find the active path

All module paths below start at [src/flambeau](src/flambeau). Follow the
entry point for the behavior you want to change. The Python SDK sends HTTP
requests through `client.py`. An embedded application can call
`FlambeauRuntime` directly.

| Task | Entry point and implementation | First tests under `tests/` |
| --- | --- | --- |
| Read-only MCP tools and stdio | `cli.py` → `mcp.py` → `client.py` | `test_mcp.py` |
| HTTP request, response or NDJSON event | `server.py` → `contracts.py` → `runtime.py`, with client decoding in `client.py` | `test_http_contract.py`, `test_flambeau_unit.py` |
| Ingest, re-ingest or bound model calls | `runtime.py::ingest_text` → `ingest/chunking.py`, `ingest/extraction.py`, `lifecycle/jobs.py::publish_inline`, `storage/unified.py` | `test_publication.py`, `test_ingest_pipeline.py`, `test_flambeau_integration.py` |
| Rank passages, change strategies or restrict visibility | `runtime.py::retrieve` → `storage/filters.py::DocumentScope`, `storage/unified.py`, `query/cascade.py` | `test_passage_selection.py`, `test_lexical_and_cascade.py`, `test_snapshot_consistency.py`, `test_memgraph_integration.py` |
| Validate citations or handle revoked evidence | `runtime.py::answer`, `runtime.py::_revalidate_scope`, then response handling in `server.py` | `test_http_contract.py`, `test_memgraph_integration.py` |
| Remove a membership or delete a document | `runtime.py::delete_documents` → `lifecycle/deletion.py::remove_many` → `spi.py` | `test_flambeau_integration.py`, `test_schema_migrations.py` |
| Add trusted extensions or migrate a workspace | `cli.py`, `spi.py`, `schema/identity.py`, `schema/runner.py` | `test_spi_and_config.py`, `test_schema_migrations.py` |
| Migrate graph facts or verify legacy cleanup | `schema/runner.py`, `storage/unified.py`, `storage/source_graph_index.py`, `schema/purge.py` | `test_facts_regression.py`, `test_purge_safety.py`, `test_schema_migrations.py` |
| Adjust settings, connection pools or write retries | `config.py`, `db/pool.py`, `db/retry.py`, `lifecycle/jobs.py` | `test_db_and_lifecycle.py`, `test_spi_and_config.py` |

For example, the HTTP strategies are `fast`, `deep` and `auto`. The runtime
selects a path and `query/cascade.py::should_escalate_to_graph` controls the
automatic decision. The separate five-mode engine in `query/native.py` and
the optional prompt views in `query/prompt_compression.py` serve Python
integrations. File parsers are invoked through `ingest/parse.py`. The
document endpoint accepts extracted text. Check the
[extension matrix](docs/extensions.md) before adding a callback.

## Preserve the invariants

- A document ID is workspace-wide. Publishing a replacement changes every
  folder that shares it. Prepare model output before committing the new
  generation, chunks and facts together. Test provider failure and competing
  writers against an existing document.
- Apply the same folder, filter and plugin scope to each read path, including
  graph expansion and evidence checks. Keep source IDs and generations paired
  with the selected passages. Test empty results and revocation as well as a hit.
- Removing one membership keeps other memberships intact. Only the last
  removal physically deletes a document. External cleanup runs after commit.
  A failed hook must leave the committed result observable.
- Use permanent, unique migration names. Test restarts with a missing plugin,
  interrupted writes and recovery. Keep migration and legacy purge separate.

### Decision references in source comments

These summaries explain the local meaning of the historical ADR numbers.
The linked modules and their tests describe the current behavior.

| ADR | Invariant and scope |
| --- | --- |
| 008 | [Chunking](src/flambeau/ingest/chunking.py) preserves evidence offsets in the original text. Optional PDF headings only suggest boundaries. |
| 012 | [Worker recovery](src/flambeau/lifecycle/recovery.py) keeps retry budgets attached to a document job. A new owner cannot reuse a previous worker's in-memory state. |
| 013 | [Document facts](src/flambeau/storage/source_graph.py) retain their owners. Compute a projection from visible documents. Administrative [graph corrections](src/flambeau/storage/graph_policy.py) apply to the targeted document only. |
| 014 | [Job ownership](src/flambeau/lifecycle/jobs.py) fences stale workers. [Database retries](src/flambeau/db/retry.py) reopen a transaction after a confirmed conflict. Only eligible create-if-absent writes retry unique violations. A lost response can conceal a successful commit. |
| 015 | [Manual retry](src/flambeau/lifecycle/jobs.py) may repair a failed property declaration only for a still-owned failed admission. Validation and scheduling share a transaction. |
| 017 | [Optional prompt compression](src/flambeau/query/prompt_compression.py) may alter a temporary prompt view. Ranking, evidence and structured output retain the originals. |

## Keep the public contract synchronized

After a public change, update the models, HTTP and SDK tests, working
examples, [HTTP guide](docs/http.md), [README](README.md) and
[agent reference](llms.txt). Generate the contract from the installed
checkout and review the diff. The outputs include `docs/contract.json`,
`docs/openapi-1.2.1.json` and `docs/examples-1.2.1.json` for this
release. Use the filenames matching the target release.

```sh
python scripts/export_contract.py
python scripts/export_contract.py --check
```

For an independent SDK check, follow the isolated invocation in
[scripts/check_generated_client.py](scripts/check_generated_client.py).
It exercises a generated Python client against FastAPI and decodes each
NDJSON line with the generated event models.

With a sibling website checkout, synchronize its public copies and verify
both repositories from the same revision.

```sh
python scripts/export_contract.py --site ../flambeau-landing
python scripts/export_contract.py --check --site ../flambeau-landing
```

Review the site diff and run its checks before publishing changed public
files. Include affected routes, migration needs, test results and any
unverified behavior in the pull request.

## Release checklist

1. Set the target version in `pyproject.toml`, refresh the installation and
   regenerate the public contract. Check package metadata, `/health`,
   OpenAPI, examples and site links together.
2. Run the test matrix for Python 3.12 and 3.13, the Apache boundary check,
   lint, formatting and live coverage. Report coverage from that run.
3. Build from a clean checkout using `python -m pip install build` and
   `python -m build --wheel`. In a separate fresh build environment install
   `build`, `wheel` and `setuptools==77.0.3` and repeat with
   `python -m build --wheel --no-isolation` to exercise the lower bound.
4. Install each resulting wheel in its own empty virtual environment. Run
   `python scripts/check_wheel.py` and `flambeau --help` with that environment
   active. Set `MEMGRAPH_URI` to the disposable instance and run
   `python scripts/check_wheel.py --live` for the local provider test. Check
   license files, README links and packaged tokenizer data.
5. Record the revision and artifact checksums. Publish the verified artifacts
   through the release channel, then download the published wheel, compare
   its checksum, and repeat the clean install checks. Verify published docs,
   agent reference, examples and OpenAPI against the same release.
