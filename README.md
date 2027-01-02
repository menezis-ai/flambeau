# Flambeau

[![CI](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml/badge.svg)](https://github.com/menezis-ai/flambeau/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flambeau.svg)](https://pypi.org/project/flambeau/)
[![crates.io](https://img.shields.io/crates/v/flambeau.svg)](https://crates.io/crates/flambeau)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/menezis-ai/flambeau/blob/v1.2.1/LICENSE)

Flambeau indexes text and Markdown in Memgraph. Use it to retrieve passages with their document, path and generation, or to ask a model for an answer with passage citations. Each document owns its chunks and extracted facts. Removing its last folder membership removes that evidence without rebuilding the rest of the graph.

**Flambeau 1.2.1** fixes graph reads and migration of facts with missing vector norms. Before removing legacy stores, run a fresh [cleanup preview](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/operations.md#preview-and-apply-legacy-cleanup). Check a running service at `GET /health` and `GET /openapi.json`.

Install the [Python package](https://pypi.org/project/flambeau/1.2.1/) with `python -m pip install flambeau==1.2.1`. Use the matching source checkout for the local example below.

## First search without model credentials

Use Python 3.12 or 3.13, Git and Docker. These commands use a POSIX shell and a disposable Memgraph 3.12.0 database. Keep port 7687 free. The first run downloads the image and Python dependencies.

In terminal A, start Memgraph. Leave this command running until you finish.

```sh
docker run --rm --name flambeau-demo -p 127.0.0.1:7687:7687 memgraph/memgraph-mage:3.12.0
```

In terminal B, install the CLI and the Python package together. If you already have this checkout, start at `python3.12` from its root. Substitute `python3.13` if needed.

```sh
git clone --branch v1.2.1 --depth 1 https://github.com/menezis-ai/flambeau.git
cd flambeau
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
export MEMGRAPH_URI=bolt://127.0.0.1:7687
python examples/local.py
```

Expect `processed` followed by `atlas.md Atlas uses a battery.` The [example](https://github.com/menezis-ai/flambeau/blob/v1.2.1/examples/local.py) uses a four-dimensional keyword embedder in workspace `example_local`. It demonstrates the lifecycle and handles an empty result. It cannot measure ranking quality. Stop the disposable database with Ctrl+C in A when finished.

For a **released CLI** only, `uvx --python 3.12 flambeau --help` runs in a temporary environment. Homebrew and pipx also isolate the CLI. To import the released SDK, install `flambeau` with `python -m pip install flambeau` in the interpreter's own virtual environment.

## Connect an agent

With an [HTTP service](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/http.md) running and a document in the `ops` folder, launch the stdio adapter from the installed checkout.

```sh
export FLAMBEAU_BASE_URL=http://127.0.0.1:8000
export FLAMBEAU_MCP_FOLDER=ops
flambeau mcp
```

The host starts this process and sends MCP messages on stdin. The two tools are `retrieve` and `answer`. The host fixes the service and folder. Only `answer` can send passages to a chat model. Keep writes in an authorized application. See [Claude Code and Cursor setup](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/mcp.md) for credentials and the `uvx flambeau mcp` command.

## Explain a passage

Use `include_trace` on retrieval with a 1.2 service. Each trace row has the same `n` as its passage and source. The field is absent by default.

```python
from flambeau import FlambeauClient

with FlambeauClient("http://127.0.0.1:8000") as client:
    hits = client.retrieve("ORA-01555", folder="ops", include_trace=True)
    for row in hits["trace"]:
        print(row["n"], row["selected_by"], row["rrf_rank"], row["matched_identifiers"])
```

Graph expansion keeps the first result and the highest-ranked passage containing each exact normalized query identifier on the fast page. This can leave fewer graph slots. A graph-only passage has null fusion ranks and score. See [ranking and timing](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/http.md#ranking-and-timing) for scoring and scope.

## Choose a path

| Goal | Start here |
| --- | --- |
| Run a local HTTP server or call it from Python | [HTTP and SDK walkthrough](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/http.md) |
| Integrate a tool or agent | [Task guide](https://github.com/menezis-ai/flambeau/blob/v1.2.1/llms.txt) · [OpenAPI](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/openapi-1.2.1.json) · [Tested examples](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/examples-1.2.1.json) |
| Add trusted application code | [Extension matrix](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/extensions.md) |
| Migrate, recover or manage data | [Operations guide](https://github.com/menezis-ai/flambeau/blob/v1.2.1/docs/operations.md) |
| Tokenize identifiers or compile lexical queries in Rust | [Rust crate](https://crates.io/crates/flambeau) · [Examples](https://github.com/menezis-ai/flambeau/blob/v1.2.1/crates/flambeau/README.md) |
| Change the engine | [Contributing](https://github.com/menezis-ai/flambeau/blob/v1.2.1/CONTRIBUTING.md) · [Instructions for coding agents](https://github.com/menezis-ai/flambeau/blob/v1.2.1/AGENTS.md) |

## Upgrading from 1.0.x

Keep the original embedding model. When `EMBEDDING_DIM` is unset, Flambeau reuses the workspace's stored dimension, including 1,024. A new workspace defaults to 1,536. An explicit dimension must match existing data and the provider output. See the [upgrade notes](https://github.com/menezis-ai/flambeau/blob/v1.2.1/CHANGELOG.md) for provider settings and input validation.

Existing IDs with spaces work unchanged. Pass the exact ID in JSON and to the SDK. When constructing a DELETE URL yourself, encode the ID once as a path segment, for example `Guide%202025` for `Guide 2025`.

## What changes when you write or query

- **Write** with `POST /v2/documents`. A document ID is shared across its workspace. Reusing an ID replaces the content visible in every folder that holds it. The default `deferred` embeds passages and clears old facts. Submit again with `now` to extract fresh facts before publication. Updates cost model calls. A competing writer can receive 409.
- **Retrieve** with `POST /v2/retrieve`. This embeds the question and returns evidence without a chat call. `fast` combines dense and lexical ranks. `auto` can request a bounded graph search. `deep` requests it explicitly. Read `meta.strategy_used` and `meta.graph.passages_added` to see whether it ran and changed the selection.
- **Answer** with `POST /v2/answer`. With evidence, the model receives the question and selected passages. `grounded` means the answer passed citation, lexical and literal checks. A contradiction can still pass. Keep the sources and verify the meaning before relying on the answer.
- **Remove** with `DELETE /v2/documents/{id}?folder=ops`. Removing one membership can leave others active. Check `physically_deleted` and `hooks_status` before scheduling any cleanup.

Keep the default listener on loopback. The optional `FLAMBEAU_API_KEY` protects all `/v2` routes with one service key. Your application must authorize each user, workspace, folder and operation. Client-supplied filters cannot establish permissions. A configured model provider can receive document text even in deferred mode.

## Performance and license

The [historical README](https://github.com/menezis-ai/flambeau/blob/455cff355a5545d55faa0699f940c61759cd2aed/README.md) reported a 14.4 ms fast-search median, a 58% memory reduction and 240/240 rank-one identifier hits in specific experiments using 1,024-dimensional vectors. The complete workload, machine details and raw traces are unavailable here. Treat these historical figures separately from current behavior and measure your corpus, provider and concurrency.

[Apache License 2.0](https://github.com/menezis-ai/flambeau/blob/v1.2.1/LICENSE) · [Notice](https://github.com/menezis-ai/flambeau/blob/v1.2.1/NOTICE) · [Report an issue](https://github.com/menezis-ai/flambeau/issues) · [Report a vulnerability privately](https://github.com/menezis-ai/flambeau/blob/v1.2.1/SECURITY.md)
