# Working on Flambeau

This file is for agents editing the repository. For calling a running
service, start with [llms.txt](llms.txt) and [docs/http.md](docs/http.md).
Use [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the test map, historical
decisions and the release checklist.

## Locate the change

- The HTTP path runs through `src/flambeau/server.py`, `contracts.py` and
  `runtime.py`. The SDK lives in `client.py`. The installed package version
  comes from `pyproject.toml`. Read-only MCP tools live in `mcp.py` and use
  the HTTP SDK. Keep folder selection under host control. Reinstall after metadata changes.
- For `auto`, `fast` or `deep`, start at `FlambeauRuntime.retrieve`, then
  `query/cascade.py`, `storage/filters.py` and `storage/unified.py`.
  `query/native.py` is a separate optional engine.
- For writes, follow `ingest_text`, `lifecycle/jobs.py::publish_inline` and
  `lifecycle/deletion.py::remove_many`. Preserve atomic publication, shared
  document IDs, generation checks and membership-scoped deletion.
- For plugins, check [docs/extensions.md](docs/extensions.md) and `spi.py`.
  For schema work, read [docs/operations.md](docs/operations.md). Keep
  extension migrations idempotent and preserve their history.

## Verify the change

Run from the root with an editable dev install. Start with the focused test,
then run the checks relevant to the change.

```sh
python -m pytest -q -m 'not integration'
ruff check src tests scripts examples
black --check src tests scripts examples
python scripts/export_contract.py --check
```

After lexical changes run `python scripts/check_rust_parity.py` with Cargo
available. Exercise the stdio adapter with `python -m pytest -q tests/test_mcp.py`.

Use a disposable Memgraph instance for `python examples/local.py` and
`python -m pytest -q -m integration`. Set `MEMGRAPH_URI` explicitly. The
tests change schema and delete fixtures. The commands in
[CONTRIBUTING.md](CONTRIBUTING.md) bind a separate loopback port.

For a public contract change, update tests, examples, the task reference
and HTTP docs. Regenerate with `python scripts/export_contract.py`. With
the site checkout available, add `--site ../flambeau-landing` to synchronize
the public copies, then verify with
`python scripts/export_contract.py --check --site ../flambeau-landing`.
Report which checks ran and any outstanding compatibility or migration risks.
