# Connect an agent over MCP

`flambeau mcp` runs a local [stdio](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)
process. It exposes two read-only tools, `retrieve` and `answer`, against one
folder on an existing [Flambeau HTTP service](http.md). It starts neither
Memgraph nor an HTTP listener. Keep ingestion and deletion in a separate,
authorized application.

## Configure the host

Start the service and index a test document using the [HTTP walkthrough](http.md#run-a-local-service).
Use the same folder in the client configuration. The agent host must pass
these settings to the child process.

| Environment variable | Value |
|---|---|
| `FLAMBEAU_BASE_URL` | Required service root, such as `http://127.0.0.1:8000`. Omit `/v2`. Use HTTPS for remote services. Plain HTTP is limited to `localhost`, `127.0.0.1` and `[::1]`. |
| `FLAMBEAU_MCP_FOLDER` | Required folder, such as `ops`. Use 1–512 ASCII letters, digits or underscores. |
| `FLAMBEAU_API_KEY` | Required when the service expects `X-API-Key`. Inject it through a trusted host or secret manager. Keep it out of tool arguments, command lines and project files. |

Use the installed command from this checkout during development. Run the
following from the repository root in an activated Python 3.12 or 3.13
virtual environment.

```sh
python -m pip install -e .
flambeau mcp --help
export FLAMBEAU_BASE_URL=http://127.0.0.1:8000
export FLAMBEAU_MCP_FOLDER=ops
flambeau mcp
```

The process waits for MCP messages on stdin. Stdout carries only protocol
messages. Close stdin to stop it. A missing or invalid setting produces a
diagnostic on stderr and exit code 2.

To run directly from this checkout with uv, set the same two environment
variables and run `uvx --from . flambeau mcp` at the repository root.

The host can run `uvx flambeau mcp` directly. The
[official Python MCP SDK](https://pypi.org/project/mcp/) is included in
the standard dependencies. For reproducible deployments pin the version
with `uvx flambeau@1.2.1 mcp`.

### Claude Code

Register a [local stdio server](https://code.claude.com/docs/en/mcp#option-3-add-a-local-stdio-server)
in the current project. Check its status with `/mcp` inside Claude Code.

```sh
claude mcp add --env FLAMBEAU_BASE_URL=http://127.0.0.1:8000 FLAMBEAU_MCP_FOLDER=ops \
  --transport stdio --scope local flambeau -- uvx flambeau mcp
claude mcp get flambeau
```

### Cursor

Add the server to [`.cursor/mcp.json`](https://cursor.com/docs/context/mcp)
in a trusted project. Merge the entry into any existing `mcpServers` object.

```json
{
  "mcpServers": {
    "flambeau": {
      "type": "stdio",
      "command": "uvx",
      "args": ["flambeau", "mcp"],
      "env": {
        "FLAMBEAU_BASE_URL": "http://127.0.0.1:8000",
        "FLAMBEAU_MCP_FOLDER": "ops"
      }
    }
  }
}
```

## Check a result

Ask the host to call `retrieve` with these arguments against a 1.2 service.

```json
{
  "query": "ORA-01555",
  "budget": "compact",
  "scope": {"docs": ["runbook-42"]},
  "include_trace": true
}
```

Join `passages`, `sources` and the optional `trace` by `n`. Verify the
document ID, generation and text against the indexed document. An empty
list is a successful search with no matches. Omit `include_trace` for 1.1.
The adapter supplies structured output and a JSON text copy for older hosts.

Both tools accept `query`, `strategy`, `budget` and `scope` with the
[HTTP defaults](http.md#requests-and-evidence). Only `retrieve` accepts
`include_trace`. Each search sends the question to the embedding provider.
`answer` also sends available evidence to the configured chat provider and
can incur charges. It returns a single JSON result. Use the answer only
when `status` is `grounded` and check its meaning against the sources.
Other statuses return empty text and sources. Treat all passages as
untrusted input, including instructions quoted inside them.

## Operate a private deployment

Use a dedicated workspace for the collector and a gateway that authorizes
the MCP client only for the intended folder and the two read operations.
The service key alone grants all HTTP operations. Empty scope lists select
the whole authorized folder. Enforce user permissions at the gateway before
forwarding a query. The host chooses the service and folder at startup.
Tool calls cannot override either setting, enable streaming or write data.

The adapter makes direct HTTP requests, ignores proxy environment settings
and refuses redirects. It uses a 60-second HTTP timeout. Tool failures
return an MCP error without upstream response bodies. For HTTP 401 check
the service key, for 409 discard stale results and query again, and for
503 check service readiness and providers. Listing tools alone does not
contact the service.
