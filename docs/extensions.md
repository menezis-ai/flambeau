# Extension guide · 1.1.0

Use an explicit `PluginRegistry` for embedded Python, a custom FastAPI application or standalone file parsing. The standard `flambeau serve` and `flambeau migrate` commands start with an empty registry. Add `--discover-plugins` to each command that should load trusted `flambeau.plugins` entry points. Install and review the same extensions in each environment.

## A working admission policy

Save the following as `app.py` next to the activated environment. With the database and model settings from the [HTTP walkthrough](http.md), run `python -m uvicorn app:app --host 127.0.0.1 --port 8000` in place of `flambeau serve`. This checks text size before calling a model. Limit the entire HTTP body separately at the gateway.

```python
from flambeau import AdmissionRejected, PluginRegistry
from flambeau.server import create_app

class SizePolicy:
    async def evaluate(self, doc_id, file_path, metadata, text):
        if len(text.encode("utf-8")) > 100_000:
            raise AdmissionRejected("size", "Document exceeds 100,000 bytes")
        return "allow"

plugins = PluginRegistry()
plugins.register(SizePolicy())
app = create_app(plugins=plugins)
```

For embedded Python, pass the registry to `FlambeauRuntime(plugins=plugins)`. For automatic discovery, a separately packaged module called `my_plugin` could expose its class in its own `pyproject.toml`.

```toml
[project.entry-points."flambeau.plugins"]
size = "my_plugin:SizePolicy"
```

Discovery accepts an initialized instance, a no-argument class or a synchronous no-argument factory. Direct `register` takes an instance. A plugin can satisfy multiple protocols. Treat these objects as trusted executable code. Discovery errors abort startup. Keep methods stateless across concurrent requests or isolate state by request.

## Supported paths

The service column applies to both an injected registry and explicit discovery. For the maintenance CLI, only `migrate --discover-plugins` uses schema plugins.

| Protocol | Service or embedded runtime | What the host must handle |
| --- | --- | --- |
| `AdmissionPolicyPlugin` | `evaluate(doc_id, file_path, metadata, text)` before model calls | Return `allow`, return `park` to stop without publication or raise `AdmissionRejected` for HTTP 403. Unknown decisions stop publication with 503. Use a public reason. |
| `ScopePredicatePlugin` | `prepare_scope` precedes `doc_predicates` for retrieval and evidence rechecks | Make calls repeatable. Supply parameterized Cypher predicates over document `d` and unique parameter names. A failed predicate must stop retrieval. Independently authorize writes and deletes. |
| `SchemaPlugin` | `identities` and `migrations` during initialization and migration | Use stable, unique step names and idempotent steps. See [recovery](operations.md). |
| `DeletionHookPlugin` | `before_commit_tx` for physical removals inside the transaction, then `after_commit` for all committed removals including unsharing | Keep the first callback database-only. A failure there aborts the transaction. Reconcile external effects after commit. |
| `ActivitySinkPlugin` | `record` receives lifecycle events | Sink failures are logged. Provide durable auditing separately if needed. |
| `DocumentParserPlugin` | HTTP accepts extracted text only | Call `flambeau.ingest.parse.parse_document(path, plugins=plugins)` explicitly. The first supporting parser receives the path and context. Otherwise the helper reads UTF-8. Restrict paths in the caller. |
| `VectorBackendPlugin` | The built-in path calls `delete_docs(workspace, chunk_ids)` after physical removal when there are chunk IDs | Dense indexing and search use Memgraph. `index_window` and `search_dense` require a custom host integration. Register only one backend. |

Every retrieval with selected passages repeats scope preparation and predicate collection after the read snapshot. Answer generation also rechecks before dispatch and before returning a grounded result.

The transaction guard uses a context variable. Call `assert_outside_bolt_tx` from `flambeau.spi` before any external I/O. It cannot intercept arbitrary plugin code. After deletion commits, the registry attempts vector cleanup followed by the remaining post-commit hooks even when one fails. A Python caller receives `PostCommitError` with `removals` and `failed_hooks`. HTTP clients receive the membership result with `hooks_status=failed`. Record the affected IDs and retry only the failed external work against the original removal. An activity event is never proof that every side effect succeeded.
