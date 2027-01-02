# Workspace maintenance and recovery

Use this guide with the Flambeau 1.2 series, core schema v9. The maintenance CLI
writes directly to Memgraph. It uses the process environment and bypasses the
HTTP service. Use a separate shell with maintenance credentials, and keep a
record of the target and the JSON reports.

## Prepare a maintenance window

1. Identify the database, workspace, default folder, installed package and
   extension versions, embedding model and dimension. A workspace names a
   set of labels inside one database. Restoring a whole database can affect
   other workspaces too.
2. Pause inbound writes and drain workers and in-flight requests. Stop the
   servers and any scheduled jobs that can restart them. Check for queued
   or leased ingestion jobs and pending document removals. Coordinate with
   other users of the same database before running index changes.
3. Make a consistent database backup using the deployment's backup tool.
   For a cold copy, stop Memgraph cleanly and preserve its complete data
   volume. Record the server image and storage configuration. Save original
   documents, folder assignments, extension state and model settings separately.
4. Restore the backup to an **isolated** instance with a separate port or
   host. Disable outbound hooks or direct them to test services. Keep the
   original backup intact. Rehearse the following steps there first.

The commands below assume a restored instance listening on loopback port
17688 and a workspace named `manuals`. Replace the values with the recorded
configuration. Leave `EMBEDDING_DIM` unset for automatic detection. Use
`MEMGRAPH_USERNAME_FILE` and `MEMGRAPH_PASSWORD_FILE` for
file-backed credentials when needed. Keep secrets out of the repository.

```sh
export MEMGRAPH_URI=bolt://127.0.0.1:17688
export MEMGRAPH_DATABASE=memgraph
export FLAMBEAU_WORKSPACE=manuals
export FLAMBEAU_DEFAULT_FOLDER=default
flambeau migrate --workspace "$FLAMBEAU_WORKSPACE"
```

## Migrate and verify

Both `migrate` and server startup run the schema runner. Run one maintenance
process at a time. The runner acquires the workspace lease, reads the current
state, ensures constraints and indexes, creates the default folder if needed
and applies missing steps. The core v9 step copies legacy chunks and facts
into the unified stores. Removing the old stores is a separate operation.
An active ingestion lease blocks new migration steps. Drain the worker
before retrying. An expired job lease and the maintenance lease have
different recovery rules.

The JSON report lists the version before and after the run, the effective
`embedding_dim`, the identity revision, steps applied in this run and the
cumulative `history`. Repeat the command with the same configuration.
Expect an empty `applied` list and `skipped: true` once current. Index and
identity checks still run.

### Upgrade a 1.0.0 workspace

Keep the original embedding model and endpoint. When the dimension is
omitted, a 1.0.0 workspace with 1024-dimensional indexes keeps **1024**.
A new workspace uses **1536**. Both the CLI and runtime check the chunk,
entity and relation indexes under the maintenance lease. If an index is
missing they also inspect the corresponding stored vectors. The v8 upgrade
checks the legacy vectors and their indexes. Conflicting sizes stop the
migration before new vector indexes are created.

An explicit `EMBEDDING_DIM` or `FlambeauConfig(embedding_dim=...)` requires
that exact width, including an explicit 1536. The service and CLI read the
environment. An embedded application can use `FlambeauConfig.from_env()`
to do the same. Read `runtime.config.embedding_dim` **after** initialization
to see the effective value. The caller's configuration stays unchanged.

For `text-embedding-3-small` and `text-embedding-3-large` at the standard
OpenAI endpoint, the runtime requests the selected width with `dimensions`.
Custom endpoints, other model names and injected embedders must return that
width themselves. Every returned vector is checked. Flambeau never pads or
truncates the output.

If sizes disagree, compare the reported expected and observed dimensions
with the deployment record. To keep the data, restore the original model and
dimension. To change the model, even at the same dimension, create a fresh
workspace and re-ingest the original texts with their IDs, metadata and
memberships. Compare retrieval with the previous workspace before switching
traffic. Migration copies stored embeddings without regenerating them.

### Check historical document consistency

Older installations could publish text and facts independently. Different legacy
generation IDs alone cannot prove a mismatch. Migration cannot infer which
facts belong to a prior revision. If concurrent imports or deferred updates may
have affected a document, re-ingest trusted source text using its stable ID
and intended allocation before relying on graph results. Check all memberships
first. A new publication replaces evidence across those folders. For a large
uncertain corpus, rebuild from trusted sources in an isolated workspace.
Inline writes retain up to 50 recent job records per document ID without
the source payload. Document lock records retain their fencing counters.

### Workspaces with extensions

Discovery is **opt-in**. Run the same trusted extension set at migration and
server startup. In an extension deployment use the following commands in
place of their plain equivalents.

```sh
flambeau migrate --workspace "$FLAMBEAU_WORKSPACE" --discover-plugins
flambeau serve --host 127.0.0.1 --port 8000 --discover-plugins
```

Discovery imports every installed entry point in `flambeau.plugins` in the
CLI's Python environment. Pin and review these dependencies. A plain start
can succeed with a previously applied extension absent, leaving its runtime
policies inactive. Check the deployed plugin set before opening traffic.
See [Extension contracts](extensions.md) for the callbacks wired to each
operation.

Each extension migration needs a permanent, globally unique name such as
`example.notes.v1` and a positive integer order. Core migrations run first.
Unapplied extension steps run in order of number, then name. A late step
with a lower or equal number still runs once. The stored version keeps its
highest value across runs, including runs without the extension. The history
identifies completed steps by name. Give a new change a new name.

## Resume an interrupted migration

The runner records the pending step and all previously completed names.
A failure inside a step may leave some of its writes committed. Implement
migration callbacks as idempotent operations, use `MigrationContext.write`
for transactions and `MigrationContext.ddl` for schema changes. An interrupted
step may run again. Re-enable its original extension before resuming.
A missing pending callback blocks migration and the purge.

* For a normal callback failure, fix the cause and rerun the same migration
  command. Check that the missing step completes and the next run skips it.
* For a busy lease, wait for the active owner to finish. A long index build
  may still be running. Leases have no timeout.
* After a crash, confirm the previous owner has **stopped**, including any
  outstanding DDL and automatic restarts. Confirm the backup can be restored.
  The busy error includes `owner=...`. Use that exact value once, offline.

```sh
flambeau migrate --workspace "$FLAMBEAU_WORKSPACE" --recover-lease "$OWNER"
```

Set `OWNER` from the error first and add `--discover-plugins` when needed.
Recovery replaces only a matching owner. A changed or missing owner stops
the command. Check the running processes again. Manual takeover cannot
cancel an existing DDL statement. Never use takeover to race a live operator.
A CLI lease, schema or configuration rejection exits with code 2.

## Reconcile a failed deletion hook

When a deletion returns `hooks_status: failed`, the membership change has
already committed. The embedded API raises `PostCommitError` with
`removals` and `failed_hooks`. Check the committed result, identify the
failed integration and reconcile the external records for that generation.
Reissuing the same deletion can remove a newly ingested document with the
same ID. If reliable delivery is required, record a durable work item in
the hook's `before_commit_tx` transaction and process it separately. Activity
sinks receive best-effort notifications.

## Preview and apply legacy cleanup

Keep a pre-purge backup and stop all writers again. Verify representative
documents, source IDs, visible folders and fact counts on the restored copy.
The preview inspects the workspace's old vector chunks, text chunks, source
graph facts, index markers, source graph records and legacy vector indexes.
Run a new preview with the build you intend to use for cleanup. Version
1.2.1 adds checks that can reject a plan accepted by 1.2.0.

```sh
flambeau purge-legacy-stores --workspace "$FLAMBEAU_WORKSPACE" --dry-run
```

Review `targets`, `indexes`, `nodes`, `blocked` and `fingerprint`. A blocked
plan exits with code 3 and leaves the legacy stores intact. Each chunk or
fact count in `blocked` counts affected documents.

- For `busy_jobs` or `busy_documents`, drain jobs and resolve deletion claims.
- For `missing_v9_chunks`, check the published generation against the
  recorded IDs and count. Each listed ID needs one copy with content and
  a nonempty embedding. For externally stored vectors, check that the
  corresponding legacy vector record also omitted the embedding. An empty
  list cannot justify dropping a document's remaining legacy vectors.
- For `missing_v9_facts`, check the fact generation and count against the
  published entity and relation rows and any count on the matching legacy
  index marker. A document with deferred graph extraction can lack facts.
  Older documents with no deferral flag and no graph data can also lack
  fact metadata.

If a migration stopped on a missing fact norm, [resume the pending
step](#resume-an-interrupted-migration) with 1.2.1. A completed step will
be skipped. If the workspace is already current but verification fails,
investigate on a restored copy before deleting anything. The checks cannot
certify custom metadata, vector values or external storage. When the report
matches the expected inventory and `blocked` is empty, set `FINGERPRINT`
to the exact value from this run.

```sh
flambeau purge-legacy-stores --workspace "$FLAMBEAU_WORKSPACE" --apply --confirm "$FINGERPRINT"
flambeau purge-legacy-stores --workspace "$FLAMBEAU_WORKSPACE" --dry-run
```

Apply recomputes the plan under the lease. A stale fingerprint is refused.
Deletion commits in batches. After an interruption, recover the lease if
needed, repeat the preview and review the **new** fingerprint. If an
interrupted purge removed the legacy records needed to verify external
vectors, use the pre-purge backup to reconcile them. Check for
zero remaining targets and an empty index list. Memory figures cover the
database and may change independently of the deleted node count.

## Restore and reopen traffic

If data or verification checks fail, keep writes paused. Preserve the failed
instance for diagnosis. Restore the last verified backup to a separate
volume with the matching database version and configuration. Point an
isolated deployment at that copy and restore the corresponding Flambeau
build, plugins and model settings. Account for changes made after the
backup, including external vector cleanup. Avoid mixing data volumes or
lowering a version marker by hand.

Run the matching build's migration checks, verify known document and folder
results, and test a benign retrieval. The HTTP `/health` endpoint checks
liveness. `/ready` checks storage and local embedding settings. A retrieval
also exercises the embedding provider and may send the query externally.
See [HTTP behavior](http.md) before testing real data. Promote the verified
instance, confirm the intended endpoint and workspace, then resume workers
and traffic. Retain the previous copy until the rollback window closes.
