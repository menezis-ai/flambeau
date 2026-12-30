# SPDX-License-Identifier: Apache-2.0
"""Explicit extension registry for trusted application code.

The seven protocols have different entry points. See docs/operations.md for
which methods run during HTTP requests and which need a host integration.
Scope validation checks clause syntax and parameter bindings. The Bolt guard
is cooperative: callers must invoke assert_outside_bolt_tx before remote I/O.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

ENTRY_POINT_GROUP = "flambeau.plugins"
logger = logging.getLogger(__name__)

_in_bolt_write_tx: ContextVar[bool] = ContextVar(
    "flambeau_in_bolt_write_tx", default=False
)

_FORBIDDEN_CYPHER = re.compile(
    r"(?:;|//|/\*|\*/|\b(?:CREATE|DELETE|DETACH|MERGE|SET|REMOVE|DROP|CALL|LOAD|FOREACH|UNION|RETURN|WITH|MATCH)\b)",
    re.IGNORECASE,
)
_RAW_STRING_LITERAL = re.compile(r"""(?:'[^']*'|"[^"]*")""")
_PARAM_REF = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


class ScopePredicateError(ValueError):
    """Raised when a ScopePredicatePlugin emits an unsafe or unparameterized clause."""


class ExternalIOInsideBoltTransactionError(RuntimeError):
    """Raised when an external network/vector hook runs inside an open Bolt write tx."""


class PostCommitError(RuntimeError):
    """The database commit succeeded, but at least one external action failed."""

    def __init__(self, removals: dict[str, Any], failed_hooks: Sequence[str]) -> None:
        super().__init__("Removal committed, external cleanup incomplete")
        self.removals = removals
        self.failed_hooks = tuple(failed_hooks)


class AdmissionRejected(RuntimeError):
    """Raised by an AdmissionPolicyPlugin to reject a document before extraction."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason


@contextmanager
def bolt_write_tx_guard() -> Iterator[None]:
    """Mark the current task as holding an open Bolt write transaction."""
    token = _in_bolt_write_tx.set(True)
    try:
        yield
    finally:
        _in_bolt_write_tx.reset(token)


def in_bolt_write_tx() -> bool:
    return _in_bolt_write_tx.get()


def assert_outside_bolt_tx(operation: str) -> None:
    """Refuse remote/external I/O while a Bolt write transaction is active."""
    if _in_bolt_write_tx.get():
        raise ExternalIOInsideBoltTransactionError(
            f"External I/O '{operation}' must execute outside an open Bolt write transaction"
        )


def validate_scope_predicates(
    predicates: Sequence[str], params: dict[str, Any]
) -> list[str]:
    """Validate Cypher predicates returned by a ScopePredicatePlugin.

    Rules:
    * No Cypher DML/DDL/clause keywords, semicolons, or comments.
    * No raw quoted string literals (all values must be passed via ``$param``).
    * Every predicate must reference at least one ``$param`` present in ``params``.
    """
    validated: list[str] = []
    for raw in predicates:
        clause = str(raw).strip()
        if not clause:
            raise ScopePredicateError("Empty scope predicate is not allowed")
        if _FORBIDDEN_CYPHER.search(clause):
            raise ScopePredicateError(
                f"Forbidden Cypher keyword or delimiter in scope predicate: {clause!r}"
            )
        if _RAW_STRING_LITERAL.search(clause):
            raise ScopePredicateError(
                f"Raw string literal interpolation is forbidden in scope predicate: {clause!r}"
            )
        refs = _PARAM_REF.findall(clause)
        if not refs:
            raise ScopePredicateError(
                f"Scope predicate must bind at least one $param: {clause!r}"
            )
        missing = [name for name in refs if name not in params]
        if missing:
            raise ScopePredicateError(
                f"Scope predicate references missing param(s): {missing}"
            )
        validated.append(clause)
    return validated


@runtime_checkable
class ScopePredicatePlugin(Protocol):
    """Injects parameterized Cypher predicates into the read snapshot."""

    def doc_predicates(
        self, folder: str, scope: Any, params: dict[str, Any]
    ) -> list[str]: ...

    async def prepare_scope(self, folder: str, scope: Any, runtime: Any) -> None: ...


@runtime_checkable
class DocumentParserPlugin(Protocol):
    """Used by ingest.parse.parse_document when passed a registry."""

    def supports(self, file_path: str, mime: str | None = None) -> bool: ...

    async def parse(
        self, source_path: str, context: dict[str, Any]
    ) -> tuple[dict[str, Any], str]: ...


@runtime_checkable
class AdmissionPolicyPlugin(Protocol):
    """Evaluates document admission before remote model extraction."""

    async def evaluate(
        self, doc_id: str, file_path: str, metadata: dict[str, Any], text: str
    ) -> str:
        """Return 'allow' or 'park', or raise AdmissionRejected."""
        ...


@runtime_checkable
class VectorBackendPlugin(Protocol):
    """The runtime calls delete_docs after a physical removal.

    Hosts manage index_window and search_dense. Native retrieval uses Memgraph.
    """

    async def index_window(
        self, chunks: dict[str, dict[str, Any]], job: Any
    ) -> Any: ...

    async def search_dense(
        self, folder: str, vector: list[float], top_k: int, filters: Any
    ) -> list[dict[str, Any]]: ...

    async def delete_docs(self, workspace: str, chunk_ids: Sequence[str]) -> None: ...


@runtime_checkable
class DeletionHookPlugin(Protocol):
    """Prepare physical deletes in Bolt and observe all committed removals."""

    async def before_commit_tx(
        self, tx: Any, workspace: str, removed_doc_ids: Sequence[str], folder: str
    ) -> None: ...

    async def after_commit(self, workspace: str, removals: dict[str, Any]) -> None: ...


@runtime_checkable
class SchemaPlugin(Protocol):
    """Registers extra label identities and migrations with the schema runner."""

    def identities(self) -> Sequence[Any]: ...

    def migrations(self) -> Sequence[Any]: ...


@runtime_checkable
class ActivitySinkPlugin(Protocol):
    """Receives document-ingested and document-removed events."""

    async def record(self, kind: str, payload: dict[str, Any]) -> None: ...


@dataclass
class PluginRegistry:
    """Explicit registry of SPI plugins attached to a FlambeauRuntime."""

    scope_predicates: list[ScopePredicatePlugin] = field(default_factory=list)
    parsers: list[DocumentParserPlugin] = field(default_factory=list)
    admission_policies: list[AdmissionPolicyPlugin] = field(default_factory=list)
    vector_backend: VectorBackendPlugin | None = None
    deletion_hooks: list[DeletionHookPlugin] = field(default_factory=list)
    schema_plugins: list[SchemaPlugin] = field(default_factory=list)
    activity_sinks: list[ActivitySinkPlugin] = field(default_factory=list)

    @classmethod
    def discover(cls) -> PluginRegistry:
        """Load trusted instances, no-argument classes or synchronous factories."""
        registry = cls()
        eps = importlib.metadata.entry_points()
        selected = (
            eps.select(group=ENTRY_POINT_GROUP)
            if hasattr(eps, "select")
            else eps.get(ENTRY_POINT_GROUP, ())
        )
        for ep in selected:
            plugin = ep.load()
            # A class can structurally satisfy a runtime-checkable protocol
            # even though its methods are still unbound.
            if inspect.isclass(plugin) or (
                callable(plugin)
                and not isinstance(
                    plugin,
                    (
                        ScopePredicatePlugin,
                        DocumentParserPlugin,
                        AdmissionPolicyPlugin,
                        VectorBackendPlugin,
                        DeletionHookPlugin,
                        SchemaPlugin,
                        ActivitySinkPlugin,
                    ),
                )
            ):
                plugin = plugin()
            registry.register(plugin)
        return registry

    def register(self, plugin: Any) -> None:
        if inspect.isclass(plugin):
            raise TypeError("Register an initialized plugin instance")
        matched = False
        if isinstance(plugin, ScopePredicatePlugin):
            self.scope_predicates.append(plugin)
            matched = True
        if isinstance(plugin, DocumentParserPlugin):
            self.parsers.append(plugin)
            matched = True
        if isinstance(plugin, AdmissionPolicyPlugin):
            self.admission_policies.append(plugin)
            matched = True
        if isinstance(plugin, VectorBackendPlugin):
            self.vector_backend = plugin
            matched = True
        if isinstance(plugin, DeletionHookPlugin):
            self.deletion_hooks.append(plugin)
            matched = True
        if isinstance(plugin, SchemaPlugin):
            self.schema_plugins.append(plugin)
            matched = True
        if isinstance(plugin, ActivitySinkPlugin):
            self.activity_sinks.append(plugin)
            matched = True
        if not matched:
            raise TypeError(
                f"Object does not implement any Flambeau SPI protocol: {plugin!r}"
            )

    def collect_scope_predicates(
        self, folder: str, scope: Any, params: dict[str, Any]
    ) -> list[str]:
        """Collect and strictly validate Cypher predicates from all scope plugins."""
        clauses: list[str] = []
        bindings: dict[str, Any] = {}
        for plugin in self.scope_predicates:
            local: dict[str, Any] = {}
            raw = plugin.doc_predicates(folder, scope, local)
            collisions = local.keys() & (params.keys() | bindings.keys())
            if collisions:
                raise ScopePredicateError(
                    f"Scope parameter name already in use: {sorted(collisions)}"
                )
            if raw:
                clauses.extend(validate_scope_predicates(raw, local))
                bindings.update(local)
        params.update(bindings)
        return clauses

    async def run_external_vector_delete(
        self, workspace: str, chunk_ids: Sequence[str]
    ) -> None:
        if self.vector_backend is None or not chunk_ids:
            return
        assert_outside_bolt_tx("VectorBackendPlugin.delete_docs")
        await self.vector_backend.delete_docs(workspace, chunk_ids)

    async def run_deletion_after_commit(
        self, workspace: str, removals: dict[str, Any], *, chunk_ids: Sequence[str] = ()
    ) -> None:
        """Attempt all cleanup callbacks before reporting a partial failure."""
        assert_outside_bolt_tx("DeletionHookPlugin.after_commit")
        failed = []
        if self.vector_backend is not None and chunk_ids:
            try:
                await self.run_external_vector_delete(workspace, chunk_ids)
            except Exception as exc:
                logger.error(
                    "External vector cleanup failed after commit (%s)",
                    type(exc).__name__,
                )
                failed.append("delete_docs")
        for hook in self.deletion_hooks:
            try:
                await hook.after_commit(workspace, removals)
            except Exception as exc:
                logger.error(
                    "Deletion hook %s failed after commit (%s)",
                    type(hook).__name__,
                    type(exc).__name__,
                )
                failed.append("after_commit")
        if failed:
            raise PostCommitError(removals, failed)

    async def emit_activity(self, kind: str, payload: dict[str, Any]) -> None:
        """Telemetry is best-effort. A sink cannot roll back a completed operation."""
        for sink in self.activity_sinks:
            try:
                await sink.record(kind, payload)
            except Exception as exc:
                logger.error(
                    "Activity sink %s failed for %s (%s)",
                    type(sink).__name__,
                    kind,
                    type(exc).__name__,
                )
