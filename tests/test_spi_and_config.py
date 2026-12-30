# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Flambeau SPI protocols, security guards, config, types, and identity."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import pytest

from flambeau import (
    AdmissionRejected,
    ExternalIOInsideBoltTransactionError,
    FlambeauConfig,
    PluginRegistry,
    RetrievalFilters,
    ScopePredicateError,
)
from flambeau import cli
from flambeau import config as cfg_mod
from flambeau import identity as ident_mod
from flambeau import types as types_mod
from flambeau.ingest.parse import parse_document
from flambeau.schema import identity as schema_ident
from flambeau.schema import runner
from flambeau.spi import (
    ENTRY_POINT_GROUP,
    assert_outside_bolt_tx,
    bolt_write_tx_guard,
    in_bolt_write_tx,
    validate_scope_predicates,
)


def test_validate_scope_predicates_accepts_parameterized_clauses():
    clauses = validate_scope_predicates(
        ["d.tenant_id = $tenant", "coalesce(d.audience, $aud) = $aud"],
        {"tenant": "acme", "aud": "private"},
    )
    assert len(clauses) == 2


@pytest.mark.parametrize(
    "bad_clause,params",
    [
        ("", {}),
        ("   ", {}),
        ("d.tenant = 'acme'", {}),
        ('d.tenant = "acme"', {}),
        ("d.active = true", {}),
        ("d.id = $missing", {}),
        ("d.id = $x; DROP INDEX foo", {"x": "1"}),
        ("d.id = $x DETACH DELETE d", {"x": "1"}),
        ("d.id = $x UNION MATCH (n) RETURN n", {"x": "1"}),
        ("d.id = $x // comment", {"x": "1"}),
        ("d.id = $x /* block */", {"x": "1"}),
        ("d.id = $x CALL db.labels()", {"x": "1"}),
        ("d.id = $x MERGE (z:X {id: $x})", {"x": "1"}),
    ],
)
def test_validate_scope_predicates_rejects_unsafe_clauses(bad_clause, params):
    with pytest.raises(ScopePredicateError):
        validate_scope_predicates([bad_clause], params)


def test_bolt_write_tx_guard_nested_and_exit_cleanup():
    assert in_bolt_write_tx() is False
    assert_outside_bolt_tx("before")
    with bolt_write_tx_guard():
        assert in_bolt_write_tx() is True
        with pytest.raises(ExternalIOInsideBoltTransactionError):
            assert_outside_bolt_tx("remote_delete")
        with bolt_write_tx_guard():
            assert in_bolt_write_tx() is True
        assert in_bolt_write_tx() is True
    assert in_bolt_write_tx() is False
    assert_outside_bolt_tx("after")


def test_admission_rejected_carries_code_and_reason():
    err = AdmissionRejected("policy_denied", "confidential header")
    assert err.code == "policy_denied"
    assert err.reason == "confidential header"
    assert "policy_denied" in str(err)


@pytest.mark.asyncio
async def test_plugin_registry_registers_all_seven_protocols_and_guards():
    events: list[tuple[str, object]] = []

    class _Scope:
        def doc_predicates(self, folder, scope, params):
            params["org"] = "menezis"
            return ["d.org = $org"]

        async def prepare_scope(self, folder, scope, runtime):
            return None

    class _Parser:
        def supports(self, file_path, mime=None):
            return file_path.endswith(".custom")

        async def parse(self, source_path, context):
            return {"content": "parsed"}, "parsed"

    class _Admission:
        async def evaluate(self, doc_id, file_path, metadata, text):
            return "allow"

    class _Vec:
        async def index_window(self, chunks, job):
            return []

        async def search_dense(self, folder, vector, top_k, filters):
            return []

        async def delete_docs(self, workspace, chunk_ids):
            events.append(("vec_del", list(chunk_ids)))

    class _Del:
        async def before_commit_tx(self, tx, workspace, removed_doc_ids, folder):
            events.append(("before", list(removed_doc_ids)))

        async def after_commit(self, workspace, removals):
            events.append(("after", sorted(removals)))

    class _Schema:
        def identities(self):
            return [schema_ident.Identity("extra_note", "ExtraNote_{ws}")]

        def migrations(self):
            return []

    class _Activity:
        async def record(self, kind, payload):
            events.append(("activity", kind, payload))

    reg = PluginRegistry()
    for p in (
        _Scope(),
        _Parser(),
        _Admission(),
        _Vec(),
        _Del(),
        _Schema(),
        _Activity(),
    ):
        reg.register(p)

    with pytest.raises(TypeError):
        reg.register(object())

    params: dict = {}
    assert reg.collect_scope_predicates("f1", None, params) == ["d.org = $org"]
    assert params["org"] == "menezis"

    await reg.run_external_vector_delete("ws", ["c1", "c2"])
    await reg.run_deletion_after_commit("ws", {"d1": True})
    await reg.emit_activity("ingested", {"n": 1})
    assert events == [
        ("vec_del", ["c1", "c2"]),
        ("after", ["d1"]),
        ("activity", "ingested", {"n": 1}),
    ]

    with bolt_write_tx_guard():
        with pytest.raises(ExternalIOInsideBoltTransactionError):
            await reg.run_external_vector_delete("ws", ["c1"])
        with pytest.raises(ExternalIOInsideBoltTransactionError):
            await reg.run_deletion_after_commit("ws", {"d1": True})

    # Empty chunk_ids is a no-op even inside guard check.
    reg_empty = PluginRegistry()
    await reg_empty.run_external_vector_delete("ws", [])
    await reg_empty.run_deletion_after_commit("ws", {})

    # SchemaPlugin appends identities.
    idents = schema_ident.all_identities(reg)
    assert any(i.name == "extra_note" for i in idents)


@pytest.mark.asyncio
async def test_plugin_registry_discover_loads_entry_points():
    calls = []

    class _Sink:
        async def record(self, kind, payload):
            calls.append((self, kind, payload))

        def __call__(self):
            pytest.fail("A callable plugin instance must not be used as a factory")

    instance = _Sink()

    @dataclass
    class _FakeEP:
        factory: object

        def load(self):
            return self.factory

    class _FakeEPs:
        def select(self, *, group):
            assert group == ENTRY_POINT_GROUP
            return [_FakeEP(_Sink), _FakeEP(instance), _FakeEP(lambda: _Sink())]

    with patch("importlib.metadata.entry_points", return_value=_FakeEPs()):
        reg = PluginRegistry.discover()
    await reg.emit_activity("document-ingested", {"n": 7})
    assert len(reg.activity_sinks) == 3 and reg.activity_sinks[1] is instance
    assert calls == [
        (sink, "document-ingested", {"n": 7}) for sink in reg.activity_sinks
    ]
    with pytest.raises(TypeError, match="instance"):
        reg.register(_Sink)


def test_scope_plugins_cannot_rebind_or_read_another_plugins_parameters():
    class _Scope:
        async def prepare_scope(self, folder, scope, runtime):
            pass

        def doc_predicates(self, folder, scope, params):
            assert params == {}
            params["key"] = folder
            return ["d.id = $key"]

    class _Borrow(_Scope):
        def doc_predicates(self, folder, scope, params):
            return ["d.id = $key"]

    for plugins, bindings, reason in (
        ([_Scope()], {"key": "original"}, "already in use"),
        ([_Scope(), _Scope()], {}, "already in use"),
        ([_Scope(), _Borrow()], {}, "missing param"),
    ):
        original = bindings.copy()
        with pytest.raises(ScopePredicateError, match=reason):
            PluginRegistry(scope_predicates=plugins).collect_scope_predicates(
                "f", None, bindings
            )
        assert bindings == original


@pytest.mark.asyncio
async def test_parser_dispatch_and_error_propagation():
    calls = []

    class _Parser:
        def supports(self, file_path, mime):
            calls.append((file_path, mime))
            return True

        async def parse(self, source_path, context):
            calls.append((source_path, context))
            if context.get("broken"):
                raise ValueError("Malformed input")
            return {"content": "result"}, "result"

    reg = PluginRegistry()
    reg.register(_Parser())
    parsed = await parse_document(
        "sample.dat", mime="text/plain", context={"rev": 2}, plugins=reg
    )
    assert parsed == ({"content": "result"}, "result")
    assert calls == [("sample.dat", "text/plain"), ("sample.dat", {"rev": 2})]
    with pytest.raises(ValueError, match="Malformed"):
        await parse_document("bad.dat", context={"broken": True}, plugins=reg)


def test_cli_serve_discovery_is_opt_in():
    with patch("uvicorn.run") as run:
        assert cli.main(["serve"]) == 0
        assert run.call_args.args == ("flambeau.server:create_app",)
        assert run.call_args.kwargs["factory"] is True
        assert cli.main(["serve", "--discover-plugins"]) == 0
        assert run.call_args.args == ("flambeau.cli:create_discovered_app",)
        assert run.call_args.kwargs["factory"] is True


def test_extension_version_cannot_skip_a_future_core_step(monkeypatch):
    async def apply(ctx):
        return {}

    next_core = runner.Migration(10, "new-core", apply)
    monkeypatch.setattr(runner, "CORE_MIGRATIONS", (*runner.CORE_MIGRATIONS, next_core))
    legacy = runner.SchemaState(12, 11, applied=("example.notes.v12",))
    assert runner._migration_plan(legacy, None) == [next_core]
    with pytest.raises(runner.SchemaOutOfDate, match="no pending step"):
        runner._migration_plan(runner.SchemaState(12, 11, in_progress=True), None)


def test_config_resolvers_and_context_vars(monkeypatch):
    monkeypatch.setenv("FLAMBEAU_WORKSPACE", "ws_alpha")
    assert cfg_mod.resolve_workspace() == "ws_alpha"
    cfg = FlambeauConfig.from_env()
    assert cfg.workspace == "ws_alpha"

    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "5000")
    assert cfg_mod.resolve_vector_index_capacity() == 5000
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "bad")
    with pytest.raises(ValueError):
        cfg_mod.resolve_vector_index_capacity()
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "0")
    with pytest.raises(ValueError):
        cfg_mod.resolve_vector_index_capacity()
    monkeypatch.delenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", raising=False)

    with pytest.raises(ValueError):
        cfg_mod.validate_identifier("bad-name!", "workspace")

    # Tag label prefix & path alias resolver & env aliases
    orig_prefix = cfg_mod._tag_label_prefix
    orig_resolver = cfg_mod._path_alias_resolver
    orig_cap = cfg_mod._extra_capacity_envs
    orig_mage = cfg_mod._extra_mage_envs
    try:
        cfg_mod.set_tag_label_prefix("CustomTag_")
        assert cfg_mod.tag_label("eng") == "CustomTag_eng"
        cfg_mod.register_path_alias_resolver(lambda v: [v, f"enc_{v}"])
        assert cfg_mod.resolve_document_filter_paths("a/b.md") == [
            "a/b.md",
            "enc_a/b.md",
        ]
        cfg_mod.register_path_alias_resolver(None)
        assert cfg_mod.resolve_document_filter_paths("a/b.md") == ["a/b.md"]
        cfg_mod.register_env_aliases(
            capacity_envs=("CUSTOM_VEC_CAP",), mage_envs=("CUSTOM_MAGE",)
        )
        monkeypatch.setenv("CUSTOM_VEC_CAP", "2048")
        monkeypatch.delenv("VECTOR_INDEX_CAPACITY", raising=False)
        assert cfg_mod.resolve_vector_index_capacity() == 2048
        monkeypatch.setenv("CUSTOM_MAGE", "OFF")
        monkeypatch.delenv("FLAMBEAU_MAGE", raising=False)
        assert cfg_mod.resolve_mage_env() == "off"
        monkeypatch.delenv("CUSTOM_MAGE", raising=False)
        assert cfg_mod.resolve_mage_env() == ""

        # Env prefix alias & configurable metadata keys
        orig_prefixes = cfg_mod._env_alias_prefixes
        orig_keys = dict(cfg_mod._metadata_keys)
        try:
            cfg_mod.register_env_prefix("CUSTOM_APP_")
            monkeypatch.setenv("CUSTOM_APP_DEMO_FLAG", "yes")
            assert cfg_mod.get_env("FLAMBEAU_DEMO_FLAG", "no") == "yes"
            monkeypatch.setenv("FLAMBEAU_DEMO_FLAG", "primary")
            assert cfg_mod.get_env("FLAMBEAU_DEMO_FLAG", "no") == "primary"
            cfg_mod.configure_metadata_keys(relative_path_header="X-Custom-Path")
            assert cfg_mod.get_metadata_key("relative_path_header") == "X-Custom-Path"
            with pytest.raises(KeyError):
                cfg_mod.configure_metadata_keys(nonexistent_key="x")
        finally:
            cfg_mod._env_alias_prefixes = orig_prefixes
            cfg_mod._metadata_keys.clear()
            cfg_mod._metadata_keys.update(orig_keys)
    finally:
        cfg_mod._tag_label_prefix = orig_prefix
        cfg_mod._path_alias_resolver = orig_resolver
        cfg_mod._extra_capacity_envs = orig_cap
        cfg_mod._extra_mage_envs = orig_mage

    # Context vars
    assert cfg_mod.get_active_storage_folder() is None
    with cfg_mod.storage_folder_context("f1"):
        assert cfg_mod.get_active_storage_folder() == "f1"
    assert cfg_mod.get_active_storage_folder() is None

    rf = RetrievalFilters(doc_any=frozenset({"d1"}), min_score=0.5)
    assert rf.has_doc and not rf.has_tag and not rf.has_property and not rf.is_empty
    assert RetrievalFilters().is_empty
    assert not RetrievalFilters(property_doc_ids=frozenset()).is_empty
    with cfg_mod.retrieval_filters_context(rf):
        assert cfg_mod.get_active_retrieval_filters() == rf
    assert cfg_mod.get_active_retrieval_filters() is None

    cfg_mod.capture_chunk_scores("chunks", [{"id": "c1", "similarity": 0.9}])
    with cfg_mod.chunk_scores_context() as bucket:
        cfg_mod.capture_chunk_scores(
            "chunks", [{"id": "c1", "similarity": 0.9}, {"id": "c2"}]
        )
        assert cfg_mod.get_active_chunk_scores() is bucket
        assert bucket == {"chunks": {"c1": 0.9}}
    assert cfg_mod.get_active_chunk_retrieval_scores() is None


def test_identity_and_types_and_schema_identities():
    assert ident_mod.sanitize_text_for_encoding("a\x00b\ud800c") == "abc"
    h1 = ident_mod.compute_mdhash_id("hello", prefix="doc-")
    h2 = ident_mod.compute_mdhash_id("hello", prefix="doc-")
    assert h1 == h2 and h1.startswith("doc-")
    assert ident_mod.generate_track_id("up").startswith("up_")

    err = types_mod.QueryBudgetExceeded()
    assert "max_total_tokens" in str(err)
    cv = types_mod.ChunkVersion("d1", "g1", "body", "a.md")
    assert cv.owner == "d1" and cv.generation == "g1"

    kv_ident = next(i for i in schema_ident.CORE_IDENTITIES if i.name == "kv")
    assert kv_ident.wildcard is True
    assert kv_ident.concrete_labels("ws", {"KV_ws_full_docs", "Other"}) == [
        "KV_ws_full_docs"
    ]
    fld_ident = schema_ident.Identity("tag", "Tag_{ws}_*", scope="folder")
    assert fld_ident.concrete_labels("ws", set(), ["b", "a"]) == [
        "Tag_ws_a",
        "Tag_ws_b",
    ]
    doc_ident = next(i for i in schema_ident.CORE_IDENTITIES if i.name == "doc_status")
    assert doc_ident.concrete_labels("ws", set()) == ["DocStatus_ws"]
