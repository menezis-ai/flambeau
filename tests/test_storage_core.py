# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Flambeau storage core: filters, traversal, graph_policy, source_graph_index, source_graph."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from flambeau import PluginRegistry, RetrievalFilters
from flambeau.storage import (
    filters,
    graph_policy,
    source_graph,
    source_graph_index,
    traversal,
)


def test_storage_filters_doc_tag_groups_properties_and_spi():
    class _Scope:
        def doc_predicates(self, folder, scope, params):
            params["org"] = "acme"
            return ["d.org = $org"]

        async def prepare_scope(self, folder, scope, runtime):
            return None

    reg = PluginRegistry()
    reg.register(_Scope())

    rf = RetrievalFilters(
        doc_all=frozenset({"d1"}),
        doc_any=frozenset({"d1", "doc.md"}),
        tag_all=frozenset({"Prod"}),
        tag_any=frozenset({"KMS"}),
        tag_groups=(
            (frozenset({"Alpha"}), frozenset({"Beta"})),
            (frozenset(), frozenset({"Gamma"})),
        ),
        properties=({"env": ("prod",)},),
        property_doc_ids=frozenset({"d1"}),
    )
    params: dict = {}
    dconds = filters.doc_conditions_single(rf, params, folder="f1", plugins=reg)
    assert len(dconds) == 4
    assert params["property_doc_ids"] == ["d1"]
    assert params["org"] == "acme"

    tconds = filters.tag_conditions(rf, params, "__tags")
    assert len(tconds) == 3
    assert params["tag_all"] == ["prod"]
    assert params["tag_g0_all"] == ["alpha"]
    assert params["tag_g1_any"] == ["gamma"]

    bad_prop = RetrievalFilters(properties=({"env": ("prod",)},), property_doc_ids=None)
    with pytest.raises(ValueError):
        filters.doc_conditions_single(bad_prop, {})


def test_document_scope_groups_alternatives_and_rejects_parameter_substitution():
    class _Scope:
        key = "allowed"

        def doc_predicates(self, folder, scope, params):
            params[self.key] = "A"
            return [f"d.id = ${self.key} OR d.file_path = ${self.key}"]

        async def prepare_scope(self, folder, scope, runtime):
            pass

    reg = PluginRegistry()
    plugin = _Scope()
    reg.register(plugin)
    rf = RetrievalFilters(doc_any=frozenset({"A"}), tag_all=frozenset({"Blue"}))
    scope = filters.DocumentScope.compile("folder", rf, reg)
    assert scope.where.endswith(" AND (d.id = $allowed OR d.file_path = $allowed)")
    assert scope.params["tag_all"] == ["blue"]
    with pytest.raises(filters.ScopePredicateError):
        scope.bind(allowed="B")
    for key in ("folder", "doc_any", "tag_all"):
        plugin.key = key
        with pytest.raises(filters.ScopePredicateError):
            filters.DocumentScope.compile("folder", rf, reg)


def test_traversal_config_bounds_and_path_metadata_aggregation(monkeypatch):
    monkeypatch.setenv("FLAMBEAU_GRAPH_MAX_HOPS", "3")
    monkeypatch.setenv("FLAMBEAU_GRAPH_PATHS_PER_SEED", "5")
    monkeypatch.setenv("FLAMBEAU_GRAPH_HOP_PENALTY", "0.7")
    cfg = traversal._graph_traversal_config(
        max_hops=None, paths_per_seed=None, hop_penalty=None
    )
    assert cfg == (3, 5, 0.7)

    assert traversal._bounded_graph_int("2", name="x", minimum=1, maximum=4) == 2
    with pytest.raises(ValueError):
        traversal._bounded_graph_int("99", name="x", minimum=1, maximum=4)
    with pytest.raises(ValueError):
        traversal._bounded_graph_int("bad", name="x", minimum=1, maximum=4)
    assert (
        traversal._bounded_graph_float("0.5", name="x", minimum=0.1, maximum=1.0) == 0.5
    )
    with pytest.raises(ValueError):
        traversal._bounded_graph_float("bad", name="x", minimum=0.1, maximum=1.0)

    paths = {
        "KMS": [
            {
                "edge": ("KMS", "HSM"),
                "seed": "KMS",
                "discovery_hop": 1,
                "path_hops": 1,
                "path_score": 2.0,
                "path_key": "KMS->HSM",
            },
            {
                "edge": ("HSM", "Vault"),
                "seed": "KMS",
                "discovery_hop": 2,
                "path_hops": 2,
                "path_score": 1.2,
                "path_key": "KMS->HSM->Vault",
            },
        ]
    }
    meta = traversal._edge_metadata_from_paths(["KMS"], paths)
    assert ("HSM", "KMS") in meta and ("HSM", "Vault") in meta
    sort_key = traversal._graph_relation_sort_key(
        {"weight": 2.0, "rank": 3, "src_tgt": ("KMS", "HSM")}
    )
    assert isinstance(sort_key, tuple)


def test_graph_policy_canonical_name_cycles_and_transform_record():
    policy = {
        "aliases": {"OldKMS": "KMS", "LegacyKMS": "OldKMS"},
        "suppressed": ["NoiseEntity"],
    }
    assert graph_policy.canonical_name("LegacyKMS", policy) == "KMS"
    assert graph_policy.canonical_name("NoiseEntity", policy) is None
    assert graph_policy.canonical_name("HSM", policy) == "HSM"

    with pytest.raises(ValueError, match="Cyclic"):
        graph_policy.canonical_name("A", {"aliases": {"A": "B", "B": "A"}})

    record = {
        "version": 2,
        "nodes": [
            {
                "entity_name": "LegacyKMS",
                "entity_type": "system",
                "description": "d",
                "embedding": [1.0],
            },
            {"entity_name": "NoiseEntity", "entity_type": "noise", "description": "x"},
        ],
        "edges": [
            {
                "src_id": "LegacyKMS",
                "tgt_id": "HSM",
                "keywords": "uses",
                "description": "e",
                "embedding": [1.0],
            },
            {
                "src_id": "LegacyKMS",
                "tgt_id": "OldKMS",
                "keywords": "self",
                "description": "drop",
            },
            {
                "src_id": "NoiseEntity",
                "tgt_id": "HSM",
                "keywords": "drop",
                "description": "drop",
            },
        ],
    }
    out = graph_policy.transform_record(record, policy)
    assert len(out["nodes"]) == 1
    assert out["nodes"][0]["entity_name"] == "KMS"
    assert "embedding" not in out["nodes"][0]
    assert len(out["edges"]) == 1
    assert out["edges"][0]["src_id"] == "KMS" and out["edges"][0]["tgt_id"] == "HSM"
    assert graph_policy.transform_record(record, {}) is record


@pytest.mark.asyncio
async def test_source_graph_index_helpers_streaming_and_hydration_budget():
    assert source_graph_index._labels("ws1") == (
        "SourceGraphFact_ws1",
        "SourceGraphIndex_ws1",
        "KV_ws1_source_graph",
    )
    eid = source_graph_index._entity_id("KMS")
    rid = source_graph_index._relation_id(("HSM", "KMS"))
    assert eid and rid and eid != rid

    n_txt = source_graph_index.embedding_text(
        "nodes", {"entity_name": "KMS", "description": "Key service"}
    )
    e_txt = source_graph_index.embedding_text(
        "edges",
        {"src_id": "KMS", "tgt_id": "HSM", "keywords": "uses", "description": "d"},
    )
    assert "KMS" in n_txt and "HSM" in e_txt
    assert "embedding" not in source_graph_index.without_embedding(
        {"entity_name": "KMS", "embedding": [1, 2]}
    )

    vec = source_graph_index._checked_vector([3.0, 4.0])
    assert np.allclose(vec, [3.0, 4.0]) and abs(float(np.linalg.norm(vec)) - 5.0) < 1e-6
    with pytest.raises(ValueError):
        source_graph_index._checked_vector([float("nan"), 1.0])

    keys, per = source_graph_index.hydration_budget(
        [f"k{i}" for i in range(100)], per_key=10, total=25
    )
    assert len(keys) <= 25 and per >= 1

    payload = json.dumps(
        {
            "version": 1,
            "nodes": [{"entity_name": "KMS", "description": "d", "source_id": "c1"}],
            "edges": [
                {
                    "src_id": "KMS",
                    "tgt_id": "HSM",
                    "description": "e",
                    "source_id": "c1",
                }
            ],
        }
    )

    async def _piece_stream():
        for i in range(0, len(payload), 11):
            yield payload[i : i + 11]

    items = [item async for item in source_graph_index._legacy_items(_piece_stream())]
    assert any(k == "nodes" for k, _ in items)
    assert any(k == "edges" for k, _ in items)

    assert source_graph_index._vdb_label(object()) is None


@pytest.mark.asyncio
async def test_source_graph_pack_merge_in_memory_projection_and_paths():
    chunk_results = [
        (
            {
                "KMS": [
                    {
                        "entity_name": "KMS",
                        "entity_type": "system",
                        "description": "Manages encryption keys.",
                        "source_id": "c1",
                        "file_path": "kms.md",
                    }
                ],
                "HSM": [
                    {
                        "entity_name": "HSM",
                        "entity_type": "hardware",
                        "description": "Hardware root of trust.",
                        "source_id": "c1",
                        "file_path": "kms.md",
                    }
                ],
            },
            {
                ("KMS", "HSM"): [
                    {
                        "src_id": "KMS",
                        "tgt_id": "HSM",
                        "keywords": "protects",
                        "description": "KMS delegates signing to HSM.",
                        "weight": 2.0,
                        "source_id": "c1",
                        "file_path": "kms.md",
                    }
                ],
                ("HSM", "Vault"): [
                    {
                        "src_id": "HSM",
                        "tgt_id": "Vault",
                        "keywords": "backs",
                        "description": "HSM backs Vault seals.",
                        "weight": 1.5,
                        "source_id": "c1",
                        "file_path": "kms.md",
                    }
                ],
            },
        )
    ]
    packed = source_graph.pack_contributions(chunk_results)
    assert packed["version"] == source_graph_index.RECORD_VERSION
    assert any(
        n["entity_name"] == "Vault" and n["entity_type"] == "UNKNOWN"
        for n in packed["nodes"]
    )

    for n in packed["nodes"]:
        n["embedding"] = [1.0, 0.0] if n["entity_name"] == "KMS" else [0.0, 1.0]
    for e in packed["edges"]:
        e["embedding"] = [1.0, 0.0] if e["src_id"] == "KMS" else [0.0, 1.0]

    nodes_map = {n["entity_name"]: n for n in packed["nodes"]}
    edges_map = {tuple(sorted((e["src_id"], e["tgt_id"]))): e for e in packed["edges"]}
    sg = source_graph.SourceGraph(nodes_map, edges_map)
    nodes = await sg.get_nodes_batch(["KMS", "HSM", "Missing"])
    assert "KMS" in nodes and "HSM" in nodes and "Missing" not in nodes
    edges = await sg.get_edges_batch([{"src": "KMS", "tgt": "HSM"}])
    assert ("KMS", "HSM") in edges
    degs = await sg.node_degrees_batch(["KMS", "HSM", "Vault"])
    assert degs["HSM"] == 2 and degs["KMS"] == 1
    edegs = await sg.edge_degrees_batch([("KMS", "HSM")])
    assert edegs[("KMS", "HSM")] == 3
    inc = await sg.get_nodes_edges_batch(["HSM"])
    assert len(inc["HSM"]) == 2
    nwd_nodes, nwd_degs = await sg.get_nodes_with_degrees_batch(["KMS", "HSM"])
    assert nwd_nodes["HSM"]["entity_name"] == "HSM" and nwd_degs["HSM"] == 2
    ewd_edges, ewd_degs = await sg.get_edges_with_degrees_batch(
        [{"src": "KMS", "tgt": "HSM"}]
    )
    assert ("KMS", "HSM") in ewd_edges and ewd_degs[("KMS", "HSM")] == 3
    paths = await sg.get_nodes_edges_paths_batch(["KMS"], max_hops=2, paths_per_seed=4)
    assert paths["KMS"]

    sv = source_graph.SourceVectors(
        [{**n, "id": n["entity_name"]} for n in packed["nodes"]],
        [(n["entity_name"], n["embedding"]) for n in packed["nodes"]],
        SimpleNamespace(
            embedding_func=AsyncMock(
                return_value=np.asarray([[1.0, 0.0]], dtype=np.float32)
            ),
            cosine_better_than_threshold=0.0,
        ),
    )
    hits = await sv.query("KMS", top_k=2, query_embedding=[1.0, 0.0])
    assert hits and hits[0]["entity_name"] == "KMS"
