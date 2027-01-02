# SPDX-License-Identifier: Apache-2.0
"""Rehearse irreversible v8 cleanup on isolated Memgraph workspaces."""

import pytest

from flambeau.db import pool
from flambeau.schema import purge, runner

pytestmark = pytest.mark.integration


async def _write(query, **params):
    async with pool.get_session() as session:
        await (await session.run(query, **params)).consume()


async def _legacy_rows(ws):
    ctx = runner.MigrationContext(ws)
    return {
        label: await ctx.read(
            f"MATCH (n:`{label}`) RETURN id(n) AS id, properties(n) AS data ORDER BY id"
        )
        for label in purge.legacy_store_targets(ws)
    }


async def _assert_refused(ws, reason):
    before = await _legacy_rows(ws)
    assert any(before.values())
    preview = await purge.purge_legacy_stores(ws)
    applied = await purge.purge_legacy_stores(
        ws, apply=True, confirm=preview["fingerprint"]
    )
    for report in (preview, applied):
        assert report["blocked"] == {reason: 1}
        assert report["nodes_freed"] == 0
    assert await _legacy_rows(ws) == before


async def _migrate_chunks(ws, *, manifest='["a","b"]', count=2, vector=None):
    await _write(
        f"CREATE (d:`DocStatus_{ws}` {{id:'doc', status:'processed', __graph_deferred:true, "
        "__native_generation:'live', chunks_list:$manifest, chunks_count:$count}) "
        "WITH d UNWIND ['a','b'] AS cid "
        f"CREATE (:`Vec_{ws}_chunks` {{id:cid, full_doc_id:d.id, content:cid, embedding:$vec}}), "
        f"(:`KV_{ws}_text_chunks` {{id:cid, data:'{{}}'}})",
        manifest=manifest,
        count=count,
        vec=vector,
    )
    await runner.run_migration(ws)


@pytest.mark.parametrize("damage", ["staging", "embedding", "content", "duplicate"])
async def test_requires_one_complete_copy_of_each_published_chunk(ws, damage):
    await _migrate_chunks(ws, count=None, vector=[1.0, 0.0, 0.0, 0.0])
    match = f"MATCH (c:`Chunk_{ws}` {{id:'b'}}) "
    if damage == "duplicate":
        # Simulate an interrupted repair with the uniqueness constraint absent.
        await _write(f"DROP CONSTRAINT ON (c:`Chunk_{ws}`) ASSERT c.id IS UNIQUE")
        await _write(match + f"CREATE (other:`Chunk_{ws}`) SET other=properties(c)")
    else:
        mutation = {
            "staging": "SET c.gen='failed'",
            "embedding": "REMOVE c.embedding",
            "content": "REMOVE c.content",
        }[damage]
        await _write(match + mutation)
    await _assert_refused(ws, "missing_v9_chunks")


async def test_empty_manifest_cannot_discard_legacy_vectors(ws):
    await _migrate_chunks(ws, manifest="[]", count=0)
    await _assert_refused(ws, "missing_v9_chunks")


async def test_count_only_external_vectors_can_be_purged_twice(ws):
    await _migrate_chunks(ws, manifest=None)
    for expected in (4, 0):
        preview = await purge.purge_legacy_stores(ws)
        assert not preview["blocked"]
        report = await purge.purge_legacy_stores(
            ws, apply=True, confirm=preview["fingerprint"]
        )
        assert report["nodes_freed"] == expected


@pytest.mark.parametrize(
    "damage",
    ["owner", "generation", "ambiguous", "interrupted"],
)
async def test_external_vector_exception_requires_a_matching_legacy_chunk(ws, damage):
    await _migrate_chunks(ws)
    mutation = {
        "owner": "SET v.full_doc_id='other'",
        "generation": "SET v.__native_generation='stale'",
        "ambiguous": f"CREATE (:`Vec_{ws}_chunks` {{id:'b', full_doc_id:'doc', embedding:[1.0,0.0,0.0,0.0]}})",
        "interrupted": "DETACH DELETE v",
    }[damage]
    await _write(f"MATCH (v:`Vec_{ws}_chunks` {{id:'b'}}) " + mutation)
    await _assert_refused(ws, "missing_v9_chunks")


@pytest.mark.parametrize("marker", ["absent", "genless"])
async def test_migration_without_a_usable_fact_marker_preserves_fact_and_kv(ws, marker):
    await _write(
        f"CREATE (:`DocStatus_{ws}` {{id:'doc', status:'processed', __graph_deferred:false}}), "
        f"(:`SourceGraphFact_{ws}` {{doc_id:'doc', gen:'fg', kind:'node', name:'Atlas'}}), "
        f"(:`KV_{ws}_source_graph` {{id:'doc', data:'{{}}'}})"
    )
    if marker == "genless":
        await _write(f"CREATE (:`SourceGraphIndex_{ws}` {{id:'doc', facts:1}})")
    await runner.run_migration(ws)
    await _assert_refused(ws, "missing_v9_facts")


@pytest.mark.parametrize("evidence", ["kv", "fact", "marker"])
async def test_legacy_graph_without_deferred_flag_still_needs_fact_metadata(
    ws, evidence
):
    legacy = {
        "kv": f"(:`KV_{ws}_source_graph` {{id:'doc', data:'{{}}'}})",
        "fact": f"(:`SourceGraphFact_{ws}` {{doc_id:'doc', gen:'fg', kind:'node'}})",
        "marker": f"(:`SourceGraphIndex_{ws}` {{id:'doc', facts:1}})",
    }
    await _write(
        f"CREATE (:`DocStatus_{ws}` {{id:'doc', status:'processed'}}), {legacy[evidence]}"
    )
    await runner.run_migration(ws)
    await _assert_refused(ws, "missing_v9_facts")


@pytest.mark.parametrize(
    "damage",
    [
        "REMOVE d.facts_gen",
        "REMOVE d.facts_count",
        "SET m.facts=1",
        "SET d.facts_count=1",
    ],
)
async def test_fact_metadata_and_marker_must_agree_with_published_rows(ws, damage):
    await _write(
        f"CREATE (:`DocStatus_{ws}` {{id:'doc', status:'processed', __graph_deferred:false}}), "
        f"(:`SourceGraphIndex_{ws}` {{id:'doc', gen:'fg', facts:0}})"
    )
    await runner.run_migration(ws)
    assert not (await purge.purge_legacy_stores(ws))["blocked"]
    await _write(f"MATCH (d:`DocStatus_{ws}`), (m:`SourceGraphIndex_{ws}`) " + damage)
    await _assert_refused(ws, "missing_v9_facts")
