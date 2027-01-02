# SPDX-License-Identifier: Apache-2.0
"""Live v8 fact migration and multi-document graph reads on Memgraph."""

import pytest

from flambeau.db import pool
from flambeau.schema import runner
from flambeau.storage import source_graph_index, unified

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "kind,label",
    [("node", unified.fact_entity_label), ("edge", unified.fact_relation_label)],
)
async def test_migration_recomputes_only_missing_fact_norms(ws, kind, label):
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (:`DocStatus_{ws}` {{id:'doc',status:'processed'}}), "
                f"(:`SourceGraphIndex_{ws}` {{id:'doc',gen:'g',version:2,facts:3}}) "
                "WITH 1 AS dummy UNWIND $rows AS row "
                f"CREATE (:`SourceGraphFact_{ws}` {{doc_id:'doc', gen:'g', kind:$kind, "
                "source_id:row.id, name:'A', src:'A', tgt:'B', "
                "embedding:row.embedding, norm:row.norm})",
                kind=kind,
                rows=[
                    {"id": "missing", "embedding": [3.0, 4.0, 0.0, 0.0], "norm": None},
                    {"id": "absent", "embedding": None, "norm": None},
                    {"id": "zero", "embedding": [1.0, 0.0, 0.0, 0.0], "norm": 0.0},
                ],
            )
        ).consume()

    await runner.run_migration(ws)
    facts = await runner.MigrationContext(ws).read(
        f"MATCH (d:`DocStatus_{ws}` {{id:'doc'}}), (f:`{label(ws)}` {{doc_id:d.id}}) "
        "WHERE f.gen = d.facts_gen AND d.facts_count = 3 "
        "RETURN f.source_id AS id, f.norm AS norm ORDER BY id"
    )
    assert facts == [
        {"id": "absent", "norm": 0.0},
        {"id": "missing", "norm": 5.0},
        {"id": "zero", "norm": 0.0},
    ]


@pytest.mark.parametrize("v9_docs", [0, 1, 2], ids=["legacy", "mixed", "v9"])
async def test_topology_and_hydration_across_documents(ws, v9_docs):
    await runner.run_migration(ws)
    ids = ["d1", "d2"]
    # Store each document in only one layout so an incorrect route loses a hit.
    async with pool.get_session() as session:
        await (
            await session.run(
                "UNWIND $ids AS id "
                f"CREATE (:`DocStatus_{ws}` {{id:id,status:'processed'}}) "
                "WITH id WHERE id IN $legacy "
                f"CREATE (:`SourceGraphFact_{ws}` {{doc_id:id,gen:'g',source_id:id+'-chunk', "
                "kind:'node',rank_id:'A',name:'A',weight:1.0}), "
                f"(:`SourceGraphFact_{ws}` {{doc_id:id,gen:'g',source_id:id+'-chunk', "
                "kind:'edge',rank_id:'A|B',src:'A',tgt:'B',weight:2.0})",
                ids=ids,
                legacy=ids[v9_docs:],
            )
        ).consume()
    for doc in ids[:v9_docs]:
        chunk = doc + "-chunk"
        await unified.write_facts_v9(
            ws,
            doc,
            "g",
            entities=[{"name": "A", "source_id": chunk}],
            relations=[{"src": "A", "tgt": "B", "weight": 2.0, "source_id": chunk}],
        )
    docs = [
        {"id": doc, "gen": "g", "chunks": [doc + "-chunk"], "v9": i < v9_docs}
        for i, doc in enumerate(ids)
    ]
    rows = await source_graph_index.topology(ws, docs)
    assert sorted((r["doc_id"], r["kind"], r["weight"]) for r in rows) == [
        ("d1", "edge", 2.0),
        ("d1", "node", 1.0),
        ("d2", "edge", 2.0),
        ("d2", "node", 1.0),
    ]
    for kind, key in [("node", "A"), ("edge", "A|B")]:
        facts = await source_graph_index.hydrate(
            ws, docs, kind, [key], per_key=2, total=2
        )
        assert sorted((f["doc_id"], f["source_id"]) for f in facts[key]) == [
            ("d1", "d1-chunk"),
            ("d2", "d2-chunk"),
        ]
