# SPDX-License-Identifier: Apache-2.0
"""Exercise hybrid reads across Bolt transaction and HTTP boundaries."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from neo4j.exceptions import ClientError, ServiceUnavailable

from flambeau import FlambeauConfig, FlambeauRuntime
from flambeau.db import pool
from flambeau.server import create_app
from flambeau.storage import unified

VECTOR = [1.0, 0.0, 0.0, 0.0]


def _cardinality():
    result = AsyncMock()
    result.single.return_value = {"f_cnt": 16, "ws_cnt": 1000}
    return result


@pytest.mark.parametrize("caller_owned", [True, False])
async def test_one_transaction_includes_both_scoped_fallbacks(
    monkeypatch, caller_owned
):
    tx = AsyncMock()
    tx.run.side_effect = [_cardinality(), AsyncMock(), AsyncMock(), AsyncMock()]
    session = AsyncMock()
    session.begin_transaction.return_value = nullcontext(tx)
    acquire = Mock(return_value=nullcontext(session))
    monkeypatch.setattr(pool, "get_read_session", acquire)

    _, _, stats = await unified.fast_snapshot_search(
        "ws", "main", "atlas", VECTOR, top_k=2, tx=tx if caller_owned else None
    )
    expected = 0 if caller_owned else 1
    assert acquire.call_count == session.begin_transaction.await_count == expected
    probe, hybrid, dense_scan, lexical_scan = [
        call.args[0] for call in tx.run.await_args_list
    ]
    assert "f_cnt" in probe
    assert "vector_search.search" in hybrid and "text_search.search" in hybrid
    assert stats["fallback_dense"] and "cosine_similarity" in dense_scan
    assert stats["fallback_lexical"] and "node.content" in lexical_scan
    tx.commit.assert_not_awaited()
    tx.rollback.assert_not_awaited()
    tx.close.assert_not_awaited()


@pytest.mark.parametrize(
    "query, failing_call, error",
    [
        ("atlas", "f_cnt", ServiceUnavailable("Bolt unavailable")),
        ("!", "vector_search.search", ClientError("HNSW unavailable")),
        ("atlas", "text_search.search", ClientError("Tantivy unavailable")),
    ],
)
async def test_read_error_propagates_and_maps_to_503(
    monkeypatch, query, failing_call, error
):
    async def run(cypher, **params):
        if failing_call in cypher:
            raise error
        assert "f_cnt" in cypher
        return _cardinality()

    tx = SimpleNamespace(run=run)
    monkeypatch.setattr(
        pool, "get_read_session", Mock(side_effect=AssertionError("unexpected session"))
    )
    with pytest.raises(type(error)) as raised:
        await unified.fast_snapshot_search("ws", "main", query, VECTOR, top_k=2, tx=tx)
    assert raised.value is error

    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    monkeypatch.setattr(unified, "read_snapshot", lambda: nullcontext(tx))
    rt = FlambeauRuntime(FlambeauConfig(workspace="ws", embedding_dim=4))
    rt.embed_texts = AsyncMock(return_value=[VECTOR])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(rt)), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v2/retrieve", json={"query": query, "strategy": "fast"}
        )
    assert response.status_code == 503
    assert response.json() == {"detail": "Service unavailable"}


@pytest.mark.integration
@pytest.mark.parametrize("old_id", ["doc-chunk-000", "legacy-id"])
async def test_publish_between_probe_and_hybrid_read_keeps_migrated_snapshot(
    ws, old_id
):
    # Migrate the original document, but keep the duplicate v8 store.
    async with pool.get_session() as session:
        await (
            await session.run(
                f"CREATE (d:`DocStatus_{ws}` {{id:'doc', status:'processed', "
                "chunks_list:$manifest, chunks_count:1})"
                f"-[:MEMBER_OF]->(:`Folder_{ws}` {{id:'main'}}) "
                f"CREATE (:`Vec_{ws}_chunks` {{id:$cid, full_doc_id:'doc', "
                "embedding:$vector, content:'Atlas original'})",
                cid=old_id,
                manifest=json.dumps([old_id]),
                vector=VECTOR,
            )
        ).consume()

    async def embed(texts):
        return [VECTOR for _ in texts]

    config = FlambeauConfig(workspace=ws, default_folder="main", embedding_dim=4)
    async with FlambeauRuntime(config, embed=embed) as runtime:
        publication = None
        probed = False

        try:
            async with unified.read_snapshot() as tx:
                # Commit a real replacement in a second session after the first
                # read, but before either search arm. No timing assumptions.
                async def run(cypher, **params):
                    nonlocal publication, probed
                    if "f_cnt" in cypher:
                        probed = True
                    if "vector_search.search" in cypher:
                        assert probed and publication is None
                        publication = await runtime.ingest_text(
                            "Atlas revised", doc_id="doc"
                        )
                    return await tx.run(cypher, **params)

                dense, lexical, stats = await unified.fast_snapshot_search(
                    ws, "main", "atlas", VECTOR, top_k=2, tx=SimpleNamespace(run=run)
                )
        except ClientError as exc:
            # When the ID changes Memgraph 3.12 can expose a newly indexed
            # node absent from the reader's snapshot. Only that specific
            # error is acceptable, and it must reach the caller.
            assert old_id == "legacy-id"
            assert exc.code == "Memgraph.ClientError.MemgraphError.MemgraphError"
            assert (
                exc.message
                == "Trying to get a property from an object that doesn't exist."
            )
        else:
            assert stats["folder_chunks"] == 1
            for hits in (dense, lexical):
                assert [(h["id"], h["gen"], h["content"]) for h in hits] == [
                    (old_id, "legacy-v8", "Atlas original")
                ]
        assert publication is not None
        dense, lexical, _ = await unified.fast_snapshot_search(
            ws, "main", "atlas", VECTOR, top_k=2
        )
        for hits in (dense, lexical):
            assert [(h["id"], h["gen"], h["content"]) for h in hits] == [
                ("doc-chunk-000", publication["generation"], "Atlas revised")
            ]
