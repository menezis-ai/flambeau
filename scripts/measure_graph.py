# SPDX-License-Identifier: Apache-2.0
"""Time synthetic retrieval on an empty, disposable Memgraph 3.12.0 instance.

Start the disposable container described in CONTRIBUTING.md. Before running
other examples or tests, run this from a checkout with Flambeau installed.

    MEMGRAPH_URI=bolt://127.0.0.1:17687 python scripts/measure_graph.py --disposable

The fixture remains in the temporary container. Stop and discard it after
the measurement. No external model is used. This is a timing probe, not a
test of retrieval quality or a performance guarantee.
"""

import argparse
import asyncio
import json
import os
import re
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from flambeau import FlambeauConfig, FlambeauRuntime
from flambeau.db import pool
from flambeau.storage import unified


async def seed(ws):
    """Create one chunk, four entities and four relations per document."""
    async with pool.get_session() as session:
        for start in range(0, 2000, 200):
            result = await session.run(
                f"MATCH (f:`Folder_{ws}` {{id:$ws}}) WITH f UNWIND range($start,$stop) AS i "
                "WITH f,i,'doc'+toString(i) AS did,'chunk'+toString(i) AS cid "
                f"CREATE (d:`DocStatus_{ws}` {{id:did,file_path:did,status:'processed',facts_gen:'gen',"
                "facts_count:8,__native_generation:'gen'})-[:MEMBER_OF]->(f) "
                f"CREATE (:`Chunk_{ws}` {{id:cid,doc_id:did,gen:'gen',content:'Code AX-'+toString(i),"
                "file_path:did,embedding:[1.0,0.0,0.0,0.0]}) "
                "WITH did,cid,i UNWIND range(1,4) AS j "
                "WITH did,cid,i,j,'a'+did+toString(j) AS a,'b'+did+toString(j) AS b "
                f"CREATE (:`FactEntity_{ws}` {{id:a,doc_id:did,gen:'gen',name:a,source_id:cid,"
                "rank_id:a,weight:1.0,norm:1.0,embedding:[1.0,0.0,0.0,0.0]}) "
                f"CREATE (:`FactRelation_{ws}` {{id:b,doc_id:did,gen:'gen',src:a,tgt:b,source_id:cid,"
                "rank_id:b,weight:1.0,norm:1.0,embedding:[1.0,0.0,0.0,0.0]}) "
                "RETURN count(*) AS created",
                ws=ws,
                start=start,
                stop=start + 199,
            )
            row = await result.single()
            await result.consume()
            if not row or row["created"] != 800:
                raise RuntimeError("Unexpected fixture size")


async def measure(runtime):
    graph, rank = unified.graph_snapshot_search, unified.rank_facts_v9
    preparation = []
    started = 0.0

    async def timed_graph(*args, **kwargs):
        nonlocal started
        started = perf_counter()
        return await graph(*args, **kwargs)

    async def timed_rank(*args, **kwargs):
        if args[2] == "node":
            preparation.append((perf_counter() - started) * 1000)
            if len(args[1]) != 2000:
                raise RuntimeError("Unexpected graph scope")
        return await rank(*args, **kwargs)

    with (
        patch.object(unified, "graph_snapshot_search", timed_graph),
        patch.object(unified, "rank_facts_v9", timed_rank),
    ):
        for mode in ("fast", "auto", "deep"):
            preparation.clear()
            durations = []
            for _ in range(4):
                result = await runtime.retrieve("AX-1042", strategy=mode, top_k=8)
                meta = result["meta"]
                durations.append(meta["latency_ms"]["search"])
            if len(preparation) != (4 if mode == "deep" else 0):
                raise RuntimeError(f"Unexpected graph ranking for {mode}")
            print(
                json.dumps(
                    {
                        "requested": mode,
                        "used": meta["strategy_used"],
                        "graph": meta["graph"],
                        "search_ms_after_warmup": durations[1:],
                        "median_search_ms": median(durations[1:]),
                        "median_graph_preparation_ms": (
                            median(preparation[1:]) if preparation else None
                        ),
                    }
                )
            )


async def run():
    async def embed(texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    try:
        async with pool.get_read_session() as session:
            result = await session.run("MATCH (n) RETURN 1 AS present LIMIT 1")
            if await result.single():
                raise SystemExit("Use a fresh, empty Memgraph container")
        ws = "bench_" + uuid4().hex[:8]
        config = FlambeauConfig(workspace=ws, default_folder=ws, embedding_dim=4)
        async with FlambeauRuntime(config, embed=embed) as runtime:
            await seed(ws)
            await measure(runtime)
    finally:
        await pool.close_driver()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--disposable",
        action="store_true",
        required=True,
        help="Confirm that this database can be discarded",
    )
    parser.parse_args()
    uri = os.environ.get("MEMGRAPH_URI", "")
    match = re.fullmatch(r"bolt://127\.0\.0\.1:([1-9][0-9]{0,4})", uri)
    if not match or int(match[1]) == 7687 or int(match[1]) > 65535:
        parser.error(
            "Set MEMGRAPH_URI to a disposable loopback Bolt port other than 7687"
        )
    os.environ.update(FLAMBEAU_VECTOR_INDEX_CAPACITY="16384", EMBEDDING_DIM="4")
    asyncio.run(run())


if __name__ == "__main__":
    main()
