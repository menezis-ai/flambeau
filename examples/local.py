# SPDX-License-Identifier: Apache-2.0
"""Run against a disposable Memgraph. No model, network API or token required."""

import asyncio
import os

from flambeau import FlambeauConfig, FlambeauRuntime

# Reserve a separate workspace for this four-dimensional toy index.
os.environ.setdefault("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")


async def embed(texts: list[str]) -> list[list[float]]:
    """One feature per keyword and a bias. Only useful for this example."""
    return [
        [float(word in text.lower()) for word in ("atlas", "orion", "battery")] + [1.0]
        for text in texts
    ]


async def main():
    config = FlambeauConfig(workspace="example_local", embedding_dim=4)
    async with FlambeauRuntime(config, embed=embed) as engine:
        record = await engine.ingest_text(
            "Atlas uses a battery.", doc_id="atlas", file_path="atlas.md"
        )
        print(record["status"])
        result = await engine.retrieve("Atlas", strategy="fast")
        for passage, source in zip(result["passages"], result["sources"], strict=True):
            print(source["file_path"], passage["text"])
        if not result["passages"]:
            print("No matching passages")


if __name__ == "__main__":
    asyncio.run(main())
