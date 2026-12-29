# SPDX-License-Identifier: Apache-2.0
"""Resolve original extraction evidence from each requested chunk's cache manifest."""


async def _load_extractions(cache, keys):
    entries = {}
    for key, row in zip(keys, await cache.get_by_ids(keys)):
        if isinstance(row, dict) and row.get("cache_type") == "extract":
            content = row.get("return")
            timestamp = row.get("create_time", 0)
            if isinstance(content, str) and isinstance(timestamp, int):
                entries[key] = (content, timestamp)
    return entries


async def read_cached_extractions(cache, chunk_ids, text_chunks_storage):
    """Return extraction results and provenance rows in the native rebuild shape."""
    requested = list(chunk_ids)
    chunks = {
        chunk_id: row
        for chunk_id, row in zip(
            requested, await text_chunks_storage.get_by_ids(requested)
        )
        if isinstance(row, dict) and row
    }
    manifests = {}
    for chunk_id, row in chunks.items():
        keys = row.get("llm_cache_list")
        if isinstance(keys, list):
            manifests[chunk_id] = dict.fromkeys(
                key for key in keys if isinstance(key, str)
            )

    keys = list(dict.fromkeys(key for refs in manifests.values() for key in refs))
    if not keys:
        return {}, chunks
    entries = await _load_extractions(cache, keys)

    # A prompt digest can be shared. The cache row's chunk_id identifies one
    # writer; only the current chunk's manifest establishes its own reference.
    results = {}
    for chunk_id, refs in manifests.items():
        evidence = [entries[key] for key in refs if key in entries]
        if evidence:
            results[chunk_id] = sorted(evidence, key=lambda item: item[1])
    return dict(sorted(results.items(), key=lambda item: item[1][0][1])), chunks
