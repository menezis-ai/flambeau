# SPDX-License-Identifier: Apache-2.0
"""Fit complete evidence records and assign citations after final ranking."""

from collections import Counter
import json


def cite(chunks):
    counts = Counter(
        row["file_path"]
        for row in chunks
        if row.get("file_path") and row["file_path"] != "unknown_source"
    )
    ids = {path: str(i) for i, (path, _) in enumerate(counts.most_common(), 1)}
    return (
        [{"reference_id": number, "file_path": path} for path, number in ids.items()],
        [{**row, "reference_id": ids.get(row.get("file_path"), "")} for row in chunks],
    )


def render_chunks(cited):
    def entry(row):
        data = {"reference_id": row["reference_id"], "content": row["content"]}
        if row.get("content_headings"):
            data["content_headings"] = row["content_headings"]
        return json.dumps(data, ensure_ascii=False)

    return "\n".join(map(entry, cited))


def fit_prefix(rows, encode, limit, render="\n".join):
    if not rows or limit <= 0:
        return []
    if len(encode(render(rows))) <= limit:
        return rows
    lo, hi = 0, len(rows)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if len(encode(render(rows[:mid]))) <= limit:
            lo = mid
        else:
            hi = mid
    return rows[:lo]


def fit_chunks(tokenizer, chunks, limit):
    def render(prefix):
        return render_chunks(cite(prefix)[1])

    return cite(fit_prefix(chunks, tokenizer.encode, limit, render))


def response_data(entities, relations, chunks, references):
    def fields(rows, **defaults):
        return [
            {key: row.get(key, default) for key, default in defaults.items()}
            for row in rows
        ]

    common = dict(
        description="", source_id="", file_path="unknown_source", created_at=""
    )
    return {
        "entities": fields(entities, entity_name="", entity_type="UNKNOWN", **common),
        "relationships": fields(
            relations, src_id="", tgt_id="", keywords="", weight=1.0, **common
        ),
        "chunks": fields(
            chunks, reference_id="", content="", file_path="unknown_source", chunk_id=""
        ),
        "references": references,
    }
