# SPDX-License-Identifier: Apache-2.0
"""Generate or check a versioned API reference for the repository and optional site."""

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path
from unittest.mock import patch

from flambeau import FlambeauConfig, __version__
from flambeau import contracts as c
from flambeau.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def examples():
    # Keep examples executable through the same validators as the endpoints.
    source = c.Source(
        n=1, document_id="atlas", file_path="atlas.md", chunk_id="c1", generation="g1"
    )
    meta = c.QueryMeta(
        strategy_requested="auto",
        strategy_used="fast",
        escalated=False,
        graph=c.GraphStats(
            entity_keys=0,
            relation_keys=0,
            hops=0,
            facts_hydrated=0,
            passages_added=0,
            limited=False,
        ),
        latency_ms=c.Latency(total=12, embedding=2, search=3, llm=5),
        context_tokens=18,
    )
    text = "Atlas uses a battery."
    answer = "Atlas uses a battery [1]."
    search_meta = meta.model_copy(
        update={"latency_ms": c.Latency(total=5, embedding=2, search=3, llm=0)}
    )
    request = c.RetrieveBody(
        query="Atlas", folder="ops", scope=c.ScopeBody(docs=["atlas"])
    ).model_dump(exclude={"include_trace"})
    hits = c.RetrieveResult(
        passages=[c.Passage(n=1, text=text)],
        sources=[source],
        doc_generations={"atlas": "g1"},
        meta=search_meta,
    ).model_dump(exclude_unset=True)
    return {
        "version": __version__,
        "note": "Illustrative values. Send the request object only.",
        "documents": {
            "request": c.DocumentIngestBody(
                text=text, document_id="atlas", folder="ops", file_path="atlas.md"
            ),
            "processed": c.ProcessedDocument(
                document_id="atlas",
                folder="ops",
                status="processed",
                generation="g1",
                chunks=1,
                facts=0,
            ),
            "parked": c.ParkedDocument(
                document_id="atlas", folder="ops", status="parked"
            ),
        },
        "retrieve": {
            "request": request,
            "result": hits,
            "trace_request": c.RetrieveBody(**request, include_trace=True),
            "trace_result": c.RetrieveResult(
                **hits,
                trace=[
                    c.PassageTrace(
                        n=1,
                        dense_rank=1,
                        lexical_rank=1,
                        rrf_rank=1,
                        rrf_score=2 / 11,
                        matched_identifiers=[],
                        selected_by="fast",
                    )
                ],
            ),
            "empty": c.RetrieveResult(
                passages=[],
                sources=[],
                doc_generations={},
                meta=search_meta.model_copy(update={"context_tokens": 0}),
            ).model_dump(exclude_unset=True),
        },
        "answer": {
            "request": c.AnswerBody(query="What powers Atlas?", folder="ops"),
            "result": c.AnswerResult(
                answer=answer, status="grounded", sources=[source], meta=meta
            ),
            "stream_request": c.AnswerBody(
                query="What powers Atlas?", folder="ops", stream=True
            ),
            "events": [
                c.Delta(type="delta", text=answer),
                c.Done(type="done", status="grounded", sources=[source], meta=meta),
            ],
            "conflict_events": [c.ConflictDone()],
        },
        "delete": c.RemovalBody(
            document_id="atlas",
            physically_deleted=True,
            remaining_folders=[],
            hooks_status="ok",
        ),
    }


def encode(data):
    return (
        json.dumps(
            data,
            default=lambda model: model.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail on drift without writing files"
    )
    parser.add_argument(
        "--site", type=Path, help="Path to the flambeau-landing checkout"
    )
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    if version != __version__:
        raise SystemExit("Install this checkout again before exporting its contract")
    with patch.dict(os.environ):
        os.environ.pop("FLAMBEAU_API_KEY", None)
        schema = create_app(config=FlambeauConfig()).openapi()
    files = {
        f"openapi-{version}.json": encode(schema),
        f"examples-{version}.json": encode(examples()),
        "llms.txt": (ROOT / "llms.txt").read_bytes(),
    }
    for name in ("llms.txt", "README.md"):
        if not all(
            file in (ROOT / name).read_text()
            for file in files
            if file.endswith(".json")
        ):
            raise SystemExit(f"{name} must link to the current reference")
    files["contract.json"] = encode(
        {
            "version": version,
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        }
    )
    targets = [ROOT / "docs"]
    if args.site:
        targets.append(args.site.resolve() / "public")
    stale = []
    for target in targets:
        if not target.is_dir():
            raise SystemExit(f"Missing directory {target}")
        for name, data in files.items():
            if target == targets[0] and name == "llms.txt":
                continue
            path = target / name
            if args.check:
                if not path.is_file() or path.read_bytes() != data:
                    stale.append(str(path))
            else:
                path.write_bytes(data)
    if stale:
        raise SystemExit("Stale or missing contract files\n" + "\n".join(stale))
    print(
        "Verified" if args.check else "Exported",
        version,
        "in",
        ", ".join(map(str, targets)),
    )


if __name__ == "__main__":
    main()
