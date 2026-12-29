# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for Flambeau (`flambeau serve|migrate|purge-legacy-stores`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

from .config import resolve_workspace
from .db import pool as _pool
from .schema import purge as purge_mod
from .schema import runner as schema_runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flambeau",
        description="Flambeau — Document-owned graph and hybrid retrieval engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the headless FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    mig = sub.add_parser("migrate", help="Apply idempotent v9 schema migration")
    mig.add_argument("--workspace", default=None)
    mig.add_argument("--default-folder", default="default")

    prg = sub.add_parser(
        "purge-legacy-stores",
        help="Inspect or remove pre-v9 duplicated stores offline",
    )
    prg.add_argument("--workspace", default=None)
    mode = prg.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    prg.add_argument("--confirm", default=None)
    return parser


async def _run_async(args: argparse.Namespace) -> int:
    try:
        ws = args.workspace or resolve_workspace()
        if args.command == "migrate":
            report = await schema_runner.run_migration(
                ws, default_folder=args.default_folder
            )
            print(
                json.dumps(
                    {
                        "workspace": report.workspace,
                        "before": report.before.version,
                        "after": report.after.version,
                        "identity_revision": report.after.identity_revision,
                        "applied": report.applied,
                        "skipped": report.skipped,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "purge-legacy-stores":
            res = await purge_mod.purge_legacy_stores(
                ws, apply=bool(args.apply), confirm=args.confirm
            )
            print(json.dumps(res, indent=2, default=str))
            return 3 if res["blocked"] else 0
        return 2
    finally:
        await _pool.close_driver()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "flambeau.server:create_app",
            factory=True,
            host=args.host,
            port=args.port,
        )
        return 0
    return asyncio.run(_run_async(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
