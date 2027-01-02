# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for the HTTP service, MCP adapter and maintenance tools."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence

from .config import resolve_workspace
from .db import pool as _pool
from .schema import purge as purge_mod
from .schema import runner as schema_runner
from .spi import PluginRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flambeau",
        description="Flambeau — Document-owned graph and hybrid retrieval engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the headless FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    sub.add_parser(
        "mcp",
        help="Serve read-only retrieval and answer tools over stdio",
        description=(
            "Connect to an existing service over HTTP. Set FLAMBEAU_BASE_URL "
            "and FLAMBEAU_MCP_FOLDER, plus FLAMBEAU_API_KEY for keyed services."
        ),
    )

    mig = sub.add_parser("migrate", help="Apply idempotent v9 schema migration")
    mig.add_argument("--workspace", default=None)
    mig.add_argument(
        "--default-folder", default=os.getenv("FLAMBEAU_DEFAULT_FOLDER", "default")
    )
    mig.add_argument(
        "--recover-lease",
        metavar="OWNER",
        help="Offline only: replace a stopped schema holder matching this exact owner ID",
    )
    for command in (serve, mig):
        command.add_argument(
            "--discover-plugins",
            action="store_true",
            help="Load trusted installed entry points from flambeau.plugins",
        )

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
        ws = args.workspace if args.workspace is not None else resolve_workspace()
        if args.command == "migrate":
            report = await schema_runner.run_migration(
                ws,
                default_folder=args.default_folder,
                plugins=PluginRegistry.discover() if args.discover_plugins else None,
                recover_lease=args.recover_lease,
            )
            print(
                json.dumps(
                    {
                        "workspace": report.workspace,
                        "before": report.before.version,
                        "after": report.after.version,
                        "identity_revision": report.after.identity_revision,
                        "embedding_dim": report.embedding_dim,
                        "applied": report.applied,
                        "history": report.after.applied,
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


def create_discovered_app():
    """Uvicorn factory used only with --discover-plugins."""
    from .server import create_app

    return create_app(plugins=PluginRegistry.discover())


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            (
                "flambeau.cli:create_discovered_app"
                if args.discover_plugins
                else "flambeau.server:create_app"
            ),
            factory=True,
            host=args.host,
            port=args.port,
        )
        return 0
    try:
        if args.command == "mcp":
            from .mcp import run_stdio

            run_stdio()
            return 0
        return asyncio.run(_run_async(args))
    except (
        schema_runner.SchemaLeaseBusy,
        schema_runner.SchemaOutOfDate,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
