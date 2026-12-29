# SPDX-License-Identifier: Apache-2.0
"""Best-effort cleanup of uploaded source files after ingestion.

enterprise deployments must not retain imported source documents on disk once the
document has reached Flambeau's terminal processed state. The only allowed
cleanup scope is the configured ``INPUT_DIR`` tree; ``file_path`` values stored
in DocStatus are user-controlled metadata and must never delete arbitrary paths.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import re
import shutil
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from .upload_paths import canonicalize_parser_hinted_basename

logger = logging.getLogger(__name__)
PARSED_DIR_NAME = "__parsed__"


_worker_workspace = ContextVar("flambeau_input_workspace", default=None)


@contextmanager
def input_workspace(workspace):
    """Native uploads use the runtime's physical workspace even without WORKSPACE."""
    from ..config import validate_identifier

    token = _worker_workspace.set(validate_identifier(workspace, "workspace"))
    try:
        yield
    finally:
        _worker_workspace.reset(token)


def configured_input_dir() -> Path:
    return Path(os.getenv("INPUT_DIR", "").strip() or Path.cwd() / "inputs")


def _workspace_subdirectory() -> str:
    """The upload subdirectory Flambeau derives from ``WORKSPACE``, or "".

    Mirrors the two upstream steps exactly, because cleanup must target the
    directory the upload actually wrote to:

    - ``api/config.py``: ``args.workspace = get_env_value("WORKSPACE", "")``,
      then ``re.sub(r"[^a-zA-Z0-9_]", "_", ...)``;
    - ``api/routers/document_routes.py``: ``self.input_dir =
      self.base_input_dir / workspace`` when that workspace is non-empty.

    Deliberately NOT ``_constants.resolve_workspace()``: that resolver prefers
    ``MEMGRAPH_WORKSPACE`` and falls back to ``"base"``, so it can name a
    directory no upload ever used. The storage label and the upload directory
    are two different things.

    The raw value is sanitized WITHOUT stripping it first: upstream does not
    strip either (``utils.get_env_value`` only strips on the ``bool`` branch),
    so surrounding whitespace becomes an underscore and is part of the
    directory name. ``WORKSPACE=" kb1"`` writes uploads to ``_kb1``; stripping
    here would aim the sweep at ``kb1``, which no upload ever wrote to — the
    exact silent failure this module was fixed for.

    Reads the environment only. An explicit ``--workspace`` argument wins
    upstream and must agree with ``WORKSPACE``
    (``docs/operations/workspace-upgrade-recovery.md``).
    """
    raw = os.getenv("WORKSPACE", "")
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw) if raw else ""


def cleanup_roots() -> list[Path]:
    """Input trees a cleanup may delete under, most specific first.

    The workspace subdirectory is where current uploads land. The base is kept
    as a second root so a deployment that ran without ``WORKSPACE`` — or that
    still holds files written before one was set — is still cleaned. Each root
    confines its own candidates, so a sweep never descends into a SIBLING
    workspace's directory.
    """
    base = configured_input_dir().resolve()
    workspace = _worker_workspace.get() or _workspace_subdirectory()
    if not workspace or (base / workspace).is_symlink():
        return [base]
    return [base / workspace, base]


def _status_value(props: Mapping[str, Any]) -> str:
    raw = props.get("status")
    if raw is None:
        return ""
    value = getattr(raw, "value", raw)
    return str(value or "").strip().lower()


def _is_policy_rejected_failure(props: Mapping[str, Any]) -> bool:
    """Return True when a failed DocStatus row was permanently rejected by policy.

    Policy rejections (MIP classification gate or vision policy gate) are
    terminal governance blocks, not transient technical errors that
    ``reprocess_failed`` should retry; their uploaded source files (notably
    C3/C4 classified documents) must not remain on disk.
    """
    metadata = props.get("metadata")
    if isinstance(metadata, str) and metadata.strip():
        try:
            metadata = json.loads(metadata)
        except (ValueError, TypeError):
            metadata = None
    if (
        isinstance(metadata, Mapping)
        and metadata.get("classification_rejected") is True
    ):
        return True

    error_msg = props.get("error_msg")
    # Deterministic verdict prefixes emitted by _vision.py and mirrored in
    # policy rejection prefixes kept in sync with downstream clients.
    # Keep these three sites in sync if the reason prefixes change. Technical
    # errors (vision-timeout:, vision-error:, etc.) stay retryable.
    if isinstance(error_msg, str) and error_msg.strip().startswith(
        ("image-dropped:", "vision-size-limit:", "vision-prefilter:")
    ):
        return True

    return False


def should_cleanup_import(props: Mapping[str, Any]) -> bool:
    """Return True when a DocStatus row represents a terminal import state."""
    if not props.get("file_path"):
        return False
    status = _status_value(props)
    return status == "processed" or (
        status == "failed" and _is_policy_rejected_failure(props)
    )


async def cleanup_processed_imports(props_list: list[dict[str, Any]]) -> None:
    """Delete uploaded sources for processed or policy-rejected DocStatus rows, best effort."""
    file_paths = [
        str(props["file_path"]) for props in props_list if should_cleanup_import(props)
    ]
    if not file_paths:
        return
    await asyncio.to_thread(_cleanup_many_sync, file_paths)


async def cleanup_import_paths(file_paths: list[str]) -> None:
    """Delete known import paths after a successful physical document delete.

    Unlike :func:`cleanup_processed_imports`, this entry point is intentionally
    status-agnostic: the DocStatus row no longer exists after the cascade.  The
    same INPUT_DIR confinement and canonical-name handling still apply.
    """
    paths = [str(path) for path in file_paths if str(path).strip()]
    if paths:
        await asyncio.to_thread(_cleanup_many_sync, paths)


def _cleanup_many_sync(file_paths: list[str]) -> None:
    roots = cleanup_roots()
    for file_path in dict.fromkeys(file_paths):
        removed = 0
        # One try PER ROOT: a failure on the workspace root must not cancel the
        # base root (the legacy-orphan catcher), and a removal that already
        # happened must still be logged — on a module whose contract is
        # non-retention, an untraced deletion is the worst outcome.
        for root in roots:
            try:
                removed += _cleanup_one_sync(root, file_path)
            except Exception as exc:  # pragma: no cover - defensive IO guard
                logger.warning(
                    "Flambeau import cleanup failed for %s under %s: %s",
                    Path(file_path).name,
                    root,
                    exc,
                )
        if removed:
            logger.info(
                "Flambeau import cleanup removed %d file/artifact(s) for %s",
                removed,
                Path(file_path).name,
            )


def _cleanup_one_sync(base: Path, file_path: str) -> int:
    removed = 0
    seen: set[Path] = set()
    for candidate in _candidate_paths(base, file_path):
        resolved = _confined(candidate, base)
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.exists() and not resolved.is_symlink():
            continue
        if resolved.is_dir():
            # Only parser sidecar directories under __parsed__ are removable.
            # An upload is always a FILE, so a directory that matched by
            # canonical name is someone else's: now that the sweep runs inside
            # the workspace tree, its entries include Flambeau's own
            # ``__parsed__`` / legacy ``__enqueued__`` directories, and the
            # base root lists every SIBLING workspace directory. A document
            # named after one of those would otherwise rmtree it.
            if resolved.parent != (base / PARSED_DIR_NAME).resolve():
                continue
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
        removed += 1
    return removed


def _candidate_paths(base: Path, file_path: str) -> list[Path]:
    raw = Path(str(file_path))
    if raw.is_absolute() and _confined(raw, base) is None:
        return []
    basename = raw.name
    names = _cleanup_names(basename)
    parsed_root = base / PARSED_DIR_NAME

    candidates: list[Path] = []
    if raw.is_absolute():
        # Absolute DocStatus paths are allowed only when the confinement check
        # below proves they live under INPUT_DIR. Older cleanup skipped this
        # exact path and could leave a same-name upload blocker behind.
        candidates.append(raw)
    else:
        candidates.append(base / raw)
    candidates.extend(base / name for name in names)
    candidates.extend(parsed_root / name for name in names)
    candidates.extend(parsed_root / f"{name}.parsed" for name in names)
    candidates.extend(_canonical_name_matches(base, names))
    candidates.extend(_canonical_name_matches(parsed_root, names))

    # Flambeau may add suffixes to sidecar directories on collision. Limit the
    # sweep to the exact parser-artifact prefix under INPUT_DIR/__parsed__.
    if parsed_root.exists():
        for name in names:
            prefix = f"{name}.parsed"
            candidates.extend(parsed_root.glob(f"{glob.escape(prefix)}_*"))
    return candidates


def _canonical_name_matches(root: Path, names: list[str]) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    targets = {cleanup_name for name in names for cleanup_name in _cleanup_names(name)}
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    return [
        entry
        for entry in entries
        if any(cleanup_name in targets for cleanup_name in _cleanup_names(entry.name))
    ]


def _cleanup_names(basename: str) -> list[str]:
    return list(
        dict.fromkeys(
            name
            for name in (
                basename,
                canonicalize_parser_hinted_basename(basename),
                _strip_final_parser_hint(basename),
            )
            if name
        )
    )


def _strip_final_parser_hint(basename: str) -> str:
    return re.sub(r"\.\[[^\]/]+\](\.[^./\\]+)$", r"\1", basename, count=1)


def _confined(path: Path, base: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return None
    # ``resolved == base`` is refused (audit 2026-08-06, R-01): the cleanup
    # targets artifacts UNDER the input tree, never the tree itself — a
    # ``file_path`` of "." or INPUT_DIR would otherwise rmtree the whole
    # directory. The confinement must be intrinsically safe rather than rely
    # on upstream path normalization (which currently blocks this input).
    return resolved if base in resolved.parents else None
