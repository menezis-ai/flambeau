# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for live tests on a disposable Memgraph instance."""

from uuid import uuid4

import pytest


@pytest.fixture
def workspace(monkeypatch):
    ws = f"test_{uuid4().hex[:12]}"
    monkeypatch.setenv("FLAMBEAU_WORKSPACE", ws)
    monkeypatch.setenv("FLAMBEAU_DEFAULT_FOLDER", "main")
    monkeypatch.setenv("FLAMBEAU_VECTOR_INDEX_CAPACITY", "256")
    monkeypatch.setenv("EMBEDDING_DIM", "4")
    monkeypatch.delenv("FLAMBEAU_API_KEY", raising=False)
    return ws


@pytest.fixture
async def ws(workspace):
    """Clean up live fixtures before closing the driver tied to this event loop."""
    from test_memgraph_integration import _wipe_workspace

    from flambeau.db import pool

    try:
        yield workspace
    finally:
        try:
            await _wipe_workspace(workspace)
        finally:
            await pool.close_driver()
