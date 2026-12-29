# SPDX-License-Identifier: Apache-2.0
"""Bounded traversal and deterministic ranking of projected evidence."""

import math

from ..config import get_env as _get_env

_GRAPH_MAX_HOPS_ENV = "FLAMBEAU_GRAPH_MAX_HOPS"
_GRAPH_PATHS_PER_SEED_ENV = "FLAMBEAU_GRAPH_PATHS_PER_SEED"
_GRAPH_HOP_PENALTY_ENV = "FLAMBEAU_GRAPH_HOP_PENALTY"
_GRAPH_MAX_WIDTH_ENV = "FLAMBEAU_GRAPH_MAX_NEIGHBORS"
_GRAPH_MAX_EXPANSIONS_ENV = "FLAMBEAU_GRAPH_MAX_EXPANSIONS"
_DEFAULT_GRAPH_MAX_HOPS = 2
_MAX_GRAPH_MAX_HOPS = 3
_DEFAULT_GRAPH_PATHS_PER_SEED = 20
_MAX_GRAPH_PATHS_PER_SEED = 100
_DEFAULT_GRAPH_HOP_PENALTY = 0.15
_DEFAULT_GRAPH_MAX_WIDTH = 64
_MAX_GRAPH_MAX_WIDTH = 100_000
_DEFAULT_GRAPH_MAX_EXPANSIONS = 2048
_MAX_GRAPH_MAX_EXPANSIONS = 1_000_000


def _bounded_graph_int(value, *, name: str, minimum: int, maximum: int) -> int:
    """Validate a traversal integer without accepting bool as an integer."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}"
        ) from exc
    if str(value).strip() != str(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return parsed


def _bounded_graph_float(value, *, name: str, minimum: float, maximum: float) -> float:
    """Validate a finite traversal coefficient in a documented closed range."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be between {minimum} and {maximum}") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


def _graph_width() -> int:
    """Edges kept per expanded node (width of the bounded planner)."""
    return _bounded_graph_int(
        _get_env(_GRAPH_MAX_WIDTH_ENV, str(_DEFAULT_GRAPH_MAX_WIDTH)),
        name=_GRAPH_MAX_WIDTH_ENV,
        minimum=1,
        maximum=_MAX_GRAPH_MAX_WIDTH,
    )


def _graph_max_expansions() -> int:
    """Trails the planner may materialise across the whole batch."""
    return _bounded_graph_int(
        _get_env(_GRAPH_MAX_EXPANSIONS_ENV, str(_DEFAULT_GRAPH_MAX_EXPANSIONS)),
        name=_GRAPH_MAX_EXPANSIONS_ENV,
        minimum=1,
        maximum=_MAX_GRAPH_MAX_EXPANSIONS,
    )


def _graph_traversal_config(
    *,
    max_hops=None,
    paths_per_seed=None,
    hop_penalty=None,
) -> tuple[int, int, float]:
    """Resolve and validate the bounded graph-traversal controls.

    Explicit arguments are primarily useful to storage-level callers and
    tests.  The Flambeau hot path uses the corresponding ``FLAMBEAU_GRAPH_*``
    environment variables.
    """
    max_hops = (
        _get_env(_GRAPH_MAX_HOPS_ENV, str(_DEFAULT_GRAPH_MAX_HOPS))
        if max_hops is None
        else max_hops
    )
    paths_per_seed = (
        _get_env(_GRAPH_PATHS_PER_SEED_ENV, str(_DEFAULT_GRAPH_PATHS_PER_SEED))
        if paths_per_seed is None
        else paths_per_seed
    )
    hop_penalty = (
        _get_env(_GRAPH_HOP_PENALTY_ENV, str(_DEFAULT_GRAPH_HOP_PENALTY))
        if hop_penalty is None
        else hop_penalty
    )
    return (
        _bounded_graph_int(
            max_hops,
            name=_GRAPH_MAX_HOPS_ENV,
            minimum=1,
            maximum=_MAX_GRAPH_MAX_HOPS,
        ),
        _bounded_graph_int(
            paths_per_seed,
            name=_GRAPH_PATHS_PER_SEED_ENV,
            minimum=1,
            maximum=_MAX_GRAPH_PATHS_PER_SEED,
        ),
        _bounded_graph_float(
            hop_penalty,
            name=_GRAPH_HOP_PENALTY_ENV,
            minimum=0.0,
            maximum=1.0,
        ),
    )


def _graph_candidate_key(metadata: dict) -> tuple:
    """Lower key wins when one edge is discovered through several paths."""
    return (
        -float(metadata["graph_path_score"]),
        int(metadata["graph_hops"]),
        int(metadata["graph_path_hops"]),
        str(metadata["graph_seed"]),
        str(metadata["graph_path_key"]),
    )


def _graph_relation_sort_key(relation: dict) -> tuple:
    """Deterministic retrieval order with explicit topology evidence first.

    Multi-hop results are ranked by the bounded path score, then by nearest
    discovery hop, total path length, scoped degree, stored edge weight, and
    finally the canonical endpoint pair.  Legacy backends without path
    metadata preserve Flambeau's degree-then-weight ordering.
    """
    pair = tuple(relation["src_tgt"])
    if relation.get("graph_path_score") is not None:
        return (
            0,
            -float(relation["graph_path_score"]),
            int(relation["graph_hops"]),
            int(relation["graph_path_hops"]),
            -float(relation["rank"]),
            -float(relation["weight"]),
            pair,
        )
    # Same 7-slot shape as above: neutral constants pad the path-metadata
    # slots so legacy tuples still order by (rank, weight, pair) among
    # themselves while the leading 1 keeps them after any path-scored tuple.
    return (
        1,
        0.0,
        0,
        0,
        -float(relation["rank"]),
        -float(relation["weight"]),
        pair,
    )


def _edge_metadata_from_paths(node_names, batch_paths_dict) -> dict:
    """Keep the best-path metadata per canonical edge pair (lower key wins)."""
    edge_metadata: dict[tuple[str, str], dict] = {}
    for node_name in node_names:
        for traversal in batch_paths_dict.get(node_name, []):
            raw_edge = traversal.get("edge")
            if not isinstance(raw_edge, (list, tuple)) or len(raw_edge) != 2:
                continue
            pair = tuple(sorted(raw_edge))
            metadata = {
                "graph_seed": traversal["seed"],
                "graph_hops": int(traversal["discovery_hop"]),
                "graph_path_hops": int(traversal["path_hops"]),
                "graph_path_score": float(traversal["path_score"]),
                "graph_path_key": traversal["path_key"],
            }
            current = edge_metadata.get(pair)
            if current is None or _graph_candidate_key(metadata) < _graph_candidate_key(
                current
            ):
                edge_metadata[pair] = metadata
    return edge_metadata
