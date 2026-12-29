# SPDX-License-Identifier: Apache-2.0
"""Parameterized Cypher scope filters with strict ScopePredicatePlugin validation."""

from __future__ import annotations

from typing import Any

from ..config import RetrievalFilters, resolve_document_filter_paths
from ..spi import PluginRegistry

_CYPHER_AND = " AND "


def doc_conditions_single(
    filters: RetrievalFilters,
    params: dict[str, Any],
    *,
    folder: str | None = None,
    plugins: PluginRegistry | None = None,
) -> list[str]:
    conds: list[str] = []
    if filters.has_property:
        if filters.property_doc_ids is None:
            raise ValueError("Property candidates must be resolved before retrieval")
        params["property_doc_ids"] = sorted(filters.property_doc_ids)
        conds.append("d.id IN $property_doc_ids")
    if filters.doc_all:
        params["doc_all_terms"] = [
            {"id": term, "paths": resolve_document_filter_paths(term)}
            for term in sorted(filters.doc_all)
        ]
        conds.append(
            "all(__x IN $doc_all_terms WHERE __x.id = d.id "
            "OR coalesce(d.file_path, '') IN __x.paths)"
        )
    if filters.doc_any:
        params["doc_any"] = sorted(filters.doc_any)
        params["doc_any_paths"] = sorted(
            {
                path
                for term in filters.doc_any
                for path in resolve_document_filter_paths(term)
            }
        )
        conds.append(
            "(d.id IN $doc_any OR coalesce(d.file_path, '') IN $doc_any_paths)"
        )
    if plugins is not None and folder is not None:
        conds.extend(plugins.collect_scope_predicates(folder, filters, params))
    return conds


def tag_conditions(
    filters: RetrievalFilters, params: dict[str, Any], tags_expr: str = "__dtags"
) -> list[str]:
    conds: list[str] = []
    if filters.tag_all:
        params["tag_all"] = sorted(t.lower() for t in filters.tag_all)
        conds.append(f"all(__rt IN $tag_all WHERE __rt IN {tags_expr})")
    if filters.tag_any:
        params["tag_any"] = sorted(t.lower() for t in filters.tag_any)
        conds.append(f"any(__ot IN $tag_any WHERE __ot IN {tags_expr})")
    group_conds: list[str] = []
    for idx, group in enumerate(filters.tag_groups):
        required, optional = group
        parts: list[str] = []
        if required:
            params[f"tag_g{idx}_all"] = sorted(t.lower() for t in required)
            parts.append(f"all(__rt IN $tag_g{idx}_all WHERE __rt IN {tags_expr})")
        if optional:
            params[f"tag_g{idx}_any"] = sorted(t.lower() for t in optional)
            parts.append(f"any(__ot IN $tag_g{idx}_any WHERE __ot IN {tags_expr})")
        if parts:
            group_conds.append("(" + _CYPHER_AND.join(parts) + ")")
    if group_conds:
        conds.append("(" + " OR ".join(group_conds) + ")")
    return conds
