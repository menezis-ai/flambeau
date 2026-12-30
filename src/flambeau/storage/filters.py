# SPDX-License-Identifier: Apache-2.0
"""Parameterized Cypher scope filters with strict ScopePredicatePlugin validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import (
    RetrievalFilters,
    resolve_document_filter_paths,
    tag_label,
    validate_identifier,
)
from ..spi import PluginRegistry, ScopePredicateError

_CYPHER_AND = " AND "


def doc_conditions_single(
    filters: RetrievalFilters,
    params: dict[str, Any],
    *,
    folder: str | None = None,
    plugins: PluginRegistry | None = None,
) -> list[str]:
    conds: list[str] = []
    if filters.has_property or filters.property_doc_ids is not None:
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
        # A plugin may add alternatives within its own predicate, but cannot
        # override document/folder restrictions or rebind a query parameter.
        predicates = plugins.collect_scope_predicates(folder, filters, params)
        conds.extend(f"({predicate})" for predicate in predicates)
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


@dataclass(frozen=True)
class DocumentScope:
    """The same predicate over `d` for every read in one retrieval snapshot."""

    where: str
    params: dict[str, Any]
    tag_where: str

    @classmethod
    def compile(
        cls,
        folder: str,
        filters: RetrievalFilters | None,
        plugins: PluginRegistry | None = None,
    ) -> DocumentScope:
        selectors = filters or RetrievalFilters()
        params = {"folder": validate_identifier(folder, "folder")}
        tags = tag_conditions(selectors, params)
        clauses = [
            "d.status = 'processed'",
            "d.__delete_claim IS NULL",
            "(d.chunk_generation IS NULL OR d.chunk_generation = d.chunk_published_generation)",
            *doc_conditions_single(selectors, params, folder=folder, plugins=plugins),
        ]
        return cls(_CYPHER_AND.join(clauses), params, _CYPHER_AND.join(tags))

    def bind(self, **params: Any) -> dict[str, Any]:
        collisions = self.params.keys() & params.keys()
        if collisions:
            raise ScopePredicateError(
                f"Scope parameter already bound: {sorted(collisions)}"
            )
        return {**self.params, **params}

    def tags(self, keep: str = "d") -> str:
        if not self.tag_where:
            return ""
        label = tag_label(self.params["folder"])
        return (
            f" OPTIONAL MATCH (d)-[:TAGGED_WITH]->(__t:`{label}`) "
            f"WITH {keep}, collect(DISTINCT toLower(__t.id)) AS __dtags "
            f"WHERE {self.tag_where} "
        )
