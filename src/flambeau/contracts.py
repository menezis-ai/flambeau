# SPDX-License-Identifier: Apache-2.0
"""Public JSON and per-line NDJSON contracts shared by the API and its examples."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
)

from .config import RetrievalFilters

BUDGETS = {"compact": 4, "standard": 8, "extended": 16}
Name = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]
Folder = Annotated[str, Field(max_length=512, pattern=r"^[A-Za-z0-9_]+$")]


def _document_segment(value: str) -> str:
    if value.isspace() or value in {".", ".."}:
        raise ValueError("A document ID must be a nonblank URL path segment")
    return value


# The same exact identifier must survive JSON input, a path parameter and a
# round trip through the SDK. Dot segments can be normalized by URL clients.
DocumentId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=512,
        strict=True,
        pattern=r"^[^/\u0000-\u001f\u007f-\u009f\u2028\u2029]+$",
        json_schema_extra={"not": {"pattern": r"^(?:\s*|\.{1,2})$"}},
    ),
    AfterValidator(_document_segment),
]
Strategy = Literal["auto", "fast", "deep"]
AnswerStatus = Literal[
    "grounded", "insufficient_information", "citation_validation_failed"
]


class ScopeBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    docs: list[Annotated[Name, StringConstraints(strip_whitespace=False)]] = Field(
        default_factory=list,
        max_length=100,
        description="Match any exact document ID or file path, preserving spaces.",
    )
    tags: list[Name] = Field(
        default_factory=list,
        max_length=100,
        description="Require all provisioned folder tags, case insensitive.",
    )

    def filters(self) -> RetrievalFilters | None:
        selected = RetrievalFilters(
            doc_any=frozenset(self.docs),
            tag_all=frozenset(t.lower() for t in self.tags),
        )
        return None if selected.is_empty else selected


class _QueryBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    folder: Folder | None = None
    strategy: Strategy = "auto"
    budget: Literal["compact", "standard", "extended"] = Field(
        default="standard",
        description="Return up to 4, 8 or 16 passages, respectively.",
    )
    scope: ScopeBody = Field(default_factory=ScopeBody)


class RetrieveBody(_QueryBody):
    include_trace: StrictBool = Field(
        default=False,
        description="Explain the final passages in a separate trace list joined by n.",
    )


class AnswerBody(_QueryBody):
    stream: StrictBool = Field(
        default=False,
        description="Buffer before sending NDJSON. Require a terminal done event.",
    )


class DocumentIngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(
        min_length=1,
        pattern=r"\S",
        description="Plain text or Markdown. Whitespace is preserved.",
    )
    document_id: DocumentId | None = Field(
        default=None,
        description="Stable workspace-wide ID. Spaces are significant. Reusing an ID updates all memberships.",
    )
    file_path: Name = "document.md"
    folder: Folder | None = None
    allocation: Literal["now", "deferred"] = Field(
        default="deferred",
        description="now extracts facts before publication. deferred indexes passages only.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class Health(BaseModel):
    status: Literal["ok"]
    engine: Literal["flambeau"]
    version: str


class ErrorBody(BaseModel):
    detail: str


class ParkedDocument(BaseModel):
    document_id: str
    folder: str
    status: Literal["parked"]


class ProcessedDocument(BaseModel):
    document_id: str
    folder: str
    status: Literal["processed"]
    chunks: int
    facts: int
    generation: str


class RemovalBody(BaseModel):
    document_id: str
    physically_deleted: bool
    remaining_folders: list[str]
    hooks_status: Literal["ok", "failed"] = Field(
        description="A failed post-commit hook does not undo the deletion."
    )


class Passage(BaseModel):
    n: int
    text: str


class Source(BaseModel):
    n: int
    document_id: str
    chunk_id: str
    file_path: str
    generation: str


class Latency(BaseModel):
    total: float = Field(
        description="Elapsed engine time including generation and validation on the answer route."
    )
    embedding: float
    search: float
    llm: float


class GraphStats(BaseModel):
    entity_keys: int
    relation_keys: int
    hops: int
    facts_hydrated: int
    passages_added: int
    limited: bool


class QueryMeta(BaseModel):
    strategy_requested: Strategy
    strategy_used: Literal["fast", "deep"]
    escalated: bool
    latency_ms: Latency
    context_tokens: int
    graph: GraphStats


class PassageTrace(BaseModel):
    """One selected passage. Ranks start at 1 and missing ranks are null."""

    n: int = Field(ge=1)
    dense_rank: int | None = Field(ge=1)
    lexical_rank: int | None = Field(ge=1)
    rrf_rank: int | None = Field(ge=1, description="Rank before graph augmentation.")
    rrf_score: float | None = Field(
        description="Sum of reciprocal ranks (offset 10) and the identifier bonus."
    )
    matched_identifiers: list[str] = Field(
        description="Normalized query identifiers credited by the lexical branch."
    )
    selected_by: Literal["fast", "graph"] = Field(
        description="Stage that admitted this passage to the final page."
    )


class RetrieveResult(BaseModel):
    passages: list[Passage]
    sources: list[Source]
    doc_generations: dict[str, str]
    meta: QueryMeta
    trace: list[PassageTrace] | None = Field(
        default=None, description="Omitted unless requested. Join to passages by n."
    )


class AnswerResult(BaseModel):
    """Grounded indicates citation checks, not a proof of semantic entailment."""

    status: AnswerStatus
    answer: str
    sources: list[Source]
    meta: QueryMeta


class Delta(BaseModel):
    type: Literal["delta"]
    text: str


class Done(BaseModel):
    type: Literal["done"]
    status: AnswerStatus
    sources: list[Source]
    meta: QueryMeta


class ConflictDone(BaseModel):
    type: Literal["done"] = "done"
    status: Literal["query_failed"] = "query_failed"
    sources: list[Source] = Field(default_factory=list, max_length=0)
