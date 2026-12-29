# SPDX-License-Identifier: Apache-2.0
"""Stored document states and result types shared by Flambeau services."""

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, Any, Callable

CUSTOM_CHUNK_PATCH_METADATA_KEY = "custom_chunk_patch"


class StorageControlPlaneError(RuntimeError):
    """The store cannot give a complete answer."""


class SourceConflictRepairCASError(StorageControlPlaneError):
    """The candidate set changed between planning and execution."""


class StorageRecordNotFoundError(KeyError):
    """A strict point read found no record."""


class PipelineBusyDeletionError(RuntimeError):
    """The document is leased by another operation."""


class PipelineCancelledException(RuntimeError):
    """The operator cancelled this job."""


class WorkerTimeoutError(TimeoutError):
    """The active worker exceeded its deadline."""


@dataclass
class Store:
    namespace: str
    workspace: str
    global_config: dict
    embedding_func: Callable | None


@dataclass
class EmbeddingFunc:
    embedding_dim: int
    func: Callable
    max_token_size: int | None = None
    model_name: str | None = None

    async def __call__(self, texts, *, context=None, _priority=None):
        return await self.func(texts)


class DocStatus(str, Enum):
    """Document processing status.
    Pipeline order: PENDING -> PARSING -> ANALYZING (optional) -> PROCESSING -> PROCESSED | FAILED.
    PREPROCESSED is deprecated, kept for backward compatibility.
    """

    PENDING = "pending"
    PARSING = "parsing"
    ANALYZING = "analyzing"
    PROCESSING = "processing"
    PREPROCESSED = "preprocessed"
    PROCESSED = "processed"
    FAILED = "failed"


@dataclass
class DocProcessingStatus:
    content_summary: str
    content_length: int
    file_path: str
    status: DocStatus
    created_at: str
    updated_at: str
    track_id: str | None = None
    chunks_count: int | None = None
    chunks_list: list[str] | None = field(default_factory=list)
    error_msg: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    multimodal_processed: bool | None = field(default=None, repr=False)
    content_hash: str | None = None

    def __post_init__(self):
        if self.multimodal_processed is False and self.status == DocStatus.PROCESSED:
            self.status = DocStatus.PREPROCESSED


@dataclass
class DeletionResult:
    status: str
    doc_id: str
    message: str
    status_code: int = 200
    file_path: str | None = None


class CursorPosition:
    """A continuation or one of the two identity-tested bounds."""


CURSOR_START = CursorPosition()
CURSOR_END = CursorPosition()


@dataclass(frozen=True)
class CursorAfter(CursorPosition):
    opaque: str


@dataclass(frozen=True)
class DocSchedulingRecord:
    id: str
    status: DocStatus
    created_at: str
    updated_at: str
    file_path: str | None
    track_id: str | None
    has_custom_chunk_journal: bool


@dataclass(frozen=True)
class DocStatusPage:
    docs: dict[str, DocSchedulingRecord]
    next_position: CursorPosition


@dataclass(frozen=True)
class SourceAbsent:
    pass


@dataclass(frozen=True)
class SourceUnique:
    doc_id: str
    doc: DocSchedulingRecord


@dataclass(frozen=True)
class SourceConflict:
    candidate_count: int | None
    sample_doc_ids: tuple[str, ...]


SourceResolution = SourceAbsent | SourceUnique | SourceConflict


@dataclass(frozen=True)
class SourceConflictSummary:
    canonical_source_key: str
    candidate_count: int | None
    sample_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceConflictPage:
    conflicts: tuple[SourceConflictSummary, ...]
    next_position: CursorPosition


@dataclass(frozen=True)
class SourceConflictRepairResult:
    canonical_source_key: str
    primary_doc_id: str
    candidate_count: int
    fingerprint: str
    demoted_sample_doc_ids: tuple[str, ...]
    committed: bool


class ChunkVersion(NamedTuple):
    owner: str
    generation: str | None
    content: str
    file_path: str


class QueryBudgetExceeded(ValueError):
    def __init__(self) -> None:
        super().__init__("max_total_tokens is too small for the prompt")
