# SPDX-License-Identifier: Apache-2.0
"""Core runtime configuration, identifier validation, and request scope context."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

GRAPH_FIELD_SEP = "<SEP>"
DEFAULT_WORKSPACE = "default"
DEFAULT_MEMGRAPH_URI = "bolt://localhost:7687"
CONNECTION_POOL_SIZE = 50
DEFAULT_PAGE_SIZE = 50
DEFAULT_VECTOR_INDEX_CAPACITY = 100_000
VECTOR_INDEX_CAPACITY = DEFAULT_VECTOR_INDEX_CAPACITY
_MIN_VECTOR_INDEX_CAPACITY = 1
_MAX_VECTOR_INDEX_CAPACITY = 100_000_000
_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]+$")
_FALSE_FLAG_VALUES = frozenset({"0", "false", "no", "off"})

MEMGRAPH_WORKSPACE_ENV = "MEMGRAPH_WORKSPACE"
WORKSPACE_ENV = "WORKSPACE"
MEMGRAPH_POOL_SIZE_ENV = "MEMGRAPH_POOL_SIZE"
MEMGRAPH_CONNECTION_ACQUIRE_TIMEOUT_ENV = "MEMGRAPH_CONNECTION_ACQUIRE_TIMEOUT"
DEFAULT_CONNECTION_ACQUIRE_TIMEOUT = 5.0
MEMGRAPH_OPERATION_TIMEOUT_ENV = "MEMGRAPH_OPERATION_TIMEOUT"
DEFAULT_OPERATION_TIMEOUT = 80.0
MEMGRAPH_IDLE_DISCONNECT_SECONDS_ENV = "MEMGRAPH_IDLE_DISCONNECT_SECONDS"
DEFAULT_IDLE_DISCONNECT_SECONDS = 3600.0
MEMGRAPH_MAX_CONNECTION_LIFETIME_ENV = "MEMGRAPH_MAX_CONNECTION_LIFETIME"
DEFAULT_MAX_CONNECTION_LIFETIME = 1800.0
MEMGRAPH_READ_POOL_SIZE_ENV = "MEMGRAPH_READ_POOL_SIZE"
DEFAULT_READ_POOL_SIZE = 20
MEMGRAPH_WRITE_CONCURRENCY_ENV = "MEMGRAPH_WRITE_CONCURRENCY"
DEFAULT_WRITE_CONCURRENCY = 8
MEMGRAPH_WRITE_SLOT_ACQUIRE_TIMEOUT_ENV = "MEMGRAPH_WRITE_SLOT_ACQUIRE_TIMEOUT"
DEFAULT_WRITE_SLOT_ACQUIRE_TIMEOUT = 5.0
FLAMBEAU_MAGE_ENV = "FLAMBEAU_MAGE"

_tag_label_prefix: str = "FolderTag_"
_extra_capacity_envs: tuple[str, ...] = ()
_extra_mage_envs: tuple[str, ...] = ()
_env_alias_prefixes: tuple[str, ...] = ()
_path_alias_resolver = None
_metadata_keys: dict[str, str] = {
    "outline_key": "flambeau_pdf_outline",
    "section_key": "flambeau_section",
    "block_boundaries_key": "flambeau_block_boundaries",
    "blocks_jsonl_key": "flambeau_blocks_jsonl",
    "relative_path_header": "X-Flambeau-Relative-Path",
    "storage_path_prefix": "flb_rel_",
}


def set_tag_label_prefix(prefix: str) -> None:
    global _tag_label_prefix
    validate_identifier(prefix.rstrip("_"), "tag_label_prefix")
    _tag_label_prefix = prefix


def tag_label(folder: str) -> str:
    return f"{_tag_label_prefix}{validate_identifier(folder, 'folder')}"


def register_path_alias_resolver(fn) -> None:
    global _path_alias_resolver
    _path_alias_resolver = fn


def resolve_document_filter_paths(value: str) -> list[str]:
    if _path_alias_resolver is not None:
        return list(_path_alias_resolver(value))
    return [value]


def register_env_prefix(prefix: str) -> None:
    """Register an optional fallback environment variable prefix (e.g. legacy integrations)."""
    global _env_alias_prefixes
    clean = str(prefix).strip()
    if clean and clean not in _env_alias_prefixes:
        _env_alias_prefixes = (*_env_alias_prefixes, clean)


def get_env(canonical_name: str, default: str = "") -> str:
    """Read ``FLAMBEAU_*`` env var, falling back to registered prefix aliases if unset."""
    val = os.environ.get(canonical_name)
    if val is not None:
        return val
    if canonical_name.startswith("FLAMBEAU_"):
        suffix = canonical_name[len("FLAMBEAU_") :]
        for prefix in _env_alias_prefixes:
            alias_val = os.environ.get(f"{prefix}{suffix}")
            if alias_val is not None:
                return alias_val
    return default


def configure_metadata_keys(**overrides: str) -> None:
    """Override default chunk/header metadata key names for downstream integrations."""
    for key, value in overrides.items():
        if key not in _metadata_keys:
            raise KeyError(f"Unknown metadata key: {key!r}")
        _metadata_keys[key] = str(value)


def get_metadata_key(key: str) -> str:
    return _metadata_keys[key]


def register_env_aliases(
    *,
    capacity_envs: tuple[str, ...] = (),
    mage_envs: tuple[str, ...] = (),
) -> None:
    global _extra_capacity_envs, _extra_mage_envs
    if capacity_envs:
        _extra_capacity_envs = tuple(capacity_envs)
    if mage_envs:
        _extra_mage_envs = tuple(mage_envs)


def resolve_mage_env() -> str:
    val = get_env(FLAMBEAU_MAGE_ENV, "").strip()
    if val:
        return val.lower()
    for key in _extra_mage_envs:
        alias = os.environ.get(key, "").strip()
        if alias:
            return alias.lower()
    return ""


_active_storage_folder: ContextVar[str | None] = ContextVar(
    "flambeau_active_storage_folder", default=None
)
_active_retrieval_filters: ContextVar["RetrievalFilters | None"] = ContextVar(
    "flambeau_active_retrieval_filters", default=None
)
_active_chunk_scores: ContextVar[dict[str, dict[str, float]] | None] = ContextVar(
    "flambeau_active_chunk_scores", default=None
)


@dataclass(frozen=True)
class RetrievalFilters:
    """Scoped retrieval filter selectors enforced at the Memgraph storage layer."""

    doc_all: frozenset[str] = frozenset()
    doc_any: frozenset[str] = frozenset()
    tag_all: frozenset[str] = frozenset()
    tag_any: frozenset[str] = frozenset()
    tag_groups: tuple[tuple[frozenset[str], frozenset[str]], ...] = ()
    properties: tuple[dict[str, tuple[str, ...]], ...] = ()
    property_doc_ids: frozenset[str] | None = None
    min_score: float = 0.0

    @property
    def has_doc(self) -> bool:
        return bool(self.doc_all or self.doc_any)

    @property
    def has_tag(self) -> bool:
        return bool(self.tag_all or self.tag_any or self.tag_groups)

    @property
    def has_property(self) -> bool:
        return bool(self.properties)

    @property
    def is_empty(self) -> bool:
        return (
            not self.has_doc
            and not self.has_tag
            and not self.has_property
            and self.property_doc_ids is None
            and self.min_score <= 0.0
        )


class _AutomaticDimension(int):
    """Keep the numeric public default distinct from an explicit 1536."""


DEFAULT_EMBEDDING_DIM = _AutomaticDimension(1536)


def embedding_dim_from_env() -> int:
    raw = os.getenv("EMBEDDING_DIM")
    if raw is None:
        return DEFAULT_EMBEDDING_DIM
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("EMBEDDING_DIM must be a positive integer") from exc


def requested_embedding_dim(value: int) -> int | None:
    """Return a required dimension or defer to the workspace during migration."""
    if isinstance(value, _AutomaticDimension):
        return None
    if type(value) is not int or value <= 0:
        raise ValueError("EMBEDDING_DIM must be a positive integer")
    return value


@dataclass(frozen=True)
class FlambeauConfig:
    """Headless runtime configuration for Flambeau."""

    workspace: str = DEFAULT_WORKSPACE
    default_folder: str = "default"
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    max_embed_tokens: int = 8192
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    cosine_threshold: float = 0.0
    embedding_batch_num: int = 10
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    entity_types: tuple[str, ...] = (
        "organization",
        "person",
        "system",
        "component",
        "concept",
        "event",
    )
    max_gleaning: int = 0
    entity_extract_max_records: int | None = None
    entity_extract_max_entities: int | None = None
    tokenizer_path: str | None = None
    relative_path_header: str = "X-Flambeau-Relative-Path"
    storage_path_prefix: str = "flb_rel_"
    outline_key: str = "flambeau_pdf_outline"
    section_key: str = "flambeau_section"
    block_boundaries_key: str = "flambeau_block_boundaries"
    blocks_jsonl_key: str = "flambeau_blocks_jsonl"

    def __post_init__(self) -> None:
        validate_identifier(self.workspace, "workspace")
        validate_identifier(self.default_folder, "folder")
        requested_embedding_dim(self.embedding_dim)
        if self.embedding_batch_num <= 0:
            raise ValueError("EMBEDDING_BATCH_NUM must be positive")
        if self.max_embed_tokens <= 0:
            raise ValueError("MAX_EMBED_TOKENS must be positive")
        if not 0 <= self.chunk_overlap_token_size < self.chunk_token_size:
            raise ValueError("Expected 0 <= CHUNK_OVERLAP_SIZE < CHUNK_SIZE")
        if not 0.0 <= self.cosine_threshold <= 1.0:
            raise ValueError("COSINE_THRESHOLD must be between 0 and 1")

    @classmethod
    def from_env(cls) -> FlambeauConfig:
        return cls(
            workspace=resolve_workspace(),
            default_folder=os.getenv("FLAMBEAU_DEFAULT_FOLDER", "default"),
            embedding_dim=embedding_dim_from_env(),
            max_embed_tokens=int(os.getenv("MAX_EMBED_TOKENS", "8192")),
            chunk_token_size=int(os.getenv("CHUNK_SIZE", "1200")),
            chunk_overlap_token_size=int(os.getenv("CHUNK_OVERLAP_SIZE", "100")),
            cosine_threshold=float(
                os.getenv("COSINE_THRESHOLD", str(cls.cosine_threshold))
            ),
            embedding_batch_num=int(os.getenv("EMBEDDING_BATCH_NUM", "10")),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            llm_base_url=os.getenv("LLM_BINDING_HOST"),
            llm_api_key=os.getenv("LLM_BINDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
            embedding_base_url=os.getenv("EMBEDDING_BINDING_HOST"),
            embedding_api_key=os.getenv("EMBEDDING_BINDING_API_KEY")
            or os.getenv("OPENAI_API_KEY"),
            tokenizer_path=os.getenv("FLAMBEAU_TOKENIZER_PATH"),
        )


def validate_identifier(value: str, name: str = "identifier") -> str:
    if (
        not isinstance(value, str)
        or not value
        or not _VALID_IDENTIFIER_RE.fullmatch(value)
    ):
        raise ValueError(
            f"Invalid {name}: {value!r} — only ASCII alphanumerics and underscores allowed"
        )
    return value


def service_api_key() -> str | None:
    """Read the optional service key with the same header rules on both ends."""
    key = os.getenv("FLAMBEAU_API_KEY")
    if key is not None and (
        not key.strip()
        or not key.isascii()
        or not key.isprintable()
        or key != key.strip()
    ):
        raise ValueError("FLAMBEAU_API_KEY must be a non-empty ASCII header value")
    return key


def resolve_workspace() -> str:
    raw = (
        os.getenv("FLAMBEAU_WORKSPACE")
        or os.getenv("MEMGRAPH_WORKSPACE")
        or DEFAULT_WORKSPACE
    ).strip()
    return validate_identifier(raw or DEFAULT_WORKSPACE, "workspace")


def resolve_vector_index_capacity() -> int:
    raw = ""
    for key in (
        "FLAMBEAU_VECTOR_INDEX_CAPACITY",
        "VECTOR_INDEX_CAPACITY",
        *_extra_capacity_envs,
    ):
        val = os.getenv(key, "").strip()
        if val:
            raw = val
            break
    if not raw:
        raw = str(DEFAULT_VECTOR_INDEX_CAPACITY)
    try:
        cap = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid vector index capacity: {raw!r}") from exc
    if not (_MIN_VECTOR_INDEX_CAPACITY <= cap <= _MAX_VECTOR_INDEX_CAPACITY):
        raise ValueError(
            f"Vector index capacity {cap} out of bounds "
            f"[{_MIN_VECTOR_INDEX_CAPACITY}, {_MAX_VECTOR_INDEX_CAPACITY}]"
        )
    return cap


def get_active_storage_folder() -> str | None:
    return _active_storage_folder.get()


@contextmanager
def storage_folder_context(folder: str | None) -> Iterator[None]:
    token = _active_storage_folder.set(folder)
    try:
        yield
    finally:
        _active_storage_folder.reset(token)


def get_active_retrieval_filters() -> RetrievalFilters | None:
    return _active_retrieval_filters.get()


@contextmanager
def retrieval_filters_context(filters: RetrievalFilters | None) -> Iterator[None]:
    token = _active_retrieval_filters.set(filters)
    try:
        yield
    finally:
        _active_retrieval_filters.reset(token)


storage_filter_context = retrieval_filters_context


def capture_chunk_scores(namespace: str, rows: list[dict]) -> None:
    bucket = _active_chunk_scores.get()
    if bucket is None:
        return
    scores = bucket.setdefault(namespace, {})
    for row in rows:
        cid = row.get("id")
        sim = row.get("similarity")
        if cid is not None and sim is not None:
            scores[str(cid)] = float(sim)


def get_active_chunk_scores() -> dict[str, dict[str, float]] | None:
    return _active_chunk_scores.get()


@contextmanager
def chunk_scores_context() -> Iterator[dict[str, dict[str, float]]]:
    bucket: dict[str, dict[str, float]] = {}
    token = _active_chunk_scores.set(bucket)
    try:
        yield bucket
    finally:
        _active_chunk_scores.reset(token)


_active_chunk_retrieval_scores: ContextVar[dict[str, float] | None] = ContextVar(
    "flambeau_active_chunk_retrieval_scores", default=None
)


def get_active_chunk_retrieval_scores() -> dict[str, float] | None:
    return _active_chunk_retrieval_scores.get()
