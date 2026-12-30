# SPDX-License-Identifier: Apache-2.0
"""Flambeau — Document-owned graph and hybrid retrieval engine on Memgraph."""

from importlib.metadata import version

from .client import FlambeauClient
from .config import FlambeauConfig, RetrievalFilters
from .runtime import FlambeauRuntime
from .spi import (
    ActivitySinkPlugin,
    AdmissionPolicyPlugin,
    AdmissionRejected,
    DeletionHookPlugin,
    DocumentParserPlugin,
    ExternalIOInsideBoltTransactionError,
    PluginRegistry,
    PostCommitError,
    SchemaPlugin,
    ScopePredicateError,
    ScopePredicatePlugin,
    VectorBackendPlugin,
)

__version__ = version("flambeau")

__all__ = [
    "__version__",
    "FlambeauClient",
    "FlambeauConfig",
    "FlambeauRuntime",
    "PluginRegistry",
    "PostCommitError",
    "RetrievalFilters",
    "ActivitySinkPlugin",
    "AdmissionPolicyPlugin",
    "AdmissionRejected",
    "DeletionHookPlugin",
    "DocumentParserPlugin",
    "ExternalIOInsideBoltTransactionError",
    "SchemaPlugin",
    "ScopePredicateError",
    "ScopePredicatePlugin",
    "VectorBackendPlugin",
]
