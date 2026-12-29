# SPDX-License-Identifier: Apache-2.0
"""Flambeau — Document-owned graph and hybrid retrieval engine on Memgraph."""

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
    SchemaPlugin,
    ScopePredicateError,
    ScopePredicatePlugin,
    VectorBackendPlugin,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FlambeauClient",
    "FlambeauConfig",
    "FlambeauRuntime",
    "PluginRegistry",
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
