# SPDX-License-Identifier: Apache-2.0
"""Shared error handling for embedding and chat providers."""

from contextlib import contextmanager


class ProviderError(RuntimeError):
    """A model call failed or returned unusable data."""


@contextmanager
def provider_errors(operation: str):
    """Expose the failed operation without copying provider response bodies."""
    try:
        yield
    except ProviderError:
        raise
    except Exception as exc:
        raise ProviderError(f"{operation} failed") from exc
