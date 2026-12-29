# SPDX-License-Identifier: Apache-2.0
"""Dump every thread's Python stack when the process dies natively (#661).

A crash inside a C extension ends the process without a Python traceback: on
2026-10-26 PDFium segfaulted, then hit an ``int3`` trap (exit code 133), and the
logs simply stopped. ``faulthandler`` writes the stack of every thread to
stderr from the signal handler itself, so the next native crash names the
Python call that entered the library.

``enable()`` covers SIGSEGV, SIGFPE, SIGABRT, SIGBUS and SIGILL. SIGTRAP, the
``int3`` that Chromium-derived libraries such as PDFium use to abort on
purpose, is registered separately and chained to its previous disposition, so
the process still dies with the same signal and exit code after the dump.
This is ``PYTHONFAULTHANDLER=1`` plus that registration, applied by
the ASGI app factory. It writes to the process's original
stderr. It never raises: a platform without one of these signals, or without
a usable stderr, keeps booting with a warning.
"""

from __future__ import annotations

import faulthandler
import logging
import signal
import sys

logger = logging.getLogger(__name__)


def install() -> bool:
    """Arm the native crash dumps; return whether they are armed."""
    stream = sys.__stderr__
    try:
        if stream is None:
            raise OSError("no stderr")
        if not faulthandler.is_enabled():
            faulthandler.enable(file=stream, all_threads=True)
        trap = getattr(signal, "SIGTRAP", None)
        if trap is not None:
            faulthandler.register(trap, file=stream, all_threads=True, chain=True)
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Native crash tracebacks are unavailable: %s", exc)
        return False
    return True
