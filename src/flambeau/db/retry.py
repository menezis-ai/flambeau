# SPDX-License-Identifier: Apache-2.0
"""Retry Memgraph transactions aborted by a confirmed write conflict.

Each attempt must open its own session and acquire its own write slot. This
releases capacity during backoff and gives a new transaction a fresh snapshot.
Always repeat the guards inside that transaction. For example, an unshare
increments DocStatus.__membership_epoch and the next ingestion attempt checks
the epoch recorded at admission before publishing any evidence.

Only retry an aborted transaction. Losing a response to a timeout or transport
failure leaves the commit outcome unknown. Repeating a compare-and-set in
that case could mistake our own successful write for a competing writer.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger("flambeau")


# Total attempts including the original call.
MAX_WRITE_ATTEMPTS = 3

# Linear backoff: attempt N sleeps N * this. Deliberately short — the loser of
# a Memgraph write conflict just needs the winner to commit, not a real
# congestion backoff.
BACKOFF_STEP_SECONDS = 0.05


def is_conflicting_transaction(exc: BaseException) -> bool:
    """True for Memgraph's write/write conflict abort.

    Substring match by necessity — see the module docstring on why there is
    no exception type to catch here.
    """
    return "cannot resolve conflicting transactions" in str(exc).lower()


def is_unique_violation(exc: BaseException) -> bool:
    """True when a commit was refused by a unique constraint.

    This is the loser of a create-if-absent race on a constrained key
    (ADR 014): the winner's node is committed, so re-running the MERGE
    matches it. Opt-in per call site — a unique violation is a real refusal
    for ``create_only`` catalog writes and deletion claims, never a retry.
    """
    return "unique constraint violation" in str(exc).lower()


async def with_conflict_retry[T](
    op_name: str,
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = MAX_WRITE_ATTEMPTS,
    retry_unique_violation: bool = False,
) -> T:
    """Run ``fn``, retrying only on a Memgraph transaction conflict.

    ``retry_unique_violation`` widens the predicate to a unique-constraint
    refusal at commit, for MERGE-by-key writers whose retry matches the
    node the concurrent winner committed (ADR 014). Never set it on a
    writer for which the refusal is the answer.

    ``fn`` must be re-runnable and must acquire its own write slot and
    session (invariants 1 and 2 in the module docstring). Any exception that
    is not a conflict propagates on the first occurrence, and a conflict on
    the final attempt propagates too — this never converts a failure into a
    silent success.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            conflict = is_conflicting_transaction(exc)
            retryable = conflict or (
                retry_unique_violation and is_unique_violation(exc)
            )
            if attempt < max_attempts and retryable:
                logger.warning(
                    "%s %s (attempt %d/%d); retrying",
                    op_name,
                    (
                        "hit a Memgraph transaction conflict"
                        if conflict
                        else "lost a create race on a unique key"
                    ),
                    attempt,
                    max_attempts,
                )
                await asyncio.sleep(BACKOFF_STEP_SECONDS * attempt)
                continue
            raise
    # Unreachable: the loop either returns or raises on the last attempt.
    raise AssertionError(f"{op_name}: retry loop exited without a result")
