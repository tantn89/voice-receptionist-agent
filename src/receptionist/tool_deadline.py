"""A per-tool-call deadline that the calendar enforces itself.

Cancelling a coroutine does not stop a worker thread, so a timeout in the voice layer alone
could tell the caller "nothing was booked" while a write in the thread commits a moment later.
Instead the voice layer sets a deadline here (a context variable, which asyncio.to_thread copies
into the thread), and the calendar:
- waits for SQLite's write lock only until the deadline;
- checks the deadline again just before COMMIT and rolls back if it has passed.
So a write either commits before the deadline, and the tool reports it, or never commits.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Iterator
from contextlib import contextmanager

_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("tool_deadline", default=None)
_STALL: contextvars.ContextVar[float] = contextvars.ContextVar("tool_stall", default=0.0)
NO_DEADLINE_LOCK_WAIT = 5.0


class DeadlineExceeded(Exception):
    """The tool call ran out of time; nothing was written."""


@contextmanager
def tool_deadline(seconds: float, stall: float = 0.0) -> Iterator[None]:
    """Run the body under a deadline. `stall` is the planted tool_timeout fault: the calendar sleeps
    that long inside the thread, after reading or writing and before committing."""
    deadline_token = _DEADLINE.set(time.monotonic() + seconds)
    stall_token = _STALL.set(stall)
    try:
        yield
    finally:
        _DEADLINE.reset(deadline_token)
        _STALL.reset(stall_token)


def lock_wait_seconds() -> float:
    """How long SQLite may wait for a lock: the time left, or the default when no deadline is set."""
    deadline = _DEADLINE.get()
    if deadline is None:
        return NO_DEADLINE_LOCK_WAIT
    return max(0.01, deadline - time.monotonic())


def checkpoint() -> None:
    """Sleep the planted stall once, then raise if the deadline has passed."""
    stall, deadline = _STALL.get(), _DEADLINE.get()
    if stall:
        _STALL.set(0.0)
        if deadline is not None:  # a stall past the deadline would only keep the caller waiting longer
            stall = min(stall, max(0.0, deadline - time.monotonic()) + 0.05)
        time.sleep(stall)
    if deadline is not None and time.monotonic() > deadline:
        raise DeadlineExceeded
