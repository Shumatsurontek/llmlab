"""Signals to a whole process group."""

from __future__ import annotations

import contextlib
import os


def signal_group(pid: int, number: int) -> None:
    """macOS refuses a signal to a group that is exiting, so the caller confirms the end by itself."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, number)
