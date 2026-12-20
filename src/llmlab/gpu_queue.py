"""Machine-wide run slot: one accelerator run at a time across every worktree.

The lock is a kernel `flock`, released when the holder dies. The owner file is informative only.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from llmlab.runtime import cache_dir

QUEUE_WAIT_MAX_SECONDS = 45 * 60
QUEUE_POLL_SECONDS = 2.0
QUEUE_REMINDER_EVERY_POLLS = 30
LOCK_NAME = "gpu.lock"
OWNER_NAME = "gpu.owner.json"


class QueueTimeout(RuntimeError):
    pass


def _read_owner(owner_path: Path) -> str:
    if not owner_path.is_file():
        return "unknown owner"
    owner = json.loads(owner_path.read_text())
    age = time.time() - owner["started_at"]
    return f"{owner['label']} (pid {owner['pid']}, {age:.0f}s, {owner['worktree']})"


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def gpu_slot(
    label: str, worktree: Path, wait_max_seconds: float, poll_seconds: float, out: TextIO
) -> Iterator[None]:
    assert wait_max_seconds >= 0 and poll_seconds > 0
    lock_path = cache_dir() / LOCK_NAME
    owner_path = cache_dir() / OWNER_NAME
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        max_polls = math.ceil(wait_max_seconds / poll_seconds) + 1
        acquired = False
        for poll in range(max_polls):
            acquired = _try_lock(fd)
            if acquired:
                break
            if poll % QUEUE_REMINDER_EVERY_POLLS == 0:
                print(f"[queue] waiting for {_read_owner(owner_path)}", file=out, flush=True)
            if poll < max_polls - 1:
                time.sleep(poll_seconds)
        if not acquired:
            raise QueueTimeout(
                f"queue timeout after {wait_max_seconds:.0f}s "
                f"waiting for {_read_owner(owner_path)}; report blocked"
            )
        started = time.time()
        owner_path.write_text(
            json.dumps({"label": label, "pid": os.getpid(), "worktree": str(worktree), "started_at": started})
        )
        print(f"[queue] acquired by {label}", file=out, flush=True)
        try:
            yield
        finally:
            owner_path.unlink(missing_ok=True)
            fcntl.flock(fd, fcntl.LOCK_UN)
            print(f"[queue] released by {label} after {time.time() - started:.1f}s", file=out, flush=True)
    finally:
        os.close(fd)


def status() -> str:
    lock_path = cache_dir() / LOCK_NAME
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if _try_lock(fd):
            fcntl.flock(fd, fcntl.LOCK_UN)
            return "idle"
        return f"busy: {_read_owner(cache_dir() / OWNER_NAME)}"
    finally:
        os.close(fd)
