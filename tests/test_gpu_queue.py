from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from llmlab.gpu_queue import OWNER_NAME, QueueTimeout, gpu_slot, status

WORKTREE = Path("/tmp/worktree-a")


def test_slot_is_idle_then_busy_then_idle_again(isolated_cache):
    assert status() == "idle"
    with gpu_slot("first", WORKTREE, 0.0, 0.01, io.StringIO()):
        assert status().startswith("busy: first (pid ")
        owner = json.loads((isolated_cache / OWNER_NAME).read_text())
        assert owner["label"] == "first" and owner["worktree"] == str(WORKTREE)
    assert status() == "idle"
    assert not (isolated_cache / OWNER_NAME).exists()


def test_second_run_times_out_with_a_blocked_report_instead_of_waiting_forever(isolated_cache):
    log = io.StringIO()
    with (
        gpu_slot("first", WORKTREE, 0.0, 0.01, io.StringIO()),
        pytest.raises(QueueTimeout, match=r"queue timeout after 0s waiting for first .*report blocked"),
        gpu_slot("second", Path("/tmp/worktree-b"), 0.03, 0.01, log),
    ):
        pytest.fail("the second run must never acquire the slot")
    assert "[queue] waiting for first" in log.getvalue()


def test_slot_is_released_when_the_holder_raises(isolated_cache):
    with pytest.raises(RuntimeError, match="boom"), gpu_slot("first", WORKTREE, 0.0, 0.01, io.StringIO()):
        raise RuntimeError("boom")
    assert status() == "idle"


def test_acquire_and_release_are_logged(isolated_cache):
    log = io.StringIO()
    with gpu_slot("first", WORKTREE, 0.0, 0.01, log):
        pass
    assert "[queue] acquired by first" in log.getvalue()
    assert "[queue] released by first after" in log.getvalue()
