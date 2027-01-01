"""A trainer that costs nothing, in its own process so that it outlives the studio as a remote GPU would."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from studio.trainer import ConnectionLost, Ended, Job, Update, fake_games
from studio.trainer.local import LocalTrainer

SPEED_VARIABLE = "STUDIO_FAKE_SPEED"
FAULT_VARIABLE = "STUDIO_FAKE_FAULT"
DEFAULT_SPEED = 12.0
FAULTS = ("", "crash", "hang", "unstoppable", "full", *fake_games.PLAYS_LIKE)
OFFLINE_NAME = "offline"


class FakeTrainer(LocalTrainer):
    name = "fake"
    prefix = "fake"

    def __init__(self, home: Path) -> None:
        super().__init__(home / "fake-gpu")

    def account(self, job: Job) -> str:
        return "fake"

    def unavailable(self, gpu: str) -> str:
        return ""

    def _check_online(self) -> None:
        if (self._root / OFFLINE_NAME).exists():
            raise ConnectionLost("the simulated network is down")

    def command(self, job: Job) -> list[str]:
        return [sys.executable, "-m", "studio.trainer.fake_gpu"]

    def payload(self, job: Job) -> dict:
        fault = os.environ.get(FAULT_VARIABLE, "")
        assert fault in FAULTS, f"{FAULT_VARIABLE} must be one of {FAULTS}"
        speed = float(os.environ.get(SPEED_VARIABLE) or DEFAULT_SPEED)
        return {**super().payload(job), "speed": speed, "fault": fault}

    def interruption(self, job: Job) -> str:
        return ""

    def submit(self, job: Job) -> str:
        self._check_online()
        return super().submit(job)

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        self._check_online()
        return super().poll(job, call_id, cursor)

    def cancel(self, job: Job, call_id: str | None) -> Ended | None:
        self._check_online()
        return super().cancel(job, call_id)

    def kill(self, folder: Path, pid: int) -> None:
        if json.loads((folder / "job.json").read_text())["fault"] != "unstoppable":
            super().kill(folder, pid)

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None:
        self._check_online()
        super().download(job, call_id, name, target)
