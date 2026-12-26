"""Trains, converts and scores on this Mac, for free."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

from studio import power
from studio.errors import StepFailed
from studio.trainer import Job
from studio.trainer.local import LocalTrainer

GPU_PROJECT = Path(__file__).parents[4] / "gpu"
TOOLS_MISSING = "The training tools are not installed. Close the studio and run studio/start again."
QUIET = {"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}


def gpu_python() -> Path:
    return GPU_PROJECT / ".venv" / "bin" / "python"


class MacTrainer(LocalTrainer):
    prefix = "mac"

    def __init__(self, home: Path) -> None:
        super().__init__(home / "jobs")

    def unavailable(self) -> str:
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return "Training here needs a Mac with an Apple chip."
        if not gpu_python().is_file():
            return TOOLS_MISSING
        return power.cannot_start(power.read())

    def interruption(self, job: Job) -> str:
        """Scoring pauses by itself between two answers. The other jobs can't pause, so they stop."""
        return "" if job.kind == "score" else power.cannot_go_on(power.read())

    def command(self, job: Job) -> list[str]:
        if job.kind == "score":
            return [sys.executable, "-m", "studio.trainer.score_job"]
        if not gpu_python().is_file():
            raise StepFailed(TOOLS_MISSING)
        return [str(gpu_python()), "-m", "studio_gpu.mac"]

    def environment(self) -> dict[str, str]:
        return {**os.environ, **QUIET}
