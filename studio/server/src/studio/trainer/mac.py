"""Trains, converts and scores on this Mac, for free."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

from studio import power
from studio.errors import StepFailed
from studio.trainer import Job
from studio.trainer.local import LocalTrainer

GPU_PROJECT = Path(__file__).parents[4] / "gpu"
TOOLS_MISSING = "The training tools are not installed. Close the studio and run studio/start again."
OWN_JOB = "studio_gpu.mac"
LIST_SECONDS = 5
QUIET = {"HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}

ANSWERING = {
    "score": "studio.trainer.score_job",
    "benchmark": "studio.trainer.benchmark_job",
    "swarm": "studio.trainer.swarm_job",
}


def gpu_python() -> Path:
    return GPU_PROJECT / ".venv" / "bin" / "python"


def other_training() -> bool:
    """Whether another program trains with the studio's tools. The ledger only knows the studio's own jobs."""
    listed = subprocess.run(
        ["/bin/ps", "-axo", "command="], capture_output=True, text=True, timeout=LIST_SECONDS, check=True
    )
    return any(
        line.startswith(f"{gpu_python()} ") and OWN_JOB not in line for line in listed.stdout.splitlines()
    )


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
        return "" if job.kind in ANSWERING else power.cannot_go_on(power.read())

    def command(self, job: Job) -> list[str]:
        if job.kind in ANSWERING:
            return [sys.executable, "-m", ANSWERING[job.kind]]
        if not gpu_python().is_file():
            raise StepFailed(TOOLS_MISSING)
        return [str(gpu_python()), "-m", OWN_JOB]

    def environment(self) -> dict[str, str]:
        return {**os.environ, **QUIET}
