"""How a job that asks a model runs in its own process: `python -m <module> <folder>`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from studio_gpu.report import FolderReport, claim, end_after

from studio.errors import Stopped
from studio.trainer.local import CANCELLED


def run(work: Callable[..., dict]) -> None:
    folder = Path(sys.argv[1])
    if not claim(folder, str(os.getpid())):
        sys.exit("this job was cancelled before it started")
    job = json.loads((folder / "job.json").read_text())
    report = FolderReport(folder)
    end_after(job["max_seconds"], report)
    subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        report.finish(work(job["spec"], folder, report, max_seconds=job["max_seconds"]))
    except Stopped as stopped:
        (folder / CANCELLED).write_text(str(stopped))
