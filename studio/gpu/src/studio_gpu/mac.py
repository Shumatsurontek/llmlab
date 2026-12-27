"""One job on this Mac: `python -m studio_gpu.mac <folder>`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from studio_gpu.activations import activations
from studio_gpu.export import export, original
from studio_gpu.inside import inside
from studio_gpu.report import FolderReport, claim, end_after
from studio_gpu.train import train

JOBS = {"train": train, "export": export, "original": original, "inside": inside, "activations": activations}


def main() -> None:
    folder = Path(sys.argv[1])
    if not claim(folder, str(os.getpid())):
        sys.exit("this job was cancelled before it started")
    job = json.loads((folder / "job.json").read_text())
    report = FolderReport(folder)
    end_after(job["max_seconds"], report)
    subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    report.finish(JOBS[job["kind"]](job["spec"], folder, report))
    report.send("log", line="Done")


if __name__ == "__main__":
    main()
