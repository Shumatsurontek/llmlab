"""How a job on this Mac claims its folder and reports to the studio."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Protocol

CLAIM_NAME = "claim"
EVENTS_NAME = "events.jsonl"
RESULT_NAME = "result.json"


class Report(Protocol):
    def send(self, kind: str, **payload) -> None:
        """Kinds: phase, log, metric, sample, checkpoint, resumed."""
        ...

    def saved(self) -> None:
        """Files were just written that must survive this machine."""
        ...


def claim(folder: Path, owner: str) -> bool:
    """Only the first caller gets the job: the process that will run it, or the person who cancels it."""
    draft = folder / f"claim-{os.getpid()}-{threading.get_ident()}"
    draft.write_text(owner)
    try:
        os.link(draft, folder / CLAIM_NAME)
    except FileExistsError:
        return False
    finally:
        draft.unlink()
    return True


class FolderReport:
    """Events go to a file, one JSON object per line, with the seconds since the job started."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._started = time.monotonic()
        self._out = (folder / EVENTS_NAME).open("a", encoding="utf-8")

    def send(self, kind: str, **payload) -> None:
        elapsed = round(time.monotonic() - self._started, 2)
        line = json.dumps({"type": kind, "elapsed": elapsed, **payload}, allow_nan=False)
        self._out.write(line + "\n")
        self._out.flush()

    def saved(self) -> None:
        """This Mac's disk keeps them already."""

    def finish(self, result: dict) -> None:
        partial = self.folder / "result.partial"
        partial.write_text(json.dumps(result, allow_nan=False))
        partial.replace(self.folder / RESULT_NAME)


def end_after(seconds: float, report: Report) -> None:
    """Ends this process, whatever it is doing, once its time limit has passed."""

    def end() -> None:
        report.send("log", line="Time limit reached. The job stops.")
        os._exit(1)

    timer = threading.Timer(seconds, end)
    timer.daemon = True
    timer.start()
