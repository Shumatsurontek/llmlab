"""One training on Modal. The studio reads its events from a shared Dict and its adapter from a Volume."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

VOLUME_FOLDER = "/adapters"
FLUSH_SECONDS = 1.0
MAX_BATCH = 200
CLOSE_SECONDS = 30
ERROR_CHARS = 500


def claim_key(job_id: str) -> str:
    return f"{job_id}/claim"


def events_key(job_id: str, number: int) -> str:
    return f"{job_id}/events/{number}"


class DictReport:
    """Sends events in groups from another thread, so that the network never slows the training."""

    def __init__(self, store, job_id: str) -> None:
        self._store, self._job_id = store, job_id
        self._started = time.monotonic()
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        self._closing = threading.Event()
        self._sent = 0
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def send(self, kind: str, **payload) -> None:
        elapsed = round(time.monotonic() - self._started, 2)
        self._waiting.put({"type": kind, "elapsed": elapsed, **payload})

    def _flush(self) -> None:
        batch = []
        while len(batch) < MAX_BATCH and not self._waiting.empty():
            batch.append(self._waiting.get())
        if batch:
            self._store.put(events_key(self._job_id, self._sent), batch)
            self._sent += 1

    def _work(self) -> None:
        while not self._closing.wait(FLUSH_SECONDS):
            self._flush()

    def close(self) -> None:
        """Everything sent before this call is stored when it returns."""
        self._closing.set()
        self._thread.join(timeout=CLOSE_SECONDS)
        while not self._waiting.empty():
            self._flush()


def run(job: dict) -> dict:
    """Never raises for a failed training: the reason comes back as text, without the machine's libraries."""
    import modal

    from studio_gpu.train import train

    store = modal.Dict.from_name(job["store"])
    if not store.put(claim_key(job["id"]), modal.current_function_call_id(), skip_if_exists=True):
        return {
            "error": "The job was cancelled, or Modal moved it to another machine. It did not start again."
        }
    report = DictReport(store, job["id"])
    out = Path(VOLUME_FOLDER) / job["id"]
    try:
        out.mkdir()
        result = train(job["spec"], out, report)
        modal.Volume.from_name(job["volume"]).commit()
        report.send("log", line="Done")
        return {"result": result}
    except Exception as error:
        report.send("log", line=f"{type(error).__name__}: {error}"[:ERROR_CHARS])
        return {"error": f"{type(error).__name__}: {error}"[:ERROR_CHARS]}
    finally:
        report.close()
