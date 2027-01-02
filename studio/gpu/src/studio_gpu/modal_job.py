"""One training on Modal. The studio reads its events from a shared Dict and its adapter from a Volume."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

from studio_gpu.guard import claim_key

VOLUME_FOLDER = "/adapters"
FLUSH_SECONDS = 1.0
MAX_BATCH = 200
CLOSE_SECONDS = 30
ERROR_CHARS = 500
START = "start"
TAKEN = "It was cancelled before it started."
MOVED_TOO_LATE = "Modal took its machine back when no time was left. Resume goes on from the last check."


def start_folder(job_id: str) -> str:
    """Where the studio puts the trained version that this job goes on from. It is beside the job's own
    folder, which only the job makes."""
    return f"{job_id}-{START}"


def first_start_key(job_id: str) -> str:
    return f"{job_id}/first-start"


def late_key(job_id: str) -> str:
    return f"{job_id}/late"


def events_key(job_id: str, number: int) -> str:
    return f"{job_id}/events/{number}"


class DictReport:
    """Sends events in groups from another thread, so that the network never slows the training."""

    def __init__(self, store, job_id: str, volume, *, before: float) -> None:
        """`before` is the time that an earlier machine already spent on this job. Its events stay."""
        self._store, self._job_id, self._volume = store, job_id, volume
        self._started = time.monotonic() - before
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        self._closing = threading.Event()
        self._sent = 0
        while store.contains(events_key(job_id, self._sent)):
            self._sent += 1
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def send(self, kind: str, **payload) -> None:
        elapsed = round(time.monotonic() - self._started, 2)
        self._waiting.put({"type": kind, "elapsed": elapsed, **payload})

    def saved(self) -> None:
        """A machine that is stopped loses what was not committed."""
        self._volume.commit()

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


def _turn_off_after(seconds: float, store, job_id: str, call_id: str) -> threading.Timer:
    """Modal's own limit starts again on each machine, so the job also ends itself."""
    import modal

    def turn_off() -> None:
        try:
            store.put(late_key(job_id), time.time())
        except Exception as error:
            print(f"Could not tell the studio: {type(error).__name__}")
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)

    timer = threading.Timer(seconds, turn_off)
    timer.daemon = True
    timer.start()
    return timer


def run(job: dict) -> dict:
    """The end is part of the answer, because the studio may only ask for it hours later."""
    try:
        answer = _run(job)
    except Exception as error:
        answer = {"error": f"{type(error).__name__}: {error}"[:ERROR_CHARS]}
    return {**answer, "ended_at": time.time()}


def _run(job: dict) -> dict:
    """A failed training comes back as text, without the machine's libraries. The clock runs before those
    libraries load, because loading them can fail too.

    Modal can take a machine back and start the job again on another one. It then goes on from the last check,
    in the time that remains since its first start."""
    import modal

    store, own = modal.Dict.from_name(job["store"]), modal.current_function_call_id()
    moved = not store.put(claim_key(job["id"]), own, skip_if_exists=True)
    if moved and store.get(claim_key(job["id"])) != own:
        return {"error": TAKEN}
    store.put(first_start_key(job["id"]), time.time(), skip_if_exists=True)
    spent = max(0.0, time.time() - store.get(first_start_key(job["id"])))
    left = job["max_seconds"] - spent
    if left <= 0:
        return {"error": MOVED_TOO_LATE}
    timer = _turn_off_after(left, store, job["id"], own)
    volume = modal.Volume.from_name(job["volume"])
    report = DictReport(store, job["id"], volume, before=spent)
    out = Path(VOLUME_FOLDER) / job["id"]
    spec = {**job["spec"], "most_seconds": left}
    if START in spec:
        spec[START] = {**spec[START], "folder": str(Path(VOLUME_FOLDER) / start_folder(job["id"]))}
    if moved:
        spec["resume"] = [*spec["resume"], job["id"]]
        report.send("moved")
    try:
        from studio_gpu.train import train

        out.mkdir(exist_ok=moved)
        result = train(spec, out, report)
        report.saved()
        report.send("log", line="Done")
        return {"result": result}
    except Exception as error:
        report.send("log", line=f"{type(error).__name__}: {error}"[:ERROR_CHARS])
        return {"error": f"{type(error).__name__}: {error}"[:ERROR_CHARS]}
    finally:
        timer.cancel()
        report.close()
