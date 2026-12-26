"""Jobs that run as a process on this Mac, in their own folder, and outlive the studio."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from studio_gpu.report import CLAIM_NAME, EVENTS_NAME, RESULT_NAME, claim

from studio.limits import MAX_EVENTS_PER_PAGE, STOP_CONFIRM_SECONDS
from studio.process import signal_group
from studio.trainer import Job, Update

CANCELLED = "cancelled"
ERROR_CHARS = 400
TRACEBACK = "Traceback (most recent call last)"
KILLED = "It was ended from outside before it could finish. Resume runs this step again."
LARGE_FILES = ("model.gguf", "model.safetensors", "adapter_model.safetensors")


def alive(pid: int) -> bool:
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
        if reaped == pid:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class LocalTrainer:
    prefix = "local"

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def folder(self, job: Job) -> Path:
        return self._root / job.id

    def command(self, job: Job) -> list[str]:
        raise NotImplementedError

    def payload(self, job: Job) -> dict:
        return {
            "id": job.id,
            "kind": job.kind,
            "gpu": job.gpu,
            "max_seconds": job.max_seconds,
            "spec": job.spec,
        }

    def environment(self) -> dict[str, str]:
        return dict(os.environ)

    def _pid(self, call_id: str) -> int:
        return int(call_id.removeprefix(f"{self.prefix}-"))

    def submit(self, job: Job) -> str:
        folder = self.folder(job)
        command = self.command(job)
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "job.json").write_text(json.dumps(self.payload(job)))
        with (folder / "output.txt").open("wb") as output:
            process = subprocess.Popen(
                [*command, str(folder)],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                env=self.environment(),
            )
        return f"{self.prefix}-{process.pid}"

    def _error(self, folder: Path) -> str:
        output = (folder / "output.txt").read_text(errors="replace").strip()
        return output.splitlines()[-1][:ERROR_CHARS] if TRACEBACK in output else KILLED

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        folder = self.folder(job)
        running = alive(self._pid(call_id))
        path = folder / EVENTS_NAME
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        lines = text[: text.rfind("\n") + 1].splitlines()
        page = tuple(json.loads(line) for line in lines[cursor : cursor + MAX_EVENTS_PER_PAGE])
        billed = max((event["elapsed"] for event in map(json.loads, lines[-1:])), default=0.0)
        end = cursor + len(page)
        state, result, error = "running" if lines else "starting", None, ""
        if end == len(lines) and not running:
            if (folder / RESULT_NAME).exists():
                state, result = "succeeded", json.loads((folder / RESULT_NAME).read_text())
            elif (folder / CANCELLED).exists():
                state = "cancelled"
            else:
                state, error = "failed", self._error(folder)
        return Update(state=state, cursor=end, events=page, billed_seconds=billed, result=result, error=error)

    def cancel(self, job: Job, call_id: str | None) -> bool:
        folder = self.folder(job)
        folder.mkdir(parents=True, exist_ok=True)
        if claim(folder, CANCELLED):
            return True
        owner = (folder / CLAIM_NAME).read_text()
        if owner == CANCELLED:
            return True
        pid = int(owner)
        if alive(pid):
            (folder / CANCELLED).touch()
            self.kill(folder, pid)
        deadline = time.monotonic() + STOP_CONFIRM_SECONDS
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        return not alive(pid)

    def kill(self, folder: Path, pid: int) -> None:
        signal_group(pid, signal.SIGKILL)

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None:
        """The file is already on this disk: a second name costs neither time nor space."""
        source = self.folder(job) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        partial.unlink(missing_ok=True)
        os.link(source, partial)
        partial.replace(target)

    def release(self, job: Job) -> None:
        """Drops the job's own name of each large file, so that deleting a model frees its space."""
        for name in LARGE_FILES:
            (self.folder(job) / name).unlink(missing_ok=True)
