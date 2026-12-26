"""Trains on a rented GPU at Modal. Only the training is paid: files, scores and chat stay on this Mac."""

from __future__ import annotations

import os
import time
from pathlib import Path

from studio_gpu import modal_job

from studio.catalogue import JOB_CORES, JOB_MEMORY_GIB
from studio.errors import StepFailed
from studio.limits import MAX_EVENTS_PER_PAGE, SCALEDOWN_SECONDS, STARTUP_MAX_SECONDS, STOP_CONFIRM_SECONDS
from studio.trainer import ConnectionLost, Job, Update
from studio.trainer.mac import GPU_PROJECT

APP_NAME = VOLUME_NAME = STORE_NAME = "llmlab-studio"
FUNCTION_NAME = "train"
BUILDER_VERSION = "2025.06"
PYTHON_VERSION = "3.12"
CANCELLED = "cancelled"
SIGN_IN = "Modal is not connected on this Mac. Run: uvx modal token new"
BUSY = f"Another training of the app {APP_NAME} is active at Modal. Stop it first: https://modal.com/apps"
CONFIRM_POLL_SECONDS = 0.5
ERROR_CHARS = 400
CLOCK_MARK = "@"


def _modal():
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", BUILDER_VERSION)
    import modal

    return modal


def _lost(modal) -> tuple[type[BaseException], ...]:
    errors = modal.exception
    return (errors.ConnectionError, errors.ServiceError, errors.InternalError, errors.ClientClosed, OSError)


def signed_in() -> bool:
    """Checks that a login exists. Its content is read by Modal's own library only."""
    chosen = os.environ.get("MODAL_CONFIG_PATH")
    file = Path(chosen) if chosen else Path.home() / ".modal.toml"
    return "MODAL_TOKEN_ID" in os.environ or file.is_file()


class ModalTrainer:
    def unavailable(self) -> str:
        return "" if signed_in() else SIGN_IN

    def _store(self, modal):
        return modal.Dict.from_name(STORE_NAME, create_if_missing=True)

    def definition(self, job: Job):
        """The app with one function, whose limits Modal enforces even when this Mac is off."""
        modal = _modal()
        image = (
            modal.Image.debian_slim(python_version=PYTHON_VERSION)
            .uv_sync(str(GPU_PROJECT), extras=["train"], frozen=True)
            .add_local_python_source("studio_gpu")
        )
        app = modal.App(APP_NAME)
        function = app.function(
            name=FUNCTION_NAME,
            image=image,
            gpu=job.gpu,
            cpu=JOB_CORES,
            memory=JOB_MEMORY_GIB * 1024,
            timeout=job.max_seconds,
            startup_timeout=STARTUP_MAX_SECONDS,
            retries=0,
            max_containers=1,
            min_containers=0,
            single_use_containers=True,
            scaledown_window=SCALEDOWN_SECONDS,
            volumes={modal_job.VOLUME_FOLDER: modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)},
            include_source=False,
        )(modal_job.run)
        return app, function

    def _busy(self, modal) -> bool:
        """The ledger knows this studio's jobs only. Modal also knows those of another copy of it."""
        try:
            stats = modal.Function.from_name(APP_NAME, FUNCTION_NAME).get_current_stats()
        except modal.exception.NotFoundError:
            return False
        return stats.num_total_runners > 0 or stats.backlog > 0

    def interruption(self, job: Job) -> str:
        return ""

    def submit(self, job: Job) -> str:
        assert job.kind == "train", "only the training runs on Modal"
        if not signed_in():
            raise StepFailed(SIGN_IN)
        modal = _modal()
        if self._busy(modal):
            raise StepFailed(BUSY)
        self._store(modal).hydrate()
        app, function = self.definition(job)
        app.deploy(environment_name=None)
        started = time.time()
        call = function.spawn({"id": job.id, "spec": job.spec, "store": STORE_NAME, "volume": VOLUME_NAME})
        return f"{call.object_id}{CLOCK_MARK}{started:.0f}"

    def _split(self, call_id: str) -> tuple[str, float]:
        name, started = call_id.split(CLOCK_MARK)
        return name, float(started)

    def _outcome(self, modal, name: str) -> tuple[str, dict | None, str]:
        """state, result, error. Raises the connection errors of Modal's library."""
        try:
            reply = modal.FunctionCall.from_id(name).get(timeout=0)
        except modal.exception.FunctionTimeoutError:
            return "failed", None, "The training passed its time limit. Modal stopped it."
        except modal.exception.OutputExpiredError:
            return "failed", None, "Modal no longer has the result of this job."
        except TimeoutError:
            return "running", None, ""
        except modal.exception.InputCancellation:
            return "cancelled", None, ""
        except modal.exception.RemoteError as error:
            text = str(error)[:ERROR_CHARS]
            return (
                ("cancelled" if "cancel" in text.lower() or "terminated" in text.lower() else "failed"),
                None,
                text,
            )
        if "error" in reply:
            return "failed", None, reply["error"]
        return "succeeded", reply["result"], ""

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        """The time is counted from the submission, so the price shown is never below Modal's."""
        modal = _modal()
        name, started = self._split(call_id)
        try:
            state, result, error = self._outcome(modal, name)
            store = self._store(modal)
            events: list[dict] = []
            end = cursor
            while len(events) < MAX_EVENTS_PER_PAGE:
                batch = store.get(modal_job.events_key(job.id, end))
                if batch is None:
                    break
                events += batch
                end += 1
            else:
                state, result, error = "running", None, ""
        except _lost(modal) as problem:
            raise ConnectionLost(f"Modal does not answer: {type(problem).__name__}") from problem
        if state == "running" and end == 0:
            state = "starting"
        return Update(
            state=state,
            cursor=end,
            events=tuple(events),
            billed_seconds=max(0.0, time.time() - started),
            result=result,
            error=error,
        )

    def cancel(self, job: Job, call_id: str | None) -> bool:
        """Takes the job if it has not started, otherwise ends its machine and waits until it is gone."""
        modal = _modal()
        try:
            store = self._store(modal)
            store.put(modal_job.claim_key(job.id), CANCELLED, skip_if_exists=True)
            owner = store.get(modal_job.claim_key(job.id))
            name = self._split(call_id)[0] if call_id else owner
            if name == CANCELLED:
                return True
            modal.FunctionCall.from_id(name).cancel(terminate_containers=True)
            function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
            deadline = time.monotonic() + STOP_CONFIRM_SECONDS
            while time.monotonic() < deadline:
                ended = self._outcome(modal, name)[0] != "running"
                if ended and function.get_current_stats().num_total_runners == 0:
                    return True
                time.sleep(CONFIRM_POLL_SECONDS)
        except _lost(modal) as problem:
            raise ConnectionLost(f"Modal does not answer: {type(problem).__name__}") from problem
        return False

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None:
        modal = _modal()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        try:
            with partial.open("wb") as out:
                for chunk in modal.Volume.from_name(VOLUME_NAME).read_file(f"{job.id}/{name}"):
                    out.write(chunk)
        except _lost(modal) as problem:
            raise ConnectionLost(f"Modal does not answer: {type(problem).__name__}") from problem
        except modal.exception.NotFoundError as problem:
            raise StepFailed(f"{name} is no longer at Modal") from problem
        partial.replace(target)

    def release(self, job: Job) -> None:
        """Deletes what the job left at Modal, where storage is billed by the month."""
        modal = _modal()
        store = self._store(modal)
        number = 0
        while store.pop(modal_job.events_key(job.id, number), None) is not None:
            number += 1
        store.pop(modal_job.claim_key(job.id), None)
        modal.Volume.from_name(VOLUME_NAME).remove_file(job.id, recursive=True)
