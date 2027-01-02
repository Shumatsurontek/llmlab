"""Trains on a rented GPU at Modal. Only the training is paid: files, scores and chat stay on this Mac."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from studio_gpu import guard, methods, modal_job

from studio.catalogue import GUARD_CORES, GUARD_MEMORY_MIB, MEMORY_CEILING
from studio.config import PREVIEW_OFF, previewing
from studio.db import session
from studio.errors import Refused, StepFailed
from studio.ledger import jobs_at_modal
from studio.limits import (
    GUARD_SEEN_SECONDS,
    GUARD_SPARE_SECONDS,
    GUARD_STARTS,
    MAX_EVENTS_PER_PAGE,
    MAX_OTHER_APPS,
    SCALEDOWN_SECONDS,
    SENDER_KEPT_SECONDS,
    STARTUP_MAX_SECONDS,
    STARTUP_ONCE_SECONDS,
    STOP_CONFIRM_SECONDS,
    life_seconds,
    most_paid_seconds,
)
from studio.trainer import FINAL_STATES, AnswerLost, ConnectionLost, Ended, Job, Update
from studio.trainer.mac import GPU_PROJECT

SHARED_APP = VOLUME_NAME = STORE_NAME = "llmlab-studio"
FUNCTION_NAME = "train"
GUARD_NAME = "guard"
BUILDER_VERSION = "2025.06"
PYTHON_VERSION = "3.12"
SIGN_IN = "Modal is not connected on this Mac. Run: uvx modal token new"
BUSY = "This training is already active at Modal. Stop it first: https://modal.com/apps"
TOO_LONG = "The training passed its time limit. Its machine is off."
NEVER_BEGAN = (
    f"The training had not begun after {STARTUP_MAX_SECONDS // 60} minutes, so it was stopped. "
    "Modal had no card free, or its machine could not start. Try again, or choose another card."
)
STOPPED_THERE = "The training was stopped at Modal."
NOT_STOPPED = (
    "The guard at Modal has not stopped this job yet. It tries again for up to "
    f"{guard.PATIENCE_SECONDS // 3600} hours. Check https://modal.com/apps."
)
NO_ANSWER = "Modal does not answer"
LOGIN_REFUSED = "Modal refuses this Mac's login. If that lasts, run: uvx modal token new"
FORGOTTEN = "Modal no longer knows this job."
ELSEWHERE = (
    "Another copy of the studio has a training at Modal, {app}. Neither copy counts what the other spends, "
    "so nothing was sent. Wait until it ends, or stop it at https://modal.com/apps"
)
SENDS_ELSEWHERE = (
    "Another copy of the studio is sending a training to Modal. Neither copy counts what the other spends, "
    f"so nothing was sent. Try again in {SENDER_KEPT_SECONDS // 60} minutes"
)
STILL_THERE = (
    "An earlier training of this studio still has a machine at Modal, {app}, so nothing was sent. "
    "Stop it at https://modal.com/apps"
)
TOO_MANY_APPS = (
    f"More than {MAX_OTHER_APPS} other apps of the studio are still at Modal, too many to check, so nothing "
    "was sent. Stop the old ones at https://modal.com/apps"
)
NOT_CHECKED = (
    "Modal did not say whether another copy of the studio has a training there ({error}), so nothing was sent"
)
START_NOT_SENT = "The version to go on from could not be sent to Modal ({error}), so nothing was started"
SENDER_KEY = "sender"
CONFIRM_POLL_SECONDS = 0.5
CANCEL_SEEN_SECONDS = 10
ERROR_CHARS = 400
CLOCK_MARK = "@"
EXACTLY = {"H100": "H100!"}
DEPLOYING, SENDING = threading.Lock(), threading.Lock()


def own_app(job_id: str) -> str:
    """Each training has its app, so nothing that ends one can reach another."""
    return f"{SHARED_APP}-{job_id}"


def _app(job: Job) -> str:
    return job.app or SHARED_APP


def _modal():
    """The only door to Modal."""
    if previewing():
        raise Refused(PREVIEW_OFF)
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", BUILDER_VERSION)
    import modal

    return modal


def _lost(modal) -> tuple[type[BaseException], ...]:
    """What says nothing about the job itself. A login can be refused for a moment too."""
    errors = modal.exception
    return (
        errors.ConnectionError,
        errors.ServiceError,
        errors.InternalError,
        errors.ResourceExhaustedError,
        errors.AuthError,
        errors.ClientClosed,
        OSError,
    )


@contextmanager
def _answers(modal):
    """An error of Modal's library about a job that was sent never means that the job failed."""
    try:
        yield
    except modal.exception.NotFoundError:
        raise
    except modal.exception.AuthError as problem:
        raise ConnectionLost(LOGIN_REFUSED) from problem
    except (modal.exception.Error, *_lost(modal)) as problem:
        raise ConnectionLost(f"{NO_ANSWER}: {type(problem).__name__}") from problem


def signed_in() -> bool:
    """Checks that a login exists. Its content is read by Modal's own library only."""
    chosen = os.environ.get("MODAL_CONFIG_PATH")
    file = Path(chosen) if chosen else Path.home() / ".modal.toml"
    return "MODAL_TOKEN_ID" in os.environ or file.is_file()


class ModalTrainer:
    def __init__(self, database: Path) -> None:
        """`database` holds the ledger of this copy of the studio."""
        self._database = database

    def unavailable(self) -> str:
        if previewing():
            return PREVIEW_OFF
        return "" if signed_in() else SIGN_IN

    def _store(self, modal):
        return modal.Dict.from_name(STORE_NAME, create_if_missing=True)

    def definition(self, job: Job):
        """The training and its guard, whose limits Modal enforces even when this Mac is off."""
        modal = _modal()
        plain = modal.Image.debian_slim(python_version=PYTHON_VERSION)
        image = plain.uv_sync(str(GPU_PROJECT), extras=["train"], frozen=True).add_local_python_source(
            "studio_gpu"
        )
        app = modal.App(_app(job))
        function = app.function(
            name=FUNCTION_NAME,
            image=image,
            gpu=EXACTLY.get(job.gpu, job.gpu),
            cpu=(job.cores, job.cores),
            memory=(job.memory_gb * 1024, job.memory_gb * 1024 * MEMORY_CEILING),
            region=None if job.region == "any" else job.region,
            timeout=job.max_seconds,
            startup_timeout=STARTUP_ONCE_SECONDS,
            retries=0,
            max_containers=1,
            min_containers=0,
            single_use_containers=True,
            scaledown_window=SCALEDOWN_SECONDS,
            volumes={modal_job.VOLUME_FOLDER: modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)},
            include_source=False,
        )(modal_job.run)
        app.function(
            name=GUARD_NAME,
            image=plain.add_local_python_source("studio_gpu"),
            cpu=(GUARD_CORES, GUARD_CORES),
            memory=GUARD_MEMORY_MIB,
            timeout=round(most_paid_seconds(job.max_seconds)) + guard.PATIENCE_SECONDS + GUARD_SPARE_SECONDS,
            startup_timeout=STARTUP_ONCE_SECONDS,
            retries=GUARD_STARTS - 1,
            max_containers=GUARD_STARTS,
            min_containers=0,
            single_use_containers=True,
            scaledown_window=SCALEDOWN_SECONDS,
            include_source=False,
        )(guard.run)
        return app, function

    def _busy(self, modal, app: str, function: str = FUNCTION_NAME) -> bool:
        """Whether this function still has a machine, or a call that waits for one."""
        try:
            stats = modal.Function.from_name(app, function).get_current_stats()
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
        if self._busy(modal, _app(job)):
            raise StepFailed(BUSY)
        with DEPLOYING:
            app, _ = self.definition(job)
            app.deploy(environment_name=None)
        if modal_job.START in job.spec:
            self._send_start(modal, job)
        with SENDING:
            try:
                self._refuse_two_copies(modal, job)
            except StepFailed:
                self._forget(modal, modal_job.start_folder(job.id))
                raise
            started = time.time()
            try:
                call = modal.Function.from_name(_app(job), GUARD_NAME).spawn(self._watch(job))
            except _lost(modal) as problem:
                raise AnswerLost from problem
        return f"{call.object_id}{CLOCK_MARK}{started:.0f}"

    def _send_start(self, modal, job: Job) -> None:
        """The trained version that this training goes on from. It is there before anything is paid."""
        here, there = Path(job.spec[modal_job.START]["folder"]), modal_job.start_folder(job.id)
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
        try:
            with volume.batch_upload(force=True) as sending:
                for name in methods.ADAPTER_FILES:
                    sending.put_file(str(here / name), f"{there}/{name}")
        except (modal.exception.Error, *_lost(modal)) as problem:
            raise StepFailed(START_NOT_SENT.format(error=type(problem).__name__)) from problem

    def _refuse_two_copies(self, modal, job: Job) -> None:
        """Each copy counts its own spending only, so two of them never train at once on one account.

        The copies take turns to look and send: without that, both could look before either has sent. The turn
        is kept for a while after the send, until Modal's own list surely shows it."""
        try:
            store = self._store(modal)
            self._take_turn(store, job)
            try:
                self._refuse_what_runs_elsewhere(modal)
                if store.get(SENDER_KEY)["job"] != job.id:
                    raise StepFailed(SENDS_ELSEWHERE)
            except Exception:
                self._leave_turn(store, job)
                raise
        except StepFailed:
            raise
        except Exception as problem:
            raise StepFailed(NOT_CHECKED.format(error=type(problem).__name__)) from problem

    def _take_turn(self, store, job: Job) -> None:
        mine = {"job": job.id, "at": time.time()}
        store.put(SENDER_KEY, mine, skip_if_exists=True)
        held = store.get(SENDER_KEY)
        if held is not None and held["job"] == job.id:
            return
        recent = held is not None and abs(time.time() - held["at"]) < SENDER_KEPT_SECONDS
        with session(self._database) as connection:
            running, settled, _ = jobs_at_modal(connection)
        if recent and held["job"] not in running | settled:
            raise StepFailed(SENDS_ELSEWHERE)
        store.put(SENDER_KEY, mine)

    def _leave_turn(self, store, job: Job) -> None:
        """Nothing was sent. A turn that can't be given back ends by itself."""
        try:
            if (store.get(SENDER_KEY) or {}).get("job") == job.id:
                store.pop(SENDER_KEY, None)
        except Exception as error:
            print(f"The turn of {job.id} ends by itself: {type(error).__name__}")

    def _refuse_what_runs_elsewhere(self, modal) -> None:
        """The ledger is read after Modal's list: a job is written there before its app exists.

        A listed app may have no machine, so each one is asked."""
        listed = [app.name or "" for app in modal.Environment.from_context().apps.list()]
        with session(self._database) as connection:
            running, settled, shared = jobs_at_modal(connection)
        here = {own_app(one) for one in running} | ({SHARED_APP} if shared else set())
        before = {own_app(one) for one in settled}
        others = [
            name
            for name in listed
            if (name == SHARED_APP or name.startswith(f"{SHARED_APP}-")) and name not in here
        ]
        for name in others[:MAX_OTHER_APPS]:
            if self._busy(modal, name):
                raise StepFailed((STILL_THERE if name in before else ELSEWHERE).format(app=name))
            if self._busy(modal, name, GUARD_NAME):
                if name not in before:
                    raise StepFailed(ELSEWHERE.format(app=name))
            elif name in before:
                self._take_down(modal, name)
        if len(others) > MAX_OTHER_APPS:
            raise StepFailed(TOO_MANY_APPS)

    def _take_down(self, modal, name: str) -> None:
        """An app of ours that could not be closed when its job was settled. It costs nothing meanwhile."""
        try:
            modal.App.lookup(name).stop()
        except Exception as error:
            print(f"Could not take down {name}: {type(error).__name__}: {error}")

    def _watch(self, job: Job) -> dict:
        """The guard is all that this Mac sends. It sends the training."""
        return {
            "id": job.id,
            "store": STORE_NAME,
            "app": _app(job),
            "function": FUNCTION_NAME,
            "begin_seconds": STARTUP_MAX_SECONDS,
            "life_seconds": life_seconds(job.max_seconds),
            "job": {
                "id": job.id,
                "spec": job.spec,
                "store": STORE_NAME,
                "volume": VOLUME_NAME,
                "max_seconds": job.max_seconds,
            },
        }

    def find(self, job: Job) -> str | None:
        """The guard writes its own name first, so a lost answer doesn't cost the job."""
        modal = _modal()
        deadline = time.monotonic() + GUARD_SEEN_SECONDS
        with _answers(modal):
            store = self._store(modal)
            while (began := store.get(guard.began_key(job.id))) is None:
                if time.monotonic() >= deadline:
                    return None
                time.sleep(CONFIRM_POLL_SECONDS)
        return f"{began['guard']}{CLOCK_MARK}{began['at']:.0f}"

    def _split(self, call_id: str) -> tuple[str, float]:
        name, started = call_id.split(CLOCK_MARK)
        return name, float(started)

    def _outcome(self, modal, name: str) -> tuple[str, dict | None, str, float | None]:
        """state, result, error, end. Raises what Modal's library says of the network."""
        try:
            reply = modal.FunctionCall.from_id(name).get(timeout=0)
        except modal.exception.FunctionTimeoutError:
            return "failed", None, TOO_LONG, None
        except modal.exception.OutputExpiredError:
            return "failed", None, "Modal no longer has the result of this job.", None
        except TimeoutError:
            return "running", None, "", None
        except modal.exception.InputCancellation:
            return "cancelled", None, "", None
        except modal.exception.RemoteError as error:
            text = str(error)[:ERROR_CHARS]
            return (
                ("cancelled" if "cancel" in text.lower() or "terminated" in text.lower() else "failed"),
                None,
                text,
                None,
            )
        except (modal.exception.InternalFailure, modal.exception.ExecutionError) as error:
            return "failed", None, str(error)[:ERROR_CHARS], None
        except (modal.exception.Error, OSError):
            raise
        except Exception as error:
            return "failed", None, f"{type(error).__name__}: {error}"[:ERROR_CHARS], None
        if "error" in reply:
            return "failed", None, reply["error"], reply.get("ended_at")
        return "succeeded", reply["result"], "", reply.get("ended_at")

    def _training(self, store, job: Job) -> str | None:
        """The training's own name, `NOT_SENT`, or nothing while nobody knows it."""
        holder = store.get(guard.call_key(job.id)) or store.get(guard.claim_key(job.id))
        return holder if holder == guard.NOT_SENT or guard.is_training(holder) else None

    def _without_training(self, modal, store, job: Job, watcher: str) -> tuple[str, str, float | None]:
        """state, error, end, while no training is known. The guard sends it, or says that it never will."""
        told = store.get(guard.guard_key(job.id))
        if told is not None and not self._busy(modal, _app(job)):
            return "failed", NEVER_BEGAN, told["at"]
        if store.get(guard.sending_key(job.id)) is None and told is None:
            error = self._over_because(modal, watcher)
            if error is not None and self._training(store, job) is None:
                return "failed", f"The guard at Modal could not start. {error}".strip(), None
        return "running", "", None

    def _over_because(self, modal, name: str) -> str | None:
        """Nothing while the guard runs, otherwise its error if it had one."""
        try:
            modal.FunctionCall.from_id(name).get(timeout=0)
        except TimeoutError:
            return None
        except _lost(modal):
            raise
        except (Exception, modal.exception.InputCancellation) as error:
            return str(error)[:ERROR_CHARS]
        return ""

    def _state(self, modal, store, job: Job, watcher: str) -> tuple[str, dict | None, str, float | None]:
        """What became of the job, with the reason that the person needs."""
        name = self._training(store, job)
        if name is None:
            state, error, ended = self._without_training(modal, store, job, watcher)
            return state, None, error, ended
        stopped_by_person = store.get(guard.claim_key(job.id)) == guard.CANCELLED
        if name == guard.NOT_SENT:
            return ("cancelled", None, "", None) if stopped_by_person else ("failed", None, NEVER_BEGAN, None)
        late, told = (store.get(key(job.id)) for key in (modal_job.late_key, guard.guard_key))
        try:
            state, result, error, ended = self._outcome(modal, name)
        except (modal.exception.Error, OSError):
            if told is None or told["state"] != guard.STOPPED:
                raise
            state, result, error, ended = "failed", None, "", None
        if state in ("running", "succeeded"):
            return state, result, error, ended
        if error == modal_job.TAKEN:
            return (
                ("cancelled", None, "", ended) if stopped_by_person else ("failed", None, NEVER_BEGAN, ended)
            )
        if stopped_by_person and not error:
            return "cancelled", None, "", ended or (told["at"] if told else None)
        if ended is None:
            if late is not None:
                return "failed", None, TOO_LONG, late
            if told is not None and told["why"] != guard.CANCELLED:
                why = TOO_LONG if told["why"] == guard.TOO_LONG else NEVER_BEGAN
                return "failed", None, why, told["at"]
        return state, None, error, ended

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        """The time is counted from the moment the training was sent, so the price shown is never below
        Modal's. It ends when the job ended, however late the studio asks."""
        modal = _modal()
        watcher, started = self._split(call_id)
        try:
            with _answers(modal):
                store = self._store(modal)
                state, result, error, ended = self._state(modal, store, job, watcher)
                sending, told = (store.get(key(job.id)) for key in (guard.sending_key, guard.guard_key))
                by_person = store.get(guard.claim_key(job.id)) == guard.CANCELLED
                never_sent = sending is None or store.get(guard.call_key(job.id)) == guard.NOT_SENT
                events: list[dict] = []
                end, more = cursor, False
                while len(events) < MAX_EVENTS_PER_PAGE:
                    batch = store.get(modal_job.events_key(job.id, end))
                    if batch is None:
                        break
                    events += batch
                    end += 1
                else:
                    state, result, error, more = "running", None, "", True
        except modal.exception.NotFoundError as problem:
            if time.time() - started <= most_paid_seconds(job.max_seconds):
                raise ConnectionLost(FORGOTTEN) from problem
            state, result, error, ended, sending, told = "failed", None, FORGOTTEN, None, None, None
            never_sent, by_person, events, end, more = False, False, [], cursor, False
        if state == "running" and end == 0:
            state = "starting"
        seconds = time.time() - started if ended is None or sending is None else ended - sending["at"]
        stuck = told is not None and told["state"] == guard.NOT_STOPPED and state not in FINAL_STATES
        return Update(
            state=state,
            cursor=end,
            events=tuple(events),
            billed_seconds=0.0 if never_sent else min(max(0.0, seconds), most_paid_seconds(job.max_seconds)),
            result=result,
            error=error,
            more=more,
            warning=f"{NOT_STOPPED} {told['error']}" if stuck else "",
            estimated=error == NEVER_BEGAN and not never_sent,
            reason=STOPPED_THERE if state == "cancelled" and not by_person else "",
        )

    def _gone(self, modal, store, job: Job) -> Ended | None:
        """Whether nothing of this job runs any more, by Modal's own answer. The claim comes before this, so a
        guard that has not sent the training yet never will."""
        name, sending = self._training(store, job), store.get(guard.sending_key(job.id))
        if name == guard.NOT_SENT or (name is None and sending is None):
            return Ended(seconds=0.0)
        told, ended = store.get(guard.guard_key(job.id)), None
        if name is not None:
            try:
                state, _, _, ended = self._outcome(modal, name)
            except (modal.exception.Error, OSError):
                state = "not told, so what still runs decides"
            if state == "running":
                return None
        elif told is None:
            return None
        if self._busy(modal, _app(job)):
            return None
        ended = ended or (told["at"] if told else None)
        return Ended(seconds=None if ended is None or sending is None else max(0.0, ended - sending["at"]))

    def cancel(self, job: Job, call_id: str | None) -> Ended | None:
        """Takes the job if it has not started, otherwise ends its machine and waits until it is gone.

        A machine that crashes while starting comes back after a cancel, so its app is stopped. It holds this
        job only."""
        modal = _modal()
        deadline = time.monotonic() + STOP_CONFIRM_SECONDS
        asked_at = None
        with _answers(modal):
            store = self._store(modal)
            store.put(guard.claim_key(job.id), guard.CANCELLED, skip_if_exists=True)
            while True:
                if (ended := self._gone(modal, store, job)) is not None:
                    return ended
                name = self._training(store, job)
                if name is not None and name != guard.NOT_SENT and asked_at is None:
                    modal.FunctionCall.from_id(name).cancel(terminate_containers=True)
                    asked_at = time.monotonic()
                    continue
                if asked_at is not None and time.monotonic() >= asked_at + CANCEL_SEEN_SECONDS:
                    self.close(job)
                if time.monotonic() >= deadline:
                    return None
                time.sleep(CONFIRM_POLL_SECONDS)

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None:
        modal = _modal()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial")
        try:
            with _answers(modal), partial.open("wb") as out:
                for chunk in modal.Volume.from_name(VOLUME_NAME).read_file(f"{job.id}/{name}"):
                    out.write(chunk)
        except modal.exception.NotFoundError as problem:
            raise StepFailed(f"{name} is no longer at Modal") from problem
        partial.replace(target)

    def close(self, job: Job) -> None:
        """An app without a machine costs nothing, but Modal lists it and limits how many there are."""
        if not job.app:
            return
        modal = _modal()
        try:
            modal.App.lookup(job.app).stop()
        except modal.exception.NotFoundError:
            return

    def release(self, job: Job) -> None:
        """Deletes what the job left at Modal, where storage is billed by the month. What says that its
        training was sent stays: a guard that starts again would send a second one. Modal forgets it after
        a week."""
        modal = _modal()
        store = self._store(modal)
        number = 0
        while store.pop(modal_job.events_key(job.id, number), None) is not None:
            number += 1
        for folder in (job.id, modal_job.start_folder(job.id)):
            self._forget(modal, folder)

    def _forget(self, modal, folder: str) -> None:
        try:
            modal.Volume.from_name(VOLUME_NAME).remove_file(folder, recursive=True)
        except modal.exception.NotFoundError:
            return
