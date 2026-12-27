"""Runs one paid job: reserve, submit, follow, stop, settle. Safe to call again after a crash."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from studio import catalogue, ledger
from studio.db import add_event, dumps, transaction
from studio.errors import NotSent, StepFailed, Stopped, StudioError
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    DOWNLOAD_ATTEMPTS,
    POLL_ERROR_BACKOFF_SECONDS,
    POLL_SECONDS,
    RESULT_KEPT_SECONDS,
    SCALEDOWN_SECONDS,
    most_paid_seconds,
)
from studio.trainer import FINAL_STATES, AnswerLost, ConnectionLost, Job, Update

if TYPE_CHECKING:
    from studio.pipeline.context import Context
    from studio.trainer import Ended

STOP_ATTEMPTS = 3
NEVER_ARRIVED = "The studio closed, or the connection dropped, while the job was starting."
ESTIMATED = (
    "The studio counts ${spent:.2f} for it, an estimate: Modal doesn't bill the wait for a card, but it does "
    "bill a machine that can't start, and it doesn't say which one this was."
)
NOT_CONFIRMED = {
    "mac": "Could not confirm that the job on this Mac stopped. Press Stop again.",
    "modal": "Could not confirm that the GPU stopped. Check https://modal.com/apps, then press Stop again.",
}
CONFIRMED_LATER = {"mac": "Its machine is free again.", "modal": "The GPU is off."}
STOPPED = {
    "mac": "You stopped the run. The Mac is free again.",
    "modal": "You stopped the run. The GPU is off.",
}


def not_confirmed(job: Job) -> str:
    return NOT_CONFIRMED[catalogue.gpu(job.gpu).place]


def _stopped(job: Job) -> str:
    return STOPPED[catalogue.gpu(job.gpu).place]


def worst_usd(job: Job) -> float:
    """All its time, and every attempt at bringing its files here."""
    files = DOWNLOAD_ATTEMPTS * catalogue.download_usd(job.gpu, job.download_gb)
    return most_paid_seconds(job.max_seconds) * catalogue.most_usd_per_second(job) + files


def stored(entry: dict) -> Job:
    """Jobs saved before these were chosen brought back small files only, from the usual machine."""
    return Job(**{"download_gb": 0.0, **catalogue.USUAL_MACHINE, **entry})


def load(context: Context) -> dict | None:
    row = context.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (context.id, context.loop, context.step),
    ).fetchone()
    return None if row["job"] is None else json.loads(row["job"])


def earlier(context: Context, *, gpu: str) -> list[str]:
    """The jobs that this step already ran on the same kind of machine, where their checkpoints still are."""
    held = load(context)
    if held is None:
        return []
    place = catalogue.gpu(gpu).place
    return [job["id"] for job in _all(held) if catalogue.gpu(job["gpu"]).place == place]


def _all(held: dict) -> list[dict]:
    return [*held.get("earlier", []), held["job"]]


def _save(context: Context, held: dict) -> None:
    context.connection.execute(
        "UPDATE steps SET job = ? WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (dumps(held), context.id, context.loop, context.step),
    )


def bring(context: Context, job_id: str, files: list[tuple[str, Path]]) -> None:
    """Brings files that an earlier job of this step left on its machine."""
    held = load(context)
    assert held is not None, "a step that ran no job has no file to bring"
    left = next(job for job in _all(held) if job["id"] == job_id)
    for name, target in files:
        _download(context, stored(left), held["call_id"], name, target)


def release_all(context: Context) -> None:
    held = load(context)
    assert held is not None, "a step that ran no job has nothing to release"
    for used in _all(held):
        _release(context, stored(used))


def _is_open(context: Context, job_id: str) -> bool:
    row = context.connection.execute("SELECT state FROM ledger WHERE id = ?", (job_id,)).fetchone()
    return row is not None and row["state"] != "settled"


def _usd(job: Job, seconds: float) -> float:
    return 0.0 if seconds == 0 else (seconds + SCALEDOWN_SECONDS) * catalogue.usd_per_second(job)


def _age_seconds(connection, job: Job) -> float:
    row = connection.execute("SELECT created_at FROM ledger WHERE id = ?", (job.id,)).fetchone()
    return (datetime.now(UTC) - datetime.fromisoformat(row["created_at"])).total_seconds()


def elapsed_usd(connection, job: Job) -> float:
    """What a job can have cost since its reservation, for when the trainer can't tell."""
    return min(worst_usd(job), _usd(job, _age_seconds(connection, job)))


def _stopped_usd(connection, trainer, job: Job, ended: Ended) -> float:
    """Modal forgets a job after a week, so nothing is taken as free after that."""
    if trainer.name == "fake":
        row = connection.execute("SELECT spent_usd FROM ledger WHERE id = ?", (job.id,)).fetchone()
        return row["spent_usd"]
    if ended.seconds is None or _age_seconds(connection, job) > RESULT_KEPT_SECONDS:
        return elapsed_usd(connection, job)
    return min(worst_usd(job), _usd(job, ended.seconds))


def stop(connection, trainer, job: Job, call_id: str | None, *, attempts: int = STOP_ATTEMPTS) -> bool:
    """Stops the machine and settles its cost. Without an answer from the machine's owner nothing is settled:
    the whole reservation stays, and `clear_unconfirmed` asks again."""
    for attempt in range(attempts):
        try:
            ended = trainer.cancel(job, call_id)
        except ConnectionLost:
            ended = None
        if ended is not None:
            spent = _stopped_usd(connection, trainer, job, ended)
            ledger.settle(connection, job.id, spent_usd=spent, note="stopped")
            _close(trainer, job)
            return True
        if attempt < attempts - 1:
            time.sleep(POLL_SECONDS)
    ledger.mark_unconfirmed(connection, job.id, not_confirmed(job))
    return False


def _close(trainer, job: Job) -> None:
    """The job is over and its cost is settled, so a failure here changes neither."""
    try:
        trainer.close(job)
    except Exception as error:
        print(f"Could not take down {job.id}: {type(error).__name__}: {error}")


def clear_unconfirmed(connection, trainer) -> None:
    """Asks once more about each job of an ended run whose machine could not be confirmed as gone."""
    rows = connection.execute(
        """SELECT s.pipeline_id, s.job FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           JOIN ledger l ON l.id = json_extract(s.job, '$.job.id')
           WHERE l.state = 'unconfirmed' AND p.trainer = ? AND p.status != 'running'""",
        (trainer.name,),
    ).fetchall()
    for row in rows:
        held = json.loads(row["job"])
        job = stored(held["job"])
        if stop(connection, trainer, job, held["call_id"], attempts=1):
            place = catalogue.gpu(job.gpu).place
            words = (NOT_CONFIRMED[place], CONFIRMED_LATER[place], row["pipeline_id"])
            connection.execute("UPDATE steps SET error = replace(error, ?, ?) WHERE pipeline_id = ?", words)
            connection.execute("UPDATE pipelines SET reason = replace(reason, ?, ?) WHERE id = ?", words)


def _start(context: Context, make: Callable[[], Job]) -> dict:
    """The reservation names the job in the same transaction as the step, so a studio that closes here always
    finds both, or neither."""
    before = load(context)
    job = make()
    slim = {**asdict(job), "spec": {}}
    held = {"job": slim, "call_id": None, "cursor": 0, "result": None, "here": False}
    held["earlier"] = [] if before is None else _all(before)
    with transaction(context.connection):
        if context.should_stop():
            raise Stopped("You stopped the run")
        ledger.reserve(
            context.connection,
            account=context.trainer.account(job),
            job_id=job.id,
            pipeline_id=context.id,
            loop=context.loop,
            step=context.step,
            worst_usd=worst_usd(job),
        )
        _save(context, held)
    try:
        held["call_id"] = context.trainer.submit(job)
    except AnswerLost:
        ledger.sent(context.connection, job.id)
        return held
    except Exception as error:
        stopped = stop(context.connection, context.trainer, job, None)
        detail = "" if stopped else f" {not_confirmed(job)}"
        kind = NotSent if stopped and isinstance(error, StepFailed) else StepFailed
        raise kind(f"The job could not start: {error}.{detail}") from error
    ledger.sent(context.connection, job.id)
    _save(context, held)
    return held


class Line:
    """Tells the page once when the machine can't be reached, and once when it can again."""

    def __init__(self, context: Context) -> None:
        self._context, self._online = context, True

    def lost(self, error: ConnectionLost) -> None:
        if self._online:
            self._context.emit("connection", online=False, detail=str(error))
        self._online = False

    def back(self) -> None:
        if not self._online:
            self._context.emit("connection", online=True, detail="")
        self._online = True


def _too_long_without_answer(context: Context, job: Job, held: dict, error: ConnectionLost) -> None:
    if _age_seconds(context.connection, job) > RESULT_KEPT_SECONDS:
        stop(context.connection, context.trainer, job, held["call_id"])
        raise StepFailed("Modal could not be reached for as long as it keeps a result.") from error
    time.sleep(POLL_ERROR_BACKOFF_SECONDS)


def _find(context: Context, job: Job, held: dict) -> None:
    """The studio closed, or the line dropped, while the job was sent. It may run all the same."""
    line = Line(context)
    while held["call_id"] is None:
        if context.should_stop():
            confirmed = stop(context.connection, context.trainer, job, None)
            raise Stopped(_stopped(job) if confirmed else not_confirmed(job))
        try:
            held["call_id"] = context.trainer.find(job)
        except ConnectionLost as error:
            line.lost(error)
            _too_long_without_answer(context, job, held, error)
            continue
        line.back()
        if held["call_id"] is None:
            confirmed = stop(context.connection, context.trainer, job, None)
            detail = "" if confirmed else f" {not_confirmed(job)}"
            raise Stopped(f"{NEVER_ARRIVED}{detail}")
    _save(context, held)


def run(
    context: Context, make: Callable[[], Job], download: Callable[[dict], list[tuple[str, Path]]]
) -> dict:
    """`download` names the files of the result to keep, and where."""
    held = load(context)
    finished = held is not None and held["result"] is not None
    if held is None or not (finished or _is_open(context, held["job"]["id"])):
        held = _start(context, make)
    job = stored(held["job"])
    if not finished:
        _finish(context, job, held)
    if not held["here"]:
        for name, target in download(held["result"]):
            _download(context, job, held["call_id"], name, target)
        held["here"] = True
        _save(context, held)
        release_all(context)
    return held["result"]


def _finish(context: Context, job: Job, held: dict) -> None:
    """Leaves the result saved and the cost settled, so a later failure never pays for this job again."""
    try:
        if held["call_id"] is None:
            _find(context, job, held)
        update = _follow(context, job, held)
    except StudioError:
        raise
    except Exception:
        ledger.mark_unconfirmed(context.connection, job.id, not_confirmed(job))
        raise
    spent = _usd(job, update.billed_seconds)
    note = ledger.ESTIMATE if update.estimated else update.state
    with transaction(context.connection):
        held["result"] = (
            None if update.result is None else {**update.result, "job_seconds": update.billed_seconds}
        )
        _save(context, held)
        ledger.settle(context.connection, job.id, spent_usd=spent, note=note)
    _close(context.trainer, job)
    if update.state == "cancelled":
        by_person = context.should_stop() or not update.reason
        raise Stopped(_stopped(job) if by_person else update.reason)
    if update.state == "failed":
        guess = f" {ESTIMATED.format(spent=spent)}" if update.estimated else ""
        raise StepFailed(f"The job failed: {update.error}{guess}")
    assert update.result is not None, "a job that succeeded must return a result"


def _download(context: Context, job: Job, call_id: str, name: str, target: Path) -> None:
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            context.emit("phase", name="Bringing the files to this Mac")
            context.trainer.download(job, call_id, name, target)
            _charge_download(context, job, target)
            return
        except (ConnectionLost, OSError) as error:
            _charge_download(context, job, target.with_name(f"{target.name}.partial"))
            if attempt == DOWNLOAD_ATTEMPTS:
                raise StepFailed(f"The job is done but {name} could not be brought here: {error}") from error
            time.sleep(POLL_ERROR_BACKOFF_SECONDS)


def _charge_download(context: Context, job: Job, target: Path) -> None:
    """Modal bills what leaves its machines. A file that was cut on the way counts for what arrived."""
    if target.is_file():
        usd = catalogue.download_usd(job.gpu, target.stat().st_size / 1e9)
        ledger.add_download(context.connection, job.id, usd)


def _release(context: Context, job: Job) -> None:
    """The run already has its files, so a failed clean-up is reported and does not fail the run."""
    try:
        context.trainer.release(job)
    except Exception as error:
        context.emit("log", line=f"Could not delete the finished job from its machine: {error}")


def _past_its_time(context: Context, job: Job, update: Update, begun: float) -> bool:
    """A job on this Mac sleeps with it, and this clock does too. A rented machine goes on, and tells its own
    time as soon as it has one."""
    most = most_paid_seconds(job.max_seconds)
    if catalogue.gpu(job.gpu).place == "mac":
        return time.monotonic() - begun > most + POLL_ERROR_BACKOFF_SECONDS
    if update.billed_seconds > 0:
        return update.billed_seconds >= most
    return _age_seconds(context.connection, job) > most + POLL_ERROR_BACKOFF_SECONDS


def _follow(context: Context, job: Job, held: dict) -> Update:
    """Follows a job until it ends. The machine is asked before the age is judged, so a job that ended while
    this Mac slept keeps its result. The age then bounds the wait, whatever the trainer says."""
    rate = catalogue.usd_per_second(job)
    line, warned, begun = Line(context), "", time.monotonic()
    power_checked = begun
    while True:
        if context.should_stop():
            if not stop(context.connection, context.trainer, job, held["call_id"]):
                raise Stopped(not_confirmed(job))
            raise Stopped(_stopped(job))
        if time.monotonic() - power_checked > BATTERY_CHECK_SECONDS:
            power_checked = time.monotonic()
            problem = context.trainer.interruption(job)
            if problem:
                confirmed = stop(context.connection, context.trainer, job, held["call_id"])
                raise Stopped(problem if confirmed else f"{problem} {not_confirmed(job)}")
        try:
            update = context.trainer.poll(job, held["call_id"], held["cursor"])
        except ConnectionLost as error:
            line.lost(error)
            _too_long_without_answer(context, job, held, error)
            continue
        with transaction(context.connection):
            line.back()
            for event in update.events:
                payload = {key: value for key, value in event.items() if key != "type"}
                if event["type"] == "checkpoint":
                    payload["job"] = job.id
                payload["usd"] = round(event["elapsed"] * rate, 5)
                add_event(context.connection, context.id, context.loop, context.step, event["type"], payload)
            held["cursor"] = update.cursor
            _save(context, held)
            ledger.update_spent(context.connection, job.id, update.billed_seconds * rate)
        if update.state in FINAL_STATES:
            return update
        if update.warning and update.warning != warned:
            warned = update.warning
            context.emit("log", line=warned)
        if not update.more and _past_its_time(context, job, update, begun):
            confirmed = stop(context.connection, context.trainer, job, held["call_id"])
            raise StepFailed(
                " ".join(
                    filter(
                        None,
                        ("The job passed its time limit.", warned, "" if confirmed else not_confirmed(job)),
                    )
                )
            )
        time.sleep(POLL_SECONDS)
