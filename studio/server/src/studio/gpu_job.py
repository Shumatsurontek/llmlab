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
from studio.errors import StepFailed, Stopped
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    DOWNLOAD_ATTEMPTS,
    POLL_ERROR_BACKOFF_SECONDS,
    POLL_SECONDS,
    SCALEDOWN_SECONDS,
    STARTUP_MAX_SECONDS,
)
from studio.trainer import FINAL_STATES, ConnectionLost, Job

if TYPE_CHECKING:
    from studio.steps import Context

STOP_ATTEMPTS = 3
NOT_CONFIRMED = {
    "mac": "Could not confirm that the job on this Mac stopped. Press Stop again.",
    "modal": "Could not confirm that the GPU stopped. Check https://modal.com/apps, then press Stop again.",
}
STOPPED = {
    "mac": "You stopped the run. The Mac is free again.",
    "modal": "You stopped the run. The GPU is off.",
}


def not_confirmed(job: Job) -> str:
    return NOT_CONFIRMED[catalogue.gpu(job.gpu).place]


def _stopped(job: Job) -> str:
    return STOPPED[catalogue.gpu(job.gpu).place]


def _life_seconds(job: Job) -> float:
    """The machine enforces these limits itself, so no job can be alive after them."""
    return STARTUP_MAX_SECONDS + job.max_seconds + SCALEDOWN_SECONDS


def worst_usd(job: Job) -> float:
    """All its time, and every attempt at bringing its files here."""
    files = DOWNLOAD_ATTEMPTS * catalogue.download_usd(job.gpu, job.download_gb)
    return _life_seconds(job) * catalogue.usd_per_second(job.gpu) + files


def stored(entry: dict) -> Job:
    """Jobs saved before downloads were counted brought back small files only."""
    return Job(**{"download_gb": 0.0, **entry})


def load(context: Context) -> dict | None:
    row = context.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (context.id, context.loop, context.step),
    ).fetchone()
    return None if row["job"] is None else json.loads(row["job"])


def _save(context: Context, held: dict) -> None:
    context.connection.execute(
        "UPDATE steps SET job = ? WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (dumps(held), context.id, context.loop, context.step),
    )


def _is_open(context: Context, job_id: str) -> bool:
    row = context.connection.execute("SELECT state FROM ledger WHERE id = ?", (job_id,)).fetchone()
    return row is not None and row["state"] != "settled"


def _age_seconds(connection, job: Job) -> float:
    row = connection.execute("SELECT created_at FROM ledger WHERE id = ?", (job.id,)).fetchone()
    return (datetime.now(UTC) - datetime.fromisoformat(row["created_at"])).total_seconds()


def elapsed_usd(connection, job: Job) -> float:
    """What a job can have cost since its reservation, for when the trainer can't tell."""
    seconds = _age_seconds(connection, job) + SCALEDOWN_SECONDS
    return min(worst_usd(job), seconds * catalogue.usd_per_second(job.gpu))


def stop(connection, trainer, job: Job, call_id: str | None) -> bool:
    """Stops the machine and settles its cost. Keeps the whole reservation when the stop isn't confirmed."""
    for attempt in range(STOP_ATTEMPTS):
        try:
            confirmed = trainer.cancel(job, call_id)
        except ConnectionLost:
            confirmed = False
        if confirmed:
            row = connection.execute("SELECT spent_usd FROM ledger WHERE id = ?", (job.id,)).fetchone()
            spent = row["spent_usd"] if trainer.name == "fake" else elapsed_usd(connection, job)
            ledger.settle(connection, job.id, spent_usd=spent, note="stopped")
            return True
        if attempt < STOP_ATTEMPTS - 1:
            time.sleep(POLL_SECONDS)
    if _age_seconds(connection, job) > _life_seconds(job):
        ledger.settle(
            connection, job.id, spent_usd=worst_usd(job), note="past its time limit, charged in full"
        )
        return True
    ledger.mark_unconfirmed(connection, job.id, not_confirmed(job))
    return False


def _start(context: Context, make: Callable[[], Job]) -> dict:
    job = make()
    ledger.reserve_gpu(
        context.connection,
        account=context.trainer.account(job),
        job_id=job.id,
        pipeline_id=context.id,
        loop=context.loop,
        step=context.step,
        worst_usd=worst_usd(job),
    )
    slim = {**asdict(job), "spec": {}}
    held = {"job": slim, "call_id": None, "cursor": 0, "result": None, "here": False}
    _save(context, held)
    try:
        held["call_id"] = context.trainer.submit(job)
    except Exception as error:
        stopped = stop(context.connection, context.trainer, job, None)
        detail = "" if stopped else f" {not_confirmed(job)}"
        raise StepFailed(f"The job could not start: {error}.{detail}") from error
    _save(context, held)
    return held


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
        _release(context, job)
    return held["result"]


def _finish(context: Context, job: Job, held: dict) -> None:
    """Leaves the result saved and the cost settled, so a later failure never pays for this job again."""
    if held["call_id"] is None:
        confirmed = stop(context.connection, context.trainer, job, None)
        raise StepFailed(
            "The studio closed while the job was starting." + ("" if confirmed else f" {not_confirmed(job)}")
        )
    update = _follow(context, job, held)
    billed = update.billed_seconds
    spent = 0.0 if billed == 0 else (billed + SCALEDOWN_SECONDS) * catalogue.usd_per_second(job.gpu)
    with transaction(context.connection):
        held["result"] = (
            None if update.result is None else {**update.result, "job_seconds": update.billed_seconds}
        )
        _save(context, held)
        ledger.settle(context.connection, job.id, spent_usd=spent, note=update.state)
    if update.state == "cancelled":
        raise Stopped(_stopped(job))
    if update.state == "failed":
        raise StepFailed(f"The job failed: {update.error}")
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


def _follow(context: Context, job: Job, held: dict):
    """Follows a job until it ends. The reservation's age bounds the wait, whatever the trainer says."""
    rate = catalogue.usd_per_second(job.gpu)
    limit = _life_seconds(job) + POLL_ERROR_BACKOFF_SECONDS
    online, power_checked = True, time.monotonic()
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
        if _age_seconds(context.connection, job) > limit:
            confirmed = stop(context.connection, context.trainer, job, held["call_id"])
            raise StepFailed(
                "The job passed its time limit." + ("" if confirmed else f" {not_confirmed(job)}")
            )
        try:
            update = context.trainer.poll(job, held["call_id"], held["cursor"])
        except ConnectionLost as error:
            if online:
                context.emit("connection", online=False, detail=str(error))
            online = False
            time.sleep(POLL_ERROR_BACKOFF_SECONDS)
            continue
        with transaction(context.connection):
            if not online:
                context.emit("connection", online=True, detail="")
            for event in update.events:
                payload = {key: value for key, value in event.items() if key != "type"}
                payload["usd"] = round(event["elapsed"] * rate, 5)
                add_event(context.connection, context.id, context.loop, context.step, event["type"], payload)
            held["cursor"] = update.cursor
            _save(context, held)
            ledger.update_spent(context.connection, job.id, update.billed_seconds * rate)
        online = True
        if update.state in FINAL_STATES:
            return update
        time.sleep(POLL_SECONDS)
