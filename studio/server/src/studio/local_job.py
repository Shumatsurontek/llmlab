"""A free job on this Mac, for a measure that waits in the studio's queue: start it, take it back after a
restart, follow it to its end. The jobs of a run, and the money rules, are in `gpu_job`."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict

from studio import gpu_job, ledger
from studio.errors import Refused, StudioError
from studio.limits import BATTERY_CHECK_SECONDS
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer, Update

STOPPED = "You stopped it."
CLOSED = "The studio closed while it was starting."


class Ended(Exception):
    """Why a measure ends without its result, in words for the page."""


@contextmanager
def preparing() -> Iterator[None]:
    """Around what a job needs before it is sent. A file that is gone ends the measure, never the worker."""
    try:
        yield
    except (OSError, StudioError) as error:
        raise Ended(f"It could not start: {error}") from error


def start(
    connection: sqlite3.Connection,
    trainer: Trainer,
    job: Job,
    *,
    owner: str,
    loop: int,
    step: str,
    keep: Callable[[dict], None],
    **more,
) -> dict | None:
    """Nothing when another job still holds the Mac. The measure then keeps its place."""
    try:
        try:
            ledger.reserve_gpu(
                connection,
                account=trainer.account(job),
                job_id=job.id,
                pipeline_id=owner,
                loop=loop,
                step=step,
                worst_usd=0.0,
            )
        except Refused:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
        held = {"job": {**asdict(job), "spec": {}}, "call_id": None, **more}
        keep(held)
        held["call_id"] = trainer.submit(job)
        keep(held)
        return held
    except (OSError, StudioError, ConnectionLost) as error:
        gpu_job.stop(connection, trainer, job, None)
        raise Ended(f"It could not start: {error}") from error


def take_back(connection: sqlite3.Connection, trainer: Trainer, stored: str | None) -> dict:
    """The job that a closed studio left running."""
    held = json.loads(stored) if stored else None
    if held is not None and held["call_id"] is not None:
        return held
    if held is not None:
        gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
    raise Ended(CLOSED)


def follow(
    connection: sqlite3.Connection,
    trainer: Trainer,
    held: dict,
    *,
    stopped: Callable[[], bool],
    read: Callable[[list[dict]], None],
) -> Update:
    """Reads the job from its start, so nothing is lost after a restart. The job ends itself at its time
    limit, so this wait ends too."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        if stopped():
            why = STOPPED
        elif time.monotonic() - checked > BATTERY_CHECK_SECONDS:
            checked, why = time.monotonic(), trainer.interruption(job)
        if why:
            confirmed = gpu_job.stop(connection, trainer, job, call_id)
            raise Ended(why if confirmed else f"{why} {gpu_job.not_confirmed(job)}")
        try:
            update = trainer.poll(job, call_id, cursor)
        except ConnectionLost:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            continue
        cursor = update.cursor
        read(update.events)
        if update.state in FINAL_STATES:
            break
        time.sleep(gpu_job.POLL_SECONDS)
    ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
    if update.state == "cancelled":
        raise Ended(update.reason or STOPPED)
    if update.state == "failed":
        raise Ended(f"The job failed: {update.error}")
    return update
