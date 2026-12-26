"""Moves pipelines through `STEPS`. One worker per studio folder, whichever process holds the lock."""

from __future__ import annotations

import fcntl
import json
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

from studio import catalogue, claude_cli, gpu_job, inside, ledger
from studio.checks import Checker
from studio.config import Paths
from studio.db import add_event, dumps, now, number_versions, session, transaction
from studio.errors import Refused, Skipped, Stopped, StudioError, Waiting
from studio.examples import STAND_IN, unchecked
from studio.limits import (
    CLAUDE_EXAMPLES_PER_CALL,
    CLAUDE_MAX_CALLS_PER_BATCH,
    MAX_ACTIVE_PIPELINES,
    MAX_ATTEMPTS_PER_STEP,
    MAX_LOOPS,
)
from studio.projects import load_project
from studio.settings import TrainSettings
from studio.steps import (
    GPU_STEPS,
    ON_VALIDATION,
    STEP_NAMES,
    STEPS,
    Context,
    affordable,
    claude_ceiling,
    make_plan,
    no_room,
)
from studio.trainer import Job, Trainer
from studio.trainer.fake import FakeTrainer
from studio.trainer.real import RealTrainer
from studio.writer import WRITERS

IDLE_SECONDS = 0.4
LOCK_RETRY_SECONDS = 1.0
TROUBLE_SECONDS = 10.0
MAX_STEP_RUNS = MAX_LOOPS * len(STEPS) * MAX_ATTEMPTS_PER_STEP
FINISHED = ("done", "skipped")


def make_trainer(name: str, paths: Paths) -> Trainer:
    return FakeTrainer(paths.home) if name == "fake" else RealTrainer(paths.home)


def get(connection: sqlite3.Connection, pipeline_id: str) -> dict:
    row = connection.execute("SELECT * FROM pipelines WHERE id = ?", (pipeline_id,)).fetchone()
    if row is None:
        raise StudioError(f"There is no run {pipeline_id!r}")
    return {**dict(row), "config": json.loads(row["config"])}


def steps_of(connection: sqlite3.Connection, pipeline_id: str) -> list[dict]:
    rows = connection.execute("SELECT * FROM steps WHERE pipeline_id = ?", (pipeline_id,)).fetchall()
    costs = ledger.step_costs(connection, pipeline_id)
    found = []
    for row in rows:
        entry = {key: row[key] for key in row.keys() if key not in ("inputs", "outputs", "decision", "job")}  # noqa: SIM118
        entry |= {"inputs": json.loads(row["inputs"]), "outputs": json.loads(row["outputs"])}
        entry["cost"] = costs.get((row["loop"], row["name"]))
        found.append(entry)
    return sorted(found, key=lambda entry: (entry["loop"], STEP_NAMES.index(entry["name"])))


def at_step(connection: sqlite3.Connection, pipeline_id: str) -> str | None:
    """The step a run is at, or nothing once each one is finished."""
    step = _current(connection, get(connection, pipeline_id))
    return None if step is None else step["name"]


def last_method(connection: sqlite3.Connection, row: sqlite3.Row) -> str:
    """The method of the newest version of a run, as approved with its price, or as first chosen."""
    approved = connection.execute(
        """SELECT json_extract(decision, '$.settings.method') AS method FROM steps
           WHERE pipeline_id = ? AND name = 'price' AND decision IS NOT NULL ORDER BY loop DESC LIMIT 1""",
        (row["id"],),
    ).fetchone()
    return (approved and approved["method"]) or json.loads(row["config"])["settings"]["method"]


def best_score(connection: sqlite3.Connection, pipeline_id: str) -> float | None:
    rows = connection.execute(
        "SELECT outputs FROM steps WHERE pipeline_id = ? AND name = 'compare' AND status = 'done'",
        (pipeline_id,),
    ).fetchall()
    scores = [entry["score"] for row in rows for entry in json.loads(row["outputs"])["loops"]]
    return max(scores, default=None)


def _set_pipeline(connection: sqlite3.Connection, pipeline_id: str, status: str, reason: str) -> None:
    connection.execute(
        "UPDATE pipelines SET status = ?, reason = ?, updated_at = ? WHERE id = ?",
        (status, reason, now(), pipeline_id),
    )


def _add_loop(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> None:
    connection.executemany(
        "INSERT INTO steps VALUES (?, ?, ?, 'todo', 0, '{}', '{}', NULL, '', NULL, NULL, NULL, 0)",
        [(pipeline_id, loop, name) for name in STEP_NAMES],
    )


def create(
    connection: sqlite3.Connection,
    paths: Paths,
    *,
    project_id: str,
    trainer: str,
    writer: str,
    model: str,
    new_examples: int,
    max_loops: int,
    writer_model: str,
    pilot_model: str,
    claude_ceiling_usd: float,
    settings: TrainSettings,
    score_tests: bool,
    keep_weights: bool,
    focus: str,
) -> str:
    project = load_project(paths.holding(project_id), project_id)
    if focus and Checker(project).quotes_a_test(focus):
        raise Refused("What the examples should cover repeats a test message. Say it in other words.")
    catalogue.model(model)
    check_writer(writer, trainer)
    if project.stays_here and new_examples:
        raise Refused(
            "These examples come from your traces. Nothing about them is sent to Claude to write more."
        )
    if not 1 <= max_loops <= MAX_LOOPS:
        raise Refused(f"A run makes 1 to {MAX_LOOPS} versions")
    if not score_tests and max_loops > 1:
        raise Refused("A version kept away from the tests is made one at a time")
    if not 0 <= new_examples <= CLAUDE_MAX_CALLS_PER_BATCH * CLAUDE_EXAMPLES_PER_CALL:
        raise Refused(f"Ask for at most {CLAUDE_MAX_CALLS_PER_BATCH * CLAUDE_EXAMPLES_PER_CALL} examples")
    full = no_room(paths, trainer=trainer, method=settings.method)
    if full:
        raise Refused(full)
    ceiling = claude_ceiling(
        new_examples=new_examples,
        max_loops=max_loops,
        writer=writer,
        writer_model=writer_model,
        pilot_model=pilot_model,
        waiting=unchecked(connection, project.id, writer=writer),
    )
    if abs(ceiling - claude_ceiling_usd) > 0.005:
        raise Refused(
            f"The Claude ceiling is now ${ceiling:.2f}, not ${claude_ceiling_usd:.2f}. Check it again."
        )
    pipeline_id = uuid.uuid4().hex[:8]
    config = {
        "model": model,
        "settings": settings.model_dump(),
        "score_tests": score_tests,
        "keep_weights": keep_weights,
        "new_examples": new_examples,
        "focus": focus if new_examples else "",
        "writer_model": writer_model,
        "pilot_model": pilot_model,
        "claude_ceiling_usd": ceiling,
    }
    with transaction(connection):
        _check_room(connection)
        beyond = ledger.claude_refusal(connection, account=_claude_account(writer), worst_usd=ceiling)
        if beyond:
            raise Refused(beyond)
        connection.execute(
            "INSERT INTO pipelines VALUES (?, ?, ?, ?, 'running', '', ?, 1, ?, 0, ?, ?)",
            (pipeline_id, project.id, trainer, writer, dumps(config), max_loops, now(), now()),
        )
        _add_loop(connection, pipeline_id, 1)
        add_event(connection, pipeline_id, 1, STEP_NAMES[0], "step", {"status": "todo"})
    return pipeline_id


def _current(connection: sqlite3.Connection, pipeline: dict) -> dict | None:
    for step in steps_of(connection, pipeline["id"]):
        if step["loop"] == pipeline["loop"] and step["status"] not in FINISHED:
            return step
    return None


def context_for(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline: dict, step: str
) -> Context:
    row = connection.execute(
        "SELECT decision FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (pipeline["id"], pipeline["loop"], step),
    ).fetchone()
    return Context(
        connection=connection,
        paths=paths,
        project=load_project(paths.holding(pipeline["project"]), pipeline["project"]),
        trainer=trainer,
        pipeline=pipeline,
        loop=pipeline["loop"],
        step=step,
        decision=None if row["decision"] is None else json.loads(row["decision"]),
    )


def preview(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline_id: str, settings: TrainSettings
) -> dict:
    return make_plan(context_for(connection, paths, trainer, get(connection, pipeline_id), "price"), settings)


def decide(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    pipeline_id: str,
    step: str,
    decision: dict,
) -> None:
    """Records the person's click. For the price, the amount they saw must still be the amount."""
    pipeline = get(connection, pipeline_id)
    if step == "price":
        plan = preview(
            connection, paths, trainer, pipeline_id, TrainSettings.model_validate(decision["settings"])
        )
        if not plan["allowed"]:
            raise Refused(plan["refusal"])
        if abs(plan["worst_usd"] - decision["approved_usd"]) > 0.00005:
            raise Refused(f"The price changed to ${plan['worst_usd']:.2f} at most. Check it again.")
    with transaction(connection):
        changed = connection.execute(
            """UPDATE steps SET status = 'todo', decision = ? WHERE pipeline_id = ? AND loop = ? AND name = ?
               AND status = 'waiting'""",
            (dumps(decision), pipeline_id, pipeline["loop"], step),
        ).rowcount
        if changed != 1:
            raise Refused("This step is not waiting for a decision")
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, pipeline["loop"], step, "step", {"status": "todo"})


def check_writer(writer: str, trainer: str) -> None:
    if writer not in WRITERS:
        raise StudioError(f"{writer!r} is not a writer")
    if writer == STAND_IN and trainer != "fake":
        raise Refused("Stand-in examples can only be used in the simulation")
    if writer != STAND_IN and trainer == "fake" and not claude_cli.is_replaced():
        raise Refused("The simulation never calls Claude. Use the stand-in examples.")


def _claude_account(writer: str) -> str:
    return "stand-in" if writer == STAND_IN else "claude"


def _check_room(connection: sqlite3.Connection) -> None:
    active = connection.execute(
        "SELECT COUNT(*) AS n FROM pipelines WHERE status IN ('running', 'waiting')"
    ).fetchone()["n"]
    if active >= MAX_ACTIVE_PIPELINES:
        raise Refused(f"{active} pipelines are already open. Finish or stop one first.")


def next_version(connection: sqlite3.Connection, pipeline: dict) -> dict | None:
    """The last proposal as it can be accepted now, or nothing when it can't be. When Claude's limit no longer
    pays for every example it asked for, the offer is the largest number that fits."""
    if pipeline["status"] != "done" or pipeline["loop"] >= MAX_LOOPS or not pipeline["config"]["score_tests"]:
        return None
    step = connection.execute(
        "SELECT status, outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'propose'",
        (pipeline["id"], pipeline["loop"]),
    ).fetchone()
    if step["status"] == "skipped":
        return None
    proposal = json.loads(step["outputs"])
    if proposal["action"] != "run":
        return None
    account, asked = _claude_account(pipeline["writer"]), proposal["new_examples"]
    count, worst = affordable(
        connection,
        wanted=asked,
        left=ledger.claude_left(connection, account),
        project=pipeline["project"],
        writer=pipeline["writer"],
        writer_model=pipeline["config"]["writer_model"],
        pilot_model=pipeline["config"]["pilot_model"],
    )
    refusal = ledger.claude_refusal(connection, account=account, worst_usd=worst)
    if not refusal and count == 0 < asked and proposal["settings"] == proposal["previous"]:
        refusal = (
            "This proposal only adds new examples, and Claude's limit no longer pays for any. "
            "You can still import your own."
        )
    return {"claude_usd": worst, "new_examples": count, "refusal": refusal}


def accept(connection: sqlite3.Connection, pipeline_id: str, *, claude_usd: float, new_examples: int) -> None:
    """Adds the version that Claude proposed. The person still approves its examples and its price."""
    pipeline = get(connection, pipeline_id)
    offered = next_version(connection, pipeline)
    if offered is None:
        raise Refused("This run has no proposal left to accept")
    check_writer(pipeline["writer"], pipeline["trainer"])
    if abs(offered["claude_usd"] - claude_usd) > 0.005 or offered["new_examples"] != new_examples:
        raise Refused(
            f"Claude can now write {offered['new_examples']} examples, for ${offered['claude_usd']:.2f} at "
            "most. Check it again."
        )
    if offered["refusal"]:
        raise Refused(offered["refusal"])
    account = _claude_account(pipeline["writer"])
    loops = range(1, pipeline["loop"] + 1)
    spent = sum(ledger.loop_spent(connection, pipeline_id, loop, (account,)) for loop in loops)
    accepted = {
        **pipeline["config"].get("accepted_examples", {}),
        str(pipeline["loop"] + 1): offered["new_examples"],
    }
    config = {
        **pipeline["config"],
        "claude_ceiling_usd": spent + offered["claude_usd"],
        "accepted_examples": accepted,
    }
    with transaction(connection):
        _check_room(connection)
        connection.execute(
            "UPDATE pipelines SET max_loops = ?, config = ? WHERE id = ?",
            (pipeline["loop"] + 1, dumps(config), pipeline_id),
        )
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, pipeline["loop"], "propose", "step", {"status": "done"})


def resume(connection: sqlite3.Connection, trainer: Trainer, pipeline_id: str) -> None:
    pipeline = get(connection, pipeline_id)
    if pipeline["status"] not in ("failed", "stopped"):
        raise Refused("Only a stopped or failed run can be resumed")
    check_writer(pipeline["writer"], pipeline["trainer"])
    _clear_unconfirmed(connection, trainer, pipeline_id)
    step = _current(connection, pipeline)
    assert step is not None, "a failed or stopped pipeline has a step to resume"
    if step["attempts"] >= MAX_ATTEMPTS_PER_STEP:
        raise Refused(f"This step already ran {MAX_ATTEMPTS_PER_STEP} times. Start a new run.")
    loop = pipeline["loop"]
    with transaction(connection):
        connection.execute(
            "UPDATE steps SET status = 'todo', error = '' WHERE pipeline_id = ? AND loop = ? AND name = ?",
            (pipeline_id, loop, step["name"]),
        )
        if step["name"] in GPU_STEPS and _needs_new_price(connection, pipeline, step["name"]):
            connection.execute(
                """UPDATE steps SET status = 'todo', decision = NULL, attempts = 0
                   WHERE pipeline_id = ? AND loop = ? AND name = 'price'""",
                (pipeline_id, loop),
            )
        connection.execute("UPDATE pipelines SET stop_requested = 0 WHERE id = ?", (pipeline_id,))
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, loop, step["name"], "step", {"status": "todo"})


def score_on_tests(connection: sqlite3.Connection, paths: Paths, pipeline_id: str) -> None:
    """The version chosen on the messages kept aside now meets the tests. Its training is not repeated, and a
    deleted model file is made again from the trained weights."""
    pipeline = get(connection, pipeline_id)
    if pipeline["config"]["score_tests"] or pipeline["status"] != "done":
        raise Refused("Only a finished version that has not seen the tests can be scored on them")
    check_writer(pipeline["writer"], pipeline["trainer"])
    config = {**pipeline["config"], "score_tests": True}
    folder, again = paths.run_dir(pipeline_id, pipeline["loop"]), ("score", "compare", "propose")
    if not (folder / "model.gguf").is_file():
        if not any((folder / "adapter").glob("*.safetensors")):
            raise Refused("The file of this version was deleted, and its trained weights are not on this Mac")
        again = ("export", *again)
    with transaction(connection):
        _check_room(connection)
        connection.execute("UPDATE pipelines SET config = ? WHERE id = ?", (dumps(config), pipeline_id))
        connection.executemany(
            """UPDATE steps SET status = 'todo', attempts = 0, job = NULL WHERE pipeline_id = ? AND loop = ?
               AND name = ?""",
            [(pipeline_id, pipeline["loop"], name) for name in again],
        )
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, pipeline["loop"], again[0], "step", {"status": "todo"})


def _needs_new_price(connection: sqlite3.Connection, pipeline: dict, step: str) -> bool:
    """A retry that could cost more than the amount approved for this loop goes back to the person."""
    entries = {s["name"]: s for s in steps_of(connection, pipeline["id"]) if s["loop"] == pipeline["loop"]}
    row = connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
        (pipeline["id"], pipeline["loop"], step),
    ).fetchone()
    if row["job"] is not None and json.loads(row["job"])["result"] is not None:
        return False
    agreed = entries["price"]["outputs"]
    remaining = GPU_STEPS[GPU_STEPS.index(step) :]
    ahead = sum(job["worst_usd"] for job in agreed["jobs"] if job["kind"] in remaining)
    spent = ledger.loop_spent(connection, pipeline["id"], pipeline["loop"], ledger.GPU_ACCOUNTS)
    return spent + ahead > agreed["approved_usd"] + 1e-6


def _open_jobs(connection: sqlite3.Connection, pipeline_id: str) -> list[tuple[Job, str | None]]:
    rows = connection.execute(
        """SELECT s.job FROM steps s JOIN ledger l ON l.id = json_extract(s.job, '$.job.id')
           WHERE s.pipeline_id = ? AND l.state != 'settled'""",
        (pipeline_id,),
    ).fetchall()
    held = [json.loads(row["job"]) for row in rows]
    return [(gpu_job.stored(entry["job"]), entry["call_id"]) for entry in held]


def _clear_unconfirmed(connection: sqlite3.Connection, trainer: Trainer, pipeline_id: str) -> None:
    for job, call_id in _open_jobs(connection, pipeline_id):
        if not gpu_job.stop(connection, trainer, job, call_id):
            raise Refused(gpu_job.not_confirmed(job))


def stop(connection: sqlite3.Connection, trainer: Trainer, pipeline_id: str) -> dict:
    """Stops the machine from the caller's own thread, then lets the worker notice. True once it is gone."""
    pipeline = get(connection, pipeline_id)
    connection.execute("UPDATE pipelines SET stop_requested = 1 WHERE id = ?", (pipeline_id,))
    left = [
        gpu_job.not_confirmed(job)
        for job, call_id in _open_jobs(connection, pipeline_id)
        if not gpu_job.stop(connection, trainer, job, call_id)
    ]
    confirmed = not left
    if pipeline["status"] == "waiting" or (pipeline["status"] == "stopped" and confirmed):
        step = _current(connection, pipeline)
        with transaction(connection):
            if step is not None:
                _end_step(
                    connection, pipeline, step["name"], "stopped", error="You stopped the run", seconds=0
                )
            _set_pipeline(connection, pipeline_id, "stopped", "You stopped the run")
    return {"gpu_off": confirmed, "detail": "" if confirmed else left[0]}


def _end_step(
    connection: sqlite3.Connection,
    pipeline: dict,
    step: str,
    status: str,
    *,
    seconds: float,
    outputs: dict | None = None,
    error: str = "",
) -> None:
    connection.execute(
        """UPDATE steps SET status = ?, error = ?, ended_at = ?, seconds = seconds + ?,
           outputs = COALESCE(?, outputs) WHERE pipeline_id = ? AND loop = ? AND name = ?""",
        (
            status,
            error,
            now(),
            seconds,
            None if outputs is None else dumps(outputs),
            pipeline["id"],
            pipeline["loop"],
            step,
        ),
    )
    if (step, status) == ("train", "done"):
        number_versions(connection)
    add_event(connection, pipeline["id"], pipeline["loop"], step, "step", {"status": status, "error": error})


def _finish_loop(connection: sqlite3.Connection, pipeline: dict) -> None:
    proposal = next(
        s["outputs"]
        for s in steps_of(connection, pipeline["id"])
        if s["loop"] == pipeline["loop"] and s["name"] == "propose"
    )
    with transaction(connection):
        if not pipeline["config"]["score_tests"]:
            _set_pipeline(connection, pipeline["id"], "done", ON_VALIDATION)
        elif proposal["action"] == "stop":
            _set_pipeline(connection, pipeline["id"], "done", "Claude advises to stop here")
        elif pipeline["loop"] >= pipeline["max_loops"]:
            _set_pipeline(connection, pipeline["id"], "done", "Every version is made")
        else:
            loop = pipeline["loop"] + 1
            _add_loop(connection, pipeline["id"], loop)
            connection.execute("UPDATE pipelines SET loop = ? WHERE id = ?", (loop, pipeline["id"]))
        add_event(connection, pipeline["id"], pipeline["loop"], "propose", "step", {"status": "loop"})


def advance(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    pipeline_id: str,
    on_step: Callable[[str], None],
) -> str:
    """Runs steps until a person is needed or the pipeline ends. Returns the pipeline's status."""
    for _ in range(MAX_STEP_RUNS):
        pipeline = get(connection, pipeline_id)
        if pipeline["status"] != "running":
            return pipeline["status"]
        step = _current(connection, pipeline)
        if step is None:
            _finish_loop(connection, pipeline)
            continue
        _run_step(connection, paths, trainer, pipeline, step["name"])
        on_step(pipeline_id)
    raise AssertionError(f"pipeline {pipeline_id} ran more than {MAX_STEP_RUNS} steps")


def _run_step(connection, paths, trainer, pipeline: dict, name: str) -> None:
    definition = STEPS[STEP_NAMES.index(name)]
    context = context_for(connection, paths, trainer, pipeline, name)
    with transaction(connection):
        connection.execute(
            """UPDATE steps SET attempts = attempts + (status != 'running'), status = 'running',
               started_at = COALESCE(started_at, ?), error = ''
               WHERE pipeline_id = ? AND loop = ? AND name = ?""",
            (now(), pipeline["id"], pipeline["loop"], name),
        )
        add_event(connection, pipeline["id"], pipeline["loop"], name, "step", {"status": "running"})
    started = time.monotonic()
    outcome: dict = {}
    ending, reason = None, ""
    try:
        if context.should_stop():
            raise Stopped("You stopped the run")
        status, outcome["outputs"] = "done", definition.run(context)
    except Waiting as waiting:
        status, outcome["outputs"], ending = "waiting", waiting.outputs, "waiting"
        reason = definition.title
    except Skipped as skipped:
        status, outcome = "skipped", {"outputs": skipped.outputs, "error": skipped.reason}
    except Stopped as stopped:
        status, outcome["error"], ending, reason = "stopped", str(stopped), "stopped", str(stopped)
    except StudioError as error:
        status, outcome["error"], ending, reason = "failed", str(error), "failed", str(error)
    except Exception as error:
        traceback.print_exc()
        message = f"Unexpected error in the studio: {type(error).__name__}: {error}"
        status, outcome["error"], ending, reason = "failed", message, "failed", message
    with transaction(connection):
        if status == "waiting":
            connection.execute(
                "UPDATE steps SET attempts = 0 WHERE pipeline_id = ? AND loop = ? AND name = ?",
                (pipeline["id"], pipeline["loop"], name),
            )
        _end_step(connection, pipeline, name, status, seconds=time.monotonic() - started, **outcome)
        if ending is not None:
            _set_pipeline(connection, pipeline["id"], ending, reason)


@contextmanager
def worker_lock(paths: Paths):
    """Yields True when this process may run steps. The kernel frees the lock if the process dies."""
    with paths.lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def next_running(connection: sqlite3.Connection, trainer_name: str) -> str | None:
    row = connection.execute(
        "SELECT id FROM pipelines WHERE status = 'running' AND trainer = ? ORDER BY updated_at LIMIT 1",
        (trainer_name,),
    ).fetchone()
    return None if row is None else row["id"]


@dataclass
class Health:
    """What keeps the worker from doing its work, in words for the page. Empty when all is well."""

    trouble: str = ""


def _work_once(paths: Paths, trainer: Trainer) -> None:
    with session(paths.database) as connection:
        pipeline_id = next_running(connection, trainer.name)
        if pipeline_id is not None:
            advance(connection, paths, trainer, pipeline_id, lambda _: None)
            return
        asked = inside.next_asked(connection)
        if asked is not None:
            project = load_project(paths.holding(asked[2]), asked[2])
            inside.work_one(connection, paths, trainer, project, asked)


def work(paths: Paths, trainer: Trainer, quit_event: threading.Event, health: Health) -> None:
    """The server's background thread. It takes over running pipelines left by a process that died.

    A full disk is not a bug: the worker says so, waits, and goes on once the database can be written again.
    """
    try:
        while not quit_event.is_set():
            try:
                with worker_lock(paths) as mine:
                    while mine and not quit_event.is_set():
                        _work_once(paths, trainer)
                        health.trouble = ""
                        quit_event.wait(IDLE_SECONDS)
            except (sqlite3.OperationalError, OSError) as error:
                traceback.print_exc()
                free = shutil.disk_usage(paths.home).free / 1e9
                health.trouble = (
                    f"The studio can't save its work ({error}). This Mac has {free:.1f} GB free. "
                    "It tries again by itself."
                )
                quit_event.wait(TROUBLE_SECONDS)
            quit_event.wait(LOCK_RETRY_SECONDS)
    except Exception as error:
        health.trouble = f"The studio stopped working ({error}). Run studio/stop, then studio/start."
        raise
