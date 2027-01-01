"""Moves pipelines through `STEPS`. One worker per studio folder, whichever process holds the lock."""

from __future__ import annotations

import fcntl
import json
import shutil
import sqlite3
import subprocess
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

from studio import (
    activations,
    catalogue,
    claude_cli,
    estimate,
    examples,
    gpu_job,
    inside,
    ledger,
    longer,
    mistakes,
    other_prompts,
    prompt_check,
    together,
)
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks import offered
from studio.checks import Checker
from studio.config import Paths, previewing, training_off
from studio.db import add_event, dumps, now, number_versions, session, transaction
from studio.errors import NothingToDo, NotSent, Refused, Skipped, Stopped, StudioError, Waiting
from studio.examples import STAND_IN, unchecked
from studio.judging import desk as judge_desk
from studio.limits import (
    CLAUDE_EXAMPLES_PER_CALL,
    CLAUDE_MAX_CALLS_PER_BATCH,
    CLEAR_AGAIN_SECONDS,
    MAX_FAILURES_PER_STEP,
    MAX_LOOPS,
    MAX_RESUMES_PER_STEP,
)
from studio.pipeline.context import Context
from studio.pipeline.jobs import checked_before, last_checkpoint, no_room
from studio.pipeline.pricing import ASKED_TOGETHER, SAME_USD, make_plan, plan_together
from studio.pipeline.proposing import KEPT_ASIDE
from studio.pipeline.scoring import ON_VALIDATION
from studio.pipeline.training import MAKE_A_VERSION
from studio.pipeline.writing import affordable, claude_ceiling
from studio.projects import Project, load_project
from studio.settings import TrainSettings, Version, saved, too_long_here
from studio.steps import GPU_STEPS, STEP_NAMES, STEPS
from studio.swarms import desk as swarm_desk
from studio.swarms import models
from studio.swarms import old as old_swarms
from studio.trainer import Job, Trainer
from studio.trainer.fake import FakeTrainer
from studio.trainer.real import RealTrainer
from studio.writer import WRITERS, writer_of

IDLE_SECONDS = 0.4
LOCK_RETRY_SECONDS = 1.0
TROUBLE_SECONDS = 10.0
MAX_STEP_RUNS = MAX_LOOPS * len(STEPS) * MAX_FAILURES_PER_STEP
FINISHED = ("done", "skipped")
STEERED = (
    "This proposal was made from scores by type of a test, which would flatter the next score. "
    "Ask Saphira for a new one: she now reads the messages kept aside only."
)


def make_trainer(name: str, paths: Paths) -> Trainer:
    return FakeTrainer(paths.home) if name == "fake" else RealTrainer(paths.home)


def get(connection: sqlite3.Connection, pipeline_id: str) -> dict:
    row = connection.execute("SELECT * FROM pipelines WHERE id = ?", (pipeline_id,)).fetchone()
    if row is None:
        raise StudioError(f"There is no run {pipeline_id!r}")
    return {**dict(row), "config": saved(row["config"])}


def steps_of(connection: sqlite3.Connection, pipeline_id: str) -> list[dict]:
    rows = connection.execute("SELECT * FROM steps WHERE pipeline_id = ?", (pipeline_id,)).fetchall()
    costs = ledger.step_costs(connection, pipeline_id)
    found = []
    for row in rows:
        entry = {key: row[key] for key in row.keys() if key not in ("inputs", "outputs", "decision", "job")}  # noqa: SIM118
        entry |= {"inputs": saved(row["inputs"]), "outputs": saved(row["outputs"])}
        entry["cost"] = costs.get((row["loop"], row["name"]))
        found.append(entry)
    return sorted(found, key=lambda entry: (entry["loop"], STEP_NAMES.index(entry["name"])))


def at_step(connection: sqlite3.Connection, pipeline_id: str) -> str | None:
    """The step a run is at, or nothing once each one is finished."""
    step = _current(connection, get(connection, pipeline_id))
    return None if step is None else step["name"]


HOLDS_THE_MACHINE = {
    "prompts": "The prompts are being measured first",
    "swarm": "Your models are talking together first",
    "activations": "The model is being looked at first",
    "inside": "The model is being looked at first",
    "write": "Another version is playing first",
    "compare": "Another version is playing first",
    "train": "Another version is being trained first",
    "export": "Another version is being saved first",
    "score": "Another version is being scored first",
}


def held_by(connection: sqlite3.Connection, pipeline_id: str) -> str:
    """What a running step waits for, in words. The studio does one thing at a time."""
    pipeline = get(connection, pipeline_id)
    step = _current(connection, pipeline)
    if pipeline["status"] != "running" or step is None or step["status"] != "todo":
        return ""
    group = together.group_of(connection, pipeline_id)
    ours = {pipeline_id, *(together.runs_of(connection, group) if group else ())}
    held = connection.execute("SELECT pipeline_id, step FROM ledger WHERE state = 'open' ORDER BY created_at")
    others = [entry["step"] for entry in held if entry["pipeline_id"] not in ours]
    return next((HOLDS_THE_MACHINE[name] for name in others if name in HOLDS_THE_MACHINE), "")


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


def _can_run(trainer: str) -> None:
    if training_off(trainer):
        raise Refused(training_off(trainer))


def _set_pipeline(connection: sqlite3.Connection, pipeline_id: str, status: str, reason: str) -> None:
    if status == "running":
        _can_run(get(connection, pipeline_id)["trainer"])
    connection.execute(
        "UPDATE pipelines SET status = ?, reason = ?, updated_at = ? WHERE id = ?",
        (status, reason, now(), pipeline_id),
    )
    if status != "running":
        ledger.release_held(connection, pipeline_id)


def _add_loop(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> None:
    connection.executemany(
        "INSERT INTO steps VALUES (?, ?, ?, 'todo', 0, '{}', '{}', NULL, '', NULL, NULL, NULL, 0)",
        [(pipeline_id, loop, name) for name in STEP_NAMES],
    )


def _judge_is_ready(paths: Paths, project_id: str) -> None:
    refusal = load_project(paths.holding(project_id), project_id).judge_refusal
    if refusal:
        raise Refused(refusal)


def _learnable(connection: sqlite3.Connection, project_id: str, *, writer: str) -> int:
    return sum(
        examples.count(connection, project_id, writer=writer, status=status)
        for status in ("approved", "pending")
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
    benchmarks: list[str],
    focus: str,
    versions: tuple[Version, ...] = (),
) -> str:
    """`versions` are trained side by side from the same examples, once their price is approved."""
    _can_run(trainer)
    project = load_project(paths.holding(project_id), project_id)
    if versions:
        problem = together.refusal(
            versions, settings=settings, project=project, score_tests=score_tests, max_loops=max_loops
        )
        if problem:
            raise Refused(problem)
        settings = settings.model_copy(update=versions[0].model_dump())
    if focus and Checker(project).quotes_a_test(focus):
        raise Refused("What the examples should cover repeats a test message. Say it in other words.")
    catalogue.model(model)
    check_writer(writer, trainer)
    if project.stays_here and new_examples:
        raise Refused(
            "These examples come from your own files. Nothing about them is sent to Claude to write more."
        )
    if new_examples and not project.writable:
        raise Refused("This use case learns from its dataset. Claude can't write more examples for it yet.")
    _judge_is_ready(paths, project_id)
    if not 1 <= max_loops <= MAX_LOOPS:
        raise Refused(f"A run makes 1 to {MAX_LOOPS} versions")
    if not score_tests and max_loops > 1:
        raise Refused("A version kept away from the tests is made one at a time")
    if not 0 <= new_examples <= CLAUDE_MAX_CALLS_PER_BATCH * CLAUDE_EXAMPLES_PER_CALL:
        raise Refused(f"Ask for at most {CLAUDE_MAX_CALLS_PER_BATCH * CLAUDE_EXAMPLES_PER_CALL} examples")
    if too_long_here(settings):
        raise Refused(too_long_here(settings))
    others = tuple(version.method for version in versions[1:])
    full = no_room(paths, trainer=trainer, method=settings.method, others=others)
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
        "benchmarks": [benchmark.id for benchmark in offered.chosen(benchmarks)],
        "new_examples": new_examples,
        "focus": focus if new_examples else "",
        "writer_model": writer_model,
        "pilot_model": pilot_model,
        "claude_ceiling_usd": ceiling,
        **({ASKED_TOGETHER: [version.model_dump() for version in versions]} if versions else {}),
    }
    with transaction(connection):
        together.check_room(connection, adding=max(1, len(versions)))
        beyond = ledger.claude_refusal(connection, account=_claude_account(writer), worst_usd=ceiling)
        if beyond:
            raise Refused(beyond)
        if not new_examples and not _learnable(connection, project_id, writer=writer):
            raise Refused("There is no example to learn from: none is approved or waiting for you.")
        _begin(connection, pipeline_id, project.id, (trainer, writer), config, max_loops=max_loops)
    return pipeline_id


def _begin(
    connection: sqlite3.Connection,
    pipeline_id: str,
    project_id: str,
    made_by: tuple[str, str],
    config: dict,
    *,
    max_loops: int,
) -> None:
    """Inside the caller's transaction. `made_by` names the trainer, then the writer."""
    connection.execute(
        "INSERT INTO pipelines VALUES (?, ?, ?, ?, 'running', '', ?, 1, ?, 0, ?, ?)",
        (pipeline_id, project_id, *made_by, dumps(config), max_loops, now(), now()),
    )
    _add_loop(connection, pipeline_id, 1)
    add_event(connection, pipeline_id, 1, STEP_NAMES[0], "step", {"status": "todo"})


def learn_from_mistakes(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, source: tuple[str, int]
) -> str:
    """A run that starts from a trained version. It plays first, for free, and nothing is paid before the
    person approves the price."""
    _can_run(trainer.name)
    config = mistakes.config(connection, paths, trainer.name, project, *source)
    full = no_room(paths, trainer=trainer.name, method=config["settings"]["method"])
    if full:
        raise Refused(full)
    made_by = (trainer.name, writer_of(trainer.name))
    pipeline_id = uuid.uuid4().hex[:8]
    with transaction(connection):
        together.check_room(connection)
        _begin(connection, pipeline_id, project.id, made_by, config, max_loops=1)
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
        decision=None if row["decision"] is None else saved(row["decision"]),
    )


def preview(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    pipeline_id: str,
    settings: TrainSettings,
    versions: tuple[Version, ...] = (),
) -> dict:
    context = context_for(connection, paths, trainer, get(connection, pipeline_id), "price")
    if len(versions) < 2:
        return make_plan(context, settings)
    _still_asked(context.pipeline, versions)
    return {**make_plan(context, settings), "together": plan_together(context, settings, list(versions))}


def _still_asked(pipeline: dict, versions: tuple[Version, ...]) -> None:
    """On the price page a version can be taken out. None can come in."""
    asked = [one["method"] for one in pipeline["config"].get(ASKED_TOGETHER, [])]
    chosen = [version.method for version in versions]
    if chosen != [method for method in asked if method in chosen]:
        raise Refused("These are not the versions of this run. Reload the page.")


def _approve_together(connection, paths: Paths, trainer: Trainer, pipeline: dict, decision: dict) -> bool:
    """Whether several versions were approved at once. With a single one left, the run is an ordinary one."""
    versions = tuple(Version.model_validate(one) for one in decision.get("versions", []))
    if ASKED_TOGETHER not in pipeline["config"]:
        if versions:
            raise Refused("These are not the versions of this run. Reload the page.")
        return False
    if not versions:
        raise Refused("Choose which versions to train.")
    _still_asked(pipeline, versions)
    if len(versions) == 1:
        return False
    together.approve(connection, context_for(connection, paths, trainer, pipeline, "price"), decision)
    return True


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
    _judge_is_ready(paths, pipeline["project"])
    alone = None
    if step == "price":
        if _approve_together(connection, paths, trainer, pipeline, decision):
            return
        settings = TrainSettings.model_validate(decision["settings"])
        if ASKED_TOGETHER in pipeline["config"]:
            settings = settings.model_copy(update=decision["versions"][0])
            decision = {**decision, "settings": settings.model_dump()}
            kept = {key: value for key, value in pipeline["config"].items() if key != ASKED_TOGETHER}
            alone = {**kept, "settings": settings.model_dump()}
        together.refuse_other_settings(connection, pipeline, settings)
        plan = preview(connection, paths, trainer, pipeline_id, settings)
        shown, now_taken = decision["settings"]["gpu"], plan["settings"]["gpu"]
        if shown != now_taken:
            names = [catalogue.gpu(gpu).name.removeprefix("Modal, ") for gpu in (now_taken, shown)]
            raise Refused(f"Automatic now takes the {names[0]}, not the {names[1]}. Check the price again.")
        if not plan["allowed"]:
            raise Refused(plan["refusal"])
        if abs(plan["worst_usd"] - decision["approved_usd"]) > SAME_USD:
            raise Refused(f"The price changed to ${plan['worst_usd']:.2f} at most. Check it again.")
    with transaction(connection):
        changed = connection.execute(
            """UPDATE steps SET status = 'todo', decision = ? WHERE pipeline_id = ? AND loop = ? AND name = ?
               AND status = 'waiting'""",
            (dumps(decision), pipeline_id, pipeline["loop"], step),
        ).rowcount
        if changed != 1:
            raise Refused("This step is not waiting for a decision")
        if alone is not None:
            connection.execute("UPDATE pipelines SET config = ? WHERE id = ?", (dumps(alone), pipeline_id))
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


def next_version(connection: sqlite3.Connection, paths: Paths, pipeline: dict) -> dict | None:
    """The last proposal as it can be accepted now, or nothing when it can't be. When Claude's limit no longer
    pays for every example it asked for, the offer is the largest number that fits."""
    if pipeline["status"] != "done" or pipeline["loop"] >= MAX_LOOPS or not pipeline["config"]["score_tests"]:
        return None
    step = connection.execute(
        "SELECT status, inputs, outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'propose'",
        (pipeline["id"], pipeline["loop"]),
    ).fetchone()
    if step["status"] == "skipped":
        return None
    proposal = saved(step["outputs"])
    if proposal["action"] != "run":
        return None
    if json.loads(step["inputs"]).get("chosen_on") != KEPT_ASIDE:
        return {"claude_usd": 0.0, "new_examples": proposal["new_examples"], "refusal": STEERED}
    judge = load_project(paths.holding(pipeline["project"]), pipeline["project"]).judge_refusal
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
    refusal = (
        training_off(pipeline["trainer"])
        or judge
        or ledger.claude_refusal(connection, account=account, worst_usd=worst)
    )
    if not refusal and count == 0 < asked and proposal["settings"] == proposal["previous"]:
        refusal = (
            "This proposal only adds new examples, and Claude's limit no longer pays for any. "
            "You can still import your own."
        )
    return {"claude_usd": worst, "new_examples": count, "refusal": refusal}


def accept(
    connection: sqlite3.Connection, paths: Paths, pipeline_id: str, *, claude_usd: float, new_examples: int
) -> None:
    """Adds the version that Claude proposed. The person still approves its examples and its price."""
    pipeline = get(connection, pipeline_id)
    _judge_is_ready(paths, pipeline["project"])
    offered = next_version(connection, paths, pipeline)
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
        together.check_room(connection)
        connection.execute(
            "UPDATE pipelines SET max_loops = ?, config = ? WHERE id = ?",
            (pipeline["loop"] + 1, dumps(config), pipeline_id),
        )
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, pipeline["loop"], "propose", "step", {"status": "done"})


def _tries(connection: sqlite3.Connection, pipeline_id: str, loop: int, step: str) -> tuple[int, int]:
    """How often this step failed, and how often it was resumed, since it last ended well. A stop, a pause to
    charge, a closed studio or a job that was never sent is no failure."""
    failures = resumes = 0
    for row in connection.execute(
        """SELECT payload FROM events WHERE pipeline_id = ? AND loop = ? AND step = ? AND type = 'step'
           ORDER BY seq""",
        (pipeline_id, loop, step),
    ):
        told = json.loads(row["payload"])
        if told["status"] in (*FINISHED, "waiting"):
            failures = resumes = 0
        failures += told["status"] == "failed" and told.get("sent", True)
        resumes += told.get("resumed", False)
    return failures, resumes


def _refuse_endless_tries(connection: sqlite3.Connection, pipeline: dict, step: str) -> None:
    failures, resumes = _tries(connection, pipeline["id"], pipeline["loop"], step)
    if failures >= MAX_FAILURES_PER_STEP:
        said = f"This step failed {MAX_FAILURES_PER_STEP} times."
    elif resumes >= MAX_RESUMES_PER_STEP:
        said = f"This step was resumed {MAX_RESUMES_PER_STEP} times, the most allowed."
    else:
        return
    offers_a_version = together.group_of(connection, pipeline["id"]) is None or together.is_kept(
        connection, pipeline["id"]
    )
    saved = last_checkpoint(connection, pipeline["id"], pipeline["loop"])
    usable = saved is not None and checked_before(connection, pipeline["id"], pipeline["loop"], saved["step"])
    if step == "train" and offers_a_version and usable:
        raise Refused(f"{said} Make a version from its best saved step, or start a new run.")
    raise Refused(f"{said} Start a new run.")


def resume(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline_id: str) -> None:
    pipeline = get(connection, pipeline_id)
    if pipeline["status"] not in ("failed", "stopped"):
        raise Refused("Only a stopped or failed run can be resumed")
    _can_run(pipeline["trainer"])
    _judge_is_ready(paths, pipeline["project"])
    check_writer(pipeline["writer"], pipeline["trainer"])
    _clear_unconfirmed(connection, trainer, pipeline_id)
    step = _current(connection, pipeline)
    assert step is not None, "a failed or stopped pipeline has a step to resume"
    _refuse_endless_tries(connection, pipeline, step["name"])
    loop = pipeline["loop"]
    with transaction(connection):
        together.go_on(connection, pipeline_id)
        connection.execute(
            """UPDATE steps SET status = 'todo', error = '',
               decision = CASE WHEN name = 'train' THEN NULL ELSE decision END
               WHERE pipeline_id = ? AND loop = ? AND name = ?""",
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
        add_event(connection, pipeline_id, loop, step["name"], "step", {"status": "todo", "resumed": True})


def make_a_version(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline_id: str) -> None:
    """Ends a stopped training there: its best saved step becomes the version, and the next steps follow."""
    pipeline = get(connection, pipeline_id)
    loop, step = pipeline["loop"], _current(connection, pipeline)
    if pipeline["status"] not in ("failed", "stopped") or step is None or step["name"] != "train":
        raise Refused("Only a training that stopped before its end can become a version")
    _can_run(pipeline["trainer"])
    last = last_checkpoint(connection, pipeline_id, loop)
    if last is None or "job" not in last:
        raise Refused("This training left no saved step to make a version from")
    if not checked_before(connection, pipeline_id, loop, last["step"]):
        raise Refused("No step was checked on unseen examples yet. Resume the training first.")
    _judge_is_ready(paths, pipeline["project"])
    _clear_unconfirmed(connection, trainer, pipeline_id)
    with transaction(connection):
        together.go_on(connection, pipeline_id)
        connection.execute(
            """UPDATE steps SET status = 'todo', error = '', decision = ?
               WHERE pipeline_id = ? AND loop = ? AND name = 'train'""",
            (dumps({MAKE_A_VERSION: True, "at": now()}), pipeline_id, loop),
        )
        connection.execute("UPDATE pipelines SET stop_requested = 0 WHERE id = ?", (pipeline_id,))
        _set_pipeline(connection, pipeline_id, "running", "")
        add_event(connection, pipeline_id, loop, "train", "step", {"status": "todo"})


def score_on_tests(connection: sqlite3.Connection, paths: Paths, pipeline_id: str) -> None:
    """The version chosen on the messages kept aside now meets the tests. Its training is not repeated, and a
    deleted model file is made again from the trained weights."""
    pipeline = get(connection, pipeline_id)
    if pipeline["config"]["score_tests"] or pipeline["status"] != "done":
        raise Refused("Only a finished version that has not seen the tests can be scored on them")
    _judge_is_ready(paths, pipeline["project"])
    check_writer(pipeline["writer"], pipeline["trainer"])
    group = together.group_of(connection, pipeline_id)
    if group is not None:
        together.verdict(connection, paths, group)
    folder, again = paths.run_dir(pipeline_id, pipeline["loop"]), ("score", "compare", "propose")
    if not (folder / "model.gguf").is_file():
        if not any((folder / "adapter").glob("*.safetensors")):
            raise Refused("The file of this version was deleted, and its trained weights are not on this Mac")
        again = ("export", *again)
    with transaction(connection):
        together.check_room(connection)
        together.keep(connection, pipeline_id)
        config = {**get(connection, pipeline_id)["config"], "score_tests": True}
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
    settings = TrainSettings.model_validate(agreed["settings"])
    ahead = sum(
        max(
            job["worst_usd"],
            estimate.highest(
                settings.model_copy(update={"gpu": job["gpu"]}),
                job["max_seconds"],
                job.get("download_gb", 0.0),
            ),
        )
        for job in agreed["jobs"]
        if job["kind"] in remaining
    )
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


def stop_together(connection: sqlite3.Connection, trainer: Trainer, group_id: str) -> dict:
    """Every run is told first, so each training stops from its own thread while the others are confirmed."""
    runs = [get(connection, one) for one in together.runs_of(connection, group_id)]
    going = [
        run["id"] for run in runs if run["status"] in together.ALIVE or _open_jobs(connection, run["id"])
    ]
    connection.executemany("UPDATE pipelines SET stop_requested = 1 WHERE id = ?", [(one,) for one in going])
    answers = [stop(connection, trainer, one) for one in going]
    left = [answer["detail"] for answer in answers if not answer["gpu_off"]]
    return {"gpu_off": not left, "detail": left[0] if left else ""}


def _end_step(
    connection: sqlite3.Connection,
    pipeline: dict,
    step: str,
    status: str,
    *,
    seconds: float,
    outputs: dict | None = None,
    error: str = "",
    sent: bool = True,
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
    told = {"status": status, "error": error} | ({} if sent else {"sent": False})
    add_event(connection, pipeline["id"], pipeline["loop"], step, "step", told)


def _finish_loop(connection: sqlite3.Connection, pipeline: dict) -> None:
    step = next(
        s
        for s in steps_of(connection, pipeline["id"])
        if s["loop"] == pipeline["loop"] and s["name"] == "propose"
    )
    proposal = step["outputs"]
    with transaction(connection):
        if not pipeline["config"]["score_tests"]:
            _set_pipeline(connection, pipeline["id"], "done", ON_VALIDATION)
        elif step["status"] == "skipped":
            _set_pipeline(connection, pipeline["id"], "done", step["error"])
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
        off = training_off(pipeline["trainer"])
        if off:
            with transaction(connection):
                if step is not None:
                    _end_step(connection, pipeline, step["name"], "stopped", error=off, seconds=0)
                _set_pipeline(connection, pipeline_id, "stopped", off)
            return "stopped"
        if step is None:
            _finish_loop(connection, pipeline)
            continue
        side_by_side = together.ready_to_train(connection, pipeline_id)
        if side_by_side:
            _train_together(connection, paths, trainer, side_by_side)
            on_step(pipeline_id)
            continue
        _run_step(connection, paths, trainer, pipeline, step["name"])
        on_step(pipeline_id)
    raise AssertionError(f"pipeline {pipeline_id} ran more than {MAX_STEP_RUNS} steps")


def _asked_again(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline_ids: list[str]
) -> bool:
    """Whether the sum rose after the approval. Then nothing is sent, and a person sees both prices."""
    going = [run for run in (get(connection, one) for one in pipeline_ids) if not run["stop_requested"]]
    contexts = [context_for(connection, paths, trainer, run, "price") for run in going]
    asked = together.dearer(connection, contexts) if contexts else {}
    if not asked:
        return False
    copies: list[str] = []
    with transaction(connection):
        if any("together" in plan for plan in asked.values()):
            copies = together.untie(connection, going[0]["id"])
        for one, plan in asked.items():
            _end_step(connection, get(connection, one), "price", "waiting", seconds=0, outputs=plan)
            _set_pipeline(connection, one, "waiting", STEPS[STEP_NAMES.index("price")].title)
    for copy in copies:
        shutil.rmtree(paths.run_dir(copy, 1).parent, ignore_errors=True)
    return True


def _train_together(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, pipeline_ids: list[str]
) -> None:
    """Sets the sum aside, then follows each training from its own thread. One that fails or is stopped ends
    alone. What the studio itself can't write is told once they are all over."""
    if _asked_again(connection, paths, trainer, pipeline_ids):
        return
    refused, why = together.set_aside(connection, trainer, pipeline_ids)
    for pipeline_id in refused:
        with transaction(connection):
            _end_step(
                connection, get(connection, pipeline_id), "train", "failed", error=why, seconds=0, sent=False
            )
            _set_pipeline(connection, pipeline_id, "failed", why)
    troubles: list[Exception] = []

    def follow(pipeline_id: str) -> None:
        try:
            with session(paths.database) as own:
                _run_step(own, paths, trainer, get(own, pipeline_id), "train")
        except Exception as error:
            troubles.append(error)

    threads = [
        threading.Thread(target=follow, args=(one,), daemon=True)
        for one in pipeline_ids
        if one not in refused
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if troubles:
        raise troubles[0]


def _take_checks(context: Context) -> None:
    """The benchmarks chosen for this run, right after its scores and before anyone reads the results. One
    that can't finish leaves the scores as they are, and can start again from the page."""
    if not context.config["benchmarks"]:
        return
    trouble = benchmark_desk.in_a_run(
        context.connection,
        context.paths,
        context.trainer,
        context.project,
        context.id,
        context.loop,
        context.config["benchmarks"],
        should_stop=context.should_stop,
        say=lambda phase: context.emit("phase", name=phase),
    )
    if context.should_stop():
        raise Stopped("You stopped the run. The Mac is free again.")
    if trouble:
        context.emit("log", line=f"The benchmarks stopped before their end. {trouble}")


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
        if name == "score":
            _take_checks(context)
    except Waiting as waiting:
        status, outcome["outputs"], ending = "waiting", waiting.outputs, "waiting"
        reason = definition.title
    except Skipped as skipped:
        status, outcome = "skipped", {"outputs": skipped.outputs, "error": skipped.reason}
    except NothingToDo as end:
        status, outcome["outputs"], ending, reason = "done", end.outputs, "done", end.reason
    except Stopped as stopped:
        status, outcome["error"], ending, reason = "stopped", str(stopped), "stopped", str(stopped)
    except StudioError as error:
        status, outcome["error"], ending, reason = "failed", str(error), "failed", str(error)
        outcome["sent"] = not isinstance(error, NotSent | Refused)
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
        if ending == "done":
            _skip_the_rest(connection, pipeline)
        if ending is not None:
            _set_pipeline(connection, pipeline["id"], ending, reason)


def _skip_the_rest(connection: sqlite3.Connection, pipeline: dict) -> None:
    connection.execute(
        "UPDATE steps SET status = 'skipped' WHERE pipeline_id = ? AND loop = ? AND status = 'todo'",
        (pipeline["id"], pipeline["loop"]),
    )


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


def _talk(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, name: str) -> None:
    swarm_desk.work_one(connection, trainer, name)
    try:
        models.end_dead(paths.home)
    except (StudioError, subprocess.SubprocessError) as error:
        print(f"Could not end the models of a conversation: {error}")


def _work_once(paths: Paths, trainer: Trainer) -> None:
    """A conversation that a closed studio left running still holds this Mac, so it gives way before a run."""
    with session(paths.database) as connection:
        left = swarm_desk.left_running(connection)
        if left is not None:
            _talk(connection, paths, trainer, left)
            return
        pipeline_id = next_running(connection, trainer.name)
        if pipeline_id is not None:
            advance(connection, paths, trainer, pipeline_id, lambda _: None)
            return
        old_swarms.close_unfinished(connection, trainer)
        talk = swarm_desk.next_asked(connection)
        if talk is not None:
            _talk(connection, paths, trainer, talk)
            return
        for measure in (prompt_check, activations, inside, judge_desk, benchmark_desk):
            asked = measure.next_asked(connection)
            if asked is not None:
                project = load_project(paths.holding(asked[2]), asked[2])
                measure.work_one(connection, paths, trainer, project, asked)
                return
        for patient in (longer, other_prompts):
            asked = patient.next_asked(connection)
            if asked is not None:
                project = load_project(paths.holding(asked[2]), asked[2])
                patient.work_one(
                    connection,
                    paths,
                    trainer,
                    project,
                    asked,
                    wanted_elsewhere=lambda: _wanted(connection, trainer),
                )
                return


def _wanted(connection: sqlite3.Connection, trainer: Trainer) -> bool:
    """Whether the person started something that the scores of the other prompts keep waiting."""
    return (
        next_running(connection, trainer.name) is not None
        or swarm_desk.next_asked(connection) is not None
        or any(
            measure.next_asked(connection) is not None
            for measure in (prompt_check, activations, inside, judge_desk, benchmark_desk)
        )
    )


def work(paths: Paths, trainer: Trainer, quit_event: threading.Event, health: Health) -> None:
    """The server's background thread. It takes over running pipelines left by a process that died.

    A full disk is not a bug: the worker says so, waits, and goes on once the database can be written again.
    """
    cleared = float("-inf")
    try:
        while not quit_event.is_set():
            try:
                with worker_lock(paths) as mine:
                    while mine and not quit_event.is_set():
                        if time.monotonic() - cleared > CLEAR_AGAIN_SECONDS and not previewing():
                            with session(paths.database) as connection:
                                gpu_job.clear_unconfirmed(connection, trainer)
                                swarm_desk.clear_unconfirmed(connection, trainer)
                            cleared = time.monotonic()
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
            except StudioError as error:
                traceback.print_exc()
                health.trouble = f"The studio can't go on. {error}. It tries again by itself."
                quit_event.wait(TROUBLE_SECONDS)
            quit_event.wait(LOCK_RETRY_SECONDS)
    except Exception as error:
        health.trouble = f"The studio stopped working ({error}). Run make stop, then make start."
        raise
