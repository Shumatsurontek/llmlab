"""Measures the original and its prompts before any training, to see whether training has room to help.

It reads the messages kept aside from training and never a frozen test: this measure helps to choose, and a
test that chose something can no longer judge it. It is free, on this Mac, in the studio's own queue."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import asdict

from studio import catalogue, estimate, examples, gpu_job, inside, ledger, llama, measure, steps
from studio.asked import before
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now
from studio.errors import Refused, StudioError
from studio.judging import rules as judging
from studio.limits import BATTERY_CHECK_SECONDS, EXPORT_MAX_SECONDS
from studio.projects import Project
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer
from studio.trainer.mac import other_training
from studio.writer import writer_of

STEP = "prompts"
MACHINE = "mac"
ORIGINAL_FILE, SCORE = "original", "score"
MOST_MESSAGES = 200
LEAST_MESSAGES = 20
MOST_SECONDS = 3600
CHECKS_WAITING = 5
ROOM = 0.10
FILE_SHARE = 0.53
STARTING_SECONDS = 10
SHORT_ANSWER_SECONDS = 0.04
BUSY = ("waiting", "running")
STOPPED = "You stopped it."
TITLES = {
    "room": "Training has room to help",
    "little": "A prompt may be enough",
    "unclear": "Too close to tell",
}


def messages(connection: sqlite3.Connection, project: Project, *, writer: str) -> list[dict]:
    """A fixed draw among the messages kept aside, without those that the prompt already shows."""
    shown = {normalise(question) for question, _ in project.baseline_examples}
    held = [
        row
        for row in examples.pool(connection, project.id, writer=writer, status=None)
        if row["status"] != "rejected"
        and not row["problems"]
        and examples.is_validation(row["question"], row["conversation"])
        and normalise(row["question"]) not in shown
    ]
    held.sort(key=lambda row: hashlib.sha256(f"{row['id']} {row['question']}".encode()).hexdigest())
    return held[:MOST_MESSAGES]


def _judged(connection: sqlite3.Connection, project: Project, rows: list[dict], *, writer: str) -> list[dict]:
    everyone = [
        row
        for row in examples.pool(connection, project.id, writer=writer, status=None)
        if row["status"] != "rejected" and not row["problems"]
    ]
    return steps.judged_rows(project, rows, everyone)


def _digest(project: Project, model: str, rows: list[dict]) -> str:
    set_ups = [measure.set_up(project, name, model) for name in measure.baselines(project, model)]
    asked = [[row["question"], row["answer"], row["history"]] for row in rows]
    reader = [measure.reader_name(project), *project.rules]
    parts = [model, catalogue.model(model).revision, set_ups, project.answer, asked, reader]
    return hashlib.sha256(dumps(parts).encode()).hexdigest()[:20]


def _row(connection: sqlite3.Connection, project: Project, model: str) -> dict | None:
    found = connection.execute(
        "SELECT * FROM prompt_checks WHERE project = ? AND model = ?", (project.id, model)
    ).fetchone()
    if found is None:
        return None
    result = json.loads(found["result"])
    return {**dict(found), "result": result and {**result, "title": TITLES[result["room"]]}}


def _set(connection: sqlite3.Connection, row: dict, **fields) -> None:
    named = ", ".join(f"{name} = ?" for name in fields)
    values = [
        value if isinstance(value, str | int | float | None) else dumps(value) for value in fields.values()
    ]
    connection.execute(
        f"UPDATE prompt_checks SET {named} WHERE project = ? AND model = ?",
        (*values, row["project"], row["model"]),
    )


def _lacks_file(paths: Paths, trainer: Trainer, model: str) -> bool:
    known = catalogue.model(model)
    return trainer.name != "fake" and not paths.base_gguf(known.id, known.revision).is_file()


def _to_download_gb(model: str) -> float:
    known = catalogue.model(model)
    folder = measure.HUB / f"models--{known.id.replace('/', '--')}" / "snapshots" / known.revision
    return 0.0 if folder.is_dir() else known.download_gb


def _seconds(connection, paths: Paths, trainer: Trainer, project: Project, model: str, count: int) -> dict:
    """From the last measure of this model in this use case, or from what answers usually take here."""
    making = estimate.EXPORT_EXPECTED_SECONDS if _lacks_file(paths, trainer, model) else 0
    row = connection.execute(
        """SELECT seconds, json_extract(result, '$.messages') AS messages FROM prompt_checks
           WHERE project = ? AND model = ? AND status = 'done' AND seconds > 0""",
        (project.id, model),
    ).fetchone()
    if row is not None:
        return {"seconds": round(making + row["seconds"] * count / row["messages"]), "measured": True}
    names = measure.baselines(project, model)
    if not (project.judged or project.ruled):
        short = STARTING_SECONDS + count * len(names) * SHORT_ANSWER_SECONDS
        return {"seconds": round(making + short), "measured": False}
    each = estimate.ruled_seconds(project) if project.ruled else estimate.JUDGE_SECONDS
    read = count * len(names) if project.judged or project.ruled else 0
    answering = estimate.score_seconds(dict.fromkeys(names, count), judged=read, each=each)
    return {"seconds": round(making + answering - estimate.GENERAL_SECONDS), "measured": False}


def _cannot(connection, project: Project, rows: list[dict], *, writer: str) -> str:
    if len(rows) < LEAST_MESSAGES:
        return (
            f"This needs {LEAST_MESSAGES} messages kept aside from training, and there are {len(rows)}. "
            "One example in ten is kept aside: add examples first."
        )
    if project.judge_refusal:
        return project.judge_refusal
    if project.judged and not project.ruled and not _judged(connection, project, rows, writer=writer):
        return "The judge needs the meaning of each example, and some have none."
    return ""


def _not_now(trainer: Trainer, project: Project, model: str) -> str:
    if trainer.name == "fake":
        return ""
    if project.judge is not None and not measure.judge_file(project.judge).is_file():
        return "The judge isn't on this Mac yet"
    if other_training():
        return "Another training is using this Mac. Measure the prompts when it ends."
    return trainer.unavailable(MACHINE) or inside._not_now(trainer, catalogue.model(model).download_gb)


def _to_make(paths: Paths, trainer: Trainer, model: str) -> dict | None:
    """What the first measure brings to this Mac, for the page to say before the click."""
    if not _lacks_file(paths, trainer, model):
        return None
    weight = catalogue.model(model).download_gb
    return {"download_gb": _to_download_gb(model), "file_gb": round(weight * FILE_SHARE, 1)}


def view(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str
) -> dict:
    catalogue.model(model)
    writer = writer_of(trainer.name)
    rows, row = messages(connection, project, writer=writer), _row(connection, project, model)
    result = row["result"] if row else None
    return {
        "model": model,
        "status": row["status"] if row else "none",
        "reason": row["reason"] if row else "",
        "phase": row["phase"] if row else "",
        "messages": len(rows),
        "to_make": _to_make(paths, trainer, model),
        "estimate": _seconds(connection, paths, trainer, project, model, len(rows)),
        "cannot": _cannot(connection, project, rows, writer=writer),
        "result": result,
        "old": bool(result) and result["digest"] != _digest(project, model, rows),
        "simulated": trainer.name == "fake",
    }


def ask(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str) -> None:
    catalogue.model(model)
    row, writer = _row(connection, project, model), writer_of(trainer.name)
    if row is not None and row["status"] in BUSY:
        raise Refused("These prompts are already being measured")
    rows = messages(connection, project, writer=writer)
    refusal = _cannot(connection, project, rows, writer=writer) or _not_now(trainer, project, model)
    if not refusal and _lacks_file(paths, trainer, model):
        refusal = steps.no_room(paths, trainer=trainer.name, method="lora")
    if refusal:
        raise Refused(refusal)
    waiting = connection.execute(
        "SELECT COUNT(*) AS n FROM prompt_checks WHERE status = 'waiting'"
    ).fetchone()["n"]
    if waiting >= CHECKS_WAITING:
        raise Refused(f"{CHECKS_WAITING} measures already wait. Let them finish first.")
    connection.execute(
        """INSERT INTO prompt_checks (project, model, status, created_at) VALUES (?, ?, 'waiting', ?)
           ON CONFLICT (project, model) DO UPDATE SET status = 'waiting', reason = '', phase = '',
           stop_requested = 0, job = NULL, created_at = excluded.created_at, ended_at = NULL""",
        (project.id, model, now()),
    )


def stop(connection: sqlite3.Connection, project: Project, model: str) -> None:
    row = _row(connection, project, model)
    if row is None or row["status"] not in BUSY:
        raise Refused("Nothing is being measured")
    if row["status"] == "waiting":
        _ended(connection, row, STOPPED)
    else:
        _set(connection, row, stop_requested=1)


def _ended(connection: sqlite3.Connection, row: dict, reason: str) -> None:
    _set(connection, row, status="stopped", reason=reason, phase="", job=None, ended_at=now())


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    row = connection.execute(
        """SELECT project, model FROM prompt_checks WHERE status IN ('running', 'waiting')
           ORDER BY status = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["model"], 0, row["project"])


def _tasks(connection, project: Project, model: str, rows: list[dict], *, writer: str) -> list[dict]:
    digest = _digest(project, model, rows)
    ruled = f"-{judging.named(project.rules)}" if project.ruled else ""
    judged = _judged(connection, project, rows, writer=writer)
    return [
        {
            "key": name,
            "part": f"{STEP}-{digest}-{name}",
            "read_as": f"{STEP}-{digest}-{name}{ruled}",
            "rules": project.rules,
            "label": f"{len(rows)} messages kept aside",
            "variant": measure.set_up(project, name, model),
            "questions": [{"prompt": row["question"], **before(row)} for row in rows],
            "rows": judged,
            "right": [row["answer"] for row in rows],
        }
        for name in measure.baselines(project, model)
    ]


def _job(paths: Paths, trainer: Trainer, project: Project, model: str, tasks: list[dict]) -> Job:
    """The scoring, or first the file of the original that it reads, which a studio makes once."""
    known, real = catalogue.model(model), trainer.name != "fake"
    base = str(paths.base_gguf(known.id, known.revision))
    if _lacks_file(paths, trainer, model):
        kind, limit = ORIGINAL_FILE, EXPORT_MAX_SECONDS
        spec = {
            "model": known.id,
            "revision": known.revision,
            "download_gb": known.download_gb,
            "tools": str(paths.tools),
            "base_gguf": base,
        }
    else:
        kind, limit = SCORE, MOST_SECONDS
        spec = {
            "server": llama.binary() if real else "",
            "base_gguf": base,
            "trained_gguf": "",
            "judge": str(measure.require_judge(project.judge)) if real and project.judge else "",
            "judge_question": project.judge.question if project.judge else "",
            "form": project.form.name,
            "parts": str(paths.parts),
            "projects": str(paths.holding(project.id)),
            "project": project.id,
            "sampling": project.answer,
            "tasks": tasks,
            "general": {"rows": [], "shown": [], "keys": {"original": "", "trained": ""}, "subjects": []},
            "skill": 0.0,
        }
    return Job(
        id=f"{project.id[:24]}-0-{STEP}-{uuid.uuid4().hex[:6]}",
        kind=kind,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=limit,
        download_gb=0.0,
        spec=spec,
    )


def _start(connection, trainer: Trainer, row: dict, job: Job, rows: list[dict], digest: str) -> dict | None:
    """Nothing when another job still holds the Mac. The measure then keeps its place."""
    try:
        ledger.reserve_gpu(
            connection,
            account=trainer.account(job),
            job_id=job.id,
            pipeline_id=f"{STEP}-{row['project']}",
            loop=0,
            step=STEP,
            worst_usd=0.0,
        )
    except Refused:
        return None
    names = ("question", "answer", "topic", "history", "speaker")
    asked = [{name: one[name] for name in names} for one in rows]
    held = {"job": {**asdict(job), "spec": {}}, "call_id": None, "rows": asked, "digest": digest}
    _set(connection, row, status="running", job=held, reason="")
    held["call_id"] = trainer.submit(job)
    _set(connection, row, job=held)
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs one job of a measure to its end, or takes back the one that a closed studio left running."""
    model, writer = asked[0], writer_of(trainer.name)
    row = _row(connection, project, model)
    assert row is not None and row["status"] in BUSY, "only a measure in the queue is worked on"
    if row["status"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        rows = messages(connection, project, writer=writer)
        refusal = _cannot(connection, project, rows, writer=writer) or _not_now(trainer, project, model)
        if refusal:
            return _ended(connection, row, refusal)
        job = None
        try:
            tasks = _tasks(connection, project, model, rows, writer=writer)
            job = _job(paths, trainer, project, model, tasks)
            held = _start(connection, trainer, row, job, rows, _digest(project, model, rows))
        except (OSError, StudioError, ConnectionLost) as error:
            if job is not None:
                gpu_job.stop(connection, trainer, job, None)
            return _ended(connection, row, f"It could not start: {error}")
        if held is None:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
    if held is None or held["call_id"] is None:
        if held is not None:
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
        return _ended(connection, row, "The studio closed while it was starting.")
    result, reason = _follow(connection, trainer, row, held)
    if result is None:
        return _ended(connection, row, reason)
    if held["job"]["kind"] == ORIGINAL_FILE:
        if _lacks_file(paths, trainer, model):
            return _ended(connection, row, "The original's model file could not be made.")
        return _set(connection, row, status="waiting", job=None, phase="")
    return _finish(connection, project, row, held, result)


def _follow(connection, trainer: Trainer, row: dict, held: dict) -> tuple[dict | None, str]:
    """The job ends itself at its time limit, so this wait ends too."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        asked = connection.execute(
            "SELECT stop_requested FROM prompt_checks WHERE project = ? AND model = ?",
            (row["project"], row["model"]),
        ).fetchone()
        if asked["stop_requested"]:
            why = STOPPED
        elif time.monotonic() - checked > BATTERY_CHECK_SECONDS:
            checked, why = time.monotonic(), trainer.interruption(job)
        if why:
            confirmed = gpu_job.stop(connection, trainer, job, call_id)
            return None, why if confirmed else f"{why} {gpu_job.not_confirmed(job)}"
        try:
            update = trainer.poll(job, call_id, cursor)
        except ConnectionLost:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            continue
        cursor = update.cursor
        phases = [event["name"] for event in update.events if event["type"] == "phase"]
        if phases:
            _set(connection, row, phase=phases[-1])
        if update.state in FINAL_STATES:
            ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
            if update.state == "succeeded":
                return {**update.result, "seconds": update.billed_seconds}, ""
            if update.state == "cancelled":
                return None, update.reason or STOPPED
            return None, f"The job failed: {update.error}"
        time.sleep(gpu_job.POLL_SECONDS)


def room(low: float, high: float) -> str:
    """Whether the best prompt leaves at least ten points to win, over the whole likely range of its score."""
    if 1 - high >= ROOM:
        return "room"
    return "little" if 1 - low < ROOM else "unclear"


def _finish(connection: sqlite3.Connection, project: Project, row: dict, held: dict, result: dict) -> None:
    measured, count = {entry["key"]: entry for entry in result["measured"]}, len(held["rows"])
    lines = []
    for name in measure.baselines(project, row["model"]):
        metrics, _ = measure.grade_aside(project, held["rows"], measured[name])
        score = metrics[project.main_metric]
        low, high = measure.interval(score * count, count)
        label, seconds = measure.label(project, name), measured[name]["seconds"]
        lines.append(
            {"name": name, "label": label, "score": score, "low": low, "high": high, "seconds": seconds}
        )
    best = max(lines, key=lambda line: (line["score"], -line["seconds"]))
    found = room(best["low"], best["high"])
    told = {
        "digest": held["digest"],
        "messages": count,
        "lines": lines,
        "best": best["name"],
        "room": found,
        "at": now(),
    }
    _set(
        connection,
        row,
        status="done",
        result=told,
        seconds=result["seconds"],
        phase="",
        reason="",
        job=None,
        ended_at=now(),
    )


def for_claude(connection: sqlite3.Connection, project: Project) -> dict[str, dict]:
    """Whole scores only, for each original measured before a training."""
    rows = connection.execute(
        "SELECT model, result FROM prompt_checks WHERE project = ? AND result != 'null'", (project.id,)
    ).fetchall()
    return {
        row["model"]: {
            "messages_kept_aside": found["messages"],
            "scores": {line["label"]: steps.percent(line["score"]) for line in found["lines"]},
            "verdict": TITLES[found["room"]],
        }
        for row in rows
        for found in [json.loads(row["result"])]
    }
