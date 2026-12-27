"""Runs a swarm on this Mac and keeps every message. Only the person starts one, it is free, and nothing of
it leaves this Mac."""

from __future__ import annotations

import json
import sqlite3
import statistics
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from studio import catalogue, gpu_job, inside, ledger, library, llama
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    EARLIER_SWARMS_SHOWN,
    MAX_CHAT_CHARS,
    SWARM_CONTEXT_TOKENS,
    SWARM_EMOJI_TOKENS,
    SWARM_MAX_SECONDS,
    SWARM_MODELS,
    SWARM_WORD_TOKENS,
)
from studio.measure import TRAINED
from studio.projects import Project
from studio.swarms.study import study
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer

KIND = "swarm"
MACHINE = "mac"
ORIGINAL = "original"
PROMPT_ONLY = "prompt"
ROUNDS, TIMES, ORDERS, FREEDOMS = (2, 4, 8, 12), (1, 3, 5, 10), ("same", "mixed"), (0.1, 0.7, 1.0)
SUBJECT = "Let's plan a picnic for Sunday. What do we need?"
USUAL = {"rounds": 4, "times": 5, "order": "same", "freedom": 0.7}
MEMORY_EACH_GB = 1.5
CHARS_PER_TOKEN = 3
SEEDS_APART = 1000
GUESSED_SECONDS, GUESSED_LOAD_SECONDS = 0.1, 1.5
RECENT_MESSAGES = 200
STOPPED = "You stopped it."
BUSY = "This Mac is busy with a run or a measure. Start the swarm when it is done."


def talkers(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> list[dict]:
    """The models that can speak: every version and every original whose file is on this Mac."""
    lines = library.benchmark(connection, paths, project)["lines"]
    methods = {method.id: method.name for method in catalogue.METHODS}
    found, last = [], []
    for line in lines:
        test = line["tests"].get(project.main_test)
        score = None if test is None else test["metrics"][project.main_metric]
        if line["kind"] == TRAINED:
            exported = library.outputs(connection, line["pipeline_id"], line["loop"]).get("export", {})
            file, name = Path(exported.get("path") or "missing"), catalogue.model(line["model"]).name
            told = {"id": str(line["version"]), "label": f"Version {line['version']}"}
            told |= {"made_from": f"{methods[line['settings']['method']]} on {name}"}
            into = found
        elif line["kind"] == PROMPT_ONLY:
            model = catalogue.model(line["model"])
            file = paths.base_gguf(model.id, model.revision)
            told = {"id": f"{ORIGINAL}:{model.id}", "label": f"Original {model.name}"}
            told |= {"made_from": "Not trained, only told the rule"}
            into = last
        else:
            continue
        here = file.is_file()
        if here or (trainer.name == "fake" and into is last):
            size = file.stat().st_size if here else None
            into.append({**told, "score": score, "bytes": size, "file": str(file), "model": line["model"]})
    return sorted(found, key=lambda one: -int(one["id"])) + last


def _suggested(models: list[dict]) -> list[str]:
    """The latest versions, and the original of the first one: it shows what the training changed."""
    versions = [one for one in models if not one["id"].startswith(ORIGINAL)][: SWARM_MODELS - 1]
    own = [one for one in models if versions and one["id"] == f"{ORIGINAL}:{versions[0]['model']}"]
    return [one["id"] for one in versions + own]


def _subject(project: Project) -> str:
    """A first subject to change: a plan for emoji, and elsewhere a question this use case already knows."""
    known = project.starters and project.form.name != "emoji"
    return project.starters[0]["question"] if known else SUBJECT


def _message_tokens(project: Project) -> int:
    most = SWARM_EMOJI_TOKENS if project.form.name == "emoji" else SWARM_WORD_TOKENS
    return min(most, project.answer["max_tokens"])


def _too_long(project: Project, subject: str, turns: int) -> bool:
    """Whether the last speaker could have more to read than its memory for text holds."""
    told = (len(project.baseline_prompt) + len(subject)) / CHARS_PER_TOKEN
    return told + turns * _message_tokens(project) > SWARM_CONTEXT_TOKENS


def pace(connection: sqlite3.Connection, project: Project) -> dict:
    """Seconds for one message, from the latest ones of this use case. Until there are some, a guess."""
    rows = connection.execute(
        """SELECT m.seconds FROM swarm_messages m JOIN swarms s ON s.id = m.swarm
           WHERE s.project = ? ORDER BY s.created_at DESC LIMIT ?""",
        (project.id, RECENT_MESSAGES),
    ).fetchall()
    each = statistics.mean(row["seconds"] for row in rows) if rows else GUESSED_SECONDS
    return {"message_seconds": round(each, 3), "load_seconds": GUESSED_LOAD_SECONDS, "measured": bool(rows)}


def start_page(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> dict:
    rows = connection.execute(
        "SELECT * FROM swarms WHERE project = ? ORDER BY created_at DESC LIMIT ?",
        (project.id, EARLIER_SWARMS_SHOWN),
    ).fetchall()
    shown = ("id", "label", "made_from", "score", "bytes")
    models = talkers(connection, paths, trainer, project)
    return {
        "models": [{name: one[name] for name in shown} for one in models],
        "suggested": _suggested(models),
        "subject": _subject(project),
        "test": next(test.name for test in project.tests if test.id == project.main_test),
        "most_models": SWARM_MODELS,
        "most_chars": MAX_CHAT_CHARS,
        "usual": USUAL,
        "choices": {"rounds": ROUNDS, "times": TIMES, "order": ORDERS, "freedom": FREEDOMS},
        "pace": pace(connection, project),
        "earlier": [
            {
                "id": row["id"],
                "subject": row["subject"],
                "models": [seat["label"] for seat in json.loads(row["seats"])],
                "times": json.loads(row["settings"])["times"],
                "status": row["status"],
                "created_at": row["created_at"],
            }
            for row in rows
        ],
    }


def ask(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    *,
    subject: str,
    models: list[str],
    settings: dict,
) -> str:
    subject = subject.strip()
    if not subject or len(subject) > MAX_CHAT_CHARS:
        raise Refused(f"What they talk about has 1 to {MAX_CHAT_CHARS} characters")
    if not 2 <= len(models) <= SWARM_MODELS or len(set(models)) != len(models):
        raise Refused(f"Choose 2 to {SWARM_MODELS} different models")
    here = {one["id"]: one for one in talkers(connection, paths, trainer, project)}
    gone = [name for name in models if name not in here]
    if gone:
        raise Refused("One of these models has no file on this Mac")
    if _too_long(project, subject, settings["rounds"] * len(models)):
        raise Refused("The thread would be too long for these models to read. Use fewer rounds.")
    chosen = [here[name] for name in models]
    memory = sum((one["bytes"] or 0) / 1e9 + MEMORY_EACH_GB for one in chosen)
    refusal = inside._not_now(trainer, memory)
    if refusal:
        raise Refused(refusal)
    name = uuid.uuid4().hex[:8]
    kept = ("id", "label", "file", "model")
    with transaction(connection):
        if _busy(connection):
            raise Refused(BUSY)
        connection.execute(
            """INSERT INTO swarms (id, project, subject, seats, settings, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'waiting', ?)""",
            (
                name,
                project.id,
                subject,
                dumps([{key: one[key] for key in kept} for one in chosen]),
                dumps(settings),
                now(),
            ),
        )
    return name


def _busy(connection: sqlite3.Connection) -> bool:
    return bool(
        connection.execute(
            """SELECT EXISTS (SELECT 1 FROM ledger WHERE account IN ('mac', 'fake') AND state != 'settled')
               OR EXISTS (SELECT 1 FROM pipelines WHERE status = 'running')
               OR EXISTS (SELECT 1 FROM swarms WHERE status IN ('waiting', 'running')) AS busy"""
        ).fetchone()["busy"]
    )


def _row(connection: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM swarms WHERE id = ?", (name,)).fetchone()
    if row is None:
        raise Refused("There is no such swarm")
    return row


def project_of(connection: sqlite3.Connection, name: str) -> str:
    return _row(connection, name)["project"]


def _short(labels: list[str]) -> list[str]:
    """With a single original in the thread, "Original" is enough."""
    alone = sum(label.startswith("Original") for label in labels) == 1
    return ["Original" if alone and label.startswith("Original") else label for label in labels]


def read(connection: sqlite3.Connection, project: Project, name: str) -> dict:
    row = _row(connection, name)
    seats, settings = json.loads(row["seats"]), json.loads(row["settings"])
    labels = _short([seat["label"] for seat in seats])
    messages = connection.execute(
        """SELECT thread, turn, seat, text, finished, seconds FROM swarm_messages WHERE swarm = ?
           ORDER BY thread, turn""",
        (name,),
    ).fetchall()
    told = [{**dict(message), "finished": bool(message["finished"])} for message in messages]
    return {
        **{key: row[key] for key in ("id", "subject", "status", "reason", "phase", "created_at")},
        "project": project.id,
        "seats": [
            {"id": seat["id"], "label": label, "name": seat["label"]}
            for seat, label in zip(seats, labels, strict=True)
        ],
        "settings": settings,
        "rule": project.baseline_prompt,
        "said": len(told),
        "total": settings["rounds"] * settings["times"] * len(seats),
        "seconds": round(sum(message["seconds"] for message in told), 1),
        **study(project, labels, told, rounds=settings["rounds"]),
    }


def stop(connection: sqlite3.Connection, name: str) -> None:
    connection.execute(
        "UPDATE swarms SET status = 'stopped', reason = ?, ended_at = ? WHERE id = ? AND status = 'waiting'",
        (STOPPED, now(), name),
    )
    connection.execute("UPDATE swarms SET stop_requested = 1 WHERE id = ? AND status = 'running'", (name,))


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    """The one that a closed studio left running, then the one that waits."""
    row = connection.execute(
        """SELECT id, project FROM swarms WHERE status IN ('waiting', 'running')
           ORDER BY status = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["id"], 0, row["project"])


def _end(connection: sqlite3.Connection, name: str, status: str, reason: str) -> None:
    connection.execute(
        "UPDATE swarms SET status = ?, reason = ?, phase = '', ended_at = ? WHERE id = ?",
        (status, reason, now(), name),
    )


def _make_job(trainer: Trainer, project: Project, row: sqlite3.Row) -> Job:
    seats, settings = json.loads(row["seats"]), json.loads(row["settings"])
    simulated = trainer.name == "fake"
    gone = [seat["label"] for seat in seats if not simulated and not Path(seat["file"]).is_file()]
    if gone:
        raise StudioError(f"The file of {gone[0]} is no longer on this Mac.")
    right = [starter["answer"] for starter in project.starters] or [""]
    return Job(
        id=f"{row['id']}-{KIND}-{uuid.uuid4().hex[:6]}",
        kind=KIND,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=SWARM_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "server": "" if simulated else llama.binary(),
            "system": project.baseline_prompt,
            "subject": row["subject"],
            "seats": [{"label": seat["label"], "gguf": seat["file"]} for seat in seats],
            "rounds": settings["rounds"],
            "times": settings["times"],
            "order": settings["order"],
            "seeds": [llama.SEED + thread * SEEDS_APART for thread in range(settings["times"])],
            "sampling": {
                **project.answer,
                "temperature": settings["freedom"],
                "max_tokens": _message_tokens(project),
            },
            **({"form": project.form.name, "right": right} if simulated else {}),
        },
    )


def _start(connection: sqlite3.Connection, trainer: Trainer, name: str, job: Job) -> dict | None:
    """Nothing when another job took the Mac first. The swarm then keeps its place."""
    try:
        ledger.reserve_gpu(
            connection,
            account=trainer.account(job),
            job_id=job.id,
            pipeline_id=name,
            loop=0,
            step=KIND,
            worst_usd=0.0,
        )
    except Refused:
        return None
    held = {"job": {**asdict(job), "spec": {}}, "call_id": None}
    keep = "UPDATE swarms SET status = 'running', job = ? WHERE id = ?"
    connection.execute(keep, (dumps(held), name))
    held["call_id"] = trainer.submit(job)
    connection.execute(keep, (dumps(held), name))
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs a swarm to its end, or takes back the one that a closed studio left running."""
    name = asked[0]
    row = _row(connection, name)
    if row["status"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        try:
            job = _make_job(trainer, project, row)
        except StudioError as error:
            return _end(connection, name, "stopped", str(error))
        try:
            held = _start(connection, trainer, name, job)
        except (OSError, StudioError, ConnectionLost) as error:
            gpu_job.stop(connection, trainer, job, None)
            return _end(connection, name, "stopped", f"It could not start: {error}")
        if held is None:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
    if held is None or held["call_id"] is None:
        if held is not None:
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
        return _end(connection, name, "stopped", "The studio closed while it was starting.")
    return _end(connection, name, *_follow(connection, trainer, name, held))


def _follow(connection: sqlite3.Connection, trainer: Trainer, name: str, held: dict) -> tuple[str, str]:
    """Saves each message as it comes. Reads the job from its start, so nothing is lost after a restart."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        if _row(connection, name)["stop_requested"]:
            why = STOPPED
        elif time.monotonic() - checked > BATTERY_CHECK_SECONDS:
            checked, why = time.monotonic(), trainer.interruption(job)
        if why:
            confirmed = gpu_job.stop(connection, trainer, job, call_id)
            return "stopped", why if confirmed else f"{why} {gpu_job.not_confirmed(job)}"
        try:
            update = trainer.poll(job, call_id, cursor)
        except ConnectionLost:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            continue
        cursor = update.cursor
        with transaction(connection):
            for event in update.events:
                if event["type"] == "phase":
                    connection.execute("UPDATE swarms SET phase = ? WHERE id = ?", (event["name"], name))
                elif event["type"] == "message":
                    _keep(connection, name, event)
        if update.state not in FINAL_STATES:
            time.sleep(gpu_job.POLL_SECONDS)
            continue
        ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
        if update.state == "cancelled":
            return "stopped", update.reason or STOPPED
        if update.state == "failed":
            return "stopped", f"The job failed: {update.error}"
        return "done", ""


def _keep(connection: sqlite3.Connection, name: str, event: dict) -> None:
    kept = ("thread", "turn", "seat", "text", "finished", "seconds")
    connection.execute(
        """INSERT OR IGNORE INTO swarm_messages (swarm, thread, turn, seat, text, finished, seconds)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (name, *(event[key] for key in kept)),
    )
