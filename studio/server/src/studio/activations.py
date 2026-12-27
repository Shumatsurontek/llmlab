"""Shows what goes through each block while a version reads one message and writes its answer.

It runs in the studio's own queue, after every run, only when the person asks. Each message is saved in its
own file beside the version. A typed message never leaves this Mac."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from studio import catalogue, examples, gpu_job, inside, ledger
from studio.asked import PERSON, before
from studio.config import Paths
from studio.db import dumps, now
from studio.errors import Refused, StudioError
from studio.limits import (
    ACTIVATIONS_CHARS,
    ACTIVATIONS_MAX_SECONDS,
    ACTIVATIONS_SHOWN,
    ACTIVATIONS_SUGGESTED_CHARS,
    ACTIVATIONS_TYPED,
    ACTIVATIONS_WAITING,
    BATTERY_CHECK_SECONDS,
)
from studio.projects import Project
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer

SCHEMA = 1
FOLDER = "activations"
INDEX = "index.json"
KIND = "activations"
START_SECONDS = 4
START_SECONDS_PER_BILLION = 3.5
SECONDS_PER_BILLION = 0.3
LEAST_GB = 2.0
GB_PER_BILLION = 5.5
CLEARLY = 1.1
MESSAGE, START, ANSWER = "message", "start", "answer"
STOPPED = "You stopped it."
RULES = (
    "Each difference compares the two models on the same text, averaged over the blocks, in percent of the "
    "size of the original's activation. `a_random_change_gives` is the same with weights moved as much at "
    "random. A big difference is no proof that a block matters, and you never say which block does: only "
    "the line in Blocks tests that. The last blocks usually look the most changed, because differences pile "
    "up. The instruction is not counted. Each entry is one message: a pattern needs many."
)


def _folder(paths: Paths, version: dict) -> Path:
    return paths.run_dir(version["pipeline_id"], version["loop"]) / FOLDER


def _load(paths: Paths, version: dict) -> dict | None:
    """What was measured on exactly this training, or nothing."""
    path = _folder(paths, version) / INDEX
    if not path.is_file():
        return None
    found = json.loads(path.read_text(encoding="utf-8"))
    return found if (found["schema"], found["train_job"]) == (SCHEMA, version["train_job"]) else None


def _entry(paths: Paths, version: dict, one: str) -> dict:
    return json.loads((_folder(paths, version) / f"{one}.json").read_text(encoding="utf-8"))


def _row(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT * FROM activations WHERE pipeline_id = ? AND loop = ?", (pipeline_id, loop)
    ).fetchone()


def _id(message: dict) -> str:
    speaker = message.get("speaker", PERSON)
    told = [message["question"], message["history"], *([speaker] if speaker != PERSON else [])]
    return hashlib.sha256(dumps(told).encode()).hexdigest()[:16]


def suggested(paths: Paths, project: Project, version: dict) -> list[dict]:
    """A few messages kept aside from the training, of different types. Never one of the tests."""
    kept = examples.frozen(paths.run_dir(version["pipeline_id"], version["loop"]), "validation")
    rows = [row for row in kept if len(row["question"]) <= ACTIVATIONS_SUGGESTED_CHARS]
    if project.form.looks is not None:
        chosen = inside.shown(project.form.looks, rows)
    else:
        first = {row["topic"]: index for index, row in reversed(list(enumerate(rows)))}
        chosen = sorted(range(len(rows)), key=lambda index: (first[rows[index]["topic"]] != index, index))
    return [
        {"question": rows[index]["question"].strip(), **before(rows[index])}
        for index in chosen[:ACTIVATIONS_SHOWN]
    ]


def estimate(connection: sqlite3.Connection, project_id: str, model_id: str, messages: int) -> dict:
    """From the last measure of this model on this Mac, or from its size when there is none."""
    row = connection.execute(
        """SELECT a.cost FROM activations a JOIN pipelines p ON p.id = a.pipeline_id
           WHERE a.model = ? AND a.cost IS NOT NULL ORDER BY p.project = ? DESC, a.ended_at DESC LIMIT 1""",
        (model_id, project_id),
    ).fetchone()
    if row is not None:
        cost = json.loads(row["cost"])
        seconds = cost["start_seconds"] + cost["message_seconds"] * messages
        return {"seconds": math.ceil(seconds), "memory_gb": cost["memory_gb"], "measured": True}
    billions = float(catalogue.model(model_id).parameters.removesuffix("B"))
    return {
        "seconds": math.ceil(
            START_SECONDS + billions * (START_SECONDS_PER_BILLION + SECONDS_PER_BILLION * messages)
        ),
        "memory_gb": round(LEAST_GB + billions * GB_PER_BILLION, 1),
        "measured": False,
    }


def _cannot(paths: Paths, version: dict) -> str:
    adapter = inside._adapter(paths, version["pipeline_id"], version["loop"])
    return "" if any(adapter.glob("*.safetensors")) else inside.NO_WEIGHTS


def ask(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    pipeline_id: str,
    loop: int,
    question: str,
) -> None:
    """Puts one typed message in the queue, or the suggested ones when it is empty."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    question = question.strip()
    if len(question) > ACTIVATIONS_CHARS:
        raise Refused(f"A message has at most {ACTIVATIONS_CHARS} characters. This one has {len(question)}.")
    never = _cannot(paths, version)
    if never:
        raise Refused(never)
    row, found = _row(connection, pipeline_id, loop), _load(paths, version)
    if row is not None and row["status"] in ("waiting", "running"):
        raise Refused("This version is already in the queue")
    messages = [{"question": question, "history": []}] if question else suggested(paths, project, version)
    if not messages:
        raise Refused("This version has no message kept aside. Type one.")
    have = {entry["id"] for entry in found["messages"]} if found else set()
    messages = [entry for entry in messages if _id(entry) not in have]
    if not messages:
        raise Refused(
            "This message is already measured" if question else "These messages are already measured"
        )
    needed = estimate(connection, project.id, version["model"], len(messages))["memory_gb"]
    refusal = inside._not_now(trainer, needed)
    if refusal:
        raise Refused(refusal)
    waiting = connection.execute("SELECT COUNT(*) AS n FROM activations WHERE status = 'waiting'").fetchone()[
        "n"
    ]
    if waiting >= ACTIVATIONS_WAITING:
        raise Refused(f"{ACTIVATIONS_WAITING} measures already wait. Let them finish first.")
    connection.execute(
        """INSERT INTO activations (pipeline_id, loop, model, typed, messages, status, created_at)
           VALUES (?, ?, ?, ?, ?, 'waiting', ?)
           ON CONFLICT (pipeline_id, loop) DO UPDATE SET typed = excluded.typed, messages = excluded.messages,
           status = 'waiting', reason = '', stop_requested = 0, job = NULL, created_at = excluded.created_at,
           ended_at = NULL""",
        (pipeline_id, loop, version["model"], int(bool(question)), dumps(messages), now()),
    )


def stop(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> None:
    """A measure that waits leaves the queue at once. One that runs is ended by the worker."""
    connection.execute(
        """UPDATE activations SET status = 'stopped', reason = ?, ended_at = ?
           WHERE pipeline_id = ? AND loop = ? AND status = 'waiting'""",
        (STOPPED, now(), pipeline_id, loop),
    )
    connection.execute(
        "UPDATE activations SET stop_requested = 1 WHERE pipeline_id = ? AND loop = ? AND status = 'running'",
        (pipeline_id, loop),
    )


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    """The measure that a closed studio left running, then the oldest that waits. None may start while the
    other view holds the Mac."""
    row = connection.execute(
        """SELECT a.pipeline_id, a.loop, p.project FROM activations a JOIN pipelines p ON p.id = a.pipeline_id
           WHERE a.status = 'running' OR (a.status = 'waiting'
               AND NOT EXISTS (SELECT 1 FROM insides WHERE status = 'running'))
           ORDER BY a.status = 'waiting', a.created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["pipeline_id"], row["loop"], row["project"])


def _end(connection: sqlite3.Connection, pipeline_id: str, loop: int, status: str, reason: str) -> None:
    connection.execute(
        "UPDATE activations SET status = ?, reason = ?, ended_at = ? WHERE pipeline_id = ? AND loop = ?",
        (status, reason, now(), pipeline_id, loop),
    )


def _make_job(paths: Paths, project: Project, version: dict, messages: list[dict]) -> Job:
    model = catalogue.model(version["model"])
    return Job(
        id=f"{version['pipeline_id']}-{version['loop']}-{KIND}-{uuid.uuid4().hex[:6]}",
        kind=KIND,
        gpu=inside.MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=ACTIVATIONS_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "model": model.id,
            "revision": model.revision,
            "download_gb": model.download_gb,
            "thinking_switch": model.thinking_switch,
            "method": version["settings"]["method"],
            "adapter": str(inside._adapter(paths, version["pipeline_id"], version["loop"])),
            "system": project.training_prompt,
            "most_tokens": project.most_tokens,
            "messages": messages,
        },
    )


def _start(connection: sqlite3.Connection, trainer: Trainer, version: dict, job: Job) -> dict | None:
    """Nothing when another job still holds the Mac. The measure then keeps its place."""
    place = version["pipeline_id"], version["loop"]
    try:
        ledger.reserve_gpu(
            connection,
            account=trainer.account(job),
            job_id=job.id,
            pipeline_id=place[0],
            loop=place[1],
            step=KIND,
            worst_usd=0.0,
        )
    except Refused:
        return None
    held = {"job": {**asdict(job), "spec": {}}, "call_id": None}
    keep = "UPDATE activations SET status = 'running', job = ? WHERE pipeline_id = ? AND loop = ?"
    connection.execute(keep, (dumps(held), *place))
    held["call_id"] = trainer.submit(job)
    connection.execute(keep, (dumps(held), *place))
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs one measure to its end, or takes back the one that a closed studio left running."""
    pipeline_id, loop, _ = asked
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    row = _row(connection, pipeline_id, loop)
    messages = json.loads(row["messages"])
    if row["status"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        needed = estimate(connection, project.id, version["model"], len(messages))["memory_gb"]
        refusal = _cannot(paths, version) or inside._not_now(trainer, needed)
        if refusal:
            return _end(connection, pipeline_id, loop, "stopped", refusal)
        job = _make_job(paths, project, version, messages)
        try:
            held = _start(connection, trainer, version, job)
        except (OSError, StudioError, ConnectionLost) as error:
            gpu_job.stop(connection, trainer, job, None)
            return _end(connection, pipeline_id, loop, "stopped", f"It could not start: {error}")
        if held is None:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
    if held is None or held["call_id"] is None:
        if held is not None:
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
        return _end(connection, pipeline_id, loop, "stopped", "The studio closed while it was starting.")
    status, reason = _follow(connection, paths, trainer, version, held, messages, bool(row["typed"]))
    return _end(connection, pipeline_id, loop, status, reason)


def _follow(connection, paths: Paths, trainer: Trainer, version: dict, held: dict, messages, typed: bool):
    """Saves each message as it comes. Reads the job from its start, so nothing is lost after a restart."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    pipeline_id, loop = version["pipeline_id"], version["loop"]
    cursor, checked, model, done, elapsed = 0, time.monotonic(), None, 0, 0.0
    spent = 0.0
    while True:
        why = ""
        if _row(connection, pipeline_id, loop)["stop_requested"]:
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
        for event in update.events:
            elapsed = event["elapsed"]
            if event["type"] == "model":
                model = event
            elif event["type"] == "message":
                assert model is not None, "a job names its model before its first message"
                _keep(paths, version, model, messages[event["index"]], event, typed)
                done, spent = done + 1, spent + event["seconds"]
        if update.state not in FINAL_STATES:
            time.sleep(gpu_job.POLL_SECONDS)
            continue
        ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
        if update.state == "cancelled":
            return "stopped", update.reason or STOPPED
        if update.state == "failed":
            return "stopped", f"The job failed: {update.error}"
        if done != len(messages):
            return "stopped", inside.ENDED
        cost = {
            "start_seconds": round(max(0.0, elapsed - spent), 1),
            "message_seconds": round(spent / done, 1),
            "memory_gb": update.result["memory_gb"],
            "seconds": round(elapsed, 1),
            "messages": done,
        }
        connection.execute(
            "UPDATE activations SET cost = ? WHERE pipeline_id = ? AND loop = ?",
            (dumps(cost), pipeline_id, loop),
        )
        return "done", ""


def parts(entry: dict) -> dict[str, list[int]]:
    """The tokens of the message, the one where the answer starts, and those of the answer. The end mark
    closes the answer and is no part of it."""
    tokens = entry["tokens"]
    answer = [at for at, token in enumerate(tokens) if token["part"] == ANSWER and not token["special"]]
    start = max(at for at, token in enumerate(tokens) if token["part"] != ANSWER)
    return {
        MESSAGE: [at for at, token in enumerate(tokens) if token["part"] == MESSAGE],
        START: [start],
        ANSWER: answer,
    }


def sums(entry: dict) -> dict[str, dict[str, float]]:
    """For each part of the text, the usual difference over every block, and the one of a random change."""
    found = {}
    for name, places in parts(entry).items():
        if not places:
            continue
        found[name] = {}
        for grid in ("difference", "control"):
            values = [row[at] for row in entry[grid] for at in places]
            found[name][grid] = round(sum(values) / len(values), 5)
    return found


def peaks(entry: dict) -> bool:
    """Whether the difference is clearly larger just before the answer than on every other token shown."""
    places = parts(entry)
    drawn = range(max([*places[START], *places[ANSWER]]) + 1)
    columns = {at: sum(row[at] for row in entry["difference"]) for at in drawn}
    own = columns.pop(places[START][0])
    return own > CLEARLY * max(columns.values())


def answers_may_go(project: Project, entry: dict) -> bool:
    """Whether Claude may read both answers to a message, once the person presses Ask beside it. An answer can
    repeat what it was asked, so not for a use case made from traces, nor for a message the person typed."""
    return not project.stays_here and not entry["typed"]


def _pieces(entry: dict) -> int:
    return len(entry["loop"]["trained"]["tokens"])


def _keep(paths: Paths, version: dict, model: dict, message: dict, event: dict, typed: bool) -> None:
    folder = _folder(paths, version)
    folder.mkdir(exist_ok=True)
    found = _load(paths, version) or {
        "schema": SCHEMA,
        "train_job": version["train_job"],
        "model": version["model"],
        **{name: model[name] for name in ("kinds", "window", "conv", "width")},
        "messages": [],
    }
    one = _id(message)
    entry = {name: value for name, value in event.items() if name not in ("type", "index", "elapsed")}
    inside._save(folder / f"{one}.json", {"id": one, **entry, "sums": sums(entry), "peaks": peaks(entry)})
    others = [other for other in found["messages"] if other["id"] != one]
    written = [other["id"] for other in others if other["typed"]]
    dropped = set(written[: max(0, len(written) + 1 - ACTIVATIONS_TYPED)]) if typed else set()
    found["messages"] = [other for other in others if other["id"] not in dropped] + [
        {
            "id": one,
            "question": message["question"],
            "typed": typed,
            "seconds": event["seconds"],
            "measured_at": now(),
            "pieces": _pieces(entry),
        }
    ]
    inside._save(folder / INDEX, found)
    for old in dropped:
        (folder / f"{old}.json").unlink(missing_ok=True)


def read(connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int) -> dict:
    """What the page needs before it opens one message."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    found, row = _load(paths, version), _row(connection, pipeline_id, loop)
    blocks = found or inside.blocks_of(version["model"])
    asked = json.loads(row["messages"]) if row is not None else []
    messages = [
        entry if "pieces" in entry else {**entry, "pieces": _pieces(_entry(paths, version, entry["id"]))}
        for entry in (found["messages"] if found else [])
    ]
    have = {entry["id"] for entry in messages}
    left = [entry for entry in suggested(paths, project, version) if _id(entry) not in have]
    return {
        "version": version["version"],
        "model": catalogue.model(version["model"]).name,
        "status": row["status"] if row is not None else "none",
        "reason": row["reason"] if row is not None else "",
        "asked": [entry["question"] for entry in asked],
        "cannot": _cannot(paths, version),
        "estimates": {
            "typed": estimate(connection, project.id, version["model"], 1),
            "suggested": estimate(connection, project.id, version["model"], max(1, len(left))),
        },
        "blocks": blocks and {name: blocks[name] for name in ("kinds", "window", "conv")},
        "width": found["width"] if found else None,
        "cost": json.loads(row["cost"]) if row is not None and row["cost"] else None,
        "messages": [{**entry, "answers_may_go": answers_may_go(project, entry)} for entry in messages],
        "suggested": [entry["question"] for entry in left],
        "most_chars": ACTIVATIONS_CHARS,
        "typed_kept": ACTIVATIONS_TYPED,
    }


def message(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int, one: str
) -> dict:
    """Every value measured on one message."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    found = _load(paths, version)
    if found is None or one not in {entry["id"] for entry in found["messages"]}:
        raise StudioError("There is no such message")
    return _entry(paths, version, one)


def for_claude(paths: Paths, project: Project, version: dict, *, open_message: str) -> dict | None:
    """Averages for each measured message, and both answers to the open one when they may leave this Mac.
    Never a message."""
    found = _load(paths, version)
    if found is None or not found["messages"]:
        return None
    names = {START: "just_before_the_answer", MESSAGE: "over_the_message", ANSWER: "over_the_answer"}
    averages, both = [], None
    for number, held in enumerate(found["messages"], start=1):
        entry = _entry(paths, version, held["id"])
        shown = held["id"] == open_message
        averages.append(
            {
                "message": number,
                "the_person_is_looking_at_it": shown,
                "clearly_largest_just_before_the_answer": entry["peaks"],
                **{
                    names[part]: {
                        "difference": f"{100 * told['difference']:.0f}%",
                        "a_random_change_gives": f"{100 * told['control']:.1f}%",
                    }
                    for part, told in entry["sums"].items()
                },
            }
        )
        if shown and answers_may_go(project, held):
            both = {
                "the_original": entry["loop"]["original"]["text"],
                "the_version": entry["loop"]["trained"]["text"],
            }
    return {
        "measured": True,
        "blocks": len(found["kinds"]),
        "averages": averages,
        **({"both_answers": both} if both else {}),
        "how_to_read_it": RULES,
    }
