"""Measures what a trained model still does when only its first or last blocks keep their training.

It runs in the studio's own queue, after every run, only when the person asks. Each place of the line is saved
as soon as it is measured, so a stop keeps what is done."""

from __future__ import annotations

import json
import math
import sqlite3
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from studio import catalogue, examples, gpu_job, ledger, library, measure, memory
from studio.asked import before
from studio.config import Paths
from studio.db import dumps, now
from studio.errors import Refused, StudioError
from studio.forms.looks import Looks
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    INSIDE_LONG_MAX_SECONDS,
    INSIDE_LONG_MESSAGES,
    INSIDE_MAX_SECONDS,
    INSIDE_MESSAGES,
    INSIDE_SHOWN,
    INSIDE_WAITING,
    SHORT_TOKENS,
)
from studio.projects import Project
from studio.settings import recipe as alike
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer

SCHEMA = 1
FILE = "inside.json"
KIND = "inside"
MACHINE = "mac"
FIRST, LAST = "first", "last"
SIDES = (FIRST, LAST)
MARKED_SHOWN = 3
MEMORY_MARGIN = 1.1
LEAST_GB = 5.0
GB_PER_BILLION = 4.0
SECONDS_PER_BILLION = 48
LEAST_SECONDS = 45
USUAL_MESSAGES = 96
LONG_TEXT_TIME = 20
LONG_TEXT_MEMORY = 2.0
ENDED = "The measure ended before it was complete."
NEEDS_A_JUDGE = (
    "The answers of this use case take a reader, and this measure only counts what code can check."
)
NO_WEIGHTS = (
    "Its trained weights are not on this Mac, only the file made from them. After a full fine-tuning, the "
    "studio keeps the weights only when you ask for it before the training."
)


def _path(paths: Paths, pipeline_id: str, loop: int) -> Path:
    return paths.run_dir(pipeline_id, loop) / FILE


def _adapter(paths: Paths, pipeline_id: str, loop: int) -> Path:
    return paths.run_dir(pipeline_id, loop) / "adapter"


def _save(path: Path, found: dict) -> None:
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(dumps(found), encoding="utf-8")
    partial.replace(path)


def _load(paths: Paths, project: Project, version: dict) -> dict | None:
    """What was measured on exactly this training and with today's way to count, or nothing."""
    path = _path(paths, version["pipeline_id"], version["loop"])
    if not path.is_file():
        return None
    found = json.loads(path.read_text(encoding="utf-8"))
    same = (found["schema"], found["train_job"], found["rule"]) == (
        SCHEMA,
        version["train_job"],
        project.form.looks.rule if project.form.looks else None,
    )
    return found if same else None


def _row(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT * FROM insides WHERE pipeline_id = ? AND loop = ?", (pipeline_id, loop)
    ).fetchone()


def _version(connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int):
    everyone = library.models(connection, paths, project)
    found = next((v for v in everyone if (v["pipeline_id"], v["loop"]) == (pipeline_id, loop)), None)
    if found is None:
        raise StudioError("There is no such version")
    return found, everyone


def blocks_of(model_id: str) -> dict | None:
    """The blocks of a model, read in the original's own configuration when it is on this Mac."""
    model = catalogue.model(model_id)
    folder = measure.HUB / f"models--{model.id.replace('/', '--')}" / "snapshots" / model.revision
    path = folder / "config.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf-8"))
    kinds = config.get("layer_types") or ["full_attention"] * config["num_hidden_layers"]
    return {"kinds": kinds, "window": config.get("sliding_window"), "conv": config.get("conv_L_cache")}


def estimate(connection: sqlite3.Connection, project: Project, model_id: str, messages: int) -> dict:
    """From the last whole measure of this model on this Mac, in the same use case first because its answers
    have the same length, or from its size when there is none. Long conversations only compare with those of
    their own use case."""
    long = is_long(project)
    row = connection.execute(
        """SELECT i.cost FROM insides i JOIN pipelines p ON p.id = i.pipeline_id
           WHERE i.model = ? AND i.status = 'done' AND i.cost IS NOT NULL AND (p.project = ? OR NOT ?)
           ORDER BY p.project = ? DESC, i.ended_at DESC LIMIT 1""",
        (model_id, project.id, long, project.id),
    ).fetchone()
    if row is not None:
        cost = json.loads(row["cost"])
        share = max(1.0, messages / cost["messages"])
        return {"seconds": round(cost["seconds"] * share), "memory_gb": cost["memory_gb"], "measured": True}
    billions = float(catalogue.model(model_id).parameters.removesuffix("B"))
    seconds = max(LEAST_SECONDS, billions * SECONDS_PER_BILLION * messages / USUAL_MESSAGES)
    longer, larger = (LONG_TEXT_TIME, LONG_TEXT_MEMORY) if long else (1, 1.0)
    return {
        "seconds": round(seconds * longer),
        "memory_gb": round(LEAST_GB + billions * GB_PER_BILLION * larger, 1),
        "measured": False,
    }


def _no_memory(needed_gb: float) -> str:
    free = memory.available_gb(memory.read())
    if free >= needed_gb * MEMORY_MARGIN:
        return ""
    return (
        f"This needs about {math.ceil(needed_gb)} GB of free memory and this Mac has {free:.0f} GB. "
        "Close other apps, then try again."
    )


def _cannot(paths: Paths, project: Project, version: dict) -> str:
    """Why this version can never be measured, or nothing."""
    if project.form.looks is None:
        return NEEDS_A_JUDGE
    adapter = _adapter(paths, version["pipeline_id"], version["loop"])
    return "" if any(adapter.glob("*.safetensors")) else NO_WEIGHTS


def _not_now(trainer: Trainer, needed_gb: float) -> str:
    return "" if trainer.name == "fake" else trainer.unavailable(MACHINE) or _no_memory(needed_gb)


def is_long(project: Project) -> bool:
    return project.most_tokens > SHORT_TOKENS


def _messages(paths: Paths, project: Project, pipeline_id: str, loop: int) -> tuple[list[dict], int]:
    """Long conversations take much more time, so a few are read. They are spread over all of them, because
    the answers of one conversation follow each other."""
    everyone = examples.frozen(paths.run_dir(pipeline_id, loop), "validation")
    if not is_long(project) or len(everyone) <= INSIDE_LONG_MESSAGES:
        return everyone[:INSIDE_MESSAGES], len(everyone)
    places = [index * len(everyone) // INSIDE_LONG_MESSAGES for index in range(INSIDE_LONG_MESSAGES)]
    return [everyone[place] for place in places], len(everyone)


def shown(looks: Looks, rows: list[dict]) -> list[int]:
    """A few messages of different types, those that code can tell right or wrong first."""
    seen, marked, others = set(), [], []
    for index, row in enumerate(rows):
        if row["topic"] in seen:
            continue
        seen.add(row["topic"])
        telling = looks.mark(row["answer"], row["answer"], True) is not None
        (marked if telling else others).append(index)
    chosen = marked[:MARKED_SHOWN] + others + marked[MARKED_SHOWN:]
    rest = [index for index in range(len(rows)) if index not in set(chosen)]
    return (chosen + rest)[:INSIDE_SHOWN]


def graded(looks: Looks, rows: list[dict], answers: list[dict], chosen: list[int]) -> dict:
    """One place of the line: each score as a count with its likely range, and the few answers shown."""
    counts: dict[str, list[bool]] = {look.name: [] for group in looks.groups for look in group.looks}
    for row, answer in zip(rows, answers, strict=True):
        for name, right in looks.grade(row["answer"], answer["answer"], answer["finished"]).items():
            counts[name].append(right)
    scores = {}
    for name, found in counts.items():
        if found:
            low, high = measure.interval(sum(found), len(found))
            scores[name] = [sum(found), len(found), round(low, 4), round(high, 4)]
    return {"scores": scores, "answers": [answers[index] for index in chosen]}


def _name(side: str, blocks: int) -> str:
    return f"{FIRST if blocks == 0 else side}-{blocks}"


def _total(found: dict) -> int:
    return 2 * len(found["kinds"])


def _done(found: dict | None) -> list[list]:
    names = [] if found is None else [name.split("-") for name in found["points"]]
    return [[side, int(blocks)] for side, blocks in names]


def ask(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    pipeline_id: str,
    loop: int,
) -> None:
    """Puts a measure in the queue. Only the person asks for one."""
    version, _ = _version(connection, paths, project, pipeline_id, loop)
    never = _cannot(paths, project, version)
    if never:
        raise Refused(never)
    row, found = _row(connection, pipeline_id, loop), _load(paths, project, version)
    if row is not None and row["status"] in ("waiting", "running"):
        raise Refused("This measure is already in the queue")
    if row is not None and row["status"] == "done" and found is not None:
        raise Refused("This version is already measured")
    rows, _ = _messages(paths, project, pipeline_id, loop)
    refusal = _not_now(trainer, estimate(connection, project, version["model"], len(rows))["memory_gb"])
    if refusal:
        raise Refused(refusal)
    waiting = connection.execute("SELECT COUNT(*) AS n FROM insides WHERE status = 'waiting'").fetchone()["n"]
    if waiting >= INSIDE_WAITING:
        raise Refused(f"{INSIDE_WAITING} measures already wait. Let them finish first.")
    connection.execute(
        """INSERT INTO insides (pipeline_id, loop, model, status, created_at) VALUES (?, ?, ?, 'waiting', ?)
           ON CONFLICT (pipeline_id, loop) DO UPDATE SET status = 'waiting', reason = '', stop_requested = 0,
           job = NULL, cost = NULL, seconds_left = NULL, created_at = excluded.created_at, ended_at = NULL""",
        (pipeline_id, loop, version["model"], now()),
    )


def stop(connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int) -> None:
    """A measure that waits leaves the queue at once. One that runs is ended by the worker."""
    version, _ = _version(connection, paths, project, pipeline_id, loop)
    if _load(paths, project, version) is None:
        connection.execute(
            "DELETE FROM insides WHERE pipeline_id = ? AND loop = ? AND status = 'waiting'",
            (pipeline_id, loop),
        )
    connection.execute(
        """UPDATE insides SET status = 'stopped', reason = 'You stopped it.', ended_at = ?
           WHERE pipeline_id = ? AND loop = ? AND status = 'waiting'""",
        (now(), pipeline_id, loop),
    )
    connection.execute(
        "UPDATE insides SET stop_requested = 1 WHERE pipeline_id = ? AND loop = ? AND status = 'running'",
        (pipeline_id, loop),
    )


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    """The measure that a closed studio left running, then the oldest that waits."""
    row = connection.execute(
        """SELECT i.pipeline_id, i.loop, p.project FROM insides i JOIN pipelines p ON p.id = i.pipeline_id
           WHERE i.status IN ('running', 'waiting') ORDER BY i.status = 'waiting', i.created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["pipeline_id"], row["loop"], row["project"])


def _end(connection: sqlite3.Connection, pipeline_id: str, loop: int, status: str, reason: str) -> None:
    connection.execute(
        """UPDATE insides SET status = ?, reason = ?, seconds_left = NULL, ended_at = ?
           WHERE pipeline_id = ? AND loop = ?""",
        (status, reason, now(), pipeline_id, loop),
    )


def _make_job(paths: Paths, project: Project, version: dict, found: dict | None) -> Job:
    model = catalogue.model(version["model"])
    rows, _ = _messages(paths, project, version["pipeline_id"], version["loop"])
    return Job(
        id=f"{version['pipeline_id']}-{version['loop']}-{KIND}-{uuid.uuid4().hex[:6]}",
        kind=KIND,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=INSIDE_LONG_MAX_SECONDS if is_long(project) else INSIDE_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "model": model.id,
            "revision": model.revision,
            "download_gb": model.download_gb,
            "thinking_switch": model.thinking_switch,
            "method": version["settings"]["method"],
            "adapter": str(_adapter(paths, version["pipeline_id"], version["loop"])),
            "system": project.training_prompt,
            "form": project.form.name,
            "most_tokens": project.most_tokens,
            "rows": [{"question": row["question"], "answer": row["answer"], **before(row)} for row in rows],
            "shown": shown(project.form.looks, rows),
            "done": _done(found),
        },
    )


def _start(connection, trainer: Trainer, job: Job) -> dict | None:
    """Nothing when another job still holds the Mac. The measure then keeps its place."""
    pipeline_id, loop = job.id.rsplit("-", 3)[0], int(job.id.rsplit("-", 3)[1])
    try:
        ledger.reserve_gpu(
            connection,
            account=trainer.account(job),
            job_id=job.id,
            pipeline_id=pipeline_id,
            loop=loop,
            step=KIND,
            worst_usd=0.0,
        )
    except Refused:
        return None
    held = {"job": {**asdict(job), "spec": {}}, "call_id": None}
    keep = "UPDATE insides SET status = 'running', job = ? WHERE pipeline_id = ? AND loop = ?"
    connection.execute(keep, (dumps(held), pipeline_id, loop))
    held["call_id"] = trainer.submit(job)
    connection.execute(keep, (dumps(held), pipeline_id, loop))
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs one measure to its end, or takes back the one that a closed studio left running."""
    pipeline_id, loop, _ = asked
    version, _ = _version(connection, paths, project, pipeline_id, loop)
    row, held = _row(connection, pipeline_id, loop), None
    if row["status"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        rows, _ = _messages(paths, project, pipeline_id, loop)
        refusal = _cannot(paths, project, version) or _not_now(
            trainer, estimate(connection, project, version["model"], len(rows))["memory_gb"]
        )
        if refusal:
            return _end(connection, pipeline_id, loop, "stopped", refusal)
        job = _make_job(paths, project, version, _load(paths, project, version))
        try:
            held = _start(connection, trainer, job)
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
    status, reason = _follow(connection, paths, trainer, project, version, held)
    return _end(connection, pipeline_id, loop, status, reason)


def _follow(connection, paths: Paths, trainer: Trainer, project: Project, version: dict, held: dict):
    """Saves each point as it comes. Reads the job from its start, so nothing is lost after a restart."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    pipeline_id, loop = version["pipeline_id"], version["loop"]
    follow = _Follow(connection, paths, project, version)
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        if _row(connection, pipeline_id, loop)["stop_requested"]:
            why = "You stopped it."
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
            follow.read(event)
        if update.state in FINAL_STATES:
            ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
            return follow.finish(update)
        time.sleep(gpu_job.POLL_SECONDS)


class _Follow:
    def __init__(self, connection, paths: Paths, project: Project, version: dict) -> None:
        self.connection, self.project, self.version = connection, project, version
        self.path = _path(paths, version["pipeline_id"], version["loop"])
        self.rows, self.everyone = _messages(paths, project, version["pipeline_id"], version["loop"])
        self.looks = project.form.looks
        self.chosen = shown(self.looks, self.rows)
        self.found = _load(paths, project, version)
        self.began, self.measured = 0.0, 0

    def read(self, event: dict) -> None:
        if event["type"] == "model":
            self.began = event["elapsed"]
            if self.found is None:
                self.found = self._new(event)
        elif event["type"] == "point":
            self._point(event)

    def _new(self, event: dict) -> dict:
        return {
            "schema": SCHEMA,
            "rule": self.looks.rule,
            "train_job": self.version["train_job"],
            "model": self.version["model"],
            **{name: event[name] for name in ("kinds", "window", "conv")},
            "messages": len(self.rows),
            "of_messages": self.everyone,
            "shown": [
                {
                    "question": self.rows[index]["question"],
                    **before(self.rows[index]),
                    "reference": self.rows[index]["answer"],
                    "pieces": None,
                    "prompt_tokens": None,
                }
                for index in self.chosen
            ],
            "points": {},
            "seconds": 0.0,
            "memory_gb": 0.0,
            "measured_at": now(),
        }

    def _point(self, event: dict) -> None:
        name = _name(event["side"], event["blocks"])
        self.found["points"][name] = graded(self.looks, self.rows, event["answers"], self.chosen)
        for field in ("pieces", "prompt_tokens"):
            for message, value in zip(self.found["shown"], event.get(field, []), strict=False):
                message[field] = value
        _save(self.path, self.found)
        self.measured += 1
        left = _total(self.found) - len(self.found["points"])
        pace = (event["elapsed"] - self.began) / self.measured
        self.connection.execute(
            "UPDATE insides SET seconds_left = ? WHERE pipeline_id = ? AND loop = ?",
            (round(pace * left, 1), self.version["pipeline_id"], self.version["loop"]),
        )

    def finish(self, update) -> tuple[str, str]:
        if update.state == "cancelled":
            return "stopped", update.reason or "You stopped it."
        if update.state == "failed":
            return "stopped", f"The job failed: {update.error}"
        if self.found is None or len(self.found["points"]) != _total(self.found):
            return "stopped", ENDED
        self.found["seconds"] = round(self.found["seconds"] + update.result["job_seconds"], 1)
        self.found["memory_gb"] = max(self.found["memory_gb"], update.result["memory_gb"])
        _save(self.path, self.found)
        if update.result["points"] == _total(self.found):
            cost = {name: self.found[name] for name in ("seconds", "memory_gb", "messages")}
            self.connection.execute(
                "UPDATE insides SET cost = ? WHERE pipeline_id = ? AND loop = ?",
                (dumps(cost), self.version["pipeline_id"], self.version["loop"]),
            )
        return "done", ""


def _line(found: dict, side: str) -> list[tuple[int, dict]]:
    """The measured places of one side, in order. Both sides share the original and the whole version."""
    total, places = len(found["kinds"]), []
    for name, point in found["points"].items():
        own, blocks = name.split("-")
        if own == side or int(blocks) in (0, total):
            places.append((int(blocks), point))
    return sorted(places, key=lambda place: place[0])


def moved(before: dict, after: dict) -> dict[str, int]:
    """1 for each score that rose, -1 for one that fell, 0 for a gap whose 95% range holds zero.

    Newcombe's range, from the two Wilson ranges. The messages are the same on both sides, and only totals
    are kept, so it is wider than a comparison message by message."""
    found = {}
    for name, (right, asked, low, high) in before.items():
        now_right, now_asked, now_low, now_high = after[name]
        share, now_share = right / asked, now_right / now_asked
        gain = now_share - share
        least = gain - math.hypot(now_share - now_low, high - share)
        most = gain + math.hypot(now_high - now_share, share - low)
        found[name] = 1 if least > 0 else -1 if most < 0 else 0
    return found


def _twins(paths: Paths, project: Project, version: dict, everyone: list[dict]) -> list[dict]:
    """Versions trained in the same way on the same examples, with another seed, and measured in full."""

    def recipe(entry: dict) -> tuple:
        return entry["model"], entry["data"]["version"], alike(entry["settings"])

    found = []
    for other in everyone:
        same = recipe(other) == recipe(version) and other["settings"]["seed"] != version["settings"]["seed"]
        theirs = _load(paths, project, other) if same else None
        if theirs is not None and len(theirs["points"]) == _total(theirs):
            lines = {
                side: [{"blocks": n, "scores": point["scores"]} for n, point in _line(theirs, side)]
                for side in SIDES
            }
            found.append({"version": other["version"], **lines})
    return found


def _described(looks: Looks) -> dict:
    return {
        "groups": [asdict(group) for group in looks.groups],
        **{
            name: getattr(looks, name)
            for name in ("known", "agreed", "things", "no_sign", "written", "generous")
        },
    }


def read(
    connection: sqlite3.Connection,
    paths: Paths,
    project: Project,
    pipeline_id: str,
    loop: int,
) -> dict:
    """Everything the page draws. Nothing here is guessed between two measured places."""
    version, everyone = _version(connection, paths, project, pipeline_id, loop)
    found, row, looks = (
        _load(paths, project, version),
        _row(connection, pipeline_id, loop),
        project.form.looks,
    )
    rows, of_messages = _messages(paths, project, pipeline_id, loop)
    status = row["status"] if row is not None else None
    if status == "done" and found is None:
        status = None
    blocks = blocks_of(version["model"]) if found is None else found
    answer = {
        "version": version["version"],
        "model": catalogue.model(version["model"]).name,
        "status": status or "none",
        "reason": row["reason"] if status else "",
        "seconds_left": row["seconds_left"] if status else None,
        "cannot": "" if found else _cannot(paths, project, version),
        "estimate": estimate(connection, project, version["model"], len(rows)),
        "blocks": blocks and {name: blocks[name] for name in ("kinds", "window", "conv")},
        "looks": looks and _described(looks),
        "messages": len(rows),
        "of_messages": of_messages,
        "points_done": 0,
        "points_total": 2 * len(blocks["kinds"]) if blocks else None,
        "shown": [],
        "lines": None,
        "moved": None,
        "twins": [],
        "study": None,
    }
    if found is None:
        return answer
    marks = [
        lambda one, wanted=message["reference"]: looks.mark(wanted, one["answer"], one["finished"])
        for message in found["shown"]
    ]

    def place(blocks: int, point: dict) -> dict:
        said = []
        for one, mark_of in zip(point["answers"], marks, strict=True):
            mark = mark_of(one)
            said.append({"text": one["answer"], "mark": mark and asdict(mark)})
        return {"blocks": blocks, "scores": point["scores"], "answers": said}

    both_ends = all(_name(FIRST, size) in found["points"] for size in (0, len(found["kinds"])))
    return answer | {
        "messages": found["messages"],
        "of_messages": found["of_messages"],
        "points_done": len(found["points"]),
        "shown": found["shown"],
        "lines": {side: [place(n, point) for n, point in _line(found, side)] for side in SIDES}
        if both_ends
        else None,
        "moved": moved(
            found["points"][_name(FIRST, 0)]["scores"],
            found["points"][_name(FIRST, len(found["kinds"]))]["scores"],
        )
        if both_ends
        else None,
        "twins": _twins(paths, project, version, everyone),
        "study": found.get("study"),
    }
