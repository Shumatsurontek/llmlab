"""Measures a version and its original on the public benchmarks a person chose.

It runs in a new version's own run, or later in the studio's queue. It is free, on this Mac, and each finished
benchmark is kept even when the rest is stopped."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from studio import catalogue, examples, gpu_job, inside, ledger, library, llama, measure
from studio.benchmarks import offered
from studio.benchmarks.offered import BENCHMARKS, Benchmark
from studio.benchmarks.results import (
    GENERAL_DIFFER,
    ORIGINAL,
    estimate,
    form_explains,
    in_one_line,
    keys,
    name_of,
    result,
    smallest_gap,
)
from studio.config import Paths
from studio.db import dumps, now
from studio.errors import Refused, StudioError
from studio.limits import BATTERY_CHECK_SECONDS, BENCHMARK_MAX_SECONDS, BENCHMARKS_WAITING
from studio.measure import TRAINED
from studio.projects import Project
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer

KIND = "benchmark"
MACHINE = "mac"
MEMORY_FOR_ANSWERS_GB = 1.5
NEAR_GUESSING = 0.08
LOSS, EXPECTED = "Real loss", "Expected loss"
INSTEAD = {"emoji": "in emoji", "tool_call": "with tool calls"}
STOPPED = "You stopped it."
ENDED = "The job ended before it measured everything."
NO_FILE = "Its model file is no longer on this Mac."
NO_ORIGINAL = "The original's model file isn't on this Mac. It comes back with the next run on this model."
ALL_DONE = "This version already has these benchmarks"


def _row(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT * FROM benchmark_jobs WHERE pipeline_id = ? AND loop = ?", (pipeline_id, loop)
    ).fetchone()


def _left(
    connection: sqlite3.Connection, paths: Paths, version: dict, wanted: tuple[Benchmark, ...]
) -> dict[str, dict[str, str]]:
    """For each model, the benchmarks that nobody measured yet. An original is measured once for all."""
    left: dict[str, dict[str, str]] = {TRAINED: {}, ORIGINAL: {}}
    for benchmark in wanted:
        for subject, key in keys(paths, version, benchmark).items():
            if measure.find(connection, key) is None:
                left[subject][benchmark.id] = key
    return {subject: held for subject, held in left.items() if held}


def _gguf(connection: sqlite3.Connection, version: dict) -> Path:
    exported = library.outputs(connection, version["pipeline_id"], version["loop"]).get("export", {})
    return Path(exported.get("path") or "missing")


def _original_gguf(paths: Paths, model: str) -> Path:
    return paths.base_gguf(model, catalogue.model(model).revision)


def _cannot(connection, paths: Paths, trainer: Trainer, version: dict, *, original: bool) -> str:
    """Why a version can't be measured, or nothing. A simulated original has no file."""
    if not _gguf(connection, version).is_file():
        return NO_FILE
    if original and trainer.name != "fake" and not _original_gguf(paths, version["model"]).is_file():
        return NO_ORIGINAL
    return ""


def _wait(connection: sqlite3.Connection, version: dict, wanted: tuple[Benchmark, ...]) -> None:
    connection.execute(
        """INSERT INTO benchmark_jobs (pipeline_id, loop, model, wanted, status, created_at)
           VALUES (?, ?, ?, ?, 'waiting', ?)
           ON CONFLICT (pipeline_id, loop) DO UPDATE SET wanted = excluded.wanted, status = 'waiting',
           reason = '', phase = '', done = 0, total = 0, stop_requested = 0, job = NULL,
           created_at = excluded.created_at,
           ended_at = NULL""",
        (
            version["pipeline_id"],
            version["loop"],
            version["model"],
            dumps([benchmark.id for benchmark in wanted]),
            now(),
        ),
    )


def ask(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    pipeline_id: str,
    loop: int,
    names: list[str],
) -> None:
    """Puts the chosen benchmarks in the queue, after every run. Only the person asks for them."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    wanted = offered.chosen(names)
    if not wanted:
        raise Refused("Choose at least one benchmark")
    row = _row(connection, pipeline_id, loop)
    if row is not None and row["status"] in ("waiting", "running"):
        raise Refused("This version is already in the queue")
    left = _left(connection, paths, version, wanted)
    if not left:
        raise Refused(ALL_DONE)
    refusal = _cannot(connection, paths, trainer, version, original=ORIGINAL in left)
    refusal = refusal or inside._not_now(trainer, _memory_gb(connection, version))
    if refusal:
        raise Refused(refusal)
    waiting = connection.execute(
        "SELECT COUNT(*) AS n FROM benchmark_jobs WHERE status = 'waiting'"
    ).fetchone()["n"]
    if waiting >= BENCHMARKS_WAITING:
        raise Refused(f"{BENCHMARKS_WAITING} versions already wait. Let them finish first.")
    _wait(connection, version, wanted)


def _memory_gb(connection: sqlite3.Connection, version: dict) -> float:
    return _gguf(connection, version).stat().st_size / 1e9 + MEMORY_FOR_ANSWERS_GB


def stop(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> None:
    """One that waits leaves the queue at once. One that runs is ended by the worker."""
    connection.execute(
        """UPDATE benchmark_jobs SET status = 'stopped', reason = ?, ended_at = ?
           WHERE pipeline_id = ? AND loop = ? AND status = 'waiting'""",
        (STOPPED, now(), pipeline_id, loop),
    )
    connection.execute(
        """UPDATE benchmark_jobs SET stop_requested = 1
           WHERE pipeline_id = ? AND loop = ? AND status = 'running'""",
        (pipeline_id, loop),
    )


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    """The one that a closed studio left running, then the oldest that waits. None may start while another
    measure holds the Mac."""
    row = connection.execute(
        """SELECT b.pipeline_id, b.loop, p.project FROM benchmark_jobs b
           JOIN pipelines p ON p.id = b.pipeline_id
           WHERE b.status = 'running' OR (b.status = 'waiting'
               AND NOT EXISTS (SELECT 1 FROM ledger WHERE account IN ('mac', 'fake') AND state != 'settled'))
           ORDER BY b.status = 'waiting', b.created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["pipeline_id"], row["loop"], row["project"])


def _end(connection: sqlite3.Connection, version: dict, status: str, reason: str) -> None:
    connection.execute(
        """UPDATE benchmark_jobs SET status = ?, reason = ?, phase = '', ended_at = ?
           WHERE pipeline_id = ? AND loop = ?""",
        (status, reason, now(), version["pipeline_id"], version["loop"]),
    )


def _right(benchmark: Benchmark, row: dict) -> str:
    """An answer that the simulation can give. No model ever gets it."""
    return "Simulated answer without rules" if benchmark.kind == "rules" else row["right"]


def _make_job(connection, paths: Paths, trainer: Trainer, version: dict, left: dict) -> Job:
    simulated = trainer.name == "fake"
    places = {TRAINED: _gguf(connection, version), ORIGINAL: _original_gguf(paths, version["model"])}
    labels = {TRAINED: f"version {version['version']}", ORIGINAL: "the original"}
    tasks = []
    for benchmark in offered.chosen({name for held in left.values() for name in held}):
        put = offered.task(paths.projects, benchmark)
        rows = offered.rows(paths.projects, benchmark)
        tasks.append({**put, **({"right": [_right(benchmark, row) for row in rows]} if simulated else {})})
    return Job(
        id=f"{version['pipeline_id']}-{version['loop']}-{KIND}-{uuid.uuid4().hex[:6]}",
        kind=KIND,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=BENCHMARK_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "server": "" if simulated else llama.binary(),
            "parts": str(paths.parts),
            "tasks": tasks,
            "subjects": [
                {"name": subject, "label": labels[subject], "gguf": str(places[subject]), "keys": held}
                for subject, held in left.items()
            ],
        },
    )


def _start(connection: sqlite3.Connection, trainer: Trainer, version: dict, job: Job) -> dict | None:
    """Nothing when another job still holds the Mac. This one then keeps its place."""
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
    keep = "UPDATE benchmark_jobs SET status = 'running', job = ? WHERE pipeline_id = ? AND loop = ?"
    connection.execute(keep, (dumps(held), *place))
    held["call_id"] = trainer.submit(job)
    connection.execute(keep, (dumps(held), *place))
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    pipeline_id, loop, _ = asked
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    _work(connection, paths, trainer, project, version, lambda: False, lambda _: None)


def in_a_run(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    pipeline_id: str,
    loop: int,
    names: list[str],
    *,
    should_stop: Callable[[], bool],
    say: Callable[[str], None],
) -> str:
    """The benchmarks a run asked for, right after its scores. One that fails never costs the run its scores:
    it says why on the Benchmark page, where it can start again."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    wanted = offered.chosen(names)
    if not _left(connection, paths, version, wanted):
        return ""
    row = _row(connection, pipeline_id, loop)
    if row is None or row["status"] != "running":
        _wait(connection, version, wanted)
    _work(connection, paths, trainer, project, version, should_stop, say)
    row = _row(connection, pipeline_id, loop)
    return row["reason"] if row["status"] == "stopped" else ""


def _work(connection, paths, trainer, project, version: dict, should_stop, say) -> None:
    """Runs the chosen benchmarks to their end, or takes back those that a closed studio left running."""
    row = _row(connection, version["pipeline_id"], version["loop"])
    if row["status"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        left = _left(connection, paths, version, offered.chosen(json.loads(row["wanted"])))
        if not left:
            return _end(connection, version, "done", "")
        refusal = _cannot(connection, paths, trainer, version, original=ORIGINAL in left)
        refusal = refusal or inside._not_now(trainer, _memory_gb(connection, version))
        if refusal:
            return _end(connection, version, "stopped", refusal)
        try:
            job = _make_job(connection, paths, trainer, version, left)
        except (OSError, StudioError) as error:
            return _end(connection, version, "stopped", str(error))
        try:
            held = _start(connection, trainer, version, job)
        except (OSError, StudioError, ConnectionLost) as error:
            gpu_job.stop(connection, trainer, job, None)
            return _end(connection, version, "stopped", f"It could not start: {error}")
        if held is None:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
    if held is None or held["call_id"] is None:
        if held is not None:
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
        return _end(connection, version, "stopped", "The studio closed while it was starting.")
    status, reason = _follow(connection, paths, trainer, project, version, held, should_stop, say)
    return _end(connection, version, status, reason)


def _follow(connection, paths, trainer, project, version: dict, held: dict, should_stop, say):
    """Saves each benchmark as it comes. Reads the job from its start, so nothing is lost after a restart."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    place = version["pipeline_id"], version["loop"]
    wanted = offered.chosen(json.loads(_row(connection, *place)["wanted"]))
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        if _row(connection, *place)["stop_requested"] or should_stop():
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
            if event["type"] == "phase":
                say(event["name"])
                connection.execute(
                    """UPDATE benchmark_jobs SET phase = ?, done = 0, total = 0
                       WHERE pipeline_id = ? AND loop = ?""",
                    (event["name"], *place),
                )
            elif event["type"] == "progress":
                connection.execute(
                    "UPDATE benchmark_jobs SET done = ?, total = ? WHERE pipeline_id = ? AND loop = ?",
                    (event["done"], event["total"], *place),
                )
            elif event["type"] == "measured":
                _keep(connection, paths, project, version, event)
        if update.state not in FINAL_STATES:
            time.sleep(gpu_job.POLL_SECONDS)
            continue
        ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
        if update.state == "cancelled":
            return "stopped", update.reason or STOPPED
        if update.state == "failed":
            return "stopped", f"The job failed: {update.error}"
        return ("stopped", ENDED) if _left(connection, paths, version, wanted) else ("done", "")


def _keep(connection, paths: Paths, project: Project, version: dict, event: dict) -> None:
    benchmark, subject = offered.one(event["benchmark"]), event["subject"]
    rows = offered.rows(paths.projects, benchmark)
    graded = offered.grade(benchmark, rows, event["answers"])
    trained = subject == TRAINED
    seen = []
    if trained:
        folder = paths.run_dir(version["pipeline_id"], version["loop"])
        seen = offered.studied(rows, examples.frozen(folder, "train"))
    measure.save(
        connection,
        keys(paths, version, benchmark)[subject],
        project=project.id,
        model=version["model"],
        name=subject,
        test=name_of(benchmark),
        pipeline_id=version["pipeline_id"] if trained else None,
        loop=version["loop"] if trained else None,
        judge=measure.COMPARED,
        metrics={"share": sum(answer["share"] for answer in graded) / len(graded), "studied": seen},
        answers=graded,
        seconds=event["seconds"],
        rule=offered.GRADING,
        at=now(),
    )


def _meaning(gap: dict, *, score: float, guessing: float) -> dict:
    """What a change means, in words."""
    if not gap["certain"]:
        return {"tone": "quiet", "word": "Could be chance", "more": ""}
    if gap["gain"] > 0:
        return {"tone": "good", "word": "Real gain", "more": ""}
    near = guessing and score < guessing + NEAR_GUESSING
    return {"tone": "bad", "word": LOSS, "more": "Close to guessing" if near else ""}


def _written(told: dict, meaning: dict, *, instead: str) -> dict:
    """A fall on a check that needs a written answer. It is expected only when the saved answers show that
    the version no longer writes: having learnt another form isn't proof that it used it here."""
    if meaning["tone"] != "bad" or not instead:
        return meaning
    counted = f"{told['in_form']} of {told['questions']} answers {instead}"
    if form_explains(told):
        return {"tone": "quiet", "word": EXPECTED, "more": counted}
    return {**meaning, "more": counted if told["in_form"] else "It still answers in words"}


def answers_instead(project: Project) -> str:
    """How versions of this use case answer, when it isn't in ordinary words."""
    labels = project.form.name == "text" and bool(project.grammar)
    return "with a label" if labels else INSTEAD.get(project.form.name, "")


def _on_tests(project: Project, told: dict, line: dict) -> list[dict]:
    """The tests of the use case, against the best prompt of the same model."""
    prompts = {
        other["kind"]: other
        for other in told["lines"]
        if other["model"] == line["model"] and other["kind"] in measure.BASELINES
    }
    found = []
    for test in sorted(told["tests"], key=lambda test: test["id"] != told["main_test"]):
        verdict, after = line["verdicts"].get(test["id"]), line["tests"].get(test["id"])
        if verdict is None or after is None:
            continue
        before, gap = prompts[verdict["best"]]["tests"][test["id"]], verdict["versus"]
        sides = [
            {"score": side["metrics"][told["main_metric"]], "low": side["low"], "high": side["high"]}
            for side in (before, after)
        ]
        found.append(
            {
                "id": test["id"],
                "name": test["name"],
                "general": False,
                "decides": test["id"] == told["main_test"],
                "questions": test["questions"],
                "studied": 0,
                "against": "best prompt",
                "guessing": 0.0,
                "before": sides[0],
                "after": sides[1],
                "gap": {name: gap[name] for name in ("gain", "low", "high", "certain")},
                "meaning": _meaning(gap, score=sides[1]["score"], guessing=0.0),
                "caution": test["caution"],
                "key": after["key"],
            }
        )
    return found


def _on_general(told: dict, line: dict) -> list[dict]:
    """The general questions that every version gets."""
    original = next(
        (one for one in told["lines"] if one["kind"] == ORIGINAL and one["model"] == line["model"]), None
    )
    gap = line["general_gap"]
    if gap is None or original is None:
        return []
    general = told["general"]
    before, after = (
        {"score": one["general"], "low": one["general_range"][0], "high": one["general_range"][1]}
        for one in (original, line)
    )
    return [
        {
            "id": measure.GENERAL_TEST,
            "name": general["name"],
            "general": True,
            "decides": False,
            "questions": general["questions"],
            "studied": 0,
            "against": "original",
            "guessing": general["guessing"],
            "before": before,
            "after": after,
            "gap": gap,
            "meaning": _meaning(gap, score=after["score"], guessing=general["guessing"]),
            "caution": "",
            "key": "",
        }
    ]


def _on_benchmarks(connection, paths: Paths, project: Project, version: dict) -> list[dict]:
    found = []
    for benchmark in BENCHMARKS:
        told = result(connection, paths, project, version, benchmark)
        if told is None:
            continue
        meaning = _meaning(told["versus"], score=told["after"]["score"], guessing=benchmark.guessing)
        instead = answers_instead(project) if benchmark.words else ""
        found.append(
            {
                "id": benchmark.id,
                "name": benchmark.name,
                "general": True,
                "decides": False,
                "questions": told["questions"],
                "studied": told["studied"],
                "against": "original",
                "guessing": benchmark.guessing,
                "before": told["before"],
                "after": told["after"],
                "gap": {name: told["versus"][name] for name in ("gain", "low", "high", "certain")},
                "meaning": _written(told, meaning, instead=instead),
                "caution": "",
                "key": "",
                "copied_from": told["measured_at"] if told["on_a_copy"] else "",
            }
        )
    return found


def _copied(rows: list[dict]) -> str:
    """Where results come from when this studio didn't measure them itself."""
    found = [row for row in rows if row.get("copied_from")]
    if not found:
        return ""
    at = datetime.fromisoformat(max(row["copied_from"] for row in found)).astimezone()
    listed = in_one_line([row["name"] for row in found])
    return (
        f"{listed[:1].upper()}{listed[1:]}: measured on {at.day} {at:%B %Y} on a copy of this studio, "
        "with the same model files and the same questions."
    )


def _headline(version: dict, rows: list[dict], told: dict | None) -> tuple[str, str]:
    """One sentence with the result, then its figures. A real loss is always in the sentence."""
    main = next((row for row in rows if row["decides"]), None)
    lost = [row for row in rows if told is not None and row["id"] in told["ids"]]
    ahead = main is not None and main["meaning"]["tone"] == "good"
    said = f"Version {version['version']} "
    if main is None:
        said += told["said"] if told else "is measured"
    else:
        said += (
            "beats the best prompt"
            if ahead
            else "is behind the best prompt"
            if main["gap"]["certain"]
            else "doesn't clearly beat the best prompt"
        )
        said += f", {'but' if ahead else 'and'} {told['said']}" if told else ""
    figures = []
    if main is not None:
        scores = [measure.whole(main[side]["score"]) for side in ("after", "before")]
        figures.append(f"{main['name']}: {scores[0]}% against {scores[1]}%.")
    for general in lost or [row for row in rows if row["general"]][:1]:
        scores = [measure.whole(general[side]["score"]) for side in ("after", "before")]
        chance = "" if general["gap"]["certain"] else ", a gap that could be chance"
        figures.append(f"{general['name']}: {scores[0]}%, and the original had {scores[1]}%{chance}.")
    if lost and catalogue.method(version["settings"]["method"]).whole_model:
        figures.append("It used full fine-tuning, which changes every weight.")
    return said, " ".join(figures)


def table(connection, paths: Paths, trainer: Trainer, project: Project, pipeline_id: str, loop: int) -> dict:
    """Every benchmark of one version, what it is compared with, and those it could still take."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    told = library.benchmark(connection, paths, project)
    line = next(line for line in told["lines"] if line["train_job"] == version["train_job"])
    rows = [
        *_on_tests(project, told, line),
        *_on_general(told, line),
        *_on_benchmarks(connection, paths, project, version),
    ]
    title, said = _headline(version, rows, line["lost"])
    row = _row(connection, pipeline_id, loop)
    taken = {entry["id"] for entry in rows}
    left = [entry for entry in offers(connection, paths, version["model"]) if entry["id"] not in taken]
    needs = _left(connection, paths, version, BENCHMARKS)
    return {
        "version": version["version"],
        "title": title,
        "line": said,
        "rows": rows,
        "general_checks": sum(entry["general"] for entry in rows),
        "copied": _copied(rows),
        "note": offered.SAME_FOR_ALL,
        "instead": answers_instead(project),
        "left": left,
        "cannot": _cannot(connection, paths, trainer, version, original=ORIGINAL in needs),
        "job": None
        if row is None
        else {
            **{name: row[name] for name in ("status", "reason", "phase", "done", "total")},
            "asked": json.loads(row["wanted"]),
        },
    }


def offers(connection: sqlite3.Connection, paths: Paths, model: str) -> list[dict]:
    """What a person can add to a version of this model, with its time on this Mac."""
    times = estimate(connection, paths, model)
    return [
        {
            **entry,
            "smallest_gap": smallest_gap(entry["questions"], differing=GENERAL_DIFFER),
            **times[entry["id"]],
        }
        for entry in listed(paths)
    ]


def listed(paths: Paths) -> list[dict]:
    """The benchmarks as the pages show them, with who made them and their licence."""
    names = (
        *("id", "name", "source", "measures", "scored", "guessing", "words"),
        *("link", "licence", "licence_link"),
    )
    return [
        {
            **{name: getattr(benchmark, name) for name in names},
            "questions": len(offered.rows(paths.projects, benchmark)),
        }
        for benchmark in BENCHMARKS
    ]


def answers(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int, name: str
) -> dict:
    """Both answers to every question, for a person to read."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    benchmark = offered.one(name)
    found = {
        subject: measure.find(connection, key) for subject, key in keys(paths, version, benchmark).items()
    }
    if None in found.values():
        raise StudioError("This version is not measured on this benchmark")
    skipped = set(found[TRAINED]["metrics"]["studied"])
    return {
        "version": version["version"],
        "name": benchmark.name,
        "rows": [
            {
                "question": row["question"],
                "options": row.get("options", []),
                "right": row.get("right", ""),
                "studied": at in skipped,
                "before": before,
                "after": after,
            }
            for at, (row, before, after) in enumerate(
                zip(
                    offered.rows(paths.projects, benchmark),
                    found[ORIGINAL]["answers"],
                    found[TRAINED]["answers"],
                    strict=True,
                )
            )
        ],
    }
