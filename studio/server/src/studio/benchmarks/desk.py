"""Measures a version and its original on the public benchmarks a person chose.

It runs in a new version's own run, or later in the studio's queue. It is free, on this Mac, and each finished
benchmark is kept even when the rest is stopped."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from studio import catalogue, examples, inside, library, llama, local_job, measure, other_prompts
from studio.benchmarks import offered
from studio.benchmarks.offered import BENCHMARKS, EVERY, GENERAL, Benchmark
from studio.benchmarks.results import (
    ORIGINAL,
    before_a_run,
    estimate,
    form_explains,
    in_one_line,
    keys,
    name_of,
    pair,
    result,
    run_seconds,
)
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now
from studio.errors import Refused, StudioError
from studio.games import opening
from studio.limits import BENCHMARK_MAX_SECONDS, BENCHMARKS_WAITING
from studio.measure import TRAINED
from studio.projects import Project
from studio.trainer import Job, Trainer

KIND = "benchmark"
GAP = ("gain", "low", "high", "detectable", "certain")
MACHINE = "mac"
MEMORY_FOR_ANSWERS_GB = 1.5
NEAR_GUESSING = 0.08
LOSS, EXPECTED = "Real loss", "Expected loss"
INSTEAD = {"emoji": "in emoji", "tool_call": "with tool calls", "sql": "in SQL"}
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
               AND NOT EXISTS (SELECT 1 FROM ledger WHERE account IN ('mac', 'fake') AND state != 'settled'
                               AND step != ?))
           ORDER BY b.status = 'waiting', b.created_at LIMIT 1""",
        (other_prompts.STEP,),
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
    if benchmark.kind == "game":
        return "\n".join(call for _, call in opening.perfect(row["book"], row["task"]))
    return "Simulated answer without rules" if benchmark.kind == "rules" else row["right"]


def rights(benchmark: Benchmark, rows: tuple[dict, ...]) -> list[str]:
    """What the simulation answers each time a question is asked."""
    if benchmark.kind == "choice":
        return [letter for row in rows for letter in offered.right_letters(benchmark, row)]
    return [_right(benchmark, row) for row in rows]


def _make_job(connection, paths: Paths, trainer: Trainer, version: dict, left: dict) -> Job:
    simulated = trainer.name == "fake"
    places = {TRAINED: _gguf(connection, version), ORIGINAL: _original_gguf(paths, version["model"])}
    labels = {TRAINED: f"version {version['version']}", ORIGINAL: "the original"}
    tasks = []
    for benchmark in offered.chosen({name for held in left.values() for name in held}):
        put = offered.task(paths.projects, benchmark)
        rows = offered.rows(paths.projects, benchmark)
        tasks.append({**put, **({"right": rights(benchmark, rows)} if simulated else {})})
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
    place = version["pipeline_id"], version["loop"]
    row = _row(connection, *place)
    wanted = offered.chosen(json.loads(row["wanted"]))
    try:
        if row["status"] == "running":
            held = local_job.take_back(connection, trainer, row["job"])
        else:
            left = _left(connection, paths, version, wanted)
            if not left:
                return _end(connection, version, "done", "")
            refusal = _cannot(connection, paths, trainer, version, original=ORIGINAL in left)
            if refusal := refusal or inside._not_now(trainer, _memory_gb(connection, version)):
                raise local_job.Ended(refusal)
            try:
                job = _make_job(connection, paths, trainer, version, left)
            except (OSError, StudioError) as error:
                raise local_job.Ended(str(error)) from error
            held = local_job.start(
                connection,
                trainer,
                job,
                owner=place[0],
                loop=place[1],
                step=KIND,
                keep=lambda held: connection.execute(
                    """UPDATE benchmark_jobs SET status = 'running', job = ?
                       WHERE pipeline_id = ? AND loop = ?""",
                    (dumps(held), *place),
                ),
            )
        if held is None:
            return None
        local_job.follow(
            connection,
            trainer,
            held,
            stopped=lambda: _row(connection, *place)["stop_requested"] or should_stop(),
            read=lambda events: _read(connection, paths, project, version, events, say),
        )
        if _left(connection, paths, version, wanted):
            raise local_job.Ended(ENDED)
    except local_job.Ended as error:
        return _end(connection, version, "stopped", str(error))
    return _end(connection, version, "done", "")


def _read(connection, paths, project, version: dict, events: list[dict], say) -> None:
    """Saves each benchmark as it comes."""
    place = version["pipeline_id"], version["loop"]
    for event in events:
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


def _keep(connection, paths: Paths, project: Project, version: dict, event: dict) -> None:
    benchmark, subject = offered.one(event["benchmark"]), event["subject"]
    rows = offered.rows(paths.projects, benchmark)
    graded = offered.grade(benchmark, rows, event["answers"])
    trained = subject == TRAINED
    seen = []
    if trained and benchmark is not GENERAL:
        folder = paths.run_dir(version["pipeline_id"], version["loop"])
        seen = offered.studied(benchmark, rows, examples.frozen(folder, "train"))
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
        rule=offered.rule(benchmark),
        at=now(),
    )


def _meaning(gap: dict, *, score: float, guessing: float) -> dict:
    """What a change means, in words."""
    if not gap["certain"]:
        return {"tone": "quiet", "word": "Could be chance", "more": measure.unseen(gap["detectable"])}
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


def _ran_on(count: int) -> str:
    return f"{count} answers ran on to the end of the forced format, so its score may be too low"


def _on_tests(project: Project, told: dict, line: dict) -> list[dict]:
    """The tests of the use case, against the best prompt of the same model."""
    game = offered.game_of(project.suggested_benchmarks)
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
        whose = ((f"Version {line['version']}", after), ("The best prompt", before))
        sides = [
            {"score": side["metrics"][told["main_metric"]], "low": side["low"], "high": side["high"]}
            for side in (before, after)
        ]
        found.append(
            {
                "id": test["id"],
                "name": test["name"],
                "general": False,
                "asked": "messages",
                "decides": test["id"] == told["main_test"] and game is None,
                "detail": test["id"] == told["main_test"] and game is not None,
                "questions": test["questions"],
                "studied": 0,
                "against": "best prompt",
                "chosen_on": verdict["chosen_on"],
                "guessing": 0.0,
                "before": sides[0],
                "after": sides[1],
                "gap": {name: gap[name] for name in GAP},
                "meaning": _meaning(gap, score=sides[1]["score"], guessing=0.0),
                "caution": test["caution"],
                "key": after["key"],
                "cut": " ".join(
                    f"{name}: {said}."
                    for name, side in whose
                    for said in (
                        side["cut"] and side["cut"]["said"],
                        side["filled"] and _ran_on(side["filled"]),
                    )
                    if said
                ),
            }
        )
    return found


def _on_benchmarks(connection, paths: Paths, project: Project, version: dict) -> list[dict]:
    found, game = [], offered.game_of(project.suggested_benchmarks)
    for benchmark in EVERY:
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
                "asked": "games" if benchmark.kind == "game" else "questions",
                "decides": benchmark is game,
                "detail": False,
                "questions": told["questions"],
                "studied": told["studied"],
                "against": "original",
                "guessing": benchmark.guessing,
                "before": told["before"],
                "after": told["after"],
                "gap": {name: told["versus"][name] for name in GAP},
                "meaning": _written(told, meaning, instead=instead),
                "caution": "",
                "key": "",
                "once": told["once"],
                "copied_from": told["measured_at"] if told["on_a_copy"] else "",
            }
        )
    return found


def _again(connection, paths: Paths, version: dict, old: list[dict]) -> dict | None:
    """What was measured the old way, and the time to measure it again as it is done today."""
    if not old:
        return None
    ids = [row["id"] for row in old]
    listed = in_one_line([row["name"] for row in old])
    return {
        "wanted": ids,
        "said": f"{listed[:1].upper()}{listed[1:]}: measured the old way, each question asked once. "
        "Today each is asked four times, with its right answer at A, B, C and D, which shows smaller losses. "
        "The two ways are never compared.",
        "seconds": run_seconds(connection, paths, version["model"], ids),
    }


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


def _headline(
    version: dict, rows: list[dict], told: dict | None, games: dict | None, so_far: str = ""
) -> tuple[str, str]:
    """One sentence with the result, then its figures. A real loss is always in the sentence. `games` holds
    what the version won in whole games, when they compare this use case."""
    played = next((row for row in rows if row["decides"] and row["asked"] == "games"), None)
    main = next(
        (row for row in rows if row["asked"] == "messages" and (row["decides"] or row["detail"])), None
    )
    lost = [row for row in rows if told is not None and row["id"] in told["ids"]]
    ahead = main is not None and main["meaning"]["tone"] == "good"
    said = f"Version {version['version']} "
    if so_far:
        said = f"{so_far}. Version {version['version']} {told['said']}" if told else so_far
    elif main is None:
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
    if games is not None:
        said = games["said"]
        if told and (played is None or told["ids"] != [played["id"]]):
            won = played is not None and played["meaning"]["tone"] == "good"
            said += f", {'but' if won else 'and'} {told['said']}"
    figures = []
    if main is not None:
        scores = [measure.whole(main[side]["score"]) for side in ("after", "before")]
        figures.append(f"{main['name']}: {scores[0]}% against {scores[1]}% for the best prompt.")
        if main["chosen_on"] == measure.ON_TEST:
            figures.append(f"{measure.CHOSEN_ON_TEST}.")
        figures += filter(None, [main["cut"]])
    for general in lost or [row for row in rows if row["general"] and row is not played][:1]:
        scores = [measure.whole(general[side]["score"]) for side in ("after", "before")]
        chance = (
            ""
            if general["gap"]["certain"]
            else f", which could be chance. {measure.unseen(general['gap']['detectable'])}"
        )
        named = f"{general['name']}{', each asked once' if general.get('once') else ''}"
        figures.append(f"{named}: {scores[0]}%, and the original had {scores[1]}%{chance}.")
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
        *_on_benchmarks(connection, paths, project, version),
    ]
    rows.sort(key=lambda row: not row["decides"])
    so_far = line["so_far"].get(project.main_test, "")
    title, said = _headline(version, rows, line["lost"], line["games"], so_far)
    row = _row(connection, pipeline_id, loop)
    taken = {entry["id"] for entry in rows}
    left = [
        entry for entry in offers(connection, paths, version["model"], project) if entry["id"] not in taken
    ]
    needs = _left(connection, paths, version, EVERY)
    return {
        "version": version["version"],
        "title": title,
        "line": said,
        "rows": rows,
        "general_checks": sum(entry["general"] for entry in rows),
        "copied": _copied(rows),
        "again": _again(connection, paths, version, [row for row in rows if row.get("once")]),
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


def offers(
    connection: sqlite3.Connection, paths: Paths, model: str, project: Project | None = None
) -> list[dict]:
    """What a person can add to a version of this model, with its time on this Mac."""
    times = estimate(connection, paths, model)
    asked = frozenset(map(normalise, project.test_prompts())) if project else frozenset()
    return [
        {
            **entry,
            "smallest_gap": before_a_run(offered.one(entry["id"]), entry["questions"]),
            **times[entry["id"]],
            "in_your_test": offered.in_both(paths.projects, offered.one(entry["id"]), asked),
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
            "times": offered.places(benchmark),
        }
        for benchmark in BENCHMARKS
    ]


def answers(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int, name: str
) -> dict:
    """Both answers to every question, for a person to read."""
    version, _ = inside._version(connection, paths, project, pipeline_id, loop)
    benchmark = offered.one(name)
    held = pair(connection, paths, version, benchmark)
    if held is None:
        raise StudioError("This version is not measured on this benchmark")
    found, _ = held
    if not found[TRAINED]["answers"]:
        raise StudioError("Its answers were not kept. Measure it again to read them.")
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
