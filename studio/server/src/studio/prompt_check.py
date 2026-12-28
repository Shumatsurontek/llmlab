"""Measures the original and its prompts before any training, to see whether training has room to help.

It reads the messages kept aside from training and never a frozen test: this measure helps to choose, and a
test that chose something can no longer judge it. It is free, on this Mac, in the studio's own queue."""

from __future__ import annotations

import json
import sqlite3
import uuid

from studio import best_prompt, catalogue, estimate, inside, llama, local_job, measure, other_prompts
from studio.benchmarks import offered
from studio.benchmarks.results import least_to_show
from studio.best_prompt import messages
from studio.config import Paths
from studio.db import dumps, now, session, transaction
from studio.errors import Refused
from studio.estimate import Span
from studio.limits import EXPORT_MAX_SECONDS
from studio.pipeline.figures import percent
from studio.pipeline.jobs import no_room
from studio.projects import Project, list_projects
from studio.trainer import Job, Trainer
from studio.trainer.mac import other_training
from studio.writer import writer_of

STEP = "prompts"
MACHINE = "mac"
ORIGINAL_FILE, SCORE = "original", "score"
MOST_SECONDS = 7200
CHECKS_WAITING = 5
STARTING_SECONDS = 10
LEAST_TIMED = 10
TIMED_FIRST = 12
BUSY = ("waiting", "running")
STOPPED = "You stopped it."
TITLES = {
    "room": "Training has room to help",
    "little": "A prompt may be enough",
    "unclear": "Too close to tell",
}


def _row(connection: sqlite3.Connection, project: Project, model: str) -> dict | None:
    found = connection.execute(
        "SELECT * FROM prompt_checks WHERE project = ? AND model = ?", (project.id, model)
    ).fetchone()
    if found is None:
        return None
    result = json.loads(found["result"])
    if result:
        lines = [{**line, "label": measure.label(project, line["name"])} for line in result["lines"]]
        result = {**result, "lines": lines, "title": TITLES[result["room"]]}
    return {**dict(found), "result": result}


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
    """From the last measure of this model in this use case, if its limits are still the same. Otherwise from
    the shortest answers to every limit reached: how much a model writes first is only known once it did."""
    making = estimate.EXPORT_EXPECTED_SECONDS if _lacks_file(paths, trainer, model) else 0
    row = connection.execute(
        """SELECT seconds, result FROM prompt_checks
           WHERE project = ? AND model = ? AND status = 'done' AND seconds > 0""",
        (project.id, model),
    ).fetchone()
    result, today = json.loads(row["result"]) if row else None, best_prompt.prompts_digest(project, model)
    if result and result.get("prompts", today) == today:
        again = Span.exactly(making + row["seconds"] * count / result["messages"])
        return {**again.rounded(), "measured": True}
    names, paces = measure.baselines(project, model), best_prompt.paces(connection, project, model)
    read = Span.exactly(estimate.read_seconds(project) * len(names))
    each = sum((estimate.answer_span(project, name, model, paces) for name in names), read)
    return {**(Span.exactly(making + STARTING_SECONDS) + each.times(count)).rounded(), "measured": False}


def _answered(paths: Paths, digest: str, name: str) -> tuple[int, float]:
    """How many answers of one set-up are written, and the seconds they took without the pauses."""
    path = paths.parts / f"{best_prompt.PART}-{digest}-{name}-answers.jsonl"
    longest: dict[int, float] = {}
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        count += 1
        longest[entry["run"]] = max(longest.get(entry["run"], 0.0), entry["seconds"])
    return count, sum(longest.values())


def _time_left(paths: Paths, project: Project, row: dict | None) -> dict[str, int] | None:
    """A set-up that has begun goes on at its own pace, and the ones to come keep their wide range. None
    before there are enough answers to tell."""
    held = json.loads(row["job"]) if row and row["status"] == "running" and row["job"] else None
    if held is None or held["job"]["kind"] != SCORE:
        return None
    count, names = len(held["rows"]), measure.baselines(project, row["model"])
    written = {name: _answered(paths, held["digest"], name) for name in names}
    paces = {name: seconds / done for name, (done, seconds) in written.items() if done >= LEAST_TIMED}
    if not paces:
        return None
    left = (
        estimate.answer_span(project, name, row["model"], paces).times(count - done)
        for name, (done, _) in written.items()
    )
    judging = Span.exactly(estimate.read_seconds(project) * count * len(names))
    return sum(left, judging).rounded()


def _with_cuts(paths: Paths, project: Project, result: dict, *, old: bool) -> dict:
    """A measure made before the cut answers were counted is counted now, from its saved answers. Not once the
    use case changed: the limit that it had is then unknown."""

    def told(line: dict) -> dict:
        path = paths.parts / f"{best_prompt.PART}-{result['digest']}-{line['name']}-answers.json"
        if old or not path.is_file():
            return {"cut": None, "filled": None}
        answers = json.loads(path.read_text(encoding="utf-8"))["answers"]
        cut = measure.cut(answers, project.answer["max_tokens"])
        return {"cut": cut, "filled": measure.filled(project, line["name"], answers)}

    return {**result, "lines": [{**told(line), **line} for line in result["lines"]]}


def _form_said(project: Project, result: dict) -> str:
    """A plain prompt that finds the query but doesn't send it alone: a training wins that part by teaching
    the form. Only said for ten points or more, the room that a training needs to help."""
    plain = next((line for line in result["lines"] if line["name"] == measure.PLAIN), {})
    content = plain.get("content")
    if project.form.name != "sql" or content is None or content - plain["score"] < best_prompt.ROOM:
        return ""
    count = round(content * result["messages"])
    return (
        f"The plain prompt gets {measure.whole(plain['score'])}%, but {count} of its "
        f"{result['messages']} answers ({measure.whole(content)}%) hold a right query with text around it: "
        "part of what a training would win here is the form."
    )


def follow_the_rules(paths: Paths, trainer: Trainer) -> None:
    """Beside the server, which answers at once: running every saved SQL query again takes seconds."""
    with session(paths.database) as connection:
        bring_up_to_date(connection, paths, trainer)


def bring_up_to_date(connection: sqlite3.Connection, paths: Paths, trainer: Trainer) -> None:
    for project in list_projects(paths.projects, paths.own_projects):
        best_prompt.bring_up_to_date(connection, project, paths.parts, writer=writer_of(trainer.name))


def _on_the_test(project: Project, result: dict | None) -> dict | None:
    """The test that judges the version, and the score from which it shows a gain over the best prompt. Whole
    games are judged another way, so nothing is said of them."""
    if result is None or offered.game_of(project.suggested_benchmarks):
        return None
    test = next(test for test in project.tests if test.id == project.main_test)
    best = next(line for line in result["lines"] if line["name"] == result["best"])
    least = least_to_show(best["score"], len(test.rows))
    return {"name": test.name, "questions": len(test.rows), "least_to_show": least}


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
    return {"download_gb": _to_download_gb(model), "file_gb": round(weight * other_prompts.FILE_SHARE, 1)}


def view(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str
) -> dict:
    catalogue.model(model)
    writer = writer_of(trainer.name)
    rows, row = messages(connection, project, writer=writer), _row(connection, project, model)
    result = row["result"] if row else None
    old = bool(result) and result["digest"] != best_prompt.digest(project, model, rows)
    return {
        "model": model,
        "status": row["status"] if row else "none",
        "reason": row["reason"] if row else "",
        "phase": row["phase"] if row else "",
        "messages": len(rows),
        "to_make": _to_make(paths, trainer, model),
        "estimate": _seconds(connection, paths, trainer, project, model, len(rows)),
        "time_left": _time_left(paths, project, row),
        "cannot": best_prompt.cannot(connection, project, rows, writer=writer),
        "result": result and _with_cuts(paths, project, result, old=old),
        "test": _on_the_test(project, result),
        "form": _form_said(project, result) if result else "",
        "correction": project.correction
        if result and any("before_rule" in line for line in result["lines"])
        else "",
        "old": old,
        "left_out": measure.left_out(project, model),
        "simulated": trainer.name == "fake",
    }


def ask(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str) -> None:
    catalogue.model(model)
    row, writer = _row(connection, project, model), writer_of(trainer.name)
    if row is not None and row["status"] in BUSY:
        raise Refused("These prompts are already being measured")
    rows = messages(connection, project, writer=writer)
    refusal = best_prompt.cannot(connection, project, rows, writer=writer) or _not_now(
        trainer, project, model
    )
    if not refusal and _lacks_file(paths, trainer, model):
        refusal = no_room(paths, trainer=trainer.name, method="lora")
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
    made = best_prompt.digest(project, model, rows)
    read = best_prompt.judged(connection, project, rows, writer=writer)
    return [
        best_prompt.task(project, model, name, rows=rows, read=read, made=made)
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
            "timed_first": TIMED_FIRST,
            "tasks": tasks,
            "general": {"keys": {"original": "", "trained": ""}, "subjects": []},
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


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs one job of a measure to its end, or takes back the one that a closed studio left running."""
    model, writer = asked[0], writer_of(trainer.name)
    row = _row(connection, project, model)
    assert row is not None and row["status"] in BUSY, "only a measure in the queue is worked on"

    def read(events: list[dict]) -> None:
        if phases := [event["name"] for event in events if event["type"] == "phase"]:
            _set(connection, row, phase=phases[-1])

    try:
        if row["status"] == "running":
            held = local_job.take_back(connection, trainer, row["job"])
        else:
            rows = messages(connection, project, writer=writer)
            if refusal := best_prompt.cannot(connection, project, rows, writer=writer) or _not_now(
                trainer, project, model
            ):
                raise local_job.Ended(refusal)
            with local_job.preparing():
                tasks = _tasks(connection, project, model, rows, writer=writer)
                job = _job(paths, trainer, project, model, tasks)
            held = local_job.start(
                connection,
                trainer,
                job,
                owner=f"{STEP}-{project.id}",
                loop=0,
                step=STEP,
                keep=lambda held: _set(connection, row, status="running", job=held, reason=""),
                rows=[{name: one[name] for name in best_prompt.ASKED} for one in rows],
                digest=best_prompt.digest(project, model, rows),
                prompts=best_prompt.prompts_digest(project, model),
            )
        if held is None:
            return
        update = local_job.follow(
            connection,
            trainer,
            held,
            stopped=lambda: connection.execute(
                "SELECT stop_requested FROM prompt_checks WHERE project = ? AND model = ?",
                (project.id, model),
            ).fetchone()["stop_requested"],
            read=read,
        )
        if held["job"]["kind"] == ORIGINAL_FILE:
            if _lacks_file(paths, trainer, model):
                raise local_job.Ended("The original's model file could not be made.")
            return _set(connection, row, status="waiting", job=None, phase="")
    except local_job.Ended as error:
        return _ended(connection, row, str(error))
    _finish(connection, paths, project, model, held, {**update.result, "seconds": update.billed_seconds})


def _finish(connection, paths: Paths, project: Project, model: str, held: dict, result: dict) -> None:
    measured = {entry["key"]: entry for entry in result["measured"]}
    with transaction(connection):
        best_prompt.save(
            connection,
            project,
            model,
            made=held["digest"],
            prompts=held.get("prompts", ""),
            count=len(held["rows"]),
            lines=[
                best_prompt.line(project, name, held["rows"], measured[name])
                for name in measure.baselines(project, model)
            ],
            seconds=result["seconds"],
        )
        other_prompts.chosen_again(connection, paths, project, model)


def _limits(project: Project, result: dict) -> dict[str, str]:
    return {
        measure.label(project, line["name"]): said
        for line in result["lines"]
        for said in measure.for_claude(line).values()
    }


def for_claude(
    connection: sqlite3.Connection, paths: Paths, project: Project, *, writer: str
) -> dict[str, dict]:
    """Whole scores only, for each original measured before a training."""
    rows = connection.execute(
        "SELECT model, result FROM prompt_checks WHERE project = ? AND result != 'null'", (project.id,)
    ).fetchall()
    kept, told = messages(connection, project, writer=writer) if rows else [], []
    for row in rows:
        found = json.loads(row["result"])
        old = found["digest"] != best_prompt.digest(project, row["model"], kept)
        told.append((row, _with_cuts(paths, project, found, old=old)))
    return {
        row["model"]: {
            "messages_kept_aside": found["messages"],
            "scores": {
                measure.label(project, line["name"]): percent(line["score"]) for line in found["lines"]
            },
            **({"limit_of_the_studio": limits} if (limits := _limits(project, found)) else {}),
            "verdict": TITLES[found["room"]],
        }
        for row, found in told
    }
