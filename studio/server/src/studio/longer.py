"""Asks again the answers that the length limit cut, then moves every score of a use case to a longer limit.

A finished answer is kept. On 27 December 2026, 60 finished answers were asked again 160 times, at either
limit: 4 came back in other words and none changed its score. Every set-up with a cut answer goes through
this, so that one limit holds in the whole table. Until the last answer is written, every page keeps the old
scores."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from studio import (
    best_prompt,
    catalogue,
    examples,
    llama,
    local_job,
    measure,
    other_prompts,
)
from studio.asked import before
from studio.config import PROJECT_FILE, Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused
from studio.forms import number
from studio.judging import again
from studio.judging import rules as judging
from studio.limits import SCORE_MAX_SECONDS, WRITTEN_ANSWER_TOKENS
from studio.projects import Project, load_project
from studio.traces import usecase
from studio.trainer import Job, Trainer
from studio.trainer.local import RESTARTED
from studio.writer import writer_of

STEP = other_prompts.LONGER
BUSY = ("waiting", "running")
NUMBER = "number"
THINKING = "thinking"
NOTHING_CUT = "No score of this use case has more than a few cut answers"
ALREADY = "These answers are already being asked again"
NOTHING = "Nothing is being asked again"
RUNNING = "A run of this use case is going on. Score again once it ends."
LIMIT_LINE = re.compile(r'(?m)^("?max_tokens"? = )\d+$')


def _row(connection: sqlite3.Connection, project: Project) -> dict | None:
    found = connection.execute("SELECT * FROM longer_answers WHERE project = ?", (project.id,)).fetchone()
    if found is None:
        return None
    return {**dict(found), **{name: json.loads(found[name]) for name in ("aside", "result")}}


def _set(connection: sqlite3.Connection, project: Project, **fields) -> None:
    named = ", ".join(f"{name} = ?" for name in fields)
    connection.execute(f"UPDATE longer_answers SET {named} WHERE project = ?", (*fields.values(), project.id))


def _rest(connection: sqlite3.Connection, project: Project, status: str, reason: str = "") -> None:
    _set(connection, project, status=status, reason=reason, phase="", model="", job=None)


# The limit


def with_limit(project: Project, tokens: int) -> Project:
    return replace(project, answer={**project.answer, "max_tokens": tokens})


def limits_kept(connection: sqlite3.Connection, project: Project) -> dict[str, int]:
    """The training jobs whose version keeps its score with the earlier limit: its model file is gone."""
    row = _row(connection, project)
    return row["result"]["kept"] if row and row["result"] else {}


def as_asked(project: Project, limits: dict[str, int], train_job: str) -> Project:
    """The use case with the limit that this version was scored with."""
    return with_limit(project, limits[train_job]) if train_job in limits else project


def _written_out(project: Project) -> bool:
    """Whether a new import would give its answers all the room. A shorter limit than the most that an import
    gave then was made for short answers, and stays."""
    if project.ruled:
        return project.answer["max_tokens"] == usecase.MOST_ANSWER_TOKENS
    references = [row["reference"] for test in project.tests for row in test.rows]
    return project.form.name == NUMBER and bool(number.marker_of(references))


def longer_limit(paths: Paths, project: Project) -> int:
    """The tokens that an answer can have today, or nothing when this use case can't get more. One that comes
    with the studio keeps its file, which the person never wrote."""
    if paths.holding(project.id) != paths.own_projects:
        return 0
    if project.answer["max_tokens"] >= WRITTEN_ANSWER_TOKENS or not _written_out(project):
        return 0
    free = usecase.left_free(
        project.baseline_prompt, list(project.baseline_examples), message=project.most_tokens
    )
    return WRITTEN_ANSWER_TOKENS if free - project.baseline_thinking_tokens >= WRITTEN_ANSWER_TOKENS else 0


# What was cut


def _model_file(paths: Paths, one: dict) -> Path:
    return paths.run_dir(one["pipeline_id"], one["loop"]) / "model.gguf"


def _names(connection: sqlite3.Connection, project: Project, new: Project) -> dict[str, str]:
    """The name of each score that the pages read today, and the one it takes with the new limit. A set-up
    that is not scored yet has one too."""
    then = again.moves(connection, new)
    return {old: then[old][1] for old, (_, key) in again.moves(connection, project).items() if old == key}


def _scores(connection: sqlite3.Connection, paths: Paths, project: Project, new: Project) -> list[dict]:
    found = []
    for old, name in _names(connection, project, new).items():
        entry = measure.find(connection, old)
        if entry is None:
            continue
        cut = measure.stopped(entry["answers"])
        gone = entry["variant"] == measure.TRAINED and cut > 0 and not _model_file(paths, entry).is_file()
        found.append({**entry, "new": name, "cut": cut, "gone": gone})
    return found


def _choices(
    connection: sqlite3.Connection, paths: Paths, project: Project, scores: list[dict], *, writer: str
) -> dict[str, dict]:
    """For each original, the answers that chose its best prompt on messages kept aside, when that choice
    still holds. Otherwise the studio chooses again by its usual way."""
    found = {}
    for model in dict.fromkeys(one["model"] for one in scores):
        row = connection.execute(
            "SELECT result FROM prompt_checks WHERE project = ? AND model = ?", (project.id, model)
        ).fetchone()
        result = json.loads(row["result"]) if row else None
        rows = best_prompt.messages(connection, project, writer=writer) if result else []
        if not result or result["digest"] != best_prompt.digest(project, model, rows):
            continue
        files = {
            line["name"]: paths.parts / f"{best_prompt.PART}-{result['digest']}-{line['name']}-answers.json"
            for line in result["lines"]
        }
        if not all(path.is_file() for path in files.values()):
            continue
        lines = {
            line["name"]: {
                **line,
                "answers": json.loads(files[line["name"]].read_text(encoding="utf-8"))["answers"],
            }
            for line in result["lines"]
        }
        found[model] = {"rows": rows, "lines": lines}
    return found


def _versions(
    connection: sqlite3.Connection, paths: Paths, project: Project, scores: list[dict]
) -> list[dict]:
    """The answers of each version on the messages kept aside, when one was cut and its model is here."""
    moving = {
        (one["pipeline_id"], one["loop"])
        for one in scores
        if one["variant"] == measure.TRAINED and not one["gone"]
    }
    found = []
    for row in again.steps(connection, project, "score"):
        one = {"pipeline_id": row["pipeline_id"], "loop": row["loop"]}
        answers = json.loads(row["outputs"])["validation"]["answers"]
        if tuple(one.values()) in moving and measure.stopped(answers) and _model_file(paths, one).is_file():
            model, train_job = json.loads(row["config"])["model"], again.train_job(connection, row)
            found.append({**one, "model": model, "train_job": train_job, "answers": answers})
    return found


# What is asked again


def _kept(answers: list[dict], seconds: float, timed: str) -> dict:
    """The finished answers, and their part of the time, by what was written. The new answers then add their
    own, so that a set-up shows about what it takes with the new limit."""
    kept = [
        {
            "index": index,
            "reply": {name: one[name] for name in ("answer", "finished", "thought_cut") if name in one},
        }
        for index, one in enumerate(answers)
        if one["finished"]
    ]
    written = sum(len(one["answer"]) for one in answers)
    whole = sum(len(one["reply"]["answer"]) for one in kept)
    share = whole / written if written else 0.0
    return {"kept": kept, "kept_seconds": round(seconds * share, 2), "kept_timed": timed}


def _test_task(new: Project, one: dict, train_job: str) -> dict:
    test = next(test for test in new.tests if test.id == one["test"])
    asked = {"model": one["model"], "test": test, "name": one["variant"], "train_job": train_job}
    part = measure.key(new, **asked, rule=measure.FIRST_RULE, answers_only=True)
    task = measure.test_task(new, test, one["variant"], one["model"], part=part, scored=one["new"])
    return {"key": one["new"], **task, **_kept(one["answers"], one["seconds"], one["timed"])}


def _choice_tasks(connection, new: Project, model: str, choice: dict, *, writer: str) -> list[dict]:
    rows, made = choice["rows"], best_prompt.digest(new, model, choice["rows"])
    read = best_prompt.judged(connection, new, rows, writer=writer)
    return [
        {
            **best_prompt.task(new, model, name, rows=rows, read=read, made=made),
            "key": f"{model} {name}",
            **_kept(line["answers"], line["seconds"], measure.way_timed(line)),
        }
        for name, line in choice["lines"].items()
        if measure.stopped(line["answers"])
    ]


def _version_task(paths: Paths, new: Project, one: dict) -> dict:
    rows = examples.kept_aside(paths.run_dir(one["pipeline_id"], one["loop"]))
    part = f"{one['train_job']}-{STEP}-{new.answer['max_tokens']}"
    return {
        "key": f"{one['pipeline_id']}-{one['loop']}",
        "part": part,
        "read_as": f"{part}-{judging.named(new.rules)}" if new.ruled else part,
        "rules": new.rules,
        "label": "messages kept aside",
        "variant": measure.set_up(new, measure.TRAINED, one["model"]),
        "questions": [{"prompt": row["question"], **before(row)} for row in rows],
        "rows": [{"id": place, "reference": row["answer"]} for place, row in enumerate(rows)]
        if new.ruled
        else [],
        "right": [row["answer"] for row in rows],
        **_kept(one["answers"], 0.0, measure.WHOLE),
    }


def _left(
    connection: sqlite3.Connection, paths: Paths, project: Project, new: Project, done: dict, *, writer: str
) -> list[dict]:
    """The jobs that remain, one for each model file: the originals, then the versions made from them."""
    scores = _scores(connection, paths, project, new)
    asked = []
    for one in scores:
        if one["cut"] and not one["gone"] and measure.find(connection, one["new"]) is None:
            trained = one["variant"] == measure.TRAINED
            train_job = again.train_job(connection, one) if trained else ""
            file = str(_model_file(paths, one)) if trained else ""
            asked.append((one["model"], file, _test_task(new, one, train_job)))
    for model, choice in _choices(connection, paths, project, scores, writer=writer).items():
        for task in _choice_tasks(connection, new, model, choice, writer=writer):
            asked.append((model, "", task))
    for one in _versions(connection, paths, project, scores):
        asked.append((one["model"], str(_model_file(paths, one)), _version_task(paths, new, one)))
    jobs: dict[tuple[str, str], list[dict]] = {}
    for model, file, task in sorted(asked, key=lambda one: one[1] != ""):
        if task["read_as"] not in done:
            jobs.setdefault((model, file), []).append(task)
    return [{"model": model, "file": file, "tasks": tasks} for (model, file), tasks in jobs.items()]


def _seconds(project: Project, new: Project, answers: list[dict], seconds: float, *, thinks: bool) -> float:
    """At most, at the pace that this set-up had: every cut answer goes on until the new limit."""
    cut = [len(one["answer"]) for one in answers if not one["finished"]]
    written = sum(len(one["answer"]) for one in answers)
    if not cut or not written:
        return 0.0
    longer = new.answer["max_tokens"] / project.answer["max_tokens"]
    thoughts = len(cut) * seconds / len(answers) if thinks else 0.0
    return seconds / written * sum(cut) * longer + thoughts


# What the page shows and asks


def view(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> dict | None:
    """What can be asked again, what is being asked, or what it changed. Nothing when no limit was too
    short."""
    row = _row(connection, project)
    if row is not None and row["status"] == "done":
        return {"status": "done", **row["result"]}
    tokens = longer_limit(paths, project)
    if not tokens:
        return None
    new = with_limit(project, tokens)
    scores = _scores(connection, paths, project, new)
    if not any(measure.cut(one["answers"], 0) for one in scores):
        return None
    asked = [one for one in scores if one["cut"] and not one["gone"]]
    lines = [
        {**line, "variant": name}
        for choice in _choices(connection, paths, project, scores, writer=writer_of(trainer.name)).values()
        for name, line in choice["lines"].items()
    ]
    versions = _versions(connection, paths, project, scores)
    most = sum(
        _seconds(project, new, one["answers"], one["seconds"], thinks=one["variant"] == THINKING)
        for one in (*asked, *lines)
    )
    return {
        "status": row["status"] if row else "none",
        "reason": row["reason"] if row else "",
        "phase": row["phase"] if row else "",
        "from": project.answer["max_tokens"],
        "to": tokens,
        "cut": sum(one["cut"] for one in asked),
        "aside": sum(measure.stopped(one["answers"]) for one in (*lines, *versions)),
        "gone": [label_of(connection, project, one) for one in scores if one["gone"]],
        "seconds": round(most + other_prompts.STARTING_SECONDS),
    }


def label_of(connection: sqlite3.Connection, project: Project, one: dict) -> str:
    if one["variant"] != measure.TRAINED:
        return measure.label(project, one["variant"])
    found = connection.execute(
        "SELECT number FROM versions WHERE pipeline_id = ? AND loop = ?", (one["pipeline_id"], one["loop"])
    ).fetchone()
    return f"Version {found['number']}"


def ask(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> None:
    seen = view(connection, paths, trainer, project)
    if seen is None or seen["status"] == "done" or not seen["cut"]:
        raise Refused(NOTHING_CUT)
    if seen["status"] in BUSY:
        raise Refused(ALREADY)
    if connection.execute(
        "SELECT 1 FROM pipelines WHERE project = ? AND status = 'running'", (project.id,)
    ).fetchone():
        raise Refused(RUNNING)
    scores = _scores(connection, paths, project, with_limit(project, seen["to"]))
    for model in dict.fromkeys(one["model"] for one in scores):
        if refusal := other_prompts.cannot(paths, trainer, project, model):
            raise Refused(refusal)
    connection.execute(
        """INSERT INTO longer_answers (project, status, created_at) VALUES (?, 'waiting', ?)
           ON CONFLICT (project) DO UPDATE SET status = 'waiting', reason = '', phase = '',
           stop_requested = 0, job = NULL, created_at = excluded.created_at""",
        (project.id, now()),
    )


def stop(connection: sqlite3.Connection, project: Project) -> None:
    row = _row(connection, project)
    if row is None or row["status"] not in BUSY:
        raise Refused(NOTHING)
    if row["status"] == "waiting":
        _rest(connection, project, "stopped", other_prompts.STOPPED)
    else:
        _set(connection, project, stop_requested=1)


# The work, in the studio's own queue


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    row = connection.execute(
        """SELECT project FROM longer_answers WHERE status IN ('running', 'waiting')
           ORDER BY status = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["project"], 0, row["project"])


def _job(paths: Paths, trainer: Trainer, new: Project, asked: dict) -> Job:
    known, real = catalogue.model(asked["model"]), trainer.name != "fake"
    return Job(
        id=f"{new.id[:24]}-0-{STEP}-{uuid.uuid4().hex[:6]}",
        kind=other_prompts.KIND,
        gpu=other_prompts.MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=SCORE_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "server": llama.binary() if real else "",
            "base_gguf": str(paths.base_gguf(known.id, known.revision)),
            "trained_gguf": asked["file"],
            "judge": str(measure.require_judge(new.judge)) if real and new.judge else "",
            "judge_question": new.judge.question if new.judge else "",
            "form": new.form.name,
            "parts": str(paths.parts),
            "projects": str(paths.holding(new.id)),
            "project": new.id,
            "sampling": new.answer,
            "tasks": asked["tasks"],
            "general": {"keys": {"original": "", "trained": ""}, "subjects": []},
            "skill": 1.0,
        },
    )


def work_one(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    asked,
    *,
    wanted_elsewhere: Callable[[], bool],
) -> None:
    """Asks one model again, then goes back to the queue, so that whatever the person started passes. Every
    answer already written is kept. Once none is left, all the scores move."""
    row, gave_way = _row(connection, project), False
    assert row is not None and row["status"] in BUSY, "only what is in the queue is worked on"
    new = with_limit(project, WRITTEN_ANSWER_TOKENS)

    def read(events: list[dict]) -> None:
        if phases := [event["name"] for event in events if event["type"] == "phase"]:
            _set(connection, project, phase=phases[-1])

    def ends() -> bool:
        nonlocal gave_way
        if _row(connection, project)["stop_requested"]:
            return True
        gave_way = wanted_elsewhere()
        return gave_way

    try:
        if row["status"] == "running":
            held = local_job.take_back(connection, trainer, row["job"])
        else:
            with local_job.preparing():
                writer = writer_of(trainer.name)
                left = _left(connection, paths, project, new, row["aside"], writer=writer)
            if not left:
                return _move(connection, paths, trainer, project, new)
            if refusal := other_prompts.cannot(paths, trainer, project, left[0]["model"]):
                raise local_job.Ended(refusal)
            with local_job.preparing():
                job = _job(paths, trainer, new, left[0])
            held = local_job.start(
                connection,
                trainer,
                job,
                owner=f"{STEP}-{project.id}",
                loop=0,
                step=STEP,
                keep=lambda held: _set(
                    connection, project, status="running", model=left[0]["model"], job=dumps(held), reason=""
                ),
                read_as={task["key"]: task["read_as"] for task in left[0]["tasks"]},
            )
        if held is None:
            return None
        update = local_job.follow(connection, trainer, held, stopped=ends, read=read)
    except local_job.Ended as error:
        asked_to_stop = _row(connection, project)["stop_requested"]
        go_on = not asked_to_stop and (gave_way or str(error) in (RESTARTED, local_job.CLOSED))
        return _rest(connection, project, *(("waiting",) if go_on else ("stopped", str(error))))
    with transaction(connection):
        _keep(connection, paths, trainer, project, new, held["read_as"], update.result)
        stopped = _row(connection, project)["stop_requested"]
        _rest(connection, project, *(("stopped", other_prompts.STOPPED) if stopped else ("waiting",)))


def _keep(connection, paths: Paths, trainer: Trainer, project, new: Project, read_as: dict, result: dict):
    """A score on a test gets its new name at once, which no page reads yet. The others wait in the row."""
    scores = {one["new"]: one for one in _scores(connection, paths, project, new)}
    tests, aside = {test.id: test for test in new.tests}, _row(connection, project)["aside"]
    reader = "a simulated judge" if trainer.name == "fake" else measure.reader_name(new)
    for measured in result["measured"]:
        one = scores.get(measured["key"])
        if one is None:
            aside[read_as[measured["key"]]] = measured
            continue
        metrics, answers = measure.grade_test(new, tests[one["test"]], measured)
        told = {"metrics": metrics, "answers": answers, "seconds": measured["seconds"], "judge": reader}
        told |= {"timed": measure.way_timed(measured)}
        _save(connection, new, {**one, **told})
    _set(connection, project, aside=dumps(aside))


def _save(connection: sqlite3.Connection, new: Project, one: dict) -> None:
    measure.save(
        connection,
        one["new"],
        project=new.id,
        name=one["variant"],
        rule=new.rule_version,
        at=now(),
        **{
            name: one[name]
            for name in (
                *("model", "test", "pipeline_id", "loop"),
                *("judge", "metrics", "answers", "seconds", "timed"),
            )
        },
    )


# The move


def _move(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, new: Project
) -> None:
    """In one transaction, so that a page sees all the old scores or all the new ones. The old ones stay in
    the database under their own names."""
    writer = writer_of(trainer.name)
    with transaction(connection):
        done = _row(connection, project)["aside"]
        scores = _scores(connection, paths, project, new)
        moving = [one for one in scores if not one["gone"]]
        for one in moving:
            if not one["cut"]:
                _save(connection, new, one)
        chosen = {}
        choices = _choices(connection, paths, project, scores, writer=writer)
        for model in dict.fromkeys(one["model"] for one in scores):
            if model in choices:
                _choose(connection, new, model, choices[model], done, writer=writer)
            chosen[model] = best_prompt.chosen(connection, new, model)
        stays = {one["key"] for one in scores if one["gone"]}
        names = {old: name for old, name in _names(connection, project, new).items() if old not in stays}
        aside = _aside_again(connection, paths, project, new, scores, done)
        _runs(connection, paths, project, new, names, aside, chosen)
        gone = {again.train_job(connection, one): one for one in scores if one["gone"]}
        result = {
            "from": project.answer["max_tokens"],
            "to": new.answer["max_tokens"],
            "at": now(),
            "changes": [_change(connection, project, one) for one in moving],
            "kept": {job: project.answer["max_tokens"] for job in gone},
            "gone": [label_of(connection, project, one) for one in gone.values()],
        }
        _set(connection, project, result=dumps(result), aside="{}", ended_at=now())
        _rest(connection, project, "done")
        for model in choices:
            other_prompts.chosen_again(connection, paths, new, model)
    _write_limit(paths, new.id, result["to"])
    load_project.cache_clear()


def finish_moves(connection: sqlite3.Connection, paths: Paths) -> None:
    """A studio killed between the database and the file left the earlier limit in the file, which names
    scores that no page reads any more. The row holds both limits, so its own is written."""
    rows = connection.execute("SELECT project, result FROM longer_answers WHERE status = 'done'").fetchall()
    for project, told in ((row["project"], json.loads(row["result"])) for row in rows):
        file = paths.own_projects / project / PROJECT_FILE
        if file.is_file() and _limit_in(file.read_text(encoding="utf-8")) == told["from"]:
            _write_limit(paths, project, told["to"])
    load_project.cache_clear()


def partly_estimated(connection: sqlite3.Connection, project: Project) -> set[tuple[str, str, str]]:
    """The set-ups whose time is a share of an earlier time plus that of the answers asked again, which ran
    with fewer others beside them: by label, model and test."""
    row = _row(connection, project)
    if row is None or row["status"] != "done":
        return set()
    return {
        (one["label"], one["model"], one["test"]) for one in row["result"]["changes"] if one["cut_before"]
    }


def _change(connection: sqlite3.Connection, project: Project, one: dict) -> dict:
    after = measure.find(connection, one["new"])
    return {
        "label": label_of(connection, project, one),
        "model": one["model"],
        "test": one["test"],
        "before": one["metrics"][project.main_metric],
        "after": after["metrics"][project.main_metric],
        "cut_before": one["cut"],
        "cut_after": measure.stopped(after["answers"]),
    }


def _choose(connection, new: Project, model: str, choice: dict, done: dict, *, writer: str) -> None:
    """The best prompt is chosen again, on the same messages, from answers that all had the new limit."""
    rows = choice["rows"]
    asked = {
        task["variant"]["name"]: done[task["read_as"]]
        for task in _choice_tasks(connection, new, model, choice, writer=writer)
    }
    lines = [
        {**best_prompt.line(new, name, rows, asked[name]), "about": True}
        if name in asked
        else {key: value for key, value in line.items() if key != "answers"}
        for name, line in choice["lines"].items()
    ]
    best_prompt.save(
        connection,
        new,
        model,
        made=best_prompt.digest(new, model, rows),
        prompts=best_prompt.prompts_digest(new, model),
        count=len(rows),
        lines=lines,
        seconds=sum(line["seconds"] for line in lines),
    )


def _aside_again(connection, paths: Paths, project: Project, new: Project, scores: list, done: dict) -> dict:
    found = {}
    for one in _versions(connection, paths, project, scores):
        measured = done[_version_task(paths, new, one)["read_as"]]
        rows = examples.kept_aside(paths.run_dir(one["pipeline_id"], one["loop"]))
        metrics, answers = measure.grade_aside(new, rows, measured)
        found[one["pipeline_id"], one["loop"]] = {"metrics": metrics, "answers": answers}
    return found


def _runs(
    connection, paths: Paths, project: Project, new: Project, names: dict, aside: dict, chosen: dict
) -> None:
    """What each run saved about its scores follows, with the names of the earlier ones beside."""
    found: dict[tuple[str, int], dict] = {}
    moved: set[str] = set()
    for row in again.steps(connection, project, "score"):
        outputs, place = json.loads(row["outputs"]), (row["pipeline_id"], row["loop"])
        tests = {
            test: {name: names.get(key, key) for name, key in used.items()}
            for test, used in outputs["tests"].items()
        }
        if tests != outputs["tests"]:
            shorter = {"max_tokens": project.answer["max_tokens"], "tests": outputs["tests"]}
            validation = {**outputs["validation"], **aside.get(place, {})}
            outputs = {**outputs, "tests": tests, "validation": validation, "shorter": shorter}
            again.write(connection, row, outputs)
            moved.add(row["pipeline_id"])
        found[place] = outputs
    for row in again.steps(connection, project, "compare"):
        outputs = json.loads(row["outputs"])
        if not outputs or row["pipeline_id"] not in moved:
            continue
        loops = [found[row["pipeline_id"], loop] for loop in range(1, row["loop"] + 1)]
        choice = chosen[json.loads(row["config"])["model"]] or measure.how_chosen(outputs["tests"][0])
        fresh = measure.comparison(connection, paths.projects, new, loops, chosen=choice)
        again.write(connection, row, {**outputs, **fresh, "general": outputs["general"]})


def _limit_in(text: str) -> int:
    (found,) = LIMIT_LINE.finditer(text)
    return int(found[0].removeprefix(found[1]))


def _write_limit(paths: Paths, project: str, tokens: int) -> None:
    file = paths.own_projects / project / PROJECT_FILE
    text, count = LIMIT_LINE.subn(rf"\g<1>{tokens}", file.read_text(encoding="utf-8"))
    assert count == 1, f"{project}: {count} lines set the length of an answer, and one is expected"
    partial = file.with_suffix(".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(file)
