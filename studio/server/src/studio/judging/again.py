"""Reads every saved answer of a use case with other rules, then moves all its scores to them at once.

Two sets of rules never meet in one table: until the last answer is read, every page keeps the old scores."""

from __future__ import annotations

import json
import sqlite3

from studio import examples, measure
from studio.asked import before
from studio.config import Paths
from studio.db import dumps, now
from studio.judging import rules as judging
from studio.projects import Project


def _given(answers: list[dict]) -> list[dict]:
    return [{name: answer[name] for name in ("answer", "finished")} for answer in answers]


def steps(connection: sqlite3.Connection, project: Project, name: str) -> list[sqlite3.Row]:
    return connection.execute(
        """SELECT s.rowid, s.pipeline_id, s.loop, s.outputs, p.config FROM steps s
           JOIN pipelines p ON p.id = s.pipeline_id
           WHERE p.project = ? AND s.status = 'done' AND s.name = ? ORDER BY s.pipeline_id, s.loop""",
        (project.id, name),
    ).fetchall()


def scored(connection: sqlite3.Connection, project: Project) -> int:
    """How many versions already have a score."""
    return len(steps(connection, project, "score"))


def train_job(connection: sqlite3.Connection, row: sqlite3.Row) -> str:
    found = connection.execute(
        "SELECT outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'train'",
        (row["pipeline_id"], row["loop"]),
    ).fetchone()
    return json.loads(found["outputs"])["job"]


def moves(connection: sqlite3.Connection, new: Project) -> dict[str, tuple[str, str]]:
    """Each score in use, with its test and the name it takes under the new rules."""
    tests, named = {test.id: test for test in new.tests}, {}
    for row in steps(connection, new, "score"):
        model, job = json.loads(row["config"])["model"], train_job(connection, row)
        for test, names in json.loads(row["outputs"])["tests"].items():
            for name, old in names.items():
                key = measure.key(
                    new,
                    model=model,
                    test=tests[test],
                    name=name,
                    train_job=job if name == measure.TRAINED else "",
                    rule=new.rule_version,
                )
                named[old] = (test, key)
    return named


def _aside(paths: Paths, row: sqlite3.Row) -> list[dict]:
    return examples.kept_aside(paths.run_dir(row["pipeline_id"], row["loop"]))


def _aside_key(new: Project, row: sqlite3.Row) -> str:
    return f"aside-{row['pipeline_id']}-{row['loop']}-{judging.named(new.rules)}"


def tasks(connection: sqlite3.Connection, paths: Paths, new: Project) -> list[dict]:
    """The answers are the saved ones: no model writes again."""
    tests, made = {test.id: test for test in new.tests}, []
    for old, (test_id, key) in moves(connection, new).items():
        if key == old or measure.find(connection, key) is not None:
            continue
        entry, test = measure.find(connection, old), tests[test_id]
        if entry is None:
            continue
        made.append(
            {
                "key": key,
                "part": key,
                "read_as": key,
                "label": test.name,
                "variant": {"name": entry["variant"], "label": measure.label(new, entry["variant"])},
                "questions": measure.questions(test),
                "rows": [{"id": row["id"], "reference": row["reference"]} for row in test.rows],
                "given": _given(entry["answers"]),
            }
        )
    for row in steps(connection, new, "score"):
        rows, saved = _aside(paths, row), json.loads(row["outputs"])["validation"]
        made.append(
            {
                "key": _aside_key(new, row),
                "part": _aside_key(new, row),
                "read_as": _aside_key(new, row),
                "label": "messages kept aside",
                "variant": {"name": measure.TRAINED, "label": measure.TRAINED_LABEL},
                "questions": [{"prompt": one["question"], **before(one)} for one in rows],
                "rows": [{"id": index, "reference": one["answer"]} for index, one in enumerate(rows)],
                "given": _given(saved["answers"]),
            }
        )
    return [
        {
            **task,
            "variant": {**task["variant"], "trained": False},
            "rules": new.rules,
            "right": [row["reference"] for row in task["rows"]],
        }
        for task in made
    ]


def move(
    connection: sqlite3.Connection, paths: Paths, new: Project, read: dict[str, dict], judge: str
) -> None:
    """Inside the caller's transaction, so that a page sees all the old scores or all the new ones."""
    named, tests = moves(connection, new), {test.id: test for test in new.tests}
    for old, (test, key) in named.items():
        if key == old or key not in read:
            continue
        entry = measure.find(connection, old)
        metrics, answers = measure.grade_test(new, tests[test], read[key])
        measure.save(
            connection,
            key,
            project=new.id,
            model=entry["model"],
            name=entry["variant"],
            test=test,
            pipeline_id=entry["pipeline_id"],
            loop=entry["loop"],
            judge=judge,
            metrics=metrics,
            answers=answers,
            seconds=entry["seconds"],
            timed=entry["timed"],
            rule=new.rule_version,
            at=now(),
        )
    found: dict[tuple[str, int], dict] = {}
    for row in steps(connection, new, "score"):
        outputs = json.loads(row["outputs"])
        metrics, answers = measure.grade_aside(new, _aside(paths, row), read[_aside_key(new, row)])
        names = {
            test: {name: named[old][1] for name, old in used.items()}
            for test, used in outputs["tests"].items()
        }
        validation = {**outputs["validation"], "metrics": metrics, "answers": answers}
        outputs = {**outputs, "tests": names, "validation": validation}
        found[row["pipeline_id"], row["loop"]] = outputs
        write(connection, row, outputs)
    for row in steps(connection, new, "compare"):
        outputs = json.loads(row["outputs"])
        if outputs:
            loops = [found[row["pipeline_id"], loop] for loop in range(1, row["loop"] + 1)]
            chosen = measure.how_chosen(outputs["tests"][0])
            fresh = measure.comparison(connection, paths.projects, new, loops, chosen=chosen)
            write(
                connection,
                row,
                {**fresh, "general": outputs["general"], "before": outputs.get("before", outputs)},
            )


def write(connection: sqlite3.Connection, row: sqlite3.Row, outputs: dict) -> None:
    connection.execute("UPDATE steps SET outputs = ? WHERE rowid = ?", (dumps(outputs), row["rowid"]))
