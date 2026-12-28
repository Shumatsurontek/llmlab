"""Applies the current scoring rule of a project to the answers already saved. No answer changes and no judge
runs. The scores made with an earlier rule stay in the database, under their own rule."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from studio import measure
from studio.db import dumps, transaction
from studio.projects import Project, list_projects


def bring_up_to_date(connection: sqlite3.Connection, projects: Path, *own: Path) -> None:
    for project in list_projects(projects, *own):
        with transaction(connection):
            for test in project.tests:
                _measurements(connection, project, test)
            _runs(connection, projects, project)


def _train_job(connection: sqlite3.Connection, entry: dict) -> str:
    if entry["variant"] != measure.TRAINED:
        return ""
    row = connection.execute(
        "SELECT outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'train'",
        (entry["pipeline_id"], entry["loop"]),
    ).fetchone()
    return json.loads(row["outputs"])["job"]


def _key(project: Project, test, entry: dict, train_job: str, rule: int) -> str:
    if entry["variant"] == measure.REFERENCE:
        return measure.reference_key(project, test, rule)
    return measure.key(
        project, model=entry["model"], test=test, name=entry["variant"], train_job=train_job, rule=rule
    )


def _measurements(connection: sqlite3.Connection, project: Project, test) -> None:
    """Only what its own rule still names. A score made with another prompt or test stays as it is."""
    rows = connection.execute(
        "SELECT key FROM measurements WHERE project = ? AND test = ? AND rule < ?",
        (project.id, test.id, project.rule_version),
    ).fetchall()
    for row in rows:
        entry = measure.find(connection, row["key"])
        train_job = _train_job(connection, entry)
        if _key(project, test, entry, train_job, entry["rule"]) != entry["key"]:
            continue
        saved = entry["answers"]
        metrics, answers = measure.grade_test(
            project,
            test,
            {
                "answers": [{name: answer[name] for name in ("answer", "finished")} for answer in saved],
                "meaning": [answer["meaning"] for answer in saved],
                "read": [answer.get("read", []) for answer in saved],
            },
        )
        measure.save(
            connection,
            _key(project, test, entry, train_job, project.rule_version),
            project=project.id,
            model=entry["model"],
            name=entry["variant"],
            test=test.id,
            pipeline_id=entry["pipeline_id"],
            loop=entry["loop"],
            judge=entry["judge"],
            metrics=metrics,
            answers=answers,
            seconds=entry["seconds"],
            timed=entry["timed"],
            rule=project.rule_version,
            at=entry["created_at"],
        )


def _runs(connection: sqlite3.Connection, projects: Path, project: Project) -> None:
    """What a run saved about its scores follows, with the earlier figures kept beside it."""
    rows = connection.execute(
        """SELECT s.rowid, s.pipeline_id, s.loop, s.name, s.outputs, p.config FROM steps s
           JOIN pipelines p ON p.id = s.pipeline_id
           WHERE p.project = ? AND s.status = 'done' AND s.name IN ('score', 'compare')
           ORDER BY s.pipeline_id, s.loop, s.name DESC""",
        (project.id,),
    ).fetchall()
    scored: dict[tuple[str, int], dict] = {}
    again: set[str] = set()
    for row in rows:
        outputs = json.loads(row["outputs"])
        if row["name"] == "score":
            if outputs["tests"] and outputs.get("test_rule", measure.FIRST_RULE) != project.rule_version:
                outputs = _rescored(connection, project, row, outputs)
                _write(connection, row["rowid"], outputs)
            if thought := _thought_again(connection, project, row, outputs):
                outputs = {**outputs, "tests": thought, "tests_cut": outputs["tests"]}
                _write(connection, row["rowid"], outputs)
                again.add(row["pipeline_id"])
            scored[row["pipeline_id"], row["loop"]] = outputs
        elif outputs and (
            row["pipeline_id"] in again or outputs.get("rule", measure.FIRST_RULE) != project.rule_version
        ):
            loops = [scored[row["pipeline_id"], loop] for loop in range(1, row["loop"] + 1)]
            _write(
                connection,
                row["rowid"],
                {
                    **measure.comparison(
                        connection, projects, project, loops, chosen=measure.how_chosen(outputs["tests"][0])
                    ),
                    "general": outputs["general"],
                    "before": outputs,
                },
            )


def _rescored(connection: sqlite3.Connection, project: Project, row: sqlite3.Row, outputs: dict) -> dict:
    train_job = _train_job(connection, {**dict(row), "variant": measure.TRAINED})
    model = json.loads(row["config"])["model"]
    return {
        **outputs,
        "tests": {
            test.id: {
                name: measure.key(
                    project,
                    model=model,
                    test=test,
                    name=name,
                    train_job=train_job if name == measure.TRAINED else "",
                    rule=project.rule_version,
                )
                for name in outputs["tests"][test.id]
            }
            for test in project.tests
        },
        "test_rule": project.rule_version,
        "tests_before": outputs["tests"],
    }


def _thought_again(connection: sqlite3.Connection, project: Project, row: sqlite3.Row, outputs: dict) -> dict:
    """The prompt with thinking, once it has been measured again without the cut. Empty when nothing moves."""
    model = json.loads(row["config"])["model"]
    moved, tests = False, {}
    for test in project.tests:
        used = dict(outputs["tests"].get(test.id, {}))
        same = {
            "model": model,
            "test": test,
            "name": "thinking",
            "train_job": "",
            "rule": project.rule_version,
        }
        cut, whole = (measure.key(project, **same, cut_after_thinking=how) for how in (True, False))
        if used.get("thinking") == cut and "thinking" not in measure.baselines(project, model):
            del used["thinking"]
            moved = True
        elif used.get("thinking") == cut != whole:
            if measure.find(connection, whole) is None:
                return {}
            used["thinking"], moved = whole, True
        if used:
            tests[test.id] = used
    return tests if moved else {}


def _write(connection: sqlite3.Connection, rowid: int, outputs: dict) -> None:
    connection.execute("UPDATE steps SET outputs = ? WHERE rowid = ?", (dumps(outputs), rowid))
