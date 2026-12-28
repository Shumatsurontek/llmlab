from __future__ import annotations

import hashlib
import inspect
import json

import pytest
from studio.db import dumps, transaction
from studio.errors import StudioError
from studio.rescore import bring_up_to_date

from studio import catalogue, library, measure
from studio.projects import load_project

MODEL = catalogue.MODELS[0].id
FROZEN_RULE = (2, "037b24a3bb1f9cad")


@pytest.fixture
def project(paths):
    return load_project(paths.projects, "emoji")


@pytest.fixture
def scored(studio, project):
    """A finished run as the first rule left it: the judge accepted a wrong number of the trained model."""
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    studio.as_before_the_choice(pipeline_id)
    connection = studio.connection
    test = next(test for test in project.tests if test.id == project.main_test)
    number = next(i for i, row in enumerate(test.rows) if row["reference"] == "7️⃣")
    outputs = {name: studio.step(pipeline_id, name, loop=1)["outputs"] for name in ("score", "compare")}
    train_job = studio.step(pipeline_id, "train", loop=1)["outputs"]["job"]
    old = {}
    with transaction(connection):
        for name, key in outputs["score"]["tests"][test.id].items():
            entry = measure.find(connection, key)
            answers = entry["answers"]
            if name == measure.TRAINED:
                answers[number] |= {"answer": "9️⃣", "meaning": 1.0, "read": ["seven", "seven"]}
            metrics, answers = measure.grade(
                project,
                measure.questions(test),
                answers,
                [answer["meaning"] for answer in answers],
                [answer["read"] for answer in answers],
            )
            old[name] = measure.key(
                project,
                model=entry["model"],
                test=test,
                name=name,
                train_job=train_job if name == measure.TRAINED else "",
                rule=measure.FIRST_RULE,
            )
            connection.execute("DELETE FROM measurements WHERE key = ?", (key,))
            measure.save(
                connection,
                old[name],
                project=project.id,
                model=entry["model"],
                name=name,
                test=test.id,
                pipeline_id=entry["pipeline_id"],
                loop=entry["loop"],
                judge=entry["judge"],
                metrics=metrics,
                answers=answers,
                seconds=entry["seconds"],
                timed=entry["timed"],
                rule=measure.FIRST_RULE,
                at=entry["created_at"],
            )
        del outputs["score"]["test_rule"], outputs["compare"]["rule"]
        for name, value in outputs.items():
            connection.execute(
                "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = ? AND loop = 1",
                (dumps(value), pipeline_id, name),
            )
    return studio, pipeline_id, test, number, old


def _trained(compared: dict, test: str) -> dict:
    rows = next(entry for entry in compared["tests"] if entry["id"] == test)["rows"]
    return next(row for row in rows if row["name"] == measure.TRAINED)


def test_a_wrong_number_that_the_judge_accepted_loses_its_point_and_the_old_score_stays(scored, project):
    studio, pipeline_id, test, number, old = scored
    bring_up_to_date(studio.connection, studio.paths.projects)
    keys = studio.step(pipeline_id, "score", loop=1)["outputs"]["tests"][test.id]
    before, after = (measure.find(studio.connection, found["trained"]) for found in (old, keys))
    assert (before["rule"], after["rule"]) == (1, project.rule_version)
    assert (before["answers"][number]["share"], after["answers"][number]["share"]) == (1, 0)
    assert [row["answer"] for row in before["answers"]] == [row["answer"] for row in after["answers"]]


def test_a_finished_comparison_follows_the_rule_and_keeps_its_earlier_figures(scored, project):
    studio, pipeline_id, test, *_ = scored
    bring_up_to_date(studio.connection, studio.paths.projects)
    compared = studio.step(pipeline_id, "compare", loop=1)["outputs"]
    now, main = _trained(compared, test.id)["metrics"], project.main_metric
    assert compared["rule"] == project.rule_version
    assert compared["before"]["tests"]
    assert compared["loops"][0]["score"] == now[main]
    assert any(
        "Numbers are now compared exactly" in line
        for line in library.corrections(studio.connection, studio.paths, studio.project, pipeline_id, 1)
    ) == (now[main] != _trained(compared["before"], test.id)["metrics"][main])


def test_applying_the_rule_twice_changes_nothing_more(scored):
    studio, pipeline_id, *_ = scored
    states = []
    for _ in range(2):
        bring_up_to_date(studio.connection, studio.paths.projects)
        kept = studio.connection.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
        states.append((kept, json.dumps(studio.step(pipeline_id, "compare", loop=1)["outputs"])))
    assert states[0] == states[1]


def test_two_rules_never_meet_in_one_comparison(scored, project):
    studio, pipeline_id, test, _, old = scored
    bring_up_to_date(studio.connection, studio.paths.projects)
    keys = studio.step(pipeline_id, "score", loop=1)["outputs"]["tests"][test.id]
    with pytest.raises(StudioError, match="same rule"):
        library.against(studio.connection, keys["trained"], old["thinking"])
    shown = [
        entry["tests"][test.id]["key"]
        for entry in library.benchmark(studio.connection, studio.paths, project)["lines"]
        if test.id in entry["tests"]
    ]
    assert shown and not set(shown) & set(old.values())


def test_a_new_rule_gives_a_score_another_name(project):
    test = project.tests[0]
    names = {
        measure.key(project, model=MODEL, test=test, name="prompt", train_job="", rule=rule)
        for rule in (measure.FIRST_RULE, 2, 3)
    }
    assert len(names) == 3


def test_the_scoring_rule_is_frozen_with_its_version(project):
    """A change in how answers score needs a new `rule_version` in project.toml, and then a new pin here."""
    parts = ("score", "settled", "_number", "_form", "_loops", "split")
    task = project.score.__globals__
    source = "".join(inspect.getsource(task[name]) for name in parts) + inspect.getsource(measure.settle)
    source += repr([task[name] for name in ("LOOP_RUN", "MAX_CYCLE", "KEYCAP_TAIL")])
    assert (project.rule_version, hashlib.sha256(source.encode()).hexdigest()[:16]) == FROZEN_RULE
