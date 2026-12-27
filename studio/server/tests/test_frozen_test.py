"""A frozen test says where a version stands. It never chooses the next settings or examples."""

from __future__ import annotations

import json
import re

import pytest
from studio.errors import Refused
from studio.examples import STAND_IN
from studio.pilot import PILOTS
from studio.pipeline.figures import by_topic
from studio.pipeline.proposing import KEPT_ASIDE

from studio import engine, library, measure, pilot, saphira, tools

TEST_FIELDS = ("on_the_tests", "tests")


@pytest.fixture
def detailed(studio, monkeypatch) -> str:
    """A finished run with its scores and its proposal."""
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    return pipeline_id


def kinds(studio) -> set[str]:
    found = {kind for test in studio.project.tests for kind in {row["cat"] for row in test.rows}}
    return found | {studio.project.categories[kind] for kind in found}


def about_tests(value) -> list:
    """Every part of an answer that speaks of a test, wherever it is."""
    if isinstance(value, list):
        return [part for item in value for part in about_tests(item)]
    if not isinstance(value, dict):
        return []
    own = [value[name] for name in TEST_FIELDS if name in value]
    return own + [
        part for name, item in value.items() if name not in TEST_FIELDS for part in about_tests(item)
    ]


def names_in(value) -> set[str]:
    if isinstance(value, dict):
        return {str(name) for name in value} | {name for item in value.values() for name in names_in(item)}
    if isinstance(value, list):
        return {name for item in value for name in names_in(item)}
    return {value} if isinstance(value, str) else set()


def test_no_tool_returns_a_test_score_by_type(studio, detailed, monkeypatch):
    def told(*_):
        raise AssertionError("a tool of Saphira asked for test scores by type")

    monkeypatch.setattr(measure, "by_category", told)
    desk = tools.Desk(
        connection=studio.connection, paths=studio.paths, project=studio.project, writer=STAND_IN
    )
    said = [tools.overview(desk)]
    said += [tools.look(desk, {"tool": name, "version": 1, "other": 0}).found for name in tools.TOOLS]
    parts = about_tests(said)
    assert parts, "she still learns where a version stands on the tests"
    for part in parts:
        assert not names_in(part) & kinds(studio), "a type of test message reached Saphira"


def test_the_proposal_reads_no_test_score_by_type(studio, monkeypatch):
    seen, stand_in = [], PILOTS["stand-in"]
    propose = stand_in.propose
    monkeypatch.setattr(
        stand_in, "propose", lambda evidence, **rest: seen.append(evidence) or propose(evidence, **rest)
    )
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    parts = about_tests(json.loads(json.dumps(seen[0])))
    assert parts and not names_in(parts) & kinds(studio)
    assert seen[0]["validation_by_type"]["score_by_type"], "it still reads the messages kept aside by type"
    assert studio.step(pipeline_id, "propose", loop=1)["inputs"]["chosen_on"] == KEPT_ASIDE


def test_the_instructions_name_no_field_that_is_gone():
    for text in (pilot.SYSTEM, saphira.SYSTEM):
        assert not re.search(r"score_by_category|only scores by type|validation_by_topic", text)


def forget_the_rule(studio, pipeline_id: str) -> None:
    studio.connection.execute(
        """UPDATE steps SET inputs = json_remove(inputs, '$.chosen_on')
           WHERE pipeline_id = ? AND name = 'propose'""",
        (pipeline_id,),
    )


def test_a_proposal_made_from_test_types_can_no_longer_be_accepted(studio, detailed):
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(detailed))
    assert offered is not None and not offered["refusal"]
    forget_the_rule(studio, detailed)
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(detailed))
    assert offered["refusal"] == engine.STEERED
    with pytest.raises(Refused, match="scores by type of a test"):
        engine.accept(
            studio.connection,
            studio.paths,
            detailed,
            claude_usd=offered["claude_usd"],
            new_examples=offered["new_examples"],
        )


def test_an_earlier_answer_that_used_test_types_is_not_repeated_to_her():
    answer = {"lead": "Alarms are the weakest at 64%.", "text": "", "rows": [], "next": []}
    old = {"title": f"{saphira.READ_TEST_TYPES} 2"}
    new = {"title": "Read version 2: its settings, curve and scores"}
    turn = {"question": "What is weak?", "about": {}, "answer": answer}
    assert "64%" not in json.dumps(saphira._said({**turn, "looked": [old]}))
    assert "64%" in json.dumps(saphira._said({**turn, "looked": [new]}))


def test_a_version_made_from_such_a_proposal_says_that_its_score_may_be_flattered(studio):
    pipeline_id = studio.to_training(loops=2)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"

    def said() -> dict[int, str]:
        lines = library.benchmark(studio.connection, studio.paths, studio.project)["lines"]
        return {line["version"]: line["flattered"] for line in lines if line["kind"] == measure.TRAINED}

    assert set(said().values()) == {""}
    forget_the_rule(studio, pipeline_id)
    assert said()[1] == ""
    assert re.search(r"its settings and \d+ of its \d+ examples come from a proposal", said()[2])


def answers(topic: str, right: int, wrong: int) -> list[dict]:
    return [{"topic": topic, "share": 1.0}] * right + [{"topic": topic, "share": 0.0}] * wrong


@pytest.mark.parametrize(
    ("alarms", "weak"),
    [((3, 1), []), ((2, 2), []), ((0, 4), ["alarms"]), ((8, 12), ["alarms"])],
)
def test_a_type_is_weak_only_when_enough_messages_kept_aside_say_so(alarms, weak):
    found = by_topic(answers("alarms", *alarms) + answers("lists", 38, 2))
    assert found["surely_weak_types"] == weak
    assert ("no_weak_type" in found) is (not weak)


def test_a_repeated_question_that_was_rejected_flatters_no_earlier_version(studio):
    pipeline_id = studio.to_training(loops=2)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    forget_the_rule(studio, pipeline_id)
    first = studio.connection.execute(
        "SELECT question FROM examples WHERE batch_id = ? AND status = 'approved' LIMIT 1",
        (f"{pipeline_id}-1",),
    ).fetchone()
    studio.connection.execute(
        """UPDATE examples SET question = ?, status = 'rejected' WHERE id =
           (SELECT MIN(id) FROM examples WHERE batch_id = ?)""",
        (first["question"], f"{pipeline_id}-2"),
    )
    lines = library.benchmark(studio.connection, studio.paths, studio.project)["lines"]
    assert next(line["flattered"] for line in lines if line.get("version") == 1) == ""


def test_the_home_page_plans_examples_only_for_a_type_that_is_surely_weak(studio):
    def answers(kind: str, right: int, of: int) -> list[dict]:
        return [{"topic": kind, "share": float(place < right)} for place in range(of)]

    weak, other = list(studio.project.topic_labels)[:2]
    few = answers(weak, 3, 5) + answers(other, 45, 50)
    many = answers(weak, 10, 40) + answers(other, 45, 50)
    assert library._weak_topics(few, studio.project) == []
    assert library._weak_topics(many, studio.project) == [weak]
