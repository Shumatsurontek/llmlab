from __future__ import annotations

import json

import pytest
from studio.db import transaction
from studio.errors import StudioError
from studio.pilot import PILOTS

from studio import library, measure
from studio.projects import load_project


def answers(better: int, worse: int, total: int) -> tuple[list[dict], list[dict]]:
    same = total - better - worse
    ours = [1.0] * better + [0.0] * worse + [1.0] * same
    theirs = [0.0] * better + [1.0] * worse + [1.0] * same
    return [{"share": share} for share in ours], [{"share": share} for share in theirs]


@pytest.mark.parametrize(
    ("better", "worse", "certain"),
    [
        (38, 17, True),
        (17, 38, True),
        (32, 18, True),
        (28, 19, False),
        (4, 0, False),
        (8, 0, True),
        (0, 0, False),
    ],
)
def test_a_gap_is_real_only_when_its_range_excludes_zero(better, worse, certain):
    found = measure.versus(*answers(better, worse, 150))
    assert found["certain"] is certain
    assert found["low"] < found["gain"] < found["high"]
    assert found["certain"] is not (found["low"] <= 0 <= found["high"])


def test_claude_reads_no_test_question_and_no_expected_answer(studio, monkeypatch):
    seen = []
    pilot = PILOTS["stand-in"]
    propose = pilot.propose
    monkeypatch.setattr(
        pilot, "propose", lambda evidence, **rest: seen.append(evidence) or propose(evidence, **rest)
    )
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    assert len(seen) == 1, "the run reached its proposal"
    text = json.dumps(seen[0], ensure_ascii=False)
    for test in load_project(studio.paths.projects, "emoji").tests:
        for row in test.rows:
            assert json.dumps(row["prompt"], ensure_ascii=False)[1:-1] not in text
    assert "score_by_category" not in text


def test_the_comparison_names_the_best_baseline_with_and_without_thinking(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    for test in studio.step(pipeline_id, "compare", loop=1)["outputs"]["tests"]:
        assert test["fast"] != "thinking"
        assert {"trained", test["best"], test["fast"]} == set(test["categories"])


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"share": 1.0, "why": [], "read": ["giraffe", "giraffe"]}, ("right", "Right")),
        (
            {"share": 0.0, "why": ["The meaning is wrong"], "read": ["crab", "crab"]},
            ("wrong", "Read as crab"),
        ),
        ({"share": 0.0, "why": ["The meaning is wrong"], "read": ["a", "b"]}, ("wrong", "Read as a or b")),
        ({"share": 0.5, "why": [], "read": ["giraffe", "crab"]}, ("half", "Unsure, also read as crab")),
        ({"share": 0.0, "why": ["Not only emoji: hi"], "read": ["giraffe"] * 2}, ("wrong", "Not only emoji")),
        ({"share": 0.0, "why": ["The meaning is wrong"]}, ("wrong", "The meaning is wrong")),
    ],
)
def test_the_reason_of_a_wrong_answer_is_what_the_judge_read(answer, expected):
    assert measure.outcome(answer, "giraffe") == expected


def test_solved_general_questions_are_not_among_the_asked_ones(studio):
    shown, asked = (read(studio.paths.projects) for read in (measure.general_shown, measure.general_rows))
    assert not {row["question"] for row in shown} & {row["question"] for row in asked}
    assert sorted(row["right"] for row in shown) == sorted("ABCD" * 2), "no letter is favoured"


def test_the_benchmark_ends_with_the_reference_answers(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    lines = library.benchmark(studio.connection, studio.paths, load_project(studio.paths.projects, "emoji"))[
        "lines"
    ]
    assert lines[-1]["kind"] == measure.REFERENCE
    assert lines[-1]["tests"].keys() == {"first", "second"}


def test_two_versions_are_compared_only_on_the_same_test(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    first, second = studio.step(pipeline_id, "compare", loop=1)["outputs"]["tests"]
    keys = {row["name"]: row["key"] for row in first["rows"]}
    found = library.against(studio.connection, keys["trained"], keys[first["best"]])
    assert found == first["versus"]
    with pytest.raises(StudioError):
        library.against(studio.connection, keys["trained"], second["rows"][0]["key"])


def test_a_proposal_names_what_was_corrected_after_it_was_written(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    assert library.corrections(studio.connection, studio.paths, studio.project, pipeline_id, 1) == []
    outputs = studio.step(pipeline_id, "compare", loop=1)["outputs"]
    main = next(test for test in outputs["tests"] if test["id"] == outputs["main_test"])
    main["versus"]["certain"] = not main["versus"]["certain"]
    outputs["general"]["original"] = 0.01
    with transaction(studio.connection):
        studio.connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'compare'",
            (json.dumps(outputs), pipeline_id),
        )
    found = library.corrections(studio.connection, studio.paths, studio.project, pipeline_id, 1)
    assert len(found) == 2
    assert "They said 1%" in found[0]
    assert "the best prompt" in found[1]


def test_claude_reads_scores_as_percentages_and_the_same_verdict_as_the_page(studio, monkeypatch):
    seen = []
    pilot = PILOTS["stand-in"]
    propose = pilot.propose
    monkeypatch.setattr(
        pilot, "propose", lambda evidence, **rest: seen.append(evidence) or propose(evidence, **rest)
    )
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    compared = studio.step(pipeline_id, "compare", loop=1)["outputs"]
    for told, test in zip(seen[0]["tests"], compared["tests"], strict=True):
        gap = told["trained_against_best_baseline"]
        assert gap["gap_is_real"] is test["versus"]["certain"]
        assert gap["gain_in_points"] == round(test["versus"]["gain"] * 100, 1)
        for row in test["rows"]:
            assert told["variants"][row["label"]]["success"] == round(row["metrics"]["success"] * 100, 1)


def test_a_small_fall_on_the_general_check_is_not_called_real():
    level = measure.apart(0.825, 0.83, 200)
    assert (level["gain"], level["certain"]) == (-0.005, False)
    assert level["low"] < level["gain"] < level["high"]
    assert measure.apart(0.60, 0.83, 200)["certain"] is True
