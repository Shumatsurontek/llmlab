from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from studio.db import transaction
from studio.errors import StudioError
from studio.forms import sql
from studio.pilot import PILOTS
from studio.pipeline import proposing

from studio import engine, library, measure, tools
from studio.projects import list_projects, load_project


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


def test_beside_each_score_claude_reads_what_a_limit_of_the_studio_did_to_it(studio, monkeypatch):
    def ends_as_sql(project, name, answers):
        return counted(replace(project, form=replace(project.form, filled=sql.filled)), name, answers)

    counted, seen, stand_in = measure.filled, [], PILOTS["stand-in"]
    propose, field = stand_in.propose, "limit_of_the_studio"
    monkeypatch.setattr(measure, "filled", ends_as_sql)
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    studio.choose_prompt(best="grammar", fast="grammar")
    studio.score_every_prompt()
    who = {"connection": studio.connection, "paths": studio.paths}
    who |= {"project": studio.project, "writer": "stand-in"}
    before = tools.Desk(**who)
    assert field not in json.dumps(tools.overview(before)), "nothing is said when no limit played a part"

    main, limit = studio.project.main_test, studio.project.answer["max_tokens"]
    scored = studio.step(pipeline_id, "score", loop=1)["outputs"]
    stopped = {"answer": "SELECT " + "a" * sql.FORCED_CHARS}
    for name, finished in ((measure.TRAINED, False), ("grammar", True)):
        entry = measure.find(studio.connection, scored["tests"][main][name])
        told = [{**answer, **stopped, "finished": finished} for answer in entry["answers"]]
        studio.connection.execute(
            "UPDATE measurements SET answers = ? WHERE key = ?", (json.dumps(told), entry["key"])
        )
    aside = scored["validation"]["answers"]
    scored["validation"]["answers"] = [{**answer, "finished": False} for answer in aside]
    studio.connection.execute(
        "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'score'",
        (json.dumps(scored), pipeline_id),
    )
    said, total = f"answers were cut at {limit} pieces of text and count as wrong.", len(told)
    cut, cut_aside = f"{total} {said}", f"{len(aside)} {said}"
    ran_on = f"{total} answers ran on to the end of the forced format, so its score may be too low."
    grammar = measure.label(studio.project, "grammar")

    desk = tools.Desk(**who)
    first = tools.overview(desk)
    assert first["versions_newest_first"][0][field] == cut
    assert [best[field] for best in first["best_prompt_measured_for_each_original_model"].values()] == [
        ran_on
    ]
    version = tools.look(desk, {"tool": "version", "version": 1, "other": 0}).found
    decides = {test["decides_which_version_is_better"]: test.get(field) for test in version["on_the_tests"]}
    assert decides == {True: cut, False: None}
    assert version["on_messages_kept_aside"][field] == cut_aside

    monkeypatch.setattr(
        stand_in, "propose", lambda evidence, **rest: seen.append(evidence) or propose(evidence, **rest)
    )
    pipeline = studio.pipeline(pipeline_id)
    proposing.propose(
        engine.context_for(studio.connection, studio.paths, studio.trainer, pipeline, "propose")
    )
    variants = next(test["variants"] for test in seen[0]["tests"] if test["is_main"])
    assert {name: row[field] for name, row in variants.items() if field in row} == {
        measure.label(studio.project, measure.TRAINED): cut,
        grammar: ran_on,
    }
    assert seen[0]["validation_scores"][field] == cut_aside


def test_claude_never_gets_two_times_that_were_measured_in_two_ways(studio, monkeypatch):
    seen, stand_in = [], PILOTS["stand-in"]
    propose, asked = stand_in.propose, "seconds_for_all_questions"
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    studio.score_every_prompt()
    monkeypatch.setattr(
        stand_in, "propose", lambda evidence, **rest: seen.append(evidence) or propose(evidence, **rest)
    )
    who = {"connection": studio.connection, "paths": studio.paths}
    who |= {"project": studio.project, "writer": "stand-in"}

    def told() -> tuple[dict, dict, dict]:
        first = tools.overview(tools.Desk(**who))
        context = (studio.connection, studio.paths, studio.trainer, studio.pipeline(pipeline_id), "propose")
        proposing.propose(engine.context_for(*context))
        (best,) = first["best_prompt_measured_for_each_original_model"].values()
        return first["versions_newest_first"][0], best, seen[-1]["tests"][0]["variants"]

    version, best, variants = told()
    assert isinstance(best["seconds_per_answer"], float)
    assert all(isinstance(row[asked], float) for row in variants.values())
    studio.connection.execute(
        "UPDATE measurements SET timed = ? WHERE variant = 'trained'", (measure.TO_THE_END,)
    )
    version, best, variants = told()
    assert isinstance(version["seconds_per_answer"], float)
    assert best["seconds_per_answer"] == measure.TIMED_APART
    own = variants.pop(measure.label(studio.project, measure.TRAINED))
    assert isinstance(own[asked], float)
    assert {row[asked] for row in variants.values()} == {measure.TIMED_APART}


def test_the_comparison_names_the_best_baseline_with_and_without_thinking(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    studio.score_every_prompt()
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
    studio.score_every_prompt()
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
    studio.score_every_prompt()
    outputs = studio.step(pipeline_id, "compare", loop=1)["outputs"]
    main = next(test for test in outputs["tests"] if test["id"] == outputs["main_test"])
    main["versus"]["certain"] = not main["versus"]["certain"]
    outputs["general"]["original"] = 0.01
    with transaction(studio.connection):
        studio.connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'compare'",
            (json.dumps(outputs), pipeline_id),
        )
    said = library.corrections(studio.connection, studio.paths, studio.project, pipeline_id, 1)
    late = [line for line in said if line.startswith("This was written before the best prompt was known")]
    assert len(late) == 2, "one for each test"
    found = [line for line in said if line not in late]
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
    studio.advance(studio.to_training())
    for told in seen[0]["tests"]:
        assert told["compared_so_far"].endswith(measure.NOT_YET) and "best_baseline" not in told
        assert "points" not in json.dumps({**told, "variants": {}}).replace("in_points", "points"), "no gap"
    studio.score_every_prompt()
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    compared = studio.step(pipeline_id, "compare", loop=1)["outputs"]
    for told, test in zip(seen[1]["tests"], compared["tests"], strict=True):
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


def test_inside_a_sentence_the_test_of_each_use_case_is_named_as_on_the_pages(paths):
    shipped = [test.name for project in list_projects(paths.projects) for test in project.tests]
    imported = ["Dataset test", "Private test", "GSM8K"]
    assert {name: measure.lower(name) for name in [*shipped, *imported]} == {
        "First test": "first test",
        "Harder test": "harder test",
        "MASSIVE test, in French": "MASSIVE test, in French",
        "Spider test": "Spider test",
        "Renamed tables": "renamed tables",
        "Tool call test": "tool call test",
        "Dataset test": "dataset test",
        "Private test": "private test",
        "GSM8K": "GSM8K",
    }, "a new test must be added here, as a dataset or as a common name"
    assert [measure.lower(text) for text in ("", "A test", "Spiders")] == ["", "a test", "spiders"]
    page = (paths.projects.parent / "web/lib/format.ts").read_text(encoding="utf-8")
    assert f"|{measure.PROPER.pattern})/u" in page, (
        "the pages and the server keep the capitals of the same names"
    )
    whole = re.compile(r"""(?:test|main|first|now)(?:\.name|\[["']name["']\])\.lower\(\)""")
    sources = Path(measure.__file__).parent.rglob("*.py")
    lowered = [
        line.strip()
        for path in sources
        for line in path.read_text("utf-8").splitlines()
        if whole.search(line)
    ]
    assert [line for line in lowered if not line.startswith("named=")] == [], "only a search ignores capitals"
