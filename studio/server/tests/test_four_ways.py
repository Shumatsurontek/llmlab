"""Questions with choices are asked four times, once with the right answer at each letter."""

import hashlib
import json
import random
import re

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.benchmarks import offered, results
from studio.db import dumps
from test_benchmarks import another, ask, rows, table, work

from studio import advice, catalogue, library, measure, saphira, tools
from studio.projects import load_project

CHOICES = [benchmark for benchmark in offered.EVERY if benchmark.kind == "choice"]
WRITTEN = [benchmark for benchmark in offered.EVERY if benchmark.kind in ("number", "rules")]
MODEL = "LiquidAI/LFM3-1.7B"


@pytest.fixture
def trained(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    return pipeline_id


def letters(*given: str) -> list[dict]:
    return [{"answer": letter, "finished": True} for letter in given]


def shares(*values: float) -> list[dict]:
    return [{"share": value} for value in values]


@pytest.mark.parametrize("benchmark", CHOICES, ids=lambda one: one.id)
def test_each_right_answer_stands_once_at_every_letter(paths, benchmark):
    asked, held = offered.task(paths.projects, benchmark), offered.rows(paths.projects, benchmark)
    assert len(asked["questions"]) == 4 * len(held)
    for at, row in enumerate(held):
        right = row["options"][offered.LETTERS.index(row["right"])]
        named = offered.right_letters(benchmark, row)
        assert sorted(named) == list(offered.LETTERS)
        for turn, letter in enumerate(named):
            prompt = asked["questions"][4 * at + turn]["prompt"]
            assert f"\n{letter}. {right}\n" in prompt
            assert all(option in prompt for option in row["options"])


def test_a_model_that_always_says_the_same_letter_gets_a_quarter_and_no_more():
    row = {"question": "q", "options": ["w", "x", "y", "z"], "right": "C"}
    for letter in offered.LETTERS:
        (graded,) = offered.grade(offered.GENERAL, (row,), letters(*letter * 4))
        assert graded["share"] == 0.25 and sorted(graded["given"]) == list(offered.LETTERS)
    (knows,) = offered.grade(offered.GENERAL, (row,), letters(*offered.right_letters(offered.GENERAL, row)))
    assert (knows["share"], knows["answer"], knows["why"]) == (1.0, "C", "")
    (mostly,) = offered.grade(offered.GENERAL, (row,), letters("C", "B", "A", "A"))
    assert (mostly["share"], mostly["given"], mostly["why"]) == (
        0.75,
        ["C", "C", "C", "D"],
        "Right 3 times in 4",
    )


def test_four_placements_of_one_question_are_one_question(studio, trained):
    general = next(row for row in table(studio, trained)["rows"] if row["id"] == measure.GENERAL_TEST)
    held = measure.find(
        studio.connection,
        measure.general_key(studio.paths.projects, model=MODEL, train_job=""),
    )
    assert general["questions"] == len(held["answers"]) == 200, "800 answers, and still 200 questions"
    low, high = measure.interval(200 * general["before"]["score"], 200)
    assert (general["before"]["low"], general["before"]["high"]) == pytest.approx((low, high))


def test_asking_four_times_what_never_changes_makes_no_gap_look_surer():
    draw = random.Random(3)
    before = [float(draw.random() < 0.8) for _ in range(200)]
    after = [float(draw.random() < 0.7) for _ in range(200)]
    row = {"question": "q", "options": ["w", "x", "y", "z"], "right": "A"}

    def in_every_place(knows: float) -> dict:
        given = offered.right_letters(offered.GENERAL, row if knows else {**row, "right": "B"})
        return offered.grade(offered.GENERAL, (row,), letters(*given))[0]

    once = measure.versus(shares(*after), shares(*before))
    four = measure.versus(*([in_every_place(knows) for knows in side] for side in (after, before)))
    assert four == once, "the four placements agree, so they bring nothing"
    wrongly = measure.versus(shares(*after * 4), shares(*before * 4))
    assert wrongly["high"] - wrongly["low"] < 0.55 * (once["high"] - once["low"]), (
        "counted as 800 questions, the same answers would look twice as sure"
    )


def test_a_gap_that_can_go_unseen_is_never_nothing_and_grows_with_the_checks():
    level = shares(*[1.0] * 200)
    assert measure.versus(level, level)["detectable"] == pytest.approx(2.8 / 200, abs=1e-4)
    moved = shares(*[0.75] * 40, *[1.0] * 160)
    reach = [measure.versus(moved, level, checks=checks)["detectable"] for checks in (1, 2, 5)]
    assert reach == sorted(set(reach))
    flipped = shares(*[0.0] * 9, *[1.0] * 191)
    assert measure.versus(flipped, level)["detectable"] == pytest.approx(2.8 * 3 / 200, abs=1e-4)
    assert measure.unseen(0.0412) == "A gap under 5 points can go unseen"
    assert measure.unseen(0.01) == "A gap under 1 point can go unseen"
    assert measure.unseen(0.0) == "A gap under 1 point can go unseen"


def before_the_change(projects, benchmark, train_job: str) -> str:
    """The key that the studio computed until 27 December 2026, written again from its code of that day."""
    held, shown = (read(projects, benchmark) for read in (offered.rows, offered.shown))
    weights = [MODEL, catalogue.model(MODEL).revision, train_job]
    put = {
        "id": benchmark.id,
        "kind": benchmark.kind,
        "variant": offered.PLAIN,
        "sampling": {**offered.SAMPLING, "max_tokens": benchmark.most_tokens},
        "questions": [{"prompt": offered.asked(benchmark, row), "history": []} for row in held],
        "shown": [[offered.asked(benchmark, row), row["right"]] for row in shown],
    }
    parts = (
        [*weights, benchmark.id, [list(shown), list(held)]]
        if benchmark is offered.GENERAL
        else [*weights, put, list(held), 1]
    )
    return hashlib.sha256(dumps(parts).encode()).hexdigest()[:20]


@pytest.mark.parametrize("benchmark", [*CHOICES, *WRITTEN], ids=lambda one: one.id)
def test_what_was_measured_before_is_still_found_and_named_apart(paths, benchmark):
    named = {"model": MODEL, "train_job": "job"}
    old = before_the_change(paths.projects, benchmark, "job")
    assert offered.key(paths.projects, benchmark, **named, asked_by=offered.ONCE) == old
    assert (offered.key(paths.projects, benchmark, **named) == old) is (benchmark in WRITTEN), (
        "a written benchmark is asked as before, so nothing is measured again"
    )


def grown_old(studio, *names: str, shares: tuple[float, float] = (0.74, 0.62)) -> None:
    """These benchmarks as the studio kept them before: each question asked once, for every model."""
    projects = studio.paths.projects
    for name in names:
        benchmark = offered.one(name)
        for row in studio.connection.execute(
            "SELECT * FROM measurements WHERE test = ? AND rule = ?",
            (results.name_of(benchmark), offered.FOUR_WAYS),
        ).fetchall():
            job = ""
            if row["pipeline_id"]:
                outputs = library.outputs(studio.connection, row["pipeline_id"], row["loop"])
                job = outputs["train"]["job"]
            share = shares[bool(job)]
            held = offered.rows(projects, benchmark)
            answers = [
                {"answer": "", "finished": True, "share": float(at < share * len(held)), "why": ""}
                for at in range(len(held))
            ]
            general = benchmark is offered.GENERAL
            studio.connection.execute(
                "UPDATE measurements SET key = ?, rule = 1, metrics = ?, answers = ?, seconds = ?"
                " WHERE key = ?",
                (
                    offered.key(
                        projects, benchmark, model=row["model"], train_job=job, asked_by=offered.ONCE
                    ),
                    json.dumps({"general": share} if general else {"share": share, "studied": []}),
                    json.dumps([] if general else answers),
                    0.0 if general else 8.0,
                    row["key"],
                ),
            )


def test_an_old_measure_says_so_and_is_offered_again_with_its_time(studio, trained):
    ask(studio, trained, "belebele", "gsm8k")
    work(studio)
    assert table(studio, trained)["again"] is None
    grown_old(studio, measure.GENERAL_TEST, "belebele")
    told, found = table(studio, trained), rows(studio, trained)
    assert found[measure.GENERAL_TEST]["once"] and found["belebele"]["once"] and not found["gsm8k"]["once"]
    assert found[measure.GENERAL_TEST]["after"]["score"] == pytest.approx(0.62), "its own two scores stay"
    assert told["again"]["wanted"] == [measure.GENERAL_TEST, "belebele"]
    assert told["again"]["said"].startswith("General questions and reading in French: measured the old way")
    assert told["again"]["seconds"] >= 2 * 200 * 4 * 0.05, (
        "the time counts both models and the four placements"
    )
    assert not {"belebele", measure.GENERAL_TEST} & {entry["id"] for entry in told["left"]}


def test_measured_again_the_old_scores_leave_the_page_and_the_original_is_asked_once(studio, trained):
    ask(studio, trained, "belebele")
    work(studio)
    second = another(studio)
    studio.advance(second)
    ask(studio, second, "belebele")
    work(studio)
    grown_old(studio, measure.GENERAL_TEST, "belebele")
    for pipeline_id in (trained, second):
        ask(studio, pipeline_id, *table(studio, pipeline_id)["again"]["wanted"])
        work(studio)
        found = rows(studio, pipeline_id)
        assert table(studio, pipeline_id)["again"] is None
        assert not any(found[name]["once"] for name in ("belebele", measure.GENERAL_TEST))
    kept = studio.connection.execute(
        "SELECT test, COUNT(*) AS n FROM measurements WHERE variant = 'original' AND rule = 2"
        " AND test IN ('arc-easy', 'benchmark:belebele') GROUP BY test"
    ).fetchall()
    assert {row["test"]: row["n"] for row in kept} == {"benchmark:belebele": 1, measure.GENERAL_TEST: 1}


def test_a_new_score_is_never_set_against_an_old_one(studio, trained):
    ask(studio, trained, "belebele")
    work(studio)
    version = library.models(studio.connection, studio.paths, studio.project)[0]
    benchmark = offered.one("belebele")
    today = results.pair(studio.connection, studio.paths, version, benchmark)
    grown_old(studio, "belebele")
    for subject in ("original", "trained"):
        entry = today[0][subject]
        measure.save(
            studio.connection,
            entry["key"],
            **{name: entry[name] for name in ("project", "model", "test", "pipeline_id", "loop", "judge")},
            **{name: entry[name] for name in ("metrics", "answers", "seconds", "timed", "rule")},
            name=entry["variant"],
            at=entry["created_at"],
        )
        found, once = results.pair(studio.connection, studio.paths, version, benchmark)
        assert len({entry["rule"] for entry in found.values()}) == 1
        assert once is (subject == "original"), "one new side alone changes nothing"


def test_the_benchmark_page_shows_every_version_asked_one_way(studio, trained):
    second = another(studio)
    studio.advance(second)
    grown_old(studio, measure.GENERAL_TEST)

    def page():
        found = library.benchmark(studio.connection, studio.paths, studio.project)
        return found["general"], {line["version"]: line for line in found["lines"] if "version" in line}

    general, lines = page()
    assert general["once"] and all(line["general"] == pytest.approx(0.62) for line in lines.values())
    ask(studio, second, measure.GENERAL_TEST)
    work(studio)
    general, lines = page()
    assert not general["once"]
    assert (lines[1]["general"], lines[1]["general_old"]) == (None, True), "it waits for its new measure"
    assert lines[2]["general"] is not None and not lines[2]["general_old"]


def test_saphira_and_claude_get_no_figure_measured_the_old_way(studio, trained):
    ask(studio, trained, "belebele", "gsm8k")
    work(studio)
    grown_old(studio, measure.GENERAL_TEST, "belebele", shares=(0.743, 0.417))
    desk_ = tools.Desk(
        connection=studio.connection, paths=studio.paths, project=studio.project, writer="claude"
    )
    line = desk_.trained()[1]
    _, told = tools._version(desk_, tools.Read(tool="version", version=1, other=0))
    elsewhere = told["other_benchmarks"]["scores"]
    old = [one for one in elsewhere if "measured_the_old_way" in one]
    assert len(old) == 1 and len(elsewhere) == 2, "only the one with choices was asked the old way"
    overview = tools.overview(desk_)["versions_newest_first"][0]["real_loss"]
    said = json.dumps([told["general_questions"], old, told["real_loss"], overview, line["lost"]])
    assert not {"74", "41", "42"} & set(re.findall(r"\d+", said))
    assert told["general_questions"]["gap_is_real"] is True, "the loss itself is still told"
    assert "General questions scored lower, measured the old way" in line["lost"]["fell"]
    text = " ".join(row["text"] for row in advice.reading(desk_, 1)["rows"])
    assert "each question asked once" in text


def test_an_old_figure_never_comes_back_through_an_earlier_answer(studio, trained):
    before = {"lead": "General questions fell by 9.5 points.", "text": "", "rows": [], "next": []}
    turn = {"question": "What did it lose?", "about": {}, "answer": before}
    then = [{"title": "Read version 1: settings, curve and scores"}]
    assert saphira._said({**turn, "looked": then})["your_answer"] == saphira.ASKED_ONCE

    ask(studio, trained, "belebele")
    work(studio)
    grown_old(studio, measure.GENERAL_TEST, "belebele")
    desk = tools.Desk(
        connection=studio.connection, paths=studio.paths, project=studio.project, writer="claude"
    )
    drawn = advice.reading(desk, 1)
    assert drawn["general"]["before"], "the page still draws the old measure"
    now, _ = tools._version(desk, tools.Read(tool="version", version=1, other=0))
    written = {"lead": "It scores lower.", "reading": drawn}
    said = saphira._said({**turn, "answer": written, "looked": [{"title": now}]})
    assert said["your_answer"] == {"lead": "It scores lower.", "reading": 1}


def test_could_be_chance_always_says_what_it_can_miss(studio, trained):
    ask(studio, trained, "mmlu")
    work(studio)
    told = table(studio, trained)
    unsure = [row for row in told["rows"] if not row["gap"]["certain"]]
    assert unsure
    for row in unsure:
        assert row["meaning"]["more"] == measure.unseen(row["gap"]["detectable"])


def test_the_page_measures_general_questions_again_and_reads_every_letter(studio, trained):
    grown_old(studio, measure.GENERAL_TEST)
    app = create_app(studio.paths, studio.trainer, None, with_worker=False)
    with TestClient(app, base_url="http://127.0.0.1", headers={"origin": "http://127.0.0.1"}) as page:
        place = f"/api/pipelines/{trained}/loops/1/checks"
        assert "not kept" in page.get(f"{place}/{measure.GENERAL_TEST}").text
        assert page.post(place, json={"wanted": page.get(place).json()["again"]["wanted"]}).status_code == 200
        work(studio)
        read = page.get(f"{place}/{measure.GENERAL_TEST}").json()
    assert len(read["rows"]) == 200 and len(read["rows"][0]["after"]["given"]) == 4


def test_a_run_scored_before_keeps_what_its_proposal_was_told(studio, trained):
    grown_old(studio, measure.GENERAL_TEST)
    outputs = studio.step(trained, "compare")["outputs"]
    old = {name: value for name, value in outputs["general"].items() if name not in ("gap", "asked_by")}
    old |= {"original": 0.74, "trained": 0.62}
    studio.connection.execute(
        "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'compare'",
        (json.dumps({**outputs, "general": old}), trained),
    )

    def corrected():
        return library.corrections(studio.connection, studio.paths, studio.project, trained, 1)

    assert not any("general questions" in one for one in corrected())
    ask(studio, trained, measure.GENERAL_TEST)
    work(studio)
    assert not any("general questions" in one for one in corrected()), (
        "asking four times is another measure, not a correction"
    )


def test_the_time_of_an_old_measure_is_not_the_time_of_a_new_one(studio, trained):
    ask(studio, trained, "belebele")
    work(studio)
    grown_old(studio, "belebele")
    told = results.estimate(studio.connection, studio.paths, MODEL)["belebele"]
    assert not told["measured"] and told["seconds"] == 40 and told["original_seconds"] == 40


def test_before_a_run_four_placements_promise_a_smaller_gap(paths):
    held = {one["id"]: one for one in results.always(paths.projects, load_project(paths.projects, "emoji"))}
    assert 0.04 < held[measure.GENERAL_TEST]["smallest_gap"] < 0.05
    assert results.before_a_run(offered.one("gsm8k"), 200) > 0.12, "a written answer is asked once"
