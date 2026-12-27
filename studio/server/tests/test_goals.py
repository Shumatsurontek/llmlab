"""Where a model can gain points. The machine here is simulated: these tests prove the way, never a score."""

from __future__ import annotations

import json
import re

import pytest
from studio.benchmarks.results import smallest_gap
from studio.checks import Asked, normalise
from studio.errors import Refused

from studio import best_prompt, examples, goals, measure, prompt_check
from studio.projects import list_projects, load_project

MODEL = "Qwen/Qwen3-1.7B"
FRENCH, SQL = "french-requests", "sql"
HEADERS = {"origin": "http://127.0.0.1:4600"}


@pytest.fixture
def desk(studio):
    return (studio.connection, studio.paths, studio.trainer)


def of(view: dict, name: str) -> dict:
    return next(goal for goal in view["goals"] if goal["id"] == name)


def scored(desk, name: str, share: float) -> None:
    """A finished measure of the untrained model, as `prompt_check` keeps it."""
    connection, paths, _ = desk
    project = load_project(paths.projects, name)
    goals.bring_examples(connection, desk[2], project)
    rows = best_prompt.messages(connection, project, writer="stand-in")
    low, high = measure.interval(share * len(rows), len(rows))
    line = {"name": "examples", "label": "Examples", "score": share, "low": low, "high": high, "seconds": 9}
    told = {
        **{"digest": best_prompt.digest(project, MODEL, rows), "messages": len(rows), "lines": [line]},
        **{"best": "examples", "room": "room", "at": "2026-12-27"},
    }
    connection.execute(
        """INSERT INTO prompt_checks (project, model, status, created_at, result, seconds)
           VALUES (?, ?, 'done', '2026-12-27', ?, 300)""",
        (name, MODEL, json.dumps(told)),
    )


def test_nothing_is_guessed_before_a_measure(desk):
    view = goals.view(*desk, MODEL)
    assert [goal["id"] for goal in view["goals"]] == [FRENCH, SQL]
    for goal in view["goals"]:
        assert goal["start"]["now"] is None and goal["trained"] is None and goal["warning"] == ""
        assert goal["start"]["messages"] == best_prompt.MOST_MESSAGES, "it says what a measure would read"
        assert (
            goal["start"]["cannot"] == ""
            and goal["start"]["estimate"]["most"] > goal["start"]["estimate"]["least"] > 60
        )
        assert goal["link"].startswith("https://") and goal["who"], "a figure from elsewhere has its source"
        assert goal["questions"] < goal["published_questions"], "the page says that the two tests differ"
        assert goal["training"]["seconds"] > 0 and goal["training"]["first_scores"]["least"] > 60
        assert goal["training"]["fits"], "a goal never opens a training that the studio would refuse"
    assert view["title"] == "Where can Qwen3 1.7B gain points?"


@pytest.mark.parametrize(
    ("score", "reached", "said"),
    [
        (0.41, 0.70, ""),
        (0.20, 0.70, ""),
        (0.19, 0.70, "Under 20%"),
        (0.669, 0.70, ""),
        (0.67, 0.70, "Already near"),
        (0.90, 0.70, "Already near"),
        (0.75, 0.90, ""),
        (0.76, 0.90, "Over 75%"),
    ],
)
def test_one_sentence_says_why_little_may_move(score, reached, said):
    found = goals.warning(score, reached)
    assert found.startswith(said) and bool(found) is bool(said)


def test_a_measure_reads_the_messages_kept_aside_and_never_the_test(desk, studio, monkeypatch):
    sent = []
    submit = studio.trainer.submit
    monkeypatch.setattr(studio.trainer, "submit", lambda job: sent.append(job) or submit(job))
    project = load_project(studio.paths.projects, FRENCH)
    goals.measure_start(*desk, project, MODEL)
    assert of(goals.view(*desk, MODEL), FRENCH)["start"]["status"] == "waiting"
    prompt_check.work_one(*desk, project, prompt_check.next_asked(studio.connection))
    asked = {question["prompt"] for task in sent[0].spec["tasks"] for question in task["questions"]}
    assert asked and not asked & {row["prompt"] for row in project.tests[0].rows}
    assert not asked & {
        row["question"] for row in examples.to_learn(studio.connection, FRENCH, writer="stand-in")
    }
    found = of(goals.view(*desk, MODEL), FRENCH)
    assert found["start"]["now"]["messages"] == best_prompt.MOST_MESSAGES
    with pytest.raises(Refused, match="isn't one of the goals"):
        goals.measure_start(*desk, load_project(studio.paths.projects, "emoji"), MODEL)


def test_the_training_data_comes_once_and_waits_for_the_person(desk, studio):
    project = load_project(studio.paths.projects, SQL)
    assert goals.bring_examples(studio.connection, studio.trainer, project) == len(project.starters)
    assert goals.bring_examples(studio.connection, studio.trainer, project) == 0
    assert examples.count(studio.connection, SQL, writer="stand-in", status="approved") == 0


def test_the_sentence_follows_what_is_known(desk):
    scored(desk, SQL, 0.41)
    view = goals.view(*desk, MODEL)
    assert view["title"] == "Question to SQL: room to gain for Qwen3 1.7B"
    assert "starts at 41%" in view["line"] and "70 to 74%" in view["line"]
    desk[0].execute("DELETE FROM prompt_checks")
    scored(desk, SQL, 0.80)
    assert goals.view(*desk, MODEL)["title"].startswith("Where can"), "the other goal isn't measured yet"
    scored(desk, FRENCH, 0.10)
    view = goals.view(*desk, MODEL)
    assert view["title"] == "Little may move for Qwen3 1.7B" and all(
        goal["warning"] for goal in view["goals"]
    )
    assert all(goal["start"]["now"] is None for goal in goals.view(*desk, "LiquidAI/LFM3-1.7B")["goals"])


@pytest.mark.parametrize(
    ("gain", "certain", "said"),
    [(0.17, True, "17 points gained"), (0.02, False, "too close to tell"), (-0.06, True, "6 points lost")],
)
def test_after_a_training_only_a_sure_gap_is_a_gain(desk, monkeypatch, gain, certain, said):
    told = {
        "version": 1,
        "before": 0.41,
        "after": 0.41 + gain,
        "gain": gain,
        "certain": certain,
        "so_far": "",
    }
    monkeypatch.setattr(goals, "_trained", lambda *_: {**told, "low": gain - 0.05, "high": gain + 0.05})
    view = goals.view(*desk, MODEL)
    assert view["title"] == f"French request to action: {said}"
    assert "the best prompt gets 41%" in view["line"] and all(not goal["warning"] for goal in view["goals"])


def test_a_trained_version_is_compared_on_the_whole_test(desk, studio):
    """The whole way in the simulation: the data, its approval, a run, then the line of the goal."""
    project = load_project(studio.paths.projects, FRENCH)
    goals.bring_examples(studio.connection, studio.trainer, project)
    assert goals._trained(studio.connection, studio.paths, project, MODEL) is None
    made = studio.to_training(project=FRENCH, model=MODEL, examples=0)
    studio.advance(made)
    assert studio.step(made, "score")["status"] == "done", studio.pipeline(made)["reason"]
    view = goals.view(*desk, MODEL)
    first = of(view, FRENCH)["trained"]
    assert first["before"] is None and "gain" not in first and first["so_far"].endswith(measure.NOT_YET)
    assert view["title"].endswith(measure.NOT_YET) and "%" not in view["title"] + view["line"]
    studio.score_every_prompt()
    told = of(goals.view(*desk, MODEL), FRENCH)["trained"]
    assert told["version"] == 1 and told["after"] - told["before"] == pytest.approx(told["gain"], abs=1e-6)


@pytest.mark.parametrize("name", [FRENCH, SQL])
def test_the_smallest_gain_comes_from_the_size_of_the_test(desk, name):
    goal, project = of(goals.view(*desk, MODEL), name), load_project(desk[1].projects, name)
    assert goal["smallest_gain"][0] == smallest_gap(goal["questions"], differing=project.aim["differs"])
    assert goal["smallest_gain"][0] <= goal["smallest_gain"][1] < goal["high"] - goal["low"] + 0.10


def test_no_training_request_in_french_is_close_to_a_test_one(paths):
    project = load_project(paths.projects, FRENCH)
    test = Asked(project.tests[0].rows)
    learned = [normalise(row["question"]) for row in project.starters]
    assert len(learned) == len(set(learned)) == 4000 and not test.exact & set(learned)
    assert not [row["question"] for row in project.starters[::8] if test.closest(row["question"])]
    shown = {normalise(question) for question, _ in project.baseline_examples}
    assert not shown & (set(learned) | test.exact), "the prompt shows neither a training nor a test request"


def test_the_prompt_in_french_names_every_action_and_value(paths):
    project = load_project(paths.projects, FRENCH)
    told = (paths.projects / FRENCH / "project.toml").read_text(encoding="utf-8").split("[form.tools]\n")[1]
    actions = [line.split(" = ")[0] for line in told.splitlines()]
    values = set(re.findall(r'(\w+) = "text\?"', told))
    lines = dict(line.split(": ", 1) for line in project.baseline_prompt.splitlines()[-2:])
    assert lines["Actions"].split() == actions == sorted(actions) and set(lines["Values"].split()) == values
    assert all(f'\\"{name}\\"' in project.grammar for name in (*actions, *values))


def test_only_goals_have_the_words_of_a_goal(paths):
    found = {project.id: project.aim for project in list_projects(paths.projects)}
    assert {name for name, aim in found.items() if aim} == {FRENCH, SQL}
    for aim in (found[FRENCH], found[SQL]):
        assert 0 < aim["low"] < aim["high"] < 1 and {*goals.TOLD, "differs"} <= set(aim)


def test_a_goal_has_one_name_and_the_server_says_which_use_cases_are_goals(client):
    known = {one["id"]: one for one in client.get("/api/studio").json()["projects"]}
    told = client.get(f"/api/goals?model={MODEL}").json()["goals"]
    assert {goal["id"]: goal["name"] for goal in told} == {
        name: one["name"] for name, one in known.items() if one["is_goal"]
    }, "the start page draws its lines from the mark, before any goal is read"


def test_the_page_reads_measures_and_opens_a_goal(client):
    asked = f"/api/goals?model={MODEL}"
    assert [goal["id"] for goal in client.get(asked).json()["goals"]] == [FRENCH, SQL]
    assert client.get("/api/goals?model=nothing").status_code == 400
    done = client.post(f"/api/goals/{SQL}/measure", json={"model": MODEL}, headers=HEADERS)
    assert of(done.json(), SQL)["start"]["status"] == "waiting", done.text
    again = client.post(f"/api/goals/{SQL}/measure", json={"model": MODEL}, headers=HEADERS)
    assert again.status_code == 409
    assert client.post(f"/api/goals/{SQL}/examples", json={}, headers=HEADERS).json() == {"added": 0}
    assert client.post("/api/goals/emoji/examples", json={}, headers=HEADERS).status_code == 409
