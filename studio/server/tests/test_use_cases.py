"""A use case is data. One scored by code goes through the same steps as the one read by a judge."""

import json

import pytest
from studio.checks import Checker
from studio.errors import StudioError
from studio.pipeline.writing import claude_ceiling
from studio.reader import READERS
from studio.settings import STARTING_SETTINGS

from studio import forms, library, measure, projects
from studio.projects import load_project

TOOLS = {"set_timer": {"minutes": "integer"}, "send": {"to": "text", "text": "text"}, "nothing": {}}
RIGHT = '{"tool": "send", "arguments": {"to": "Léa", "text": "On my way"}}'


@pytest.fixture
def calls():
    return forms.load("tool_call", {"tools": TOOLS, "same_call_is_a_copy": True})


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (RIGHT, ""),
        ('{"arguments": {}, "tool": "nothing"}', ""),
        ("Sure! " + RIGHT, "Not valid JSON"),
        ('{"tool": "nothing"}', "Not a tool call"),
        ('{"tool": "delete", "arguments": {}}', "Unknown tool"),
        ('{"tool": "set_timer", "arguments": {}}', "Missing value: minutes"),
        ('{"tool": "set_timer", "arguments": {"minutes": "5"}}', "Wrong type for minutes"),
        ('{"tool": "set_timer", "arguments": {"minutes": true}}', "Wrong type for minutes"),
        ('{"tool": "nothing", "arguments": {"why": "x"}}', "Unknown value: why"),
        ('{"tool": "nothing", "tool": "send", "arguments": {}}', "Not valid JSON"),
        ("[" * 5000, "Not valid JSON"),
    ],
)
def test_a_call_is_valid_or_says_why_not(calls, answer, problem):
    found = calls.problems("anything", answer)
    assert (not problem and not found) or found[0].startswith(problem)


@pytest.mark.parametrize(
    ("answer", "success", "right_values"),
    [
        (RIGHT, 1, 1),
        ('{"tool": "send", "arguments": {"text": "on  my way", "to": "léa"}}', 1, 1),
        ('{"tool": "send", "arguments": {"to": "Tom", "text": "On my way"}}', 0, 0.5),
        ('{"tool": "nothing", "arguments": {}}', 0, 0),
        ("Léa, on my way", 0, 0),
    ],
)
def test_code_alone_scores_a_call_against_the_right_one(calls, answer, success, right_values):
    scored = calls.score([{"answer": answer, "reference": RIGHT, "finished": True}])
    assert scored["metrics"]["success"] == success
    assert scored["metrics"]["right_values"] == right_values
    assert bool(scored["verdicts"][0]["why"]) is not bool(success)


@pytest.mark.parametrize(
    ("answer", "valid", "content"),
    [
        (RIGHT, 1, 1),
        ("<tool_call><function=send><parameter=to>Léa</parameter> On my way</function></tool_call>", 0, 1),
        ("send(to=Tom, text=On my way)", 0, 0),
        ("send(to=Léa, text=On my way) or nothing()", 0, 0),
        ('{"tool": "send", "arguments": {"to": "Tom", "text": "Léa, on my way"}}', 1, 0),
    ],
)
def test_the_right_content_and_the_agreed_form_are_two_scores(calls, answer, valid, content):
    metrics = calls.score([{"answer": answer, "reference": RIGHT, "finished": True}])["metrics"]
    assert (metrics["valid"], metrics["right_content"]) == (valid, content)


def test_an_answer_cut_by_the_limit_never_scores(calls):
    scored = calls.score([{"answer": RIGHT, "reference": RIGHT, "finished": False}])
    assert scored["metrics"]["success"] == scored["metrics"]["right_content"] == 0


@pytest.mark.parametrize(
    "options", [{}, {"tools": {}}, {"tools": {"a": {"b": "date"}}}, {"tools": TOOLS, "x": 1}]
)
def test_a_use_case_with_unknown_options_does_not_load(options):
    with pytest.raises(StudioError):
        forms.load("tool_call", options)


def test_a_use_case_scored_by_code_goes_from_examples_to_scores_without_a_judge(studio, monkeypatch):
    monkeypatch.setattr(measure, "require_judge", lambda _: pytest.fail("no judge is needed"))
    project = load_project(studio.paths.projects, "tool-call")
    pipeline_id = studio.to_training(project="tool-call", examples=100)
    assert studio.advance(pipeline_id) == "done", studio.pipeline(pipeline_id)["reason"]
    (version,) = library.models(studio.connection, studio.paths, project)
    assert version["prompt_in_file"] == project.training_prompt
    benchmark = library.benchmark(studio.connection, studio.paths, project)
    trained = next(line for line in benchmark["lines"] if line["kind"] == measure.TRAINED)
    metrics = trained["tests"]["calls"]["metrics"]
    assert set(metrics) == {"success", "valid", "right_content", "right_tool", "right_values"}
    assert metrics["success"] <= metrics["right_tool"] <= metrics["valid"] <= 1
    assert library.models(studio.connection, studio.paths, studio.project) == [], "each use case has its own"


def test_the_test_messages_are_in_no_example_and_every_tool_is_tested(studio):
    project = load_project(studio.paths.projects, "tool-call")
    asked = {row["question"].casefold() for row in project.starters}
    asked |= {question.casefold() for question, _ in project.baseline_examples}
    assert len(project.starters) == 1000 and not asked & {p.casefold() for p in project.test_prompts()}
    tools = {json.loads(row["reference"])["tool"] for test in project.tests for row in test.rows}
    assert len(tools) == 8


def test_an_example_with_the_same_call_as_a_test_is_a_copy_whatever_its_words(studio):
    project = load_project(studio.paths.projects, "tool-call")
    checker = Checker(project)
    kinds = {json.loads(row["reference"])["tool"]: row for row in project.tests[0].rows}
    for tool, row in kinds.items():
        found = checker.problems("Completely other words, in no test", row["reference"], [])
        assert bool(found) == (tool != "no_tool"), "a call without values can answer many messages"
        assert checker.from_a_test("Completely other words", row["reference"]) == bool(found)
    assert not [row for row in project.starters if checker.problems(row["question"], row["answer"], [])]


def test_every_use_case_of_the_studio_loads(studio):
    found = [project.id for project in projects.list_projects(studio.paths.projects)]
    assert found == ["emoji", "french-requests", "sql", "tool-call"]


def test_data_taken_from_elsewhere_always_shows_its_licence(studio):
    for project in projects.list_projects(studio.paths.projects):
        if project.source.get("id"):
            licence = project.source["licence"]
            assert all(licence.get(part) for part in ("name", "line", "link")), project.id


def test_the_examples_that_come_with_a_use_case_need_no_claude_and_still_wait_for_approval(
    client, paths, studio, monkeypatch
):
    added = client.post("/api/projects/tool-call/starters", json={}).json()
    assert added["added"] == added["pending"] == 1000 and added["flagged"] <= 5, added["problems"]
    assert "already here" in client.post("/api/projects/tool-call/starters", json={}).json()["error"]
    known = next(p for p in client.get("/api/studio").json()["projects"] if p["id"] == "tool-call")
    assert (known["starters"], known["waiting"]["claude"], known["approved"]["claude"]) == (1000, 1000, 0)
    models = dict.fromkeys(("writer_model", "pilot_model"), "claude-sonnet-5-6")
    asked = {"project": "tool-call", "new_examples": 0, "max_loops": 1, "writer": "claude", **models}
    most = client.get("/api/ceiling", params={**STARTING_SETTINGS.model_dump(), **asked}).json()[
        "claude_ceiling_usd"
    ]
    assert most == claude_ceiling(new_examples=0, max_loops=1, writer="claude", waiting=0, **models), (
        "only the proposal is left to pay"
    )
    assert "without examples" in client.post("/api/projects/emoji/starters", json={}).json()["error"]

    def never(*_, **__):
        raise AssertionError("no model has to check an answer that code wrote")

    monkeypatch.setattr(READERS["stand-in"], "review", never)
    monkeypatch.setattr(studio, "project", load_project(paths.projects, "tool-call"))
    pipeline_id = studio.create(project="tool-call", examples=0)
    assert studio.advance(pipeline_id) == "waiting"
    assert studio.step(pipeline_id, "approve")["status"] == "waiting"
