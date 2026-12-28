"""The answers that the length limit cut are asked again with more room, and only those. Every score then
moves at once. The simulated machine answers here: these tests prove what is asked and what moves, never a
score."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest
from conftest import MODEL
from studio.api import create_app
from studio.config import PROJECT_FILE
from studio.db import dumps
from studio.errors import Refused
from studio.power import Gate
from studio.trainer.score_job import Lines, _answer

from studio import best_prompt, engine, examples, longer, measure, tools
from studio.projects import load_project

SHORT, LONG = 512, 2048
CUTS = {"prompt": 12, "trained": 1}
ASIDE_CUTS = {"prompt": 5, "grammar": 3}
VERSION_ASIDE_CUTS = 2
TEST = "traces"


def _sums(count: int) -> str:
    """Made-up words, so that no two messages are close and none is taken for a copy of the test."""
    rng = random.Random(3)
    rows = []
    for _ in range(count):
        first, second = rng.randrange(2, 900), rng.randrange(2, 900)
        name = " ".join("".join(rng.choices("abcdefghijklmnoprstuvz", k=6)) for _ in range(5))
        asked = f"{name} has {first} and gets {second}. How many?"
        said = f"{first} and {second} make {first + second}.\n#### {first + second}"
        rows.append(
            {"messages": [{"role": "user", "content": asked}, {"role": "assistant", "content": said}]}
        )
    return "\n".join(map(json.dumps, rows))


class Case:
    """An imported use case about sums, with one version, as an earlier studio left it: stopped at 512."""

    def __init__(self, client, studio, project: str) -> None:
        self.client, self.studio, self.id = client, studio, project

    @property
    def project(self):
        return load_project(self.studio.paths.own_projects, self.id)

    @property
    def address(self) -> str:
        return f"/api/projects/{self.id}/longer-answers"

    def limit(self, tokens: int) -> None:
        file = self.studio.paths.own_projects / self.id / PROJECT_FILE
        file.write_text(longer.LIMIT_LINE.sub(rf"\g<1>{tokens}", file.read_text()))
        load_project.cache_clear()

    def view(self) -> dict | None:
        return self.client.get(self.address).json()

    def ask(self) -> dict:
        found = self.client.post(self.address, json={})
        assert found.status_code == 200, found.text
        return found.json()

    def work(self, most: int = 6) -> None:
        for _ in range(most):
            engine._work_once(self.studio.paths, self.studio.trainer)

    def lines(self) -> dict[str, dict]:
        told = self.client.get(f"/api/projects/{self.id}/benchmark").json()
        return {line["kind"]: line["tests"][TEST] for line in told["lines"] if TEST in line["tests"]}

    def keys(self) -> dict[str, str]:
        return {name: line["key"] for name, line in self.lines().items()}

    def outputs(self, step: str) -> dict:
        return self.studio.step(self.pipeline, step)["outputs"]

    def answers(self) -> dict[str, list[dict]]:
        found = self.studio.connection
        return {name: measure.find(found, key)["answers"] for name, key in self.keys().items()}

    def cut(self, key: str, count: int) -> None:
        entry = measure.find(self.studio.connection, key)
        given = stopped(entry["answers"], count)
        test = self.project.tests[0]
        metrics, answers = measure.grade_test(
            self.project, test, {"answers": given, "meaning": None, "read": None}
        )
        self.studio.connection.execute(
            "UPDATE measurements SET metrics = ?, answers = ? WHERE key = ?",
            (dumps(metrics), dumps(answers), key),
        )

    def cut_aside(self) -> None:
        """What chose the best prompt, on this disk as the real scoring leaves it, then the version's own."""
        connection, project = self.studio.connection, self.project
        rows = best_prompt.messages(connection, project, writer="stand-in")
        row = connection.execute("SELECT result FROM prompt_checks WHERE project = ?", (self.id,)).fetchone()
        result = json.loads(row["result"])
        assert result["digest"] == best_prompt.digest(project, MODEL, rows)
        self.studio.paths.parts.mkdir(exist_ok=True)
        for line in result["lines"]:
            given = stopped([{"answer": one["answer"]} for one in rows], ASIDE_CUTS.get(line["name"], 0))
            file = f"{best_prompt.PART}-{result['digest']}-{line['name']}-answers.json"
            (self.studio.paths.parts / file).write_text(dumps({"answers": given, "seconds": 5.0}))
        outputs = self.outputs("score")
        kept = examples.kept_aside(self.studio.paths.run_dir(self.pipeline, 1))
        given = stopped(outputs["validation"]["answers"], VERSION_ASIDE_CUTS)
        measured = {"answers": given, "meaning": None, "read": None}
        metrics, answers = measure.grade_aside(project, kept, measured)
        outputs["validation"] |= {"metrics": metrics, "answers": answers}
        connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'score'",
            (dumps(outputs), self.pipeline),
        )


def stopped(answers: list[dict], count: int) -> list[dict]:
    """The same answers, but the last ones were cut before their number."""
    whole = len(answers) - count
    return [
        {"answer": one["answer"], "finished": True}
        if place < whole
        else {"answer": "First, I add the two and", "finished": False}
        for place, one in enumerate(answers)
    ]


@pytest.fixture
def case(client, studio) -> Case:
    sent = client.post(
        "/api/traces/files",
        params={"name": "sums.jsonl", "whole_lines_only": False},
        content=_sums(600).encode(),
        headers={"content-type": "application/octet-stream"},
    ).json()
    shares = {**sent["usual"], "kind": None}
    plan = client.post(f"/api/traces/{sent['id']}/plan", json={**shares, "system": ""}).json()
    assert plan["refusal"] == "" and plan["form"] == "numbers", plan
    named = {"name": "Sums", "goal": plan["goal"], "training_prompt": plan["training_prompt"]}
    made = client.post(f"/api/traces/{sent['id']}/use-case", json={**shares, **named})
    assert made.status_code == 200, made.text
    found = Case(client, studio, made.json()["project"])
    found.limit(SHORT)
    return found


@pytest.fixture
def scored(case) -> Case:
    """12 of 150 answers of the plain prompt were cut, 1 of the version, and none of the best prompt."""
    studio = case.studio
    case.pipeline = studio.to_training(project=case.id, examples=0, gpu="mac", batch_size=8)
    assert studio.advance(case.pipeline) == "done"
    case.work(12)
    names = case.outputs("score")["tests"][TEST]
    for name, count in CUTS.items():
        case.cut(names[name], count)
    case.file = studio.paths.run_dir(case.pipeline, 1) / "model.gguf"
    case.file.touch()
    case.cut_aside()
    case.sent = []
    submit = studio.trainer.submit
    studio.trainer.submit = lambda job: (case.sent.append(job.spec), submit(job))[1]
    return case


def asked(spec: dict) -> dict[str, int]:
    """How many answers of each set-up a model writes, on the test and on the messages kept aside."""
    return {
        f"{task['variant']['name']} {task['label']}": len(task["questions"]) - len(task["kept"])
        for task in spec["tasks"]
    }


def test_the_page_counts_what_was_cut_and_the_time_before_the_click(scored):
    seen = scored.view()
    assert seen["status"] == "none" and (seen["from"], seen["to"]) == (SHORT, LONG)
    assert seen["cut"] == sum(CUTS.values())
    assert seen["aside"] == sum(ASIDE_CUTS.values()) + VERSION_ASIDE_CUTS
    assert seen["seconds"] > 0 and seen["gone"] == []
    assert not scored.sent, "nothing is asked before the click"


def test_only_the_cut_answers_are_asked_again_the_version_included(scored):
    scored.ask()
    scored.work()
    originals, version = scored.sent
    assert originals["sampling"]["max_tokens"] == version["sampling"]["max_tokens"] == LONG
    assert originals["trained_gguf"] == "" and version["trained_gguf"] == str(scored.file)
    assert list(asked(originals).values()) == [CUTS["prompt"], ASIDE_CUTS["prompt"], ASIDE_CUTS["grammar"]]
    assert list(asked(version).values()) == [CUTS["trained"], VERSION_ASIDE_CUTS]


def test_every_finished_answer_stays_word_for_word_and_the_cut_ones_change(scored):
    before = scored.answers()
    scored.ask()
    scored.work()
    after = scored.answers()
    assert before.keys() == after.keys()
    for name, old in before.items():
        for then, now in zip(old, after[name], strict=True):
            assert now["finished"]
            assert (now["answer"] == then["answer"]) == then["finished"]
    lines = scored.lines()
    assert {name: line["stopped"] for name, line in lines.items()} == dict.fromkeys(lines, 0)


def test_the_scores_the_limit_the_choice_and_the_run_move_together(scored):
    old, compared = scored.outputs("score"), scored.outputs("compare")
    names = scored.keys()
    scored.ask()
    scored.work(2)
    assert scored.project.answer["max_tokens"] == SHORT, "one model is left, or the move itself"
    assert scored.keys() == names, "the pages keep the old scores until the last answer"
    scored.work()
    assert scored.view()["status"] == "done"
    assert scored.project.answer["max_tokens"] == LONG
    new = scored.outputs("score")
    assert new["shorter"] == {"max_tokens": SHORT, "tests": old["tests"]}
    assert not set(new["tests"][TEST].values()) & set(old["tests"][TEST].values())
    assert new["tests"][TEST][measure.TRAINED] == scored.keys()["trained"]
    for key in names.values():
        assert measure.find(scored.studio.connection, key), "an old score stays in the database"
    assert best_prompt.chosen(scored.studio.connection, scored.project, MODEL)["on"] == measure.ASIDE
    assert new["validation"]["metrics"]["success"] > old["validation"]["metrics"]["success"]
    told = scored.outputs("compare")
    assert told["general"] == compared["general"], "the general questions have their own limit"
    shares = {row["name"]: row["metrics"]["success"] for row in told["tests"][0]["rows"]}
    assert shares == {name: line["metrics"]["success"] for name, line in scored.lines().items()}


def test_the_page_then_says_what_changed_and_offers_nothing_more(scored):
    scored.ask()
    scored.work()
    seen = scored.view()
    changes = {one["label"]: one for one in seen["changes"]}
    plain = changes[measure.label(scored.project, "prompt")]
    assert (plain["cut_before"], plain["cut_after"]) == (CUTS["prompt"], 0)
    assert changes["Version 1"]["before"] < changes["Version 1"]["after"]
    assert seen["gone"] == []
    with pytest.raises(Refused, match="more than a few"):
        longer.ask(scored.studio.connection, scored.studio.paths, scored.studio.trainer, scored.project)


def test_a_time_is_called_partly_estimated_only_where_answers_were_asked_again(scored):
    assert not any(line["about"] for line in scored.lines().values())
    scored.ask()
    scored.work()
    assert {name for name, line in scored.lines().items() if line["about"]} == set(CUTS)
    who = {"connection": scored.studio.connection, "paths": scored.studio.paths}
    told = tools.overview(tools.Desk(**who, project=scored.project, writer="stand-in"))
    assert told["versions_newest_first"][0]["time_is_partly_estimated"] is True
    (best,) = told["best_prompt_measured_for_each_original_model"].values()
    asked_again = {measure.label(scored.project, name) for name in CUTS}
    assert best.get("time_is_partly_estimated", False) == (best["set_up"] in asked_again), (
        "the simulated scores choose the best prompt, and its time is whole unless it had cut answers"
    )


def test_a_version_whose_model_is_gone_keeps_its_score_and_the_page_names_it(scored):
    before = scored.lines()["trained"]
    scored.file.unlink()
    assert scored.view()["gone"] == ["Version 1"] and scored.view()["cut"] == CUTS["prompt"]
    scored.ask()
    scored.work()
    assert scored.view()["gone"] == ["Version 1"]
    assert all(spec["trained_gguf"] == "" for spec in scored.sent)
    after = scored.lines()
    assert after["trained"] == before and after["prompt"]["stopped"] == 0
    assert scored.outputs("score")["tests"][TEST][measure.TRAINED] == before["key"]


def test_the_answer_kept_for_the_benchmark_page_follows_every_step(scored):
    def told() -> dict:
        found = scored.client.get(f"/api/projects/{scored.id}/benchmark").json()["longer"]
        assert found == scored.view()
        return found

    assert told()["status"] == "none"
    scored.ask()
    assert told()["status"] == "waiting"
    scored.work(1)
    model = scored.file.read_bytes()
    scored.file.unlink()
    assert told()["gone"] == ["Version 1"], "a file that goes writes nothing in the database"
    scored.file.write_bytes(model)
    assert told()["gone"] == []
    scored.work()
    assert told()["status"] == "done"


def test_a_stop_moves_nothing_and_a_second_click_asks_only_what_is_left(scored):
    names = scored.keys()
    scored.ask()
    scored.work(1)
    assert scored.client.post(f"{scored.address}/stop", json={}).json()["status"] == "stopped"
    scored.work()
    assert len(scored.sent) == 1 and scored.keys() == names
    scored.ask()
    scored.work()
    assert scored.view()["status"] == "done"
    assert [spec["trained_gguf"] for spec in scored.sent] == ["", str(scored.file)]


def test_it_gives_way_to_what_the_person_starts_then_goes_on(scored):
    connection = scored.studio.connection
    scored.ask()
    place = longer.next_asked(connection)
    longer.work_one(
        connection,
        scored.studio.paths,
        scored.studio.trainer,
        scored.project,
        place,
        wanted_elsewhere=lambda: True,
    )
    assert scored.view()["status"] == "waiting"
    scored.work()
    assert scored.view()["status"] == "done"


def test_a_studio_that_closes_in_the_middle_goes_on_with_the_same_job(scored, closes):
    scored.ask()
    with closes():
        scored.work(1)
    assert scored.view()["status"] == "running"
    scored.work()
    assert scored.view()["status"] == "done" and len(scored.sent) == 2


class Killed(BaseException):
    """Nothing of the studio catches it, and an open transaction is lost with it."""


@pytest.mark.parametrize(("last_step", "moved"), [("_runs", False), ("_write_limit", True)])
def test_a_studio_killed_during_the_move_shows_every_score_when_it_opens_again(
    scored, monkeypatch, last_step, moved
):
    def killed(*_):
        raise Killed

    before, paths = scored.lines(), scored.studio.paths
    scored.ask()
    scored.work(2)
    with monkeypatch.context() as patched:
        patched.setattr(longer, last_step, killed)
        with pytest.raises(Killed):
            scored.work(1)
    row = scored.studio.connection.execute("SELECT status FROM longer_answers").fetchone()
    assert row["status"] == ("done" if moved else "waiting") and scored.project.answer["max_tokens"] == SHORT
    create_app(paths, scored.studio.trainer, None, with_worker=False)
    assert scored.lines().keys() == before.keys(), "a set-up without a cut answer is only copied by the move"
    scored.work()
    assert scored.view()["status"] == "done" and scored.project.answer["max_tokens"] == LONG
    after = scored.lines()
    assert after.keys() == before.keys() and after["prompt"]["stopped"] == 0
    assert len(scored.sent) == 2, "no answer is asked twice"


def test_nothing_starts_during_a_run_of_the_same_use_case(scored):
    scored.studio.connection.execute("UPDATE pipelines SET status = 'running'")
    with pytest.raises(Refused, match="Score again once it ends"):
        longer.ask(scored.studio.connection, scored.studio.paths, scored.studio.trainer, scored.project)


def test_examples_added_since_leave_the_best_prompt_where_it_was_chosen(scored):
    """The messages of the choice have changed, so its answers can't be told from others."""
    connection = scored.studio.connection
    chosen = scored.outputs("compare")["tests"][0]["best"]
    connection.execute("UPDATE prompt_checks SET result = json_set(result, '$.digest', 'another')")
    assert scored.view()["aside"] == VERSION_ASIDE_CUTS
    scored.ask()
    scored.work(4)
    test = scored.outputs("compare")["tests"][0]
    assert test["best"] == chosen and test["chosen_on"] == measure.ASIDE


def test_a_few_cut_answers_ask_for_nothing(case):
    assert case.view() is None, "nothing is scored yet"


@pytest.mark.parametrize("name", ["emoji", "tool-call", "sql"])
def test_a_use_case_that_comes_with_the_studio_keeps_its_file(paths, name):
    assert longer.longer_limit(paths, load_project(paths.projects, name)) == 0


def test_a_label_or_a_number_alone_keeps_its_short_limit(case):
    assert longer.longer_limit(case.studio.paths, case.project) == LONG
    alone = [{**row, "reference": "12"} for row in case.project.tests[0].rows]
    project = replace(case.project, tests=(replace(case.project.tests[0], rows=tuple(alone)),))
    assert longer.longer_limit(case.studio.paths, project) == 0


def test_a_longer_answer_must_fit_beside_the_longest_message_and_the_thought(case):
    crowded = replace(case.project, baseline_thinking_tokens=6000)
    assert longer.longer_limit(case.studio.paths, crowded) == 0


def test_the_real_scoring_asks_only_for_what_did_not_come_with_the_task(tmp_path):
    seen = []

    class Server:
        def ask(self, variant, question, sampling):
            seen.append(question["prompt"])
            return {"answer": "new", "finished": True}

    task = {
        "variant": {},
        "questions": [{"prompt": str(place)} for place in range(5)],
        "kept": [{"index": place, "reply": {"answer": "old", "finished": True}} for place in (0, 2, 3)],
        "kept_seconds": 7.0,
        "kept_timed": measure.WHOLE,
    }
    lines = Lines(tmp_path / "answers.jsonl")
    found = _answer(Server(), task, {}, lines, Gate(lambda *_, **__: None), timed=measure.WHOLE)
    lines.close()
    assert sorted(seen) == ["1", "4"]
    assert [one["answer"] for one in found["answers"]] == ["old", "new", "old", "old", "new"]
    assert 7.0 <= found["seconds"] < 8.0
    again = Lines(tmp_path / "answers.jsonl")
    assert (
        _answer(Server(), task, {}, again, Gate(lambda *_, **__: None), timed=measure.WHOLE)["answers"]
        == found["answers"]
    )
    assert len(seen) == 2, "an answer on this disk is never asked twice"


def test_an_answer_that_never_ends_counts_as_wrong_and_is_not_asked_a_third_time(scored):
    poll, endless = scored.studio.trainer.poll, 4

    def never_ending(job, call_id, cursor):
        update = poll(job, call_id, cursor)
        for measured in (update.result or {}).get("measured", ()):
            if measured["key"] == new and len(measured["answers"]) == 150:
                measured["answers"][-endless:] = stopped(measured["answers"][-endless:], endless)
        return update

    longest = longer.with_limit(scored.project, LONG)
    names = longer._names(scored.studio.connection, scored.project, longest)
    new = names[scored.keys()["prompt"]]
    scored.studio.trainer.poll = never_ending
    scored.ask()
    scored.work(1)
    scored.client.post(f"{scored.address}/stop", json={})
    scored.ask()
    scored.work()
    assert len(scored.sent) == 2, "the plain prompt isn't asked again after a stop either"
    seen = scored.view()
    plain = next(one for one in seen["changes"] if one["cut_before"] == CUTS["prompt"])
    assert plain["cut_after"] == scored.lines()["prompt"]["stopped"] == endless
    assert seen["status"] == "done"
    with pytest.raises(Refused, match="more than a few"):
        longer.ask(scored.studio.connection, scored.studio.paths, scored.studio.trainer, scored.project)
    scored.work()
    assert len(scored.sent) == 2
