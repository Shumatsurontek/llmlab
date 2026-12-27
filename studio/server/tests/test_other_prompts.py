"""The first answer of a version comes from the plain prompt. The best prompt is chosen after it on messages
kept aside, one prompt at a time, and only what it names then meets the tests.
The simulated machine answers here: these tests prove the order and the words, never a score."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from conftest import MODEL
from studio.benchmarks import desk as benchmark_desk
from studio.errors import Refused
from studio.swarms import desk as swarm_desk
from studio.trainer import Update
from studio.trainer.local import RESTARTED

from studio import (
    advice,
    best_prompt,
    engine,
    examples,
    ledger,
    library,
    local_job,
    measure,
    other_prompts,
    prompt_check,
    tools,
)

WAYS = list(best_prompt.ORDER)
MEANINGS = {"🙂": "a smile", "❄️": "cold snow", "🐱": "some cat", "🎂": "birthday cake", "🚗": "red car"}


def add_messages(studio, *, start: int = 0, count: int = 400) -> None:
    """Waiting examples: a run learns approved ones only, and one in ten of them is kept aside."""
    answers = list(MEANINGS)
    rows = [
        {
            **{"question": f"Tell me about number {n}", "answer": answers[n % len(answers)]},
            **{"language": "English", "topic": f"kind {n % 3}"},
        }
        for n in range(start, start + count)
    ]
    examples.add(studio.connection, "emoji", batch_id=f"b{start}", source="template", rows=rows)
    for answer, meaning in MEANINGS.items():
        studio.connection.execute(
            "UPDATE examples SET meaning = ?, meaning_state = 'clear' WHERE answer = ? AND meaning = ''",
            (meaning, answer),
        )
    examples.recheck(studio.connection, studio.project, writer="stand-in")


@pytest.fixture
def first(studio) -> str:
    """A first version with its answer, enough messages kept aside, and every prompt that waits."""
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    add_messages(studio)
    return pipeline_id


def view(studio) -> dict:
    return other_prompts.view(studio.connection, studio.project, MODEL)


def left(studio) -> list[str]:
    return other_prompts.left(studio.connection, studio.project, MODEL)


def benchmark(studio) -> dict:
    return library.benchmark(studio.connection, studio.paths, studio.project)


def version(studio) -> dict:
    return next(line for line in benchmark(studio)["lines"] if line["kind"] == measure.TRAINED)


def work(studio, wanted=lambda: False) -> None:
    asked = other_prompts.next_asked(studio.connection)
    assert asked is not None
    other_prompts.work_one(
        studio.connection, studio.paths, studio.trainer, studio.project, asked, wanted_elsewhere=wanted
    )


def studio_works(studio) -> None:
    for _ in range(20):
        if other_prompts.next_asked(studio.connection) is None:
            return
        work(studio)
    raise AssertionError("it never ends")


def sent(studio, monkeypatch) -> list:
    jobs, real = [], studio.trainer.submit
    monkeypatch.setattr(studio.trainer, "submit", lambda job: jobs.append(job) or real(job))
    return jobs


def test_a_run_scores_the_version_and_the_plain_prompt_then_it_is_over(studio, first):
    assert studio.step(first, "score")["inputs"]["measured"] == ["prompt", measure.REFERENCE, "trained"]
    assert studio.pipeline(first)["status"] == "done"
    assert left(studio) == WAYS and view(studio)["status"] == "waiting"
    assert view(studio)["time"]["most"] >= view(studio)["time"]["least"] > 0 and len(
        view(studio)["left"]
    ) == view(studio)["ways"] == len(WAYS)
    assert view(studio)["stage"] == measure.ASIDE and view(studio)["messages"] >= best_prompt.LEAST_MESSAGES


def test_the_first_answer_has_no_gap_and_no_best_prompt_anywhere(studio, first):
    line = version(studio)
    assert line["verdicts"] == {} and set(line["so_far"]) == {test.id for test in studio.project.tests}
    assert all(said.endswith(measure.NOT_YET) for said in line["so_far"].values())
    for test in studio.step(first, "compare")["outputs"]["tests"]:
        assert not {"best", "versus", "fast", "versus_fast"} & test.keys()
    told = benchmark_desk.table(studio.connection, studio.paths, studio.trainer, studio.project, first, 1)
    assert measure.NOT_YET in told["title"]
    desk = tools.Desk(
        connection=studio.connection, paths=studio.paths, project=studio.project, writer="stand-in"
    )
    reading = advice.reading(desk, 1)
    assert reading["task"] is None and reading["rows"][0]["title"] == "Not compared yet"
    summary = tools.overview(desk)
    assert summary["best_prompt_measured_for_each_original_model"] == {}
    assert len(summary["prompts_not_scored_yet_so_the_best_is_unknown"][MODEL]) == len(WAYS)


@pytest.mark.parametrize(
    ("ours", "theirs", "side"),
    [
        ([1.0] * 90 + [0.0] * 10, [0.0] * 100, "ahead"),
        ([0.0] * 100, [1.0] * 100, "behind"),
        ([1.0] * 100, [1.0] * 100, "unsure"),
    ],
)
def test_the_first_answer_says_a_side_and_never_a_size(ours, theirs, side):
    found = {
        name: {"answers": [{"share": share} for share in shares]}
        for name, shares in ((measure.TRAINED, ours), (measure.PLAIN, theirs))
    }
    told = measure.against_plain(found)
    assert told == {"so_far": {"side": side, "said": f"{measure.AGAINST_PLAIN[side]}, {measure.NOT_YET}"}}
    assert not any(letter.isdigit() for letter in told["so_far"]["said"])


def test_the_best_prompt_is_chosen_on_messages_kept_aside_and_only_it_meets_the_tests(
    studio, first, monkeypatch
):
    jobs, frozen = (
        sent(studio, monkeypatch),
        {row["prompt"] for test in studio.project.tests for row in test.rows},
    )
    for count, name in enumerate(WAYS, start=1):
        work(studio)
        (task,) = jobs[-1].spec["tasks"]
        asked = {question["prompt"] for question in task["questions"]}
        assert task["variant"]["name"] == name and asked and not asked & frozen
        assert all(map(examples.is_validation, asked))
        assert version(studio)["verdicts"] == {}, "no best prompt before the tests have seen it"
        if count < len(WAYS):
            assert left(studio) == WAYS[count:] and view(studio)["stage"] == measure.ASIDE
    chosen = best_prompt.chosen(studio.connection, studio.project, MODEL)
    wanted = [name for name in dict.fromkeys((chosen["fast"], chosen["best"])) if name != measure.PLAIN]
    assert left(studio) == wanted
    for _ in wanted:
        assert view(studio)["stage"] == measure.ON_TEST
        work(studio)
        assert {
            question["prompt"] for task in jobs[-1].spec["tasks"] for question in task["questions"]
        } <= frozen
    scored = {line["kind"] for line in benchmark(studio)["lines"] if line["tests"]}
    assert scored == {measure.PLAIN, *wanted, measure.TRAINED, measure.REFERENCE}, (
        "the others never see a test"
    )
    for verdict in version(studio)["verdicts"].values():
        assert (verdict["best"], verdict["fast"]) == (chosen["best"], chosen["fast"])
        assert (verdict["chosen_on"], verdict["messages"]) == (measure.ASIDE, chosen["messages"])
    assert view(studio)["status"] == "done" and other_prompts.next_asked(studio.connection) is None
    assert view(studio)["chosen_on"] == measure.ASIDE
    assert ledger.committed(studio.connection, "fake")[1] == 0, "nothing holds the Mac any more"


def test_the_choice_stands_even_when_another_prompt_does_better_on_the_test(studio, first):
    studio.choose_prompt(best=measure.PLAIN, fast=measure.PLAIN)
    studio.as_before_the_choice(first)
    for name in ("examples", "thinking"):
        studio.connection.execute(
            "UPDATE measurements SET metrics = json_set(metrics, '$.success', 1.0) WHERE variant = ?", (name,)
        )
    other_prompts.refresh(studio.connection, studio.paths, studio.project, MODEL)
    for test in studio.step(first, "compare")["outputs"]["tests"]:
        assert test["best"] == test["fast"] == measure.PLAIN
    assert {verdict["best"] for verdict in version(studio)["verdicts"].values()} == {measure.PLAIN}


def test_the_messages_stay_the_same_for_all_prompts_whatever_is_added(studio, first, monkeypatch):
    jobs = sent(studio, monkeypatch)
    work(studio)
    add_messages(studio, start=1000)
    work(studio)
    questions = [job.spec["tasks"][0]["questions"] for job in jobs]
    assert questions[0] == questions[1]
    while view(studio)["stage"] == measure.ASIDE:
        work(studio)
    chosen = best_prompt.chosen(studio.connection, studio.project, MODEL)
    add_messages(studio, start=2000)
    assert best_prompt.chosen(studio.connection, studio.project, MODEL) == chosen, (
        "more examples change no prompt"
    )


def test_another_prompt_starts_the_choice_again(studio, first):
    work(studio)
    changed = replace(studio.project, baseline_prompt="Answer with emoji.")
    assert best_prompt.opened(studio.connection, studio.project, MODEL)["lines"]
    assert best_prompt.opened(studio.connection, changed, MODEL) is None
    assert best_prompt.unmeasured(changed, MODEL, None) == WAYS


def test_a_new_word_for_a_prompt_makes_no_saved_measure_old(studio, first):
    named = replace(studio.project, labels={**studio.project.labels, measure.PLAIN: "Prompt only"})
    rows = best_prompt.messages(studio.connection, studio.project, writer="stand-in")
    assert best_prompt.digest(named, MODEL, rows) == best_prompt.digest(studio.project, MODEL, rows)
    assert studio.project.labels[measure.PLAIN] == "Plain prompt"


def test_too_few_messages_name_no_best_prompt(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    work(studio)
    assert view(studio)["status"] == "stopped" and "20 messages kept aside" in view(studio)["reason"]
    assert "20 messages kept aside" in view(studio)["cannot"]
    with pytest.raises(Refused, match="20 messages"):
        other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)
    assert measure.NOT_YET in version(studio)["so_far"][studio.project.main_test]


def test_the_run_then_says_what_the_best_prompt_changes_and_keeps_the_rest(studio, first):
    before = studio.step(first, "compare")["outputs"]
    studio.score_every_prompt()
    after = studio.step(first, "compare")["outputs"]
    chosen = best_prompt.chosen(studio.connection, studio.project, MODEL)
    scored = [studio.step(first, "score")["outputs"]]
    fresh = measure.comparison(
        studio.connection, studio.paths.projects, studio.project, scored, chosen=chosen
    )
    assert after["tests"] == json.loads(json.dumps(fresh["tests"]))
    assert after["first_answer"] == [test["id"] for test in before["tests"]]
    assert {**after, "tests": 0, "first_answer": 0} == {**before, "tests": 0, "first_answer": 0}
    said = library.corrections(studio.connection, studio.paths, studio.project, first, 1)
    assert sum("before the best prompt was known" in line for line in said) == len(before["tests"])


def test_the_next_version_of_a_model_is_compared_at_once(studio, first):
    studio.score_every_prompt()
    second = studio.to_training()
    assert studio.advance(second) == "done"
    assert studio.step(second, "score")["inputs"]["measured"] == [measure.TRAINED]
    assert all(
        measure.compared_with_best(test) for test in studio.step(second, "compare")["outputs"]["tests"]
    )
    assert other_prompts.next_asked(studio.connection) is None


def test_results_already_read_stay_and_say_where_their_best_prompt_was_chosen(studio, first):
    known = studio.as_before_the_choice(first)
    line, told = version(studio), view(studio)
    assert {test["id"]: test["best"] for test in known["tests"]} == {
        test: verdict["best"] for test, verdict in line["verdicts"].items()
    }
    assert {verdict["chosen_on"] for verdict in line["verdicts"].values()} == {measure.ON_TEST}
    assert line["changed"] == {}
    assert (told["status"], told["chosen_on"], left(studio)) == ("done", measure.ON_TEST, [])
    assert other_prompts.next_asked(studio.connection) is None, "nothing is measured again by itself"
    assert studio.step(first, "compare")["outputs"] == known
    desk = tools.Desk(
        connection=studio.connection, paths=studio.paths, project=studio.project, writer="stand-in"
    )
    assert measure.CHOSEN_ON_TEST in advice.reading(desk, 1)["rows"][0]["text"]
    prompts = tools.overview(desk)["best_prompt_measured_for_each_original_model"]
    assert "helps this prompt" in prompts[MODEL]["chosen_on"]
    checks = benchmark_desk.table(studio.connection, studio.paths, studio.trainer, studio.project, first, 1)
    assert measure.CHOSEN_ON_TEST in json.dumps(checks)


@pytest.mark.parametrize("asked_from", ["benchmark", "goals"])
def test_measuring_the_prompts_again_moves_them_all_to_the_new_choice(studio, first, asked_from):
    known = studio.as_before_the_choice(first)
    on = (studio.connection, studio.paths, studio.trainer, studio.project)
    if asked_from == "goals":
        prompt_check.ask(*on, MODEL)
        prompt_check.work_one(*on, prompt_check.next_asked(studio.connection))
    else:
        other_prompts.go_on(*on, MODEL)
        assert view(studio)["status"] == "waiting"
        assert version(studio)["verdicts"], "the results already read stay while it is measured"
        studio_works(studio)
    compared = studio.step(first, "compare")["outputs"]
    chosen = best_prompt.chosen(studio.connection, studio.project, MODEL)
    for test in compared["tests"]:
        assert (test["chosen_on"], test["best"]) == (measure.ASIDE, chosen["best"])
    assert compared["before"]["tests"] == known["tests"], "what the proposal read is kept"
    told = version(studio)["changed"]
    assert told.keys() == {test["id"] for test in known["tests"]}, "the page says that its comparison changed"
    assert all(said.startswith(library.CHANGED) and "Before: the" in said for said in told.values())
    assert view(studio)["chosen_on"] == measure.ASIDE and view(studio)["status"] == "done"
    said = library.corrections(studio.connection, studio.paths, studio.project, first, 1)
    assert sum("itself. Chosen on" in line for line in said) == len(compared["tests"])


def test_a_new_version_after_old_results_waits_for_the_choice(studio, first):
    known = studio.as_before_the_choice(first)
    second = studio.to_training()
    assert studio.advance(second) == "done"
    assert not any(map(measure.compared_with_best, studio.step(second, "compare")["outputs"]["tests"]))
    assert studio.step(first, "compare")["outputs"] == known
    assert view(studio)["status"] == "waiting" and left(studio) == WAYS
    studio_works(studio)
    for pipeline_id in (first, second):
        for test in studio.step(pipeline_id, "compare")["outputs"]["tests"]:
            assert test["chosen_on"] == measure.ASIDE


def test_what_a_person_stopped_waits_for_them_even_after_another_run(studio, first):
    other_prompts.stop(studio.connection, studio.project, MODEL)
    with pytest.raises(Refused):
        other_prompts.stop(studio.connection, studio.project, MODEL)
    assert (view(studio)["status"], view(studio)["reason"]) == ("stopped", other_prompts.STOPPED)
    assert studio.advance(studio.to_training()) == "done"
    assert other_prompts.next_asked(studio.connection) is None
    other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)
    with pytest.raises(Refused, match="already"):
        other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)
    studio.score_every_prompt()
    assert left(studio) == []
    with pytest.raises(Refused, match=other_prompts.ALL_DONE):
        other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)


def test_a_stop_in_the_middle_keeps_the_ways_already_scored(studio, first):
    work(studio)
    studio.connection.execute("UPDATE other_prompts SET stop_requested = 1")
    work(studio)
    assert view(studio)["status"] == "stopped" and left(studio) == WAYS[1:]
    assert measure.NOT_YET in version(studio)["so_far"][studio.project.main_test]
    assert ledger.committed(studio.connection, "fake")[1] == 0


def test_it_gives_way_in_the_middle_and_goes_on_from_the_same_answers(studio, first, monkeypatch):
    jobs = sent(studio, monkeypatch)
    work(studio, wanted=lambda: True)
    assert view(studio)["status"] == "waiting" and left(studio) == WAYS
    assert ledger.committed(studio.connection, "fake")[1] == 0, "the Mac is free for what the person started"
    work(studio)
    parts = [[task["part"] for task in job.spec["tasks"]] for job in jobs]
    assert parts[0] == parts[1], "the answers already on this disk are read again, not written again"
    assert left(studio) == WAYS[1:]


def test_a_training_started_in_the_middle_goes_first(studio, first, monkeypatch):
    real, started = other_prompts.local_job.follow, []

    def follow(connection, trainer, held, **rest):
        started.append(studio.to_training())
        return real(connection, trainer, held, **rest)

    monkeypatch.setattr(other_prompts.local_job, "follow", follow)
    engine._work_once(studio.paths, studio.trainer)
    assert view(studio)["status"] == "waiting" and left(studio) == WAYS
    monkeypatch.setattr(other_prompts.local_job, "follow", real)
    engine._work_once(studio.paths, studio.trainer)
    assert studio.pipeline(started[0])["status"] == "done" and left(studio) == WAYS


def test_nothing_of_the_person_is_refused_because_of_it(studio, first, closes):
    with closes():
        work(studio)
    assert view(studio)["status"] == "running"
    swarm_desk._refuse_if_busy(studio.connection)
    benchmark_desk.ask(studio.connection, studio.paths, studio.trainer, studio.project, first, 1, ["mmlu"])
    assert engine._wanted(studio.connection, studio.trainer), "a benchmark asked for goes first"


def test_a_closed_studio_takes_its_job_back(studio, first, closes):
    with closes():
        work(studio)
    work(studio)
    assert left(studio) == WAYS[1:]


@pytest.mark.parametrize("why", [RESTARTED, local_job.CLOSED])
def test_after_a_restart_it_goes_on_by_itself(studio, first, monkeypatch, why):
    def ended(*_, **__) -> Update:
        raise local_job.Ended(why)

    monkeypatch.setattr(other_prompts.local_job, "follow", ended)
    work(studio)
    assert view(studio)["status"] == "waiting" and left(studio) == WAYS


def test_a_fault_stops_it_with_its_reason_and_never_starts_again_alone(studio, first, monkeypatch):
    def ended(*_, **__) -> Update:
        raise local_job.Ended("The job failed: out of memory")

    monkeypatch.setattr(other_prompts.local_job, "follow", ended)
    work(studio)
    assert view(studio)["status"] == "stopped" and "out of memory" in view(studio)["reason"]
    assert other_prompts.next_asked(studio.connection) is None


def test_the_tests_stay_closed_until_a_version_answers_them(studio):
    with pytest.raises(Refused, match="No version"):
        other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)
    assert studio.advance(studio.to_training(score_tests=False)) == "done"
    assert other_prompts.next_asked(studio.connection) is None and benchmark(studio)["others"] == {}
    with pytest.raises(Refused, match="No version"):
        other_prompts.go_on(studio.connection, studio.paths, studio.trainer, studio.project, MODEL)


def test_the_page_stops_it_and_goes_on(studio, first, client):
    address, body = "/api/projects/emoji/other-prompts", {"model": MODEL}
    assert client.get(address, params=body).json()["status"] == "waiting"
    assert client.post(f"{address}/stop", json=body).json()["status"] == "stopped"
    assert client.post(f"{address}/stop", json=body).status_code == 409
    assert client.post(address, json=body).json()["status"] == "waiting"
    assert client.get("/api/projects/emoji/benchmark").json()["others"][MODEL]["ways"] == len(WAYS)
