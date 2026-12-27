"""What goes through each block while a version reads a message and answers, measured on request."""

import json
import threading
from dataclasses import replace

import pytest
from conftest import wait_until
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.errors import Refused, StudioError
from studio.limits import ACTIVATIONS_CHARS, ACTIVATIONS_TYPED
from studio.trainer.fake import FAULT_VARIABLE, SPEED_VARIABLE
from studio_gpu.activations import message_at, used

from studio import activations, engine, inside, ledger, library, saphira, tools
from studio.projects import load_project


@pytest.fixture
def trained(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    return pipeline_id


def look(studio, pipeline_id, project=None):
    return activations.read(studio.connection, studio.paths, project or studio.project, pipeline_id, 1)


def ask(studio, pipeline_id, question="", project=None):
    activations.ask(
        studio.connection, studio.paths, studio.trainer, project or studio.project, pipeline_id, 1, question
    )


def one(studio, pipeline_id, entry):
    return activations.message(studio.connection, studio.paths, studio.project, pipeline_id, 1, entry["id"])


def work(studio):
    engine._work_once(studio.paths, studio.trainer)


def test_nothing_is_measured_until_the_person_asks(studio, trained):
    work(studio)
    found = look(studio, trained)
    assert (found["status"], found["messages"], found["cannot"]) == ("none", [], "")
    assert len(found["suggested"]) == 5 and not found["estimates"]["typed"]["measured"]


def test_the_suggested_messages_are_kept_aside_and_never_from_the_tests(studio, trained):
    kept = studio.paths.run_dir(trained, 1) / "validation.jsonl"
    asked = {json.loads(line)["question"].strip() for line in kept.read_text().splitlines()}
    assert set(look(studio, trained)["suggested"]) <= asked


def test_every_message_has_a_value_for_each_block_and_token(studio, trained):
    ask(studio, trained)
    work(studio)
    found = look(studio, trained)
    assert (found["status"], len(found["messages"]), found["suggested"]) == ("done", 5, [])
    assert found["estimates"]["typed"]["measured"], "the next estimate comes from this measure"
    assert found["estimates"]["typed"]["seconds"] < 30
    for entry in found["messages"]:
        told = one(studio, trained, entry)
        for grid in ("difference", "control", "before", "after", "size_before", "size_after"):
            assert len(told[grid]) == len(found["blocks"]["kinds"])
            assert {len(row) for row in told[grid]} == {len(told["tokens"])}
        assert set(told["sums"]) == {"message", "start", "answer"}
    entry = studio.ledger()[-1]
    assert (entry["step"], entry["state"], entry["spent_usd"]) == ("activations", "settled", 0.0)
    with pytest.raises(Refused, match="already measured"):
        ask(studio, trained)


def test_a_typed_message_is_added_to_the_others(studio, trained):
    ask(studio, trained)
    work(studio)
    ask(studio, trained, "  My cat sleeps  ")
    assert look(studio, trained)["asked"] == ["My cat sleeps"]
    work(studio)
    found = look(studio, trained)
    assert len(found["messages"]) == 6 and all(entry["pieces"] >= 1 for entry in found["messages"])
    assert (found["messages"][-1]["question"], found["messages"][-1]["typed"]) == ("My cat sleeps", True)
    with pytest.raises(Refused, match="already measured"):
        ask(studio, trained, "My cat sleeps")


def test_only_the_last_typed_messages_are_kept_and_their_files_go(studio, trained):
    for index in range(ACTIVATIONS_TYPED + 2):
        ask(studio, trained, f"message {index}")
        work(studio)
    kept = look(studio, trained)["messages"]
    assert [entry["question"] for entry in kept] == [f"message {n}" for n in range(2, ACTIVATIONS_TYPED + 2)]
    files = studio.paths.run_dir(trained, 1) / activations.FOLDER
    assert {path.stem for path in files.iterdir()} == {entry["id"] for entry in kept} | {"index"}


def test_a_message_too_long_is_refused_and_says_the_limit(studio, trained):
    with pytest.raises(Refused, match=str(ACTIVATIONS_CHARS)):
        ask(studio, trained, "a" * (ACTIVATIONS_CHARS + 1))


def test_a_run_goes_before_it(studio, trained):
    ask(studio, trained)
    run = studio.create(examples=0)
    work(studio)
    assert studio.pipeline(run)["status"] == "waiting", "the run moved first"
    assert look(studio, trained)["status"] == "waiting"
    work(studio)
    assert look(studio, trained)["status"] == "done"


def test_after_a_restart_the_measure_that_holds_the_mac_goes_first(studio, trained, monkeypatch):
    monkeypatch.setattr("studio.gpu_job.POLL_ERROR_BACKOFF_SECONDS", 0)
    inside.ask(studio.connection, studio.paths, studio.trainer, studio.project, trained, 1)
    version, _ = inside._version(studio.connection, studio.paths, studio.project, trained, 1)
    job = inside._make_job(studio.paths, studio.project, version, None)
    assert inside._start(studio.connection, studio.trainer, job)["call_id"]
    ask(studio, trained)
    assert activations.next_asked(studio.connection) is None, "it can't start while the other holds the Mac"
    work(studio)
    assert inside.read(studio.connection, studio.paths, studio.project, trained, 1)["status"] == "done"
    work(studio)
    assert look(studio, trained)["status"] == "done"


def test_a_studio_that_was_closed_takes_its_measure_back(studio, trained):
    ask(studio, trained, "My cat sleeps")
    version, _ = inside._version(studio.connection, studio.paths, studio.project, trained, 1)
    messages = [{"question": "My cat sleeps", "history": []}]
    job = activations._make_job(studio.paths, studio.project, version, messages)
    assert activations._start(studio.connection, studio.trainer, version, job)["call_id"]
    assert look(studio, trained)["status"] == "running"
    work(studio)
    found = look(studio, trained)
    assert found["status"] == "done" and [entry["typed"] for entry in found["messages"]] == [True]


def test_it_waits_while_another_job_holds_the_mac(studio, trained, monkeypatch):
    monkeypatch.setattr("studio.gpu_job.POLL_ERROR_BACKOFF_SECONDS", 0)
    ledger.reserve_gpu(
        studio.connection, account="fake", job_id="x", pipeline_id="x", loop=1, step="train", worst_usd=0.0
    )
    ask(studio, trained)
    work(studio)
    assert look(studio, trained)["status"] == "waiting"


def test_a_stop_frees_the_mac_and_keeps_what_is_measured(studio, trained, monkeypatch):
    monkeypatch.setenv(SPEED_VARIABLE, "10")
    ask(studio, trained)
    worker = threading.Thread(target=work, args=(studio,))
    worker.start()
    wait_until(lambda: len(look(studio, trained)["messages"]) >= 1)
    activations.stop(studio.connection, trained, 1)
    worker.join(timeout=10)
    found = look(studio, trained)
    assert (found["status"], found["reason"]) == ("stopped", "You stopped it.")
    assert 1 <= len(found["messages"]) < 5
    assert len(found["messages"]) + len(found["suggested"]) == 5, "the others can be asked again"
    assert studio.ledger()[-1]["state"] == "settled"


def test_a_measure_that_waits_can_be_cancelled(studio, trained):
    ask(studio, trained)
    activations.stop(studio.connection, trained, 1)
    assert look(studio, trained)["status"] == "stopped"
    assert activations.next_asked(studio.connection) is None


def test_a_job_that_breaks_says_why_and_keeps_its_messages(studio, trained, monkeypatch):
    monkeypatch.setenv(FAULT_VARIABLE, "crash")
    ask(studio, trained)
    work(studio)
    found = look(studio, trained)
    assert found["status"] == "stopped" and "out of memory" in found["reason"]
    assert len(found["messages"]) == 4


def test_a_version_without_its_weights_says_why(studio, trained):
    for path in (studio.paths.run_dir(trained, 1) / "adapter").glob("*.safetensors"):
        path.unlink()
    assert "full fine-tuning" in look(studio, trained)["cannot"]
    with pytest.raises(Refused, match="full fine-tuning"):
        ask(studio, trained)


def test_values_of_another_training_are_never_shown(studio, trained):
    ask(studio, trained)
    work(studio)
    entry = look(studio, trained)["messages"][0]
    path = studio.paths.run_dir(trained, 1) / activations.FOLDER / activations.INDEX
    path.write_text(json.dumps({**json.loads(path.read_text()), "train_job": "another"}))
    assert look(studio, trained)["messages"] == []
    with pytest.raises(StudioError, match="no such message"):
        one(studio, trained, entry)


def test_a_version_being_measured_cannot_be_deleted(studio, trained):
    ask(studio, trained)
    with pytest.raises(Refused, match="being measured"):
        library.delete_model(studio.connection, studio.paths, trained, 1)


def test_a_use_case_with_long_answers_works_too(studio):
    project = load_project(studio.paths.projects, "tool-call")
    pipeline_id = studio.to_training(project="tool-call", examples=100)
    assert studio.advance(pipeline_id) == "done"
    ask(studio, pipeline_id, project=project)
    work(studio)
    assert look(studio, pipeline_id, project)["status"] == "done"


def test_an_answer_to_the_result_of_a_tool_is_measured_as_one(studio, trained):
    folder = studio.paths.run_dir(trained, 1)
    path = next(folder.rglob("validation.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    said = [{"role": "user", "content": "Which films?"}, {"role": "assistant", "content": "One moment."}]
    rows = [{**row, "speaker": "tool", "history": said} for row in rows]
    rows[0]["question"] = "a" * (activations.ACTIVATIONS_SUGGESTED_CHARS + 1)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    version, _ = activations.inside._version(studio.connection, studio.paths, studio.project, trained, 1)
    found = activations.suggested(studio.paths, studio.project, version)
    assert found and all(one["speaker"] == "tool" and one["history"] == said for one in found)
    assert rows[0]["question"] not in {one["question"] for one in found}, "too long to be drawn"
    person = {"question": found[0]["question"], "history": said}
    assert activations._id(person) != activations._id(found[0]), "who speaks changes what the model reads"


def test_the_usual_difference_leaves_the_end_mark_out():
    def token(part, special=False):
        return {"text": "a", "bytes": "61", "part": part, "special": special}

    entry = {
        "tokens": [
            token("message"),
            token("mark", True),
            token("mark"),
            token("answer"),
            token("answer", True),
        ],
        "difference": [[0.1, 9, 0.8, 0.4, 9], [0.3, 9, 0.6, 0.2, 9]],
        "control": [[0.01, 9, 0.02, 0.03, 9], [0.03, 9, 0.02, 0.03, 9]],
    }
    assert activations.sums(entry) == {
        "message": {"difference": 0.2, "control": 0.02},
        "start": {"difference": 0.7, "control": 0.02},
        "answer": {"difference": 0.3, "control": 0.03},
    }


def test_it_peaks_before_the_answer_only_when_clearly_above_every_other_token():
    def entry(*columns):
        parts = ["message", "mark", "answer"]
        tokens = [{"text": "a", "bytes": "61", "part": part, "special": False} for part in parts]
        return {"tokens": tokens, "difference": [list(columns)]}

    assert activations.peaks(entry(0.2, 0.9, 0.8))
    assert not activations.peaks(entry(0.2, 0.9, 0.85)), "less than 10% above is not clear"
    assert not activations.peaks(entry(0.95, 0.9, 0.1))


def told(studio, pipeline_id, project, opened):
    desk = tools.Desk(
        connection=studio.connection,
        paths=studio.paths,
        project=project,
        writer="stand-in",
        open_message=opened,
    )
    return tools.look(desk, {"tool": "activations", "version": 1, "other": 0}).found


def test_saphira_gets_averages_and_the_answers_of_the_open_message_but_never_a_message(studio, trained):
    ask(studio, trained)
    work(studio)
    messages = look(studio, trained)["messages"]
    closed, opened = (told(studio, trained, studio.project, one) for one in ("", messages[0]["id"]))
    assert "both_answers" not in closed and len(closed["averages"]) == 5
    assert opened["both_answers"]["the_original"] == "Sure!"
    assert not any(entry["question"] in json.dumps(opened, ensure_ascii=False) for entry in messages)
    assert saphira._sent([opened], simulated=False) == "scores and both answers to one message"
    assert saphira._sent([closed], simulated=False) == "scores, no messages"


def test_no_answer_of_a_use_case_made_from_traces_reaches_saphira(studio, trained):
    ask(studio, trained)
    work(studio)
    private = replace(studio.project, stays_here=True)
    for entry in look(studio, trained, private)["messages"]:
        found = told(studio, trained, private, entry["id"])
        assert not entry["answers_may_go"] and "both_answers" not in found
        assert "Sure!" not in json.dumps(found, ensure_ascii=False)


def test_no_answer_to_a_typed_message_reaches_saphira(studio, trained):
    ask(studio, trained, "My cat sleeps")
    work(studio)
    (entry,) = look(studio, trained)["messages"]
    assert not entry["answers_may_go"] and "both_answers" not in told(
        studio, trained, studio.project, entry["id"]
    )


def test_only_a_question_asked_beside_the_message_opens_its_answers(studio, trained, monkeypatch):
    desks = []

    def converse(desk, talk_id, turn_id, question, about, *rest):
        desks.append((desk.open_message, about["page"]))
        return {"status": "done"}

    monkeypatch.setattr(saphira, "_converse", converse)
    for page in ("activations", "inside"):
        saphira.ask(
            studio.connection,
            studio.paths,
            studio.project,
            talk_id=None,
            question="What is this?",
            about={"page": page, "version": 1, "message": "abc", "in_training": False},
            model=saphira_model(),
            max_usd=0.0,
            writer="stand-in",
            trainer="fake",
            should_stop=lambda: False,
        )
    assert desks == [("abc", "activations"), ("", "inside")]


def saphira_model() -> str:
    return next(iter(saphira.ceilings("stand-in")))


def test_the_estimate_of_a_model_never_measured_comes_from_its_own_size(studio, trained):
    ask(studio, trained)
    work(studio)
    for model, most in (("LiquidAI/LFM2.5-1.2B-Instruct", 9), ("Qwen/Qwen3-0.6B", 6)):
        found = activations.estimate(studio.connection, "emoji", model, 5)
        assert not found["measured"] and found["memory_gb"] < most, model


def test_one_pass_counts_for_each_token_and_the_spare_one_after_the_end_does_not():
    assert used(["a", "b", "c"], [5, 9], {9}) == ["a", "b"]
    assert used(["a", "b"], [5, 6], {9}) == ["a", "b"]
    with pytest.raises(AssertionError, match="passes"):
        used(["a", "b", "c"], [5, 6], {9})


def test_the_message_is_found_in_the_whole_text_and_not_in_the_instruction():
    text = "say cat|cat|"
    offsets = [(0, 3), (3, 7), (7, 8), (8, 11), (11, 12)]
    assert message_at(offsets, text, "cat") == (3, 3)


def test_the_page_can_ask_read_and_stop(paths, trainer, studio, trained):
    with TestClient(
        create_app(paths, trainer, None, with_worker=False),
        base_url="http://127.0.0.1:4600",
        headers={"origin": "http://127.0.0.1:4600"},
    ) as page:
        path = f"/api/pipelines/{trained}/loops/1/activations"
        assert page.get(path).json()["status"] == "none"
        assert page.post(path, json={"message": "My cat"}).json()["status"] == "waiting"
        assert page.post(path, json={"message": ""}).status_code == 409
        assert page.post(f"{path}/stop", json={}).json()["status"] == "stopped"
        assert page.post(path, json={"message": ""}).json()["status"] == "waiting"
        work(studio)
        entry = page.get(path).json()["messages"][0]
        assert page.get(f"{path}/{entry['id']}").json()["question"] == entry["question"]
        assert page.get(f"{path}/..%2Findex").status_code in (400, 404)
        assert page.get(f"{path}/index").status_code == 400


def test_a_measure_saved_before_the_pieces_were_counted_still_tells_them(studio, trained):
    ask(studio, trained)
    work(studio)
    now = look(studio, trained)["messages"]
    index = next(studio.paths.home.rglob("activations/index.json"))
    held = json.loads(index.read_text())
    for entry in held["messages"]:
        del entry["pieces"]
    index.write_text(json.dumps(held))
    assert look(studio, trained)["messages"] == now
