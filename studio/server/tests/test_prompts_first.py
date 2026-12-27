"""The prompts are measured before any training, on messages kept aside. The simulated machine answers here:
no model is loaded, so these tests prove the way and the arithmetic, never a score."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.errors import Refused
from studio.steps import claude_uses
from studio.trainer import Job, Update, mac
from studio.trainer.fake import FakeTrainer

from studio import engine, examples, ledger, measure, prompt_check, saphira, tools
from studio.projects import load_project

MODEL = "LiquidAI/LFM3-1.7B"
SONNET = "claude-sonnet-5-6"
ORIGIN = "http://127.0.0.1:4600"
MEANINGS = {"🙂": "a smile", "❄️": "cold snow", "🐱": "some cat", "🎂": "birthday cake", "🚗": "red car"}


@pytest.fixture
def held(studio):
    """Examples of the use case, enough for the messages kept aside. None of them is approved yet."""
    answers = list(MEANINGS)
    made = [
        {
            **{"question": f"Tell me about number {n}", "answer": answers[n % len(answers)]},
            **{"language": "English", "topic": f"kind {n % 3}"},
        }
        for n in range(700)
    ]
    examples.add(studio.connection, "emoji", batch_id="b", source="template", rows=made)
    for answer, meaning in MEANINGS.items():
        studio.connection.execute(
            "UPDATE examples SET meaning = ?, meaning_state = 'clear' WHERE answer = ?", (meaning, answer)
        )
    examples.recheck(studio.connection, studio.project, writer="stand-in")
    return studio


class Desk:
    def __init__(self, studio, trainer=None) -> None:
        self.studio, self.trainer = studio, trainer or studio.trainer
        self.on = (studio.connection, studio.paths, self.trainer, studio.project)

    def view(self) -> dict:
        return prompt_check.view(*self.on, MODEL)

    def ask(self) -> dict:
        prompt_check.ask(*self.on, MODEL)
        return self.view()

    def work(self) -> dict:
        asked = prompt_check.next_asked(self.studio.connection)
        assert asked is not None
        prompt_check.work_one(*self.on, asked)
        return self.view()


class Watched(FakeTrainer):
    """Keeps every job, and plays the one that makes the original's file."""

    def __init__(self, home) -> None:
        super().__init__(home)
        self.jobs: list[Job] = []

    def submit(self, job: Job) -> str:
        self.jobs.append(job)
        return "made" if job.kind == prompt_check.ORIGINAL_FILE else super().submit(job)

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        if call_id != "made":
            return super().poll(job, call_id, cursor)
        return Update(state="succeeded", events=[], cursor=0, result={}, error="", billed_seconds=1.0)


def test_only_messages_kept_aside_are_read_and_never_a_frozen_test(held):
    trainer = Watched(held.paths.home)
    desk = Desk(held, trainer)
    assert desk.view()["status"] == "none" and desk.view()["result"] is None
    assert desk.ask()["status"] == "waiting"
    done = desk.work()
    assert done["status"] == "done", done
    (job,) = trainer.jobs
    asked = {question["prompt"] for task in job.spec["tasks"] for question in task["questions"]}
    frozen = {row["prompt"] for test in held.project.tests for row in test.rows}
    assert asked and all(examples.is_validation(question) for question in asked)
    assert not asked & frozen, "a test that chose something can't judge it afterwards"
    assert job.spec["trained_gguf"] == "" and job.gpu == "mac"
    names = [line["name"] for line in done["result"]["lines"]]
    assert names == list(measure.baselines(held.project, MODEL))
    assert held.connection.execute("SELECT COUNT(*) AS n FROM measurements").fetchone()["n"] == 0
    assert {entry["spent_usd"] for entry in held.ledger()} == {0.0}, "it is free"


def test_the_result_grows_old_when_the_messages_change(held):
    desk = Desk(held)
    desk.ask()
    assert not desk.work()["old"]
    question = prompt_check.messages(held.connection, held.project, writer="stand-in")[0]["id"]
    held.connection.execute("UPDATE examples SET answer = '🚀' WHERE id = ?", (question,))
    assert desk.view()["old"]


@pytest.mark.parametrize(
    ("right", "count", "expected"),
    [(100, 200, "room"), (130, 200, "room"), (198, 200, "little"), (180, 200, "unclear"), (20, 20, "little")],
)
def test_room_is_said_only_when_the_whole_range_leaves_ten_points(right, count, expected):
    low, high = measure.interval(right, count)
    found = prompt_check.room(low, high)
    assert found == ("unclear" if expected == "little" and 1 - low >= prompt_check.ROOM else expected)


def test_too_few_messages_are_refused_in_words(studio):
    made = [
        {"question": f"Hi {n}", "answer": "🙂", "language": "English", "topic": "facts"} for n in range(30)
    ]
    examples.add(studio.connection, "emoji", batch_id="b", source="template", rows=made)
    desk = Desk(studio)
    assert "add examples first" in desk.view()["cannot"]
    with pytest.raises(Refused, match="kept aside"):
        desk.ask()


def test_it_can_be_stopped_while_it_waits_and_while_it_runs(held):
    desk = Desk(held)
    desk.ask()
    with pytest.raises(Refused, match="already"):
        desk.ask()
    prompt_check.stop(held.connection, held.project, MODEL)
    assert (desk.view()["status"], desk.view()["reason"]) == ("stopped", prompt_check.STOPPED)
    desk.ask()
    held.connection.execute("UPDATE prompt_checks SET stop_requested = 1")
    assert desk.work()["reason"] == prompt_check.STOPPED
    assert ledger.committed(held.connection, "fake")[1] == 0, "nothing holds the Mac any more"


def test_a_measure_left_by_a_closed_studio_is_taken_back(held, monkeypatch):
    desk = Desk(held)
    desk.ask()

    def closes(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(prompt_check, "_follow", closes)
        with pytest.raises(KeyboardInterrupt):
            desk.work()
    assert desk.view()["status"] == "running"
    assert desk.work()["status"] == "done"


def test_the_original_is_converted_first_when_nobody_trained_it_here(held, monkeypatch):
    trainer, missing = Watched(held.paths.home), [True]
    monkeypatch.setattr(prompt_check, "_lacks_file", lambda *_: missing[0])
    desk = Desk(held, trainer)
    longer = desk.view()["estimate"]["seconds"]
    desk.ask()
    submit = trainer.submit

    def makes(job: Job) -> str:
        missing[0] = False
        return submit(job)

    monkeypatch.setattr(trainer, "submit", makes)
    assert desk.work()["status"] == "waiting", "the scoring comes next, in its own job"
    assert desk.view()["estimate"]["seconds"] < longer
    assert desk.work()["status"] == "done"
    assert [job.kind for job in trainer.jobs] == ["original", "score"]
    assert {"model", "revision", "tools", "base_gguf"} <= set(trainer.jobs[0].spec)


def test_the_original_alone_becomes_one_file(tmp_path, monkeypatch):
    from studio_gpu import export

    seen = []
    monkeypatch.setattr(export, "converter", lambda *_: tmp_path / "convert.py")
    monkeypatch.setattr(export, "fetch", lambda *_: tmp_path)
    monkeypatch.setattr(export, "_room", lambda *_: None)
    monkeypatch.setattr(export, "convert", lambda *asked: (seen.append(asked), asked[2].write_bytes(b"gguf")))

    class Report:
        def send(self, *_, **__) -> None: ...

    target = tmp_path / "models" / "original.gguf"
    told = export.original({"tools": str(tmp_path), "base_gguf": str(target)}, tmp_path, Report())
    assert told == {"base_gguf": str(target), "bytes": 4} and len(seen) == 1


def test_a_measure_saved_with_older_words_is_told_with_the_new_ones(held):
    desk = Desk(held)
    desk.ask()
    desk.work()
    held.connection.execute(
        """UPDATE prompt_checks
           SET result = json_set(result, '$.room', 'unclear', '$.title', 'Training may help a little')"""
    )
    assert desk.view()["result"]["title"] == "Too close to tell"
    told = prompt_check.for_claude(held.connection, held.project)
    assert told[MODEL]["verdict"] == "Too close to tell"


def test_the_page_asks_follows_and_stops(held):
    app = create_app(held.paths, held.trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as page:
        base = "/api/projects/emoji/prompts"
        before = page.get(base, params={"model": MODEL}).json()
        assert before["simulated"] and before["estimate"]["seconds"] > 0
        assert page.post(base, json={"model": MODEL}).json()["status"] == "waiting"
        engine._work_once(held.paths, held.trainer)
        done = page.get(base, params={"model": MODEL}).json()
        assert done["status"] == "done" and done["result"]["title"] in prompt_check.TITLES.values()
        assert page.post(f"{base}/stop", json={"model": MODEL}).status_code == 409


def test_saphira_reads_it_and_her_advice_leads_to_the_button(held):
    desk = Desk(held)
    looks = tools.Desk(connection=held.connection, paths=held.paths, project=held.project, writer="stand-in")
    known = "prompts_measured_before_training_on_messages_kept_aside"
    assert tools.overview(looks)[known] == {}
    desk.ask()
    desk.work()
    told = tools.overview(looks)[known][MODEL]
    assert told["messages_kept_aside"] == desk.view()["result"]["messages"]
    assert "Tell me about" not in json.dumps(told), "scores only, no message"
    nothing = saphira.StandInVoice().say(
        {"question": "Is it worth training?", "summary": tools.overview(looks), "looked_at": []},
        looks=0,
        model=SONNET,
        config_dir="",
        max_usd=0.0,
        should_stop=lambda: False,
    )
    wanted = saphira._wanted({**nothing.data, "model": MODEL})
    button, refused = saphira.button(looks, wanted, "turn")
    assert not refused and button["label"] == "Measure the prompts first"
    assert button["href"] == "/new/?project=emoji&model=LiquidAI%2FLFM3-1.7B#prompts"


def test_saphira_and_the_page_give_one_time_for_the_same_training(held):
    app = create_app(held.paths, held.trainer, None, with_worker=False)
    asked = {
        **{"project": "emoji", "new_examples": 0, "max_loops": 1, "writer": "stand-in"},
        **{"writer_model": SONNET, "pilot_model": SONNET},
        **tools.STARTING_SETTINGS.model_dump(),
    }
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as page:
        shown = page.get("/api/ceiling", params=asked).json()
    looks = tools.Desk(connection=held.connection, paths=held.paths, project=held.project, writer="stand-in")
    _, told = tools._models(looks, tools.Read(tool="models", version=0, other=0))
    studied = examples.to_learn(held.connection, "emoji", writer="stand-in")
    assert told["for_this_many_examples_studied"] == len(studied) < 700
    on_the_page = next(
        guess
        for guess in shown["estimates"][MODEL]
        if (guess["gpu"], guess["method"]) == ("mac", tools.STARTING_SETTINGS.method)
    )
    said = next(model for model in told["models"] if model["id"] == MODEL)["one_training_with_lora"]
    here = next(guess for guess in said if guess["machine"] == "mac")
    assert here["minutes"] == round(on_the_page["expected_seconds"] / 60)


def test_the_amount_for_claude_says_what_it_is_for():
    asked = {"max_loops": 1, "writer": "claude", "writer_model": SONNET, "pilot_model": SONNET}
    uses = claude_uses(new_examples=0, waiting=0, **asked)
    assert uses["writing"] == 0 and uses["proposing"] == pytest.approx(0.15)
    assert sum(uses.values()) == pytest.approx(0.45)


def test_it_waits_while_another_job_holds_the_mac(held):
    desk = Desk(held)
    desk.ask()
    ledger.reserve_gpu(
        held.connection,
        account="fake",
        job_id="other",
        pipeline_id="p",
        loop=0,
        step="train",
        worst_usd=0.0,
    )
    began = time.monotonic()
    assert desk.work()["status"] == "waiting" and time.monotonic() - began < 5


def test_it_never_starts_beside_another_training_on_this_mac(monkeypatch):
    """The ledger only knows the jobs of this studio, so the list of programs is read too."""
    python = mac.gpu_python()
    listed = {
        "a training of another tool": f"{python} -B train.py run 3000\n",
        "a job of this studio": f"{python} -m studio_gpu.mac /jobs/one\n",
        "an editor with its path": f"/usr/bin/vim {python} train.py\n",
    }
    found = {}
    for name, lines in listed.items():
        monkeypatch.setattr(mac.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=lines))  # noqa: B023
        found[name] = mac.other_training()
    assert found == {
        "a training of another tool": True,
        "a job of this studio": False,
        "an editor with its path": False,
    }
    monkeypatch.setattr(prompt_check, "other_training", lambda: True)
    real = SimpleNamespace(name="real")
    project = SimpleNamespace(judge=None)
    assert "Another training is using this Mac" in prompt_check._not_now(real, project, MODEL)


def test_what_it_brings_to_this_mac_is_said_before_the_click(held, monkeypatch, tmp_path):
    desk = Desk(held)
    assert desk.view()["to_make"] is None
    monkeypatch.setattr(prompt_check, "_lacks_file", lambda *_: True)
    monkeypatch.setattr(measure, "HUB", tmp_path)
    assert desk.view()["to_make"] == {"download_gb": 3.5, "file_gb": 1.9}


def test_the_first_estimate_of_short_answers_is_close_to_what_they_took(held, monkeypatch):
    monkeypatch.setattr(prompt_check, "_lacks_file", lambda *_: False)
    calls = load_project(held.paths.projects, "tool-call")
    told = prompt_check._seconds(held.connection, held.paths, held.trainer, calls, "Qwen/Qwen3-1.7B", 49)
    assert told == {"seconds": 20, "measured": False}, "49 messages, five ways, took 20 s on this Mac"
