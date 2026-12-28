"""The prompts are measured before any training, on messages kept aside. The simulated machine answers here:
no model is loaded, so these tests prove the way and the arithmetic, never a score."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from studio.benchmarks.results import least_to_show
from studio.errors import Refused
from studio.forms import sql
from studio.pipeline.writing import claude_uses
from studio.traces import lengths
from studio.trainer import Job, Update, mac
from studio.trainer.fake import FakeTrainer

from studio import (
    best_prompt,
    catalogue,
    engine,
    estimate,
    examples,
    ledger,
    llama,
    measure,
    prompt_check,
    saphira,
    tools,
)
from studio.projects import list_projects, load_project

MODEL = "LiquidAI/LFM3-1.7B"
SONNET = "claude-sonnet-5-6"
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
    question = best_prompt.messages(held.connection, held.project, writer="stand-in")[0]["id"]
    held.connection.execute("UPDATE examples SET answer = '🚀' WHERE id = ?", (question,))
    assert desk.view()["old"]


@pytest.mark.parametrize(
    ("right", "count", "expected"),
    [(100, 200, "room"), (130, 200, "room"), (198, 200, "little"), (180, 200, "unclear"), (20, 20, "little")],
)
def test_room_is_said_only_when_the_whole_range_leaves_ten_points(right, count, expected):
    low, high = measure.interval(right, count)
    found = best_prompt.room(low, high)
    assert found == ("unclear" if expected == "little" and 1 - low >= best_prompt.ROOM else expected)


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


def test_a_measure_left_by_a_closed_studio_is_taken_back(held, closes):
    desk = Desk(held)
    desk.ask()
    with closes():
        desk.work()
    assert desk.view()["status"] == "running"
    assert desk.work()["status"] == "done"


def test_the_original_is_converted_first_when_nobody_trained_it_here(held, monkeypatch):
    trainer, missing = Watched(held.paths.home), [True]
    monkeypatch.setattr(prompt_check, "_lacks_file", lambda *_: missing[0])
    desk = Desk(held, trainer)
    longer = desk.view()["estimate"]["least"]
    desk.ask()
    submit = trainer.submit

    def makes(job: Job) -> str:
        missing[0] = False
        return submit(job)

    monkeypatch.setattr(trainer, "submit", makes)
    assert desk.work()["status"] == "waiting", "the scoring comes next, in its own job"
    assert desk.view()["estimate"]["least"] < longer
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
    told = prompt_check.for_claude(held.connection, held.paths, held.project, writer="stand-in")
    assert told[MODEL]["verdict"] == "Too close to tell"


def test_the_page_asks_follows_and_stops(client, held):
    base = "/api/projects/emoji/prompts"
    before = client.get(base, params={"model": MODEL}).json()
    assert before["simulated"] and before["estimate"]["most"] >= before["estimate"]["least"] > 0
    assert client.post(base, json={"model": MODEL}).json()["status"] == "waiting"
    engine._work_once(held.paths, held.trainer)
    done = client.get(base, params={"model": MODEL}).json()
    assert done["status"] == "done" and done["result"]["title"] in prompt_check.TITLES.values()
    assert client.post(f"{base}/stop", json={"model": MODEL}).status_code == 409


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


def test_saphira_and_the_page_give_one_time_for_the_same_training(client, held):
    asked = {
        **{"project": "emoji", "new_examples": 0, "max_loops": 1, "writer": "stand-in"},
        **{"writer_model": SONNET, "pilot_model": SONNET},
        **tools.STARTING_SETTINGS.model_dump(),
    }
    shown = client.get("/api/ceiling", params=asked).json()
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
    assert not told["measured"]
    assert told["least"] <= 30, "it took 20 s, because Qwen3 hardly thinks here: ten seconds less than said"
    assert told["most"] > 65, "the same model thinks for 1.3 s on SQL"


def test_a_run_asked_during_the_measure_says_what_it_waits_for(studio, client):
    pipeline_id = studio.create()
    assert engine.held_by(studio.connection, pipeline_id) == "", "nothing else holds this Mac"
    measure_of = {"account": "mac", "job_id": "p", "pipeline_id": "prompts-emoji", "loop": 0}
    ledger.reserve_gpu(studio.connection, step="prompts", worst_usd=0.0, **measure_of)
    said = "The prompts are being measured first"
    assert client.get(f"/api/pipelines/{pipeline_id}").json()["held_by"] == said
    listed = client.get("/api/studio").json()["pipelines"]
    assert [entry["held_by"] for entry in listed if entry["id"] == pipeline_id] == [said]


def test_a_run_never_waits_for_its_own_machine(studio):
    pipeline_id = studio.create()
    own = {"account": "fake", "job_id": "own", "pipeline_id": pipeline_id, "loop": 1, "step": "train"}
    ledger.reserve_gpu(studio.connection, worst_usd=0.0, **own)
    assert engine.held_by(studio.connection, pipeline_id) == ""


def _write(held, desk, name: str, seconds: list[float]) -> None:
    digest = prompt_check._row(held.connection, held.project, MODEL)["job"]
    path = held.paths.parts / f"{best_prompt.PART}-{json.loads(digest)['digest']}-{name}-answers.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"index": at, "run": 1, "seconds": took}) for at, took in enumerate(seconds)]
    path.write_text("\n".join([*lines, '{"index": 9']), encoding="utf-8")


def test_the_time_left_follows_the_answers_already_written(held):
    desk = Desk(held)
    desk.ask()
    assert desk.view()["time_left"] is None, "it waits for this Mac"
    rows = [{"question": "q"}] * 100
    job = {"job": {"kind": prompt_check.SCORE}, "call_id": "c", "rows": rows, "digest": "d"}
    held.connection.execute("UPDATE prompt_checks SET status = 'running', job = ?", (json.dumps(job),))
    assert desk.view()["time_left"] is None, "nothing is written yet, so nothing is promised"
    names = measure.baselines(held.project, MODEL)
    judged = estimate.JUDGE_SECONDS * 100 * len(names) if held.project.judged else 0
    _write(held, desk, "original", [float(at + 1) for at in range(50)])
    to_come = [estimate.answer_span(held.project, name, MODEL, {}).times(100) for name in names[1:]]
    begun = sum(to_come, estimate.Span.exactly(50 + judged))
    assert desk.view()["time_left"] == begun.rounded(), "the prompt that has begun goes on at its own pace"
    for name in names:
        _write(held, desk, name, [float(at + 1) for at in range(100)])
    only_the_judge = {"least": round(judged), "most": round(judged)}
    assert desk.view()["time_left"] == only_the_judge


@pytest.mark.parametrize(
    ("score", "questions", "least"),
    [(0.885, 150, 0.98), (0.4, 150, 0.57), (0.95, 150, None), (0.885, 60, None), (1.0, 150, None)],
)
def test_the_score_a_version_needs_to_show_its_gain(score, questions, least):
    assert least_to_show(score, questions) == least


def test_the_measure_names_the_test_that_judges_the_version(held):
    desk = Desk(held)
    assert desk.view()["test"] is None
    desk.ask()
    told = desk.work()
    main = next(test for test in held.project.tests if test.id == held.project.main_test)
    assert (told["test"]["name"], told["test"]["questions"]) == (main.name, len(main.rows))


def _with_answers(project, *, form: str, characters: int, longest: int, answer: int, thought: int):
    test = next(test for test in project.tests if test.id == project.main_test)
    return replace(
        project,
        form=replace(project.form, name=form),
        tests=(replace(test, rows=[{"prompt": "?", "reference": "x" * characters}] * 3),),
        answer={**project.answer, "max_tokens": answer},
        answer_chars=longest,
        baseline_thinking_tokens=thought,
        meaning="exact",
    )


LABELS = {"form": "label", "characters": 7, "longest": 12, "answer": 14, "thought": 2048}
SUMS = {"form": "number", "characters": 463, "longest": 1586, "answer": 512, "thought": 2048}
SQL = {"form": "sql", "characters": 105, "longest": 600, "answer": 2048, "thought": 4096}
LABEL_SECONDS = (0.036, 0.035, 0.033, 0.062, 0.65)
SUM_SECONDS = (0.42, 0.51, 0.86, 0.49, 1.21)
SQL_SECONDS = (2.12, 1.1, 0.31, 0.28, 2.1)


@pytest.mark.parametrize(
    ("asked", "model", "ways", "took"),
    [
        (LABELS, MODEL, measure.BASELINES, 0.82),
        (SUMS, MODEL, measure.BASELINES, 3.5),
        (SUMS, MODEL, ("trained",), 0.245),
        (SQL, "Qwen/Qwen3-1.7B", ("prompt", "grammar", "examples"), 0.30),
        (SQL, "Qwen/Qwen3-1.7B", ("thinking",), 1.38),
    ],
)
def test_the_first_estimate_is_near_every_real_measure(held, asked, model, ways, took):
    project = _with_answers(held.project, **asked)
    told = sum(estimate.answer_seconds(project, name, model) for name in ways)
    assert took / 1.5 < told < took * 1.5, f"one message took {took} s on this Mac"


TIMED = [
    (LABELS, MODEL, dict(zip(measure.BASELINES, LABEL_SECONDS, strict=True))),
    (SUMS, MODEL, dict(zip(measure.BASELINES, SUM_SECONDS, strict=True))),
    (SQL, MODEL, dict(zip(measure.BASELINES, SQL_SECONDS, strict=True))),
]


@pytest.mark.parametrize(("asked", "model", "took"), TIMED, ids=["labels", "sums", "sql"])
def test_every_real_measure_falls_inside_the_range_announced_before_it(held, asked, model, took):
    project = _with_answers(held.project, **asked)
    spans = {name: estimate.answer_span(project, name, model, {}) for name in took}
    whole = sum(spans.values(), estimate.NO_TIME)
    assert whole.least < sum(took.values()) < whole.most


def test_a_model_that_thinks_aloud_on_sql_was_announced_far_too_fast(held):
    project = _with_answers(held.project, **SQL)
    told = sum(estimate.answer_seconds(project, name, MODEL) for name in measure.WITHOUT_THINKING)
    assert sum(SQL_SECONDS[:-1]) > 5 * told, (
        "one figure can't be given before this model was timed on this task"
    )


def test_more_room_makes_the_longest_time_longer_and_not_the_shortest(held):
    short, long = (
        estimate.answer_span(_with_answers(held.project, **{**SUMS, "answer": room}), "prompt", MODEL, {})
        for room in (512, 2048)
    )
    assert long.most > 3 * short.most and long.least == short.least


def test_a_measured_prompt_gives_its_own_time_everywhere(held):
    desk = Desk(held)
    desk.ask()
    desk.work()
    paces = best_prompt.paces(held.connection, held.project, MODEL)
    assert set(paces) == set(measure.baselines(held.project, MODEL))
    for name, pace in paces.items():
        assert estimate.answer_span(held.project, name, MODEL, paces) == estimate.Span.exactly(pace)
    assert desk.view()["estimate"]["measured"] is True


def test_a_time_measured_with_another_limit_is_not_the_time_of_today(held):
    desk = Desk(held)
    desk.ask()
    desk.work()
    limits = {**held.project.answer, "max_tokens": 4 * held.project.answer["max_tokens"]}
    today = replace(held.project, answer=limits)
    assert best_prompt.paces(held.connection, today, MODEL) == {}
    told = prompt_check._seconds(held.connection, held.paths, held.trainer, today, MODEL, 100)
    assert told["measured"] is False


@pytest.mark.parametrize("model", catalogue.MODELS, ids=lambda model: model.name)
def test_the_job_may_last_longer_than_the_longest_time_announced(held, model):
    for project in list_projects(held.paths.projects):
        names = measure.baselines(project, model.id)
        each = sum((estimate.answer_span(project, name, model.id, {}) for name in names), estimate.NO_TIME)
        assert each.times(best_prompt.MOST_MESSAGES).most < prompt_check.MOST_SECONDS, project.id


def test_a_measure_made_before_the_cut_answers_were_counted_is_counted_from_its_saved_answers(held):
    desk = Desk(held)
    desk.ask()
    result = desk.work()["result"]
    line, count = result["lines"][1], result["messages"]
    assert line["name"] == "prompt" and line["cut"] is None
    before = {**result, "lines": [{k: v for k, v in one.items() if k != "cut"} for one in result["lines"]]}
    held.connection.execute("UPDATE prompt_checks SET result = ?", (json.dumps(before),))
    path = held.paths.parts / f"prompts-{result['digest']}-prompt-answers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"answers": [{"answer": "🙂", "finished": False}] * count, "seconds": 1.0}))
    lines = desk.view()["result"]["lines"]
    assert [bool(one["cut"]) for one in lines] == [one["name"] == "prompt" for one in lines]
    assert lines[1]["cut"]["count"] == count
    held.connection.execute("UPDATE examples SET answer = '🚀' WHERE status != 'rejected'")
    assert desk.view()["old"] and desk.view()["result"]["lines"][1]["cut"] is None, "its limit isn't known"


RIGHT = "SELECT name FROM singer"


def _sql_measure(held, monkeypatch, *, answers: dict[str, str]) -> tuple:
    """A measure of SQL prompts as the first rule left it, with its saved answers."""
    project = load_project(held.paths.projects, "sql")
    question = "Name the singers.\n\nDatabase concert_singer:\nsinger(name)"
    rows = [{"question": question, "answer": RIGHT, "history": [], "topic": "", "speaker": "user"}] * 20
    for module in (best_prompt, prompt_check):
        monkeypatch.setattr(module, "messages", lambda *_, **__: rows)
    made, lines = best_prompt.digest(project, MODEL, rows), []
    held.paths.parts.mkdir(parents=True, exist_ok=True)
    for name in measure.baselines(project, MODEL):
        saved = {"answers": [{"answer": answers[name], "finished": True}] * 20, "seconds": 9.0}
        (held.paths.parts / f"prompts-{made}-{name}-answers.json").write_text(json.dumps(saved))
        old = best_prompt.line(project, name, rows, saved)
        score = float(answers[name] == RIGHT)
        lines.append({**{k: v for k, v in old.items() if k not in ("rule", "content")}, "score": score})
    prompts = best_prompt.prompts_digest(project, MODEL)
    best_prompt.save(
        *(held.connection, project, MODEL),
        **{"made": made, "prompts": prompts, "count": 20, "lines": lines, "seconds": 45.0},
    )
    return project, lambda: prompt_check.view(held.connection, held.paths, held.trainer, project, MODEL)


def test_a_new_rule_reads_the_saved_answers_again_and_the_old_scores_stay(held, monkeypatch):
    loud, words = f"{RIGHT}? Wait, need to check.", f"Here it is:\n```sql\n{RIGHT}\n```"
    answers = {"original": "No idea", "prompt": words, "grammar": loud, "examples": loud, "thinking": RIGHT}
    _, view = _sql_measure(held, monkeypatch, answers=answers)
    assert view()["correction"] == ""
    for _ in range(2):
        prompt_check.bring_up_to_date(held.connection, held.paths, held.trainer)
        told = view()
        lines = {line["name"]: line for line in told["result"]["lines"]}
        assert {name: line["score"] for name, line in lines.items()} == {
            **{"original": 0, "prompt": 0, "grammar": 1, "examples": 1, "thinking": 1}
        }
        moved = {name: line["before_rule"] for name, line in lines.items() if "before_rule" in line}
        assert moved == {"grammar": 0, "examples": 0}, "a score that didn't move has nothing to explain"
        assert "the first ? or </think>" in told["correction"] and not told["old"]
        assert {line["seconds"] for line in lines.values()} == {9.0}, "nothing was asked again"
    assert "20 of its 20 answers (100%) hold a right query" in told["form"]


def test_the_form_is_only_named_when_the_plain_prompt_really_finds_the_queries(held, monkeypatch):
    answers = dict.fromkeys(measure.BASELINES, "No idea") | {"thinking": RIGHT}
    _, view = _sql_measure(held, monkeypatch, answers=answers)
    prompt_check.bring_up_to_date(held.connection, held.paths, held.trainer)
    assert view()["form"] == "" == view()["correction"]


def test_a_measure_whose_messages_or_answers_are_gone_keeps_its_scores(held, monkeypatch):
    answers = dict.fromkeys(measure.BASELINES, f"{RIGHT}? Wait")
    _, view = _sql_measure(held, monkeypatch, answers=answers)
    before = view()["result"]
    next(held.paths.parts.glob("prompts-*-grammar-answers.json")).unlink()
    prompt_check.bring_up_to_date(held.connection, held.paths, held.trainer)
    assert [line["score"] for line in view()["result"]["lines"]] == [
        line["score"] for line in before["lines"]
    ]
    monkeypatch.setattr(best_prompt, "messages", lambda *_, **__: [])
    prompt_check.bring_up_to_date(held.connection, held.paths, held.trainer)
    assert [line["score"] for line in view()["result"]["lines"]] == [
        line["score"] for line in before["lines"]
    ]


def test_answers_that_the_forced_format_ended_are_counted_in_a_measure_made_before(held):
    desk = Desk(held)
    desk.ask()
    result = desk.work()["result"]
    lines = [{k: v for k, v in one.items() if k != "filled"} for one in result["lines"]]
    held.connection.execute("UPDATE prompt_checks SET result = ?", (json.dumps({**result, "lines": lines}),))
    ran_on = {"answer": "SELECT " + "a" * 600, "finished": True}
    for name in ("prompt", "grammar"):
        path = held.paths.parts / f"prompts-{result['digest']}-{name}-answers.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"answers": [ran_on] * result["messages"], "seconds": 1.0}))
    forced = replace(held.project, form=replace(held.project.form, filled=sql.filled))
    told = prompt_check._with_cuts(held.paths, forced, {**result, "lines": lines}, old=False)["lines"]
    assert {one["name"]: one["filled"] for one in told if one["filled"]} == {"grammar": result["messages"]}
    assert all(one["filled"] is None for one in desk.view()["result"]["lines"]), "emoji have no such end"


TEMPLATE_TOKENS = 8


@pytest.mark.skipif(not lengths.exact(MODEL), reason="the tokenizer of this model isn't on this Mac")
@pytest.mark.parametrize("name", ["emoji", "tool-call", "french-requests", "sql"])
def test_a_long_question_leaves_room_for_the_whole_thought_and_the_whole_answer(paths, name):
    project = load_project(paths.projects, name)
    way = measure.set_up(project, "thinking", MODEL)
    said = [way["system"], *(text for pair in way["examples"] for text in pair)]
    asked = [row["prompt"] for test in project.tests for row in test.rows]
    fixed = sum(lengths.count(said, MODEL)) + TEMPLATE_TOKENS * (len(said) + 2)
    read = fixed + max(*lengths.count(asked, MODEL), project.most_tokens)
    each = llama.CONTEXT_TOKENS // llama.PARALLEL
    assert read + way["thinking_tokens"] + project.answer["max_tokens"] <= each
