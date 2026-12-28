"""A job that can't be built ends with its reason on the page, and the studio's worker goes on."""

import threading
from pathlib import Path

import pytest
from conftest import ORIGIN, wait_until
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.benchmarks import desk as benchmark_desk
from studio.errors import StepFailed
from studio.judging import desk as judge_desk
from studio.judging import rules as judging
from test_judge import POLITE, _train, judge, replies  # noqa: F401
from test_prompts_first import held  # noqa: F401

from studio import activations, engine, examples, inside, prompt_check

MODEL = "LiquidAI/LFM3-1.7B"
ERRORS = {
    "file": PermissionError(13, "Permission denied"),
    "studio": StepFailed("The tool that answers was not found."),
}


@pytest.fixture
def trained(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    return pipeline_id


def _ask(studio, module, pipeline_id: str) -> None:
    on = (studio.connection, studio.paths, studio.trainer, studio.project)
    if module is prompt_check:
        module.ask(*on, MODEL)
    elif module is benchmark_desk:
        module.ask(*on, pipeline_id, 1, ["gsm8k"])
    else:
        module.ask(*on, pipeline_id, 1, *([""] if module is activations else []))


def _told(studio, table: str) -> tuple[str, str]:
    row = studio.connection.execute(f"SELECT status, reason FROM {table}").fetchone()
    return row["status"], row["reason"]


@pytest.mark.parametrize("kind", ERRORS)
@pytest.mark.parametrize(
    ("module", "table"),
    [(inside, "insides"), (activations, "activations"), (benchmark_desk, "benchmark_jobs")],
)
def test_a_job_that_cant_be_built_ends_with_its_reason_and_can_be_asked_again(
    studio, trained, monkeypatch, module, table, kind
):
    _ask(studio, module, trained)
    with monkeypatch.context() as patched:
        patched.setattr(module, "_make_job", _raises(ERRORS[kind]))
        engine._work_once(studio.paths, studio.trainer)
    status, reason = _told(studio, table)
    assert status == "stopped" and str(ERRORS[kind]) in reason
    assert module.next_asked(studio.connection) is None, "it is never tried again by itself"
    _ask(studio, module, trained)
    engine._work_once(studio.paths, studio.trainer)
    assert _told(studio, table) == ("done", "")


@pytest.mark.parametrize("damage", [b'{"question": "Hel', b'{"question": "caf\xc3'])
def test_a_damaged_file_ends_the_job_with_its_name_and_the_studio_goes_on(studio, trained, damage):
    _ask(studio, inside, trained)
    file = studio.paths.run_dir(trained, 1) / "validation.jsonl"
    whole = file.read_bytes()
    file.write_bytes(whole + damage)
    engine._work_once(studio.paths, studio.trainer)
    status, reason = _told(studio, "insides")
    assert status == "stopped" and "validation.jsonl is damaged" in reason
    file.write_bytes(whole)
    _ask(studio, inside, trained)
    engine._work_once(studio.paths, studio.trainer)
    assert _told(studio, "insides") == ("done", "")


@pytest.mark.parametrize("kind", ERRORS)
def test_prompts_that_cant_be_prepared_end_with_their_reason(held, monkeypatch, kind):  # noqa: F811
    _ask(held, prompt_check, "")
    monkeypatch.setattr(prompt_check, "_tasks", _raises(ERRORS[kind]))
    engine._work_once(held.paths, held.trainer)
    assert _told(held, "prompt_checks") == ("stopped", f"It could not start: {ERRORS[kind]}")


@pytest.mark.parametrize("kind", ERRORS)
def test_a_reading_that_cant_be_prepared_ends_with_its_reason(judge, monkeypatch, kind):  # noqa: F811
    judge.post("read", {"rules": [judging.SAME_MEANING]})
    monkeypatch.setattr(judge_desk, "_reading_tasks", _raises(ERRORS[kind]))
    judge.work()
    assert judge_desk.next_asked(judge.connection) is None
    assert judge_desk._row(judge.connection, judge.project)["reason"] == f"It could not start: {ERRORS[kind]}"


def test_other_rules_say_that_the_messages_kept_aside_cant_be_read(judge, studio):  # noqa: F811
    pipeline_id = _train(studio, judge.id)
    judge.post("rules", {"rules": [judging.SAME_MEANING, POLITE]})
    (studio.paths.run_dir(pipeline_id, 1) / "validation.jsonl").unlink()
    judge.work()
    assert judge_desk.next_asked(judge.connection) is None
    assert judge.get()["reason"] == f"It could not start: {examples.NOT_READ}: No such file or directory."


@pytest.mark.parametrize("view", ["inside", "activations"])
@pytest.mark.parametrize(
    ("lose", "why"),
    [(Path.unlink, "No such file or directory"), (lambda path: path.chmod(0), "Permission denied")],
    ids=["gone", "closed"],
)
def test_the_page_says_that_the_messages_kept_aside_cant_be_read(studio, trained, view, lose, why):
    told = f"{examples.NOT_READ}: {why}."
    _ask(studio, inside, trained)
    lose(studio.paths.run_dir(trained, 1) / "validation.jsonl")
    engine._work_once(studio.paths, studio.trainer)
    assert _told(studio, "insides") == ("stopped", f"It could not start: {told}")
    app = create_app(studio.paths, studio.trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as opened:
        shown = opened.get(f"/api/pipelines/{trained}/loops/1/{view}")
    assert (shown.status_code, shown.json()) == (400, {"error": told})


@pytest.mark.parametrize("kind", ERRORS)
def test_the_worker_goes_on_with_the_next_job(studio, trained, monkeypatch, kind):
    monkeypatch.setattr(activations, "_make_job", _raises(ERRORS[kind]))
    monkeypatch.setattr(engine, "IDLE_SECONDS", 0.01)
    monkeypatch.setattr(threading, "excepthook", lambda _: None)
    _ask(studio, activations, trained)
    _ask(studio, inside, trained)
    health, leave = engine.Health(), threading.Event()
    worker = threading.Thread(target=engine.work, args=(studio.paths, studio.trainer, leave, health))
    worker.start()
    try:
        wait_until(lambda: health.trouble or _told(studio, "insides")[0] == "done")
    finally:
        leave.set()
        worker.join(30)
    assert health.trouble == ""
    assert _told(studio, "activations")[0] == "stopped", "the broken one goes first"
    assert _told(studio, "insides")[0] == "done"


def _raises(error: Exception):
    def broken(*_, **__):
        raise error

    return broken
