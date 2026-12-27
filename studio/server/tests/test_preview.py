from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.config import HOME_VARIABLE, PREVIEW_OFF, PREVIEW_VARIABLE, TRAINING_OFF
from studio.errors import Refused, StudioError
from studio.trainer import modal_gpu

from studio import claude_cli, cli, engine, ledger


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.setenv(PREVIEW_VARIABLE, "1")


def call() -> None:
    claude_cli.ask(
        prompt="",
        system="",
        schema={},
        model=claude_cli.MODELS[0],
        config_dir="",
        max_usd=0.1,
        max_seconds=1,
        should_stop=lambda: False,
    )


def test_no_program_is_started_for_claude_in_a_preview(preview, monkeypatch):
    monkeypatch.setattr(claude_cli.subprocess, "Popen", lambda *_, **__: pytest.fail("Claude was started"))
    monkeypatch.setattr(claude_cli.subprocess, "run", lambda *_, **__: pytest.fail("Claude was started"))
    with pytest.raises(Refused, match="off in this preview"):
        call()
    assert claude_cli.account("") == {"signed_in": False, "email": "", "plan": "", "error": PREVIEW_OFF}


def test_modal_has_one_door_and_a_preview_closes_it(preview):
    assert modal_gpu.ModalTrainer(Path("studio.db")).unavailable() == PREVIEW_OFF
    with pytest.raises(Refused, match="off in this preview"):
        modal_gpu._modal()


def test_a_question_or_new_examples_are_refused_before_anything_starts(preview, studio):
    assert ledger.claude_left(studio.connection, "claude") == 0
    assert ledger.claude_refusal(studio.connection, account="claude", worst_usd=0.45) == PREVIEW_OFF
    with pytest.raises(Refused, match="off in this preview"):
        ledger.reserve_question(studio.connection, account="claude", entry_id="one", worst_usd=0.1)


def test_a_simulated_training_can_still_be_tried_and_ends_without_a_proposal(preview, studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    step = studio.step(pipeline_id, "propose")
    assert (step["status"], step["error"]) == ("skipped", PREVIEW_OFF)
    assert (
        engine.claude_ceiling(
            new_examples=0,
            max_loops=1,
            writer="claude",
            writer_model=claude_cli.MODELS[0],
            pilot_model=claude_cli.MODELS[0],
            waiting=0,
        )
        == 0
    )


def as_if_real(studio, pipeline_id: str) -> None:
    studio.connection.execute("UPDATE pipelines SET trainer = 'real' WHERE id = ?", (pipeline_id,))


def test_no_run_starts_in_a_preview_since_it_would_share_the_mac_with_the_studio(studio, monkeypatch):
    halted = studio.create()
    assert studio.advance(halted) == "waiting"
    engine.stop(studio.connection, studio.trainer, halted)
    fresh = studio.create()
    assert studio.advance(fresh) == "waiting"
    for one in (halted, fresh):
        as_if_real(studio, one)
    monkeypatch.setenv(PREVIEW_VARIABLE, "1")
    with pytest.raises(Refused, match="Training is off"):
        studio.create(trainer="real")
    with pytest.raises(Refused, match="Training is off"):
        studio.approve_examples(fresh)
    with pytest.raises(Refused, match="Training is off"):
        engine.resume(studio.connection, studio.paths, studio.trainer, halted)
    assert studio.step(fresh, "approve")["status"] == "waiting", "a refused click changes nothing"


def test_a_run_that_was_going_in_the_copied_data_is_stopped_and_not_taken_over(studio, monkeypatch):
    pipeline_id = studio.to_training()
    as_if_real(studio, pipeline_id)
    monkeypatch.setenv(PREVIEW_VARIABLE, "1")
    monkeypatch.setattr(engine, "_run_step", lambda *_: pytest.fail("the preview trained"))
    assert studio.advance(pipeline_id) == "stopped"
    assert studio.pipeline(pipeline_id)["reason"] == TRAINING_OFF


def test_the_form_says_that_training_is_off_before_the_click(preview, studio, monkeypatch):
    monkeypatch.setattr(studio.trainer, "name", "real", raising=False)
    app = create_app(studio.paths, studio.trainer, None, with_worker=False)
    asked = {"project": studio.project.id, "new_examples": 0, "max_loops": 1, "writer": "claude"}
    models = {"writer_model": claude_cli.MODELS[0], "pilot_model": claude_cli.MODELS[0]}
    with TestClient(app, base_url="http://127.0.0.1") as page:
        settings = page.get("/api/studio").json()["starting_settings"]
        told = page.get("/api/ceiling", params={**asked, **models, **settings}).json()
    assert told["refusal"] == TRAINING_OFF


def test_the_page_is_told_that_it_shows_a_copy(preview, studio):
    app = create_app(studio.paths, studio.trainer, None, with_worker=False)
    with TestClient(app, base_url="http://127.0.0.1") as page:
        told = page.get("/api/studio").json()
        assert told["preview"] is True and told["claude"]["closed"] == PREVIEW_OFF


def test_a_preview_never_opens_the_real_data(monkeypatch):
    monkeypatch.delenv(HOME_VARIABLE, raising=False)
    monkeypatch.setenv(PREVIEW_VARIABLE, "")
    with pytest.raises(StudioError, match="needs a copy"):
        cli._execute(cli._parser().parse_args(["--preview", "status"]))
