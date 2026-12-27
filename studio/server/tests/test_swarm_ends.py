"""A conversation never keeps this Mac from the runs, whatever went wrong at its end."""

from __future__ import annotations

import subprocess
import threading

import pytest
from conftest import wait_until
from studio.errors import StudioError
from studio.swarms import desk, models, thread
from test_swarms import DASH, OTTO, ask, read, said, slow, worker  # noqa: F401

from studio import background, engine


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("ps", 5), StudioError("still in memory")])
def test_a_clean_up_that_fails_does_not_end_the_worker(studio, monkeypatch, error):
    tried, quit_event, health = threading.Event(), threading.Event(), engine.Health()

    def broken(_):
        tried.set()
        raise error

    monkeypatch.setattr(models, "end_dead", broken)
    ask(studio)
    working = threading.Thread(target=engine.work, args=(studio.paths, studio.trainer, quit_event, health))
    working.start()
    assert tried.wait(timeout=20)
    working.join(timeout=1)
    alive = working.is_alive()
    quit_event.set()
    working.join(timeout=20)
    assert alive and not health.trouble


def test_a_conversation_left_running_gives_way_before_an_approved_training(studio, slow, monkeypatch):  # noqa: F811
    run = studio.create()
    studio.advance(run)
    studio.approve_examples(run)
    studio.advance(run)
    name = ask(studio)
    held = desk._begin(studio.connection, studio.trainer, desk._row(studio.connection, name))
    wait_until(lambda: (studio.paths.home / "fake-gpu" / held["job"]["id"] / "events.jsonl").is_file())
    studio.approve_price(run)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    engine._work_once(studio.paths, studio.trainer)
    assert read(studio, name)["state"]["reason"] == desk.GAVE_WAY
    engine._work_once(studio.paths, studio.trainer)
    assert studio.pipeline(run)["status"] == "done"


def test_an_end_that_was_not_confirmed_is_asked_again(studio, worker, slow, monkeypatch):  # noqa: F811
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 1)
    with monkeypatch.context() as patch:
        patch.setattr(type(studio.trainer), "cancel", lambda *_: None)
        desk.stop(studio.connection, name)
        working.join(timeout=20)
    assert [entry["state"] for entry in studio.ledger()] == ["unconfirmed"]
    desk.clear_unconfirmed(studio.connection, studio.trainer)
    assert [entry["state"] for entry in studio.ledger()] == ["settled"]
    assert read(studio, name)["state"]["reason"] == "You stopped it. Its machine is free again."


@pytest.mark.parametrize(
    "text",
    [
        '{"tool": "set_timer", "arguments": []}',
        '{"tool": "set_timer", "arguments": [["minutes", 9]]}',
        '{"tool": null, "arguments": {}}',
        "[1]",
    ],
)
def test_a_call_that_the_others_could_not_read_stays_out(text):
    assert thread.trouble([DASH, OTTO], 0, text, []) == "form"


def test_closing_the_studio_says_that_a_conversation_goes_on(studio, monkeypatch):
    monkeypatch.setattr(background, "running", lambda _: {"pid": 1, "port": 1})
    monkeypatch.setattr(background, "_is_ours", lambda *_: False)
    monkeypatch.setattr(background.os, "kill", lambda *_: None)
    monkeypatch.setattr(background.llama, "end_left", lambda _: 0)
    name = ask(studio)
    assert background.stop(studio.paths) == "Stopped."
    studio.connection.execute("UPDATE conversations SET status = 'running' WHERE id = ?", (name,))
    assert "A conversation goes on" in background.stop(studio.paths)
