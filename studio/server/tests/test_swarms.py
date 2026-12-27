from __future__ import annotations

import itertools
import json
import threading

import pytest
from conftest import wait_until
from studio.db import session
from studio.errors import Refused
from studio.swarms import desk
from studio.swarms.study import headline, study
from studio.trainer import swarm_job

from studio import ledger
from studio.projects import load_project

SUBJECT = "Let's plan a picnic for Sunday. What do we need?"


def made(studio) -> list[str]:
    pipeline_id = studio.to_training(examples=100)
    assert studio.advance(pipeline_id) == "done"
    return [one["id"] for one in talkers(studio)]


def emoji(studio):
    return load_project(studio.paths.projects, "emoji")


def talkers(studio) -> list[dict]:
    return desk.start_page(studio.connection, studio.paths, studio.trainer, emoji(studio))["models"]


def ask(studio, models: list[str], subject: str = SUBJECT, **settings) -> str:
    chosen = {"subject": subject, "models": models, "settings": {**desk.USUAL, **settings}}
    return desk.ask(studio.connection, studio.paths, studio.trainer, emoji(studio), **chosen)


def work(studio, connection=None) -> None:
    connection = connection or studio.connection
    asked = desk.next_asked(connection)
    desk.work_one(connection, studio.paths, studio.trainer, emoji(studio), asked)


def read(studio, name: str) -> dict:
    return desk.read(studio.connection, emoji(studio), name)


def test_a_version_and_its_original_talk_in_turn_and_every_message_is_kept(studio):
    models = made(studio)
    assert models == ["1", "original:LiquidAI/LFM3-1.7B"]
    name = ask(studio, models, times=3)
    work(studio)
    told = read(studio, name)
    assert (told["status"], told["said"], told["total"]) == ("done", 24, 24)
    assert [turn["seat"] for turn in told["threads"][0]] == [0, 1] * 4
    assert [seat["label"] for seat in told["seats"]] == ["Version 1", "Original"]
    assert all(fact["messages"] == 12 and len(fact["left"]) == 4 for fact in told["facts"])
    assert told["title"].startswith("In this swarm, ")
    assert sum(entry["spent_usd"] for entry in studio.ledger() if entry["step"] == desk.KIND) == 0


def test_the_page_opens_with_the_version_next_to_its_own_original(studio):
    made(studio)
    page = desk.start_page(studio.connection, studio.paths, studio.trainer, emoji(studio))
    assert page["suggested"] == ["1", "original:LiquidAI/LFM3-1.7B"]
    assert page["subject"] == SUBJECT
    calls = load_project(studio.paths.projects, "tool-call")
    page = desk.start_page(studio.connection, studio.paths, studio.trainer, calls)
    assert page["suggested"] == []
    assert not calls.starters or page["subject"] == calls.starters[0]["question"]


def test_a_swarm_is_only_started_with_two_to_four_models_that_are_here(studio):
    models = made(studio)
    for wrong, why in (
        (models[:1], "Choose 2 to 4"),
        ([models[0], models[0]], "different models"),
        ([models[0], "7"], "no file on this Mac"),
    ):
        with pytest.raises(Refused, match=why):
            ask(studio, wrong)
    with pytest.raises(Refused, match="characters"):
        ask(studio, models, subject="  ")
    assert desk.next_asked(studio.connection) is None


def test_a_thread_that_the_models_could_not_read_to_its_end_is_refused(studio, monkeypatch):
    models = made(studio)
    monkeypatch.setattr(desk, "SWARM_CONTEXT_TOKENS", 1000)
    with pytest.raises(Refused, match="Use fewer rounds"):
        ask(studio, models, rounds=12)


def test_a_swarm_never_starts_beside_another_job(studio):
    models = made(studio)
    ledger.reserve_gpu(
        studio.connection, account="fake", job_id="x", pipeline_id="x", loop=0, step="score", worst_usd=0.0
    )
    with pytest.raises(Refused, match="busy"):
        ask(studio, models)
    ledger.settle(studio.connection, "x", spent_usd=0.0, note="done")
    ask(studio, models)
    with pytest.raises(Refused, match="busy"):
        ask(studio, models)


def test_a_stopped_swarm_keeps_its_messages_and_frees_the_mac(studio, monkeypatch):
    models = made(studio)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "20")
    name = ask(studio, models, times=10, rounds=12)

    def background() -> None:
        with session(studio.paths.database) as connection:
            work(studio, connection)

    thread = threading.Thread(target=background)
    thread.start()
    wait_until(lambda: read(studio, name)["said"] >= 3)
    desk.stop(studio.connection, name)
    thread.join(timeout=20)
    told = read(studio, name)
    assert (told["status"], told["reason"]) == ("stopped", desk.STOPPED)
    assert 3 <= told["said"] < told["total"]
    assert not [entry for entry in studio.ledger() if entry["state"] != "settled"]


def test_a_failed_swarm_says_why_and_keeps_its_messages(studio, monkeypatch):
    models = made(studio)
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "crash")
    name = ask(studio, models)
    work(studio)
    told = read(studio, name)
    assert told["status"] == "stopped" and "out of memory" in told["reason"]
    assert told["said"] == 5


def test_the_time_shown_comes_from_the_messages_of_earlier_swarms(studio):
    models = made(studio)
    assert not desk.pace(studio.connection, emoji(studio))["measured"]
    ask(studio, models)
    work(studio)
    assert desk.pace(studio.connection, emoji(studio)) == {
        "message_seconds": 0.3,
        "load_seconds": desk.GUESSED_LOAD_SECONDS,
        "measured": True,
    }


def test_each_model_reads_its_own_messages_as_answers_and_the_others_as_one_person():
    said = [(0, "a"), (1, "b"), (2, "c"), (0, "d"), (1, "e")]
    assert swarm_job.seen_by(2, "s", said) == {
        "history": [{"role": "user", "content": "s\na\nb"}, {"role": "assistant", "content": "c"}],
        "prompt": "d\ne",
    }
    assert swarm_job.seen_by(0, "s", []) == {"history": [], "prompt": "s"}


def test_a_thread_where_the_others_said_nothing_still_ends_with_a_person():
    told = swarm_job.seen_by(0, "s", [(0, "a"), (1, "")])
    assert told["prompt"] == swarm_job.SILENCE


@pytest.mark.parametrize("seats", [2, 3, 4])
def test_a_mixed_order_gives_each_model_one_turn_per_round_and_never_two_in_a_row(seats):
    for seed in range(50):
        order = swarm_job.orders(seats, 12, mixed=True, seed=seed)
        assert all(first != second for first, second in itertools.pairwise(order))
        rounds = [order[at : at + seats] for at in range(0, len(order), seats)]
        assert all(sorted(turns) == list(range(seats)) for turns in rounds)


def thread_of(*texts: str, seats: int = 2) -> list[dict]:
    return [
        {"thread": 0, "turn": turn, "seat": turn % seats, "text": text, "finished": True}
        for turn, text in enumerate(texts)
    ]


def test_the_three_measures_are_counted_by_code(studio):
    told = study(emoji(studio), ["Version 1", "Original"], thread_of("🧺🍞", "🍷", "🧺🍞", "ok 🍷"), rounds=2)
    first, second = told["facts"]
    assert (first["kept"], first["repeats"], first["later"], first["left"]) == (2, 1, 1, [1.0, 1.0])
    assert (second["kept"], second["repeats"], second["left"]) == (1, 1, [1.0, 1.0])
    assert not told["threads"][0][3]["kept"], "a word breaks the rule"


def test_an_empty_or_cut_message_breaks_the_rule(studio):
    thread = thread_of("🧺", "")
    thread[0]["finished"] = False
    told = study(emoji(studio), ["Version 1", "Original"], thread, rounds=1)
    assert [fact["kept"] for fact in told["facts"]] == [0, 0]


def fact(label: str, kept: int, repeats: int, cut: int = 0) -> dict:
    return {
        "label": label,
        "messages": 20,
        "kept": kept,
        "cut": cut,
        "later": 15,
        "repeats": repeats,
        "left": [1.0],
    }


def test_the_sentence_says_what_happened_in_this_swarm_and_names_no_winner():
    calm, loose, loud = fact("Version 19", 20, 2), fact("Original", 16, 6), fact("Version 4", 12, 13)
    only = {"broken": "are not only emoji"}
    assert headline([calm, loose], **only) == (
        "In this swarm, the original broke the rule 4 times",
        "4 of 20 messages from the original are not only emoji, against 0 of 20 from the other model. "
        "Both models were told the same rule.",
    )
    assert headline([calm, loose, loud], **only)[0] == "In this swarm, version 4 kept saying the same thing"
    assert headline([calm, calm], **only)[0] == "In this swarm, no model stood out"


def test_a_message_that_never_ended_is_not_said_to_hold_words(studio):
    said = {"thread": 0, "turn": 0, "seat": 0, "text": "🌞" * 80, "finished": False}
    told = study(emoji(studio), ["Original", "Version 4"], [said], rounds=2)
    assert "from the original never ended" in told["line"]
    mixed = headline([fact("Original", 11, 0, cut=6), fact("Version 4", 20, 0)], broken="are not only emoji")
    assert "9 of 20 messages from the original are not only emoji, or never ended" in mixed[1]


def test_an_invisible_mark_after_an_emoji_is_not_a_word(studio):
    said = {"thread": 0, "turn": 0, "seat": 0, "text": "🍪🪟\ufe0f", "finished": True}
    told = study(emoji(studio), ["Original", "Version 4"], [said], rounds=2)
    assert told["threads"][0][0]["kept"], "the reader sees two emoji and nothing else"


def test_a_swarm_left_running_by_a_closed_studio_is_taken_back(studio):
    models = made(studio)
    name = ask(studio, models)
    studio.connection.execute("UPDATE swarms SET status = 'running' WHERE id = ?", (name,))
    assert desk.next_asked(studio.connection)[0] == name
    work(studio)
    assert read(studio, name)["reason"] == "The studio closed while it was starting."


def test_the_same_thread_gets_the_same_seed_in_every_swarm(studio):
    models = made(studio)
    specs = []
    for times in (1, 3):
        name = ask(studio, models, times=times)
        row = studio.connection.execute("SELECT * FROM swarms WHERE id = ?", (name,)).fetchone()
        specs.append(desk._make_job(studio.trainer, emoji(studio), row).spec)
        desk.stop(studio.connection, name)
    assert specs[0]["seeds"] == specs[1]["seeds"][:1]
    assert json.dumps(specs[0]["sampling"]) == json.dumps(specs[1]["sampling"])
    assert specs[0]["system"] == emoji(studio).baseline_prompt, "every model is told the same rule"
