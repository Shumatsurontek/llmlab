"""Agents join and leave while they talk, between two messages. The group is always what was saved."""

from __future__ import annotations

import itertools
import json
import os
import random
import signal
import threading

import pytest
from conftest import wait_until
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.db import dumps, session
from studio.errors import Refused, StepFailed
from studio.swarms import colors, desk, group, limits, thread
from studio.swarms.thread import Change, Said
from studio.trainer import swarm_job
from test_swarms import (  # noqa: F401
    DASH,
    FOUR,
    JUNO,
    MIRA,
    MOMO,
    ORIGIN,
    ORIGINALS,
    OTTO,
    SUBJECT,
    ask,
    read,
    said,
    seated,
    slow,
    thread_of,
    turn,
    worker,
)

OTHERS = [f"original:{name}" for name in ("LiquidAI/LFM2.5-1.2B-Instruct", "Qwen/Qwen3-0.6B")]
JUNO_ID, PIP_ID = OTHERS
OTTO_ID, MIRA_ID = ORIGINALS
CLOSE_FOURS = 0.4
GONE_MIRA = thread.Agent(**{**MIRA.__dict__, "here": False})


def told(name: str, *, animal="hare", color="blue", here=True, gb=1.0, file="") -> dict:
    looks = {"id": name.lower(), "name": name, "animal": animal, "color": color, "here": here}
    return {**looks, "character": "", "way": "words", "system": "", "file": file or name, "memory_gb": gb}


def change(studio, name: str, joins=None, leaves=None, place=None) -> None:
    given = {"joins": joins, "leaves": leaves, "place": place}
    desk.change(studio.connection, studio.paths, studio.trainer, name, **given)


def join(studio, name: str, agent: str = JUNO_ID) -> None:
    change(studio, name, joins=agent)


def leave(studio, name: str, agent: str = MIRA_ID) -> None:
    change(studio, name, leaves=agent)


def names(studio, name: str) -> list[str]:
    return [one["name"] for one in read(studio, name)["agents"] if one["here"]]


def asked(studio, name: str) -> list[tuple]:
    return [(one["joins"] and one["joins"]["name"], one["leaves"]) for one in read(studio, name)["asked"]]


def came(studio, name: str) -> list[tuple]:
    told = read(studio, name)
    return [(told["agents"][one["seat"]]["name"], one["joined"]) for one in told["came"]]


# What the others read, and who speaks


def test_who_joined_and_who_left_is_a_line_of_the_thread_that_nobody_said():
    spoken = thread_of((0, "Rain again."), (1, "Bring a tent."), (0, "Two tents."))
    moves = [Change(before=1, seat=2, joined=True), Change(before=3, seat=1, joined=False)]
    group_now = [OTTO, GONE_MIRA, JUNO]
    lines = ["Otto: Rain again.", "[Juno joined the group]", "Mira: Bring a tent.", "Otto: Two tents."]
    assert thread.remembered(group_now, spoken, moves) == [*lines, "[Mira left the group]"]
    (system, asked), _ = thread.shown_to(group_now, 2, SUBJECT, spoken, "Disagree.", "", moves)
    assert "Mira" not in system["content"], "one that left is not among those who are there"
    assert "[Mira left the group]\n\nWrite Juno's next message. Disagree." in asked["content"]
    assert SUBJECT in asked["content"] and "Otto: Rain again." in asked["content"]


def test_a_change_is_forgotten_with_the_messages_around_it():
    spoken = thread_of(*((place % 2, f"message {place}") for place in range(30)))
    old, new = Change(before=5, seat=2, joined=True), Change(before=25, seat=2, joined=False)
    lines = thread.remembered(FOUR, spoken, [old, new])
    assert len(lines) == limits.TALK_MEMORY_MESSAGES + 1
    assert lines[lines.index("[Juno left the group]") + 1] == "Mira: message 25"


def test_a_newcomer_speaks_next_unless_somebody_was_named():
    came = [Change(before=20, seat=2, joined=True)]
    quiet = thread_of(*((place % 2, "Well.") for place in range(20)))
    assert all(turn([OTTO, MIRA, JUNO], quiet, seed, changes=came) == (2, thread.NEW) for seed in range(10))
    called = [*quiet[:-1], Said(place=19, seat=1, text="Otto, what now?")]
    assert turn([OTTO, MIRA, JUNO], called, changes=came) == (0, thread.NAMED)
    after = [*quiet, Said(place=20, seat=2, text="Hello."), Said(place=21, seat=0, text="Well.")]
    assert {turn([OTTO, MIRA, JUNO], after, seed, changes=came)[1] for seed in range(20)} == {thread.WAITED}


def test_one_that_comes_back_was_not_left_out_while_it_was_away():
    spoken = thread_of((2, "Hello."), *((place % 2, "Well.") for place in range(20)))
    came = [Change(before=20, seat=2, joined=True)]
    assert thread.silence(2, spoken, came) == 2
    assert thread.silence(2, spoken) == 20


def test_nobody_gives_the_turn_to_an_agent_that_left_or_speaks_to_it():
    those = [OTTO, GONE_MIRA, JUNO, DASH]
    spoken = thread_of((0, "a"), (1, "Mira, more?"), (0, "Mira, are you there?"))
    for seed in range(40):
        assert turn(those, spoken, seed)[0] in (2, 3)
        rng = random.Random(seed)
        last = thread_of((0, "a"), (1, "I am off."))
        kind, note = thread.note_for(those, 0, SUBJECT, last, ["angle", "settle", "example"], rng)
        assert "Mira" not in note and kind not in thread.TO_THE_LAST
    assert thread.named_in(those, "Mira was right, Juno.", but=0) == [2]
    assert thread.asks(those, 0, spoken) == 2


def test_the_first_message_of_a_group_whose_last_speaker_left_goes_to_anybody():
    spoken = thread_of((0, "a"), (1, "b"))
    seats = {turn([OTTO, GONE_MIRA, JUNO, MOMO], spoken, seed)[0] for seed in range(60)}
    assert seats <= {0, 2, 3} and {0, 2} <= seats


# The group


def test_an_agent_keeps_its_seat_when_it_leaves_and_takes_it_again_when_it_comes_back():
    those = group.started([told("Otto"), told("Mira"), told("Juno")])
    left, moved = group.after(those, None, "mira")
    assert moved == [{"seat": 1, "joined": False}] and [one["here"] for one in left] == [True, False, True]
    more, moved = group.after(left, told("Pip"), None)
    assert moved == [{"seat": 3, "joined": True}] and more[3]["place"] == 1, "the place is free again"
    back, moved = group.after(more, {**told("Mira"), "name": "Zelda", "file": "moved"}, None)
    assert moved == [{"seat": 1, "joined": True}]
    assert back[1] == {**those[1], "file": "moved", "place": 3}, "in this thread its name and color stay"


def test_a_swap_is_one_change_and_the_newcomer_takes_the_place():
    those = group.started([told(name) for name in ("Otto", "Mira", "Juno", "Pip")])
    after, moved = group.after(those, told("Dash"), "mira")
    assert moved == [{"seat": 1, "joined": False}, {"seat": 4, "joined": True}]
    assert after[4]["place"] == 1 and [after[seat] for seat in (0, 2, 3)] == [
        those[seat] for seat in (0, 2, 3)
    ]
    two = group.started([told("Otto"), told("Mira")])
    assert len(group.here(group.after(two, told("Dash"), "mira")[0])) == 2


def test_a_group_has_two_to_four_agents_with_different_names():
    two = group.started([told("Otto"), told("Mira")])
    with pytest.raises(Refused, match="Two is the least"):
        group.after(two, None, "mira")
    with pytest.raises(Refused, match="Otto is already"):
        group.after(two, told("Otto"), None)
    with pytest.raises(Refused, match="isn't in the conversation"):
        group.after(two, told("Pip"), "juno")
    with pytest.raises(Refused, match="called mira was already"):
        group.after(two, {**told("mira"), "id": "another"}, None)
    four = group.started([told(name) for name in ("Otto", "Mira", "Juno", "Pip")])
    with pytest.raises(Refused, match="Four is the most"):
        group.after(four, told("Dash"), None)


def test_a_newcomer_looks_like_nobody_of_its_animal_and_nobody_else_changes():
    close, groups = 0, 0
    for worn in itertools.product(colors.COLORS, repeat=4):
        those: list[dict] = []
        for color in worn:
            before = [dict(one) for one in those]
            those = group.started([*those, told("New", color=color)])
            assert those[:-1] == before
        shown = [one["color"] for one in those]
        assert len(set(shown)) == 4 and shown[0] == worn[0]
        assert not any(colors._close(*pair) for pair in itertools.combinations(shown[:3], 2))
        groups += 1
        close += any(colors._close(*pair) for pair in itertools.combinations(shown, 2))
    assert close / groups < CLOSE_FOURS, "only four of one animal can have to share close colors"


def test_two_animals_can_share_a_color_so_a_dragged_one_does_not_change():
    those = group.started([told("Mira", animal="hedgehog", color="cyan"), told("Vivi", color="cyan")])
    assert [one["color"] for one in those] == ["cyan", "cyan"]


def test_a_newcomer_rather_leaves_the_color_of_one_that_left():
    those = group.started([told("Otto"), told("Mira", animal="owl"), told("Juno", color="straw")])
    left, _ = group.after(those, None, "juno")
    after, _ = group.after(left, told("Pip", color="straw"), None)
    assert after[3]["color"] not in ("blue", "straw")


# The job, with models that a test holds


class Models:
    """Which model files are open, as the real job keeps them. One can be slow to open, or fail."""

    def __init__(self, broken: str = "", slow_for: int = 0) -> None:
        self.open: set[str] = set()
        self.broken, self.slow_for, self.looked = broken, slow_for, 0

    def look_ahead(self, agents: list[dict]) -> None:
        self.looked += bool(set(group.files(agents)) - self.open)

    def ready(self, agents: list[dict]) -> bool:
        return self.looked >= self.slow_for or set(group.files(agents)) <= self.open

    def settle(self, agents: list[dict]) -> None:
        if self.broken in group.files(agents):
            raise StepFailed("llama.cpp could not load it")
        self.open = set(group.files(agents))


def conversed(asked_at: list[tuple[int, dict]], models: Models, most=20) -> list[dict]:
    """A conversation of Otto and Mira where each change is asked for once so many messages were shown."""
    sent: list[dict] = []
    clock, count = [0.0], itertools.count()

    def asked_now() -> list[dict]:
        spoken = sum(one["type"] == "message" for one in sent)
        nothing = {"joins": None, "leaves": None, "undoes": None}
        numbered = enumerate(asked_at)
        return [{"number": number, **nothing, **what} for number, (at, what) in numbered if spoken >= at]

    def write(*_) -> tuple[str, bool]:
        rng = random.Random(next(count))
        return " ".join("".join(rng.sample("abdeilmnorstu", 6)) for _ in range(7)), True

    def wait(seconds: float) -> None:
        clock[0] += seconds

    agents = group.started([told("Otto"), told("Mira")])
    models.settle(agents)
    spec = {"agents": agents, "subject": SUBJECT, "said": [], "changes": [], "seed": 3}
    spec |= {"most_messages": most, "most_seconds": 1800}

    def send(kind: str, **event) -> None:
        sent.append({"type": kind, **event})

    ended = swarm_job.converse(spec, write, send, wait, lambda: None, lambda: clock[0], asked_now, models)
    assert ended["ended"] == "messages"
    return sent


def only(sent: list[dict], kind: str) -> list[dict]:
    return [one for one in sent if one["type"] == kind]


def test_a_change_is_made_between_two_messages_and_the_newcomer_then_talks():
    models = Models()
    sent = conversed([(4, {"joins": told("Juno")}), (10, {"leaves": "otto"})], models)
    kinds = [one["type"] for one in sent]
    for at, one in enumerate(sent):
        if one["type"] == "change":
            assert kinds[at - 1] == "message" and kinds[at + 1] == "writing", "never inside a message"
    assert [(one["status"], one["before"]) for one in only(sent, "change")] == [("done", 4), ("done", 10)]
    messages = only(sent, "message")
    assert len(messages) == 20, "a change isn't a message"
    assert all(one["seat"] != 2 for one in messages[:4]) and messages[4]["seat"] == 2
    assert messages[4]["chosen"] in (thread.NEW, thread.NAMED)
    assert {one["seat"] for one in messages[10:]} == {1, 2}
    assert models.open == {"Mira", "Juno"}


def test_the_others_go_on_talking_while_the_model_of_a_newcomer_opens():
    sent = conversed([(3, {"joins": told("Juno")})], Models(slow_for=40))
    (joined,) = only(sent, "change")
    assert joined["status"] == "done" and joined["before"] > 4


def test_a_newcomer_whose_model_does_not_open_stays_out_and_the_others_go_on():
    models = Models(broken="Juno")
    sent = conversed([(3, {"joins": told("Juno")}), (6, {"joins": told("Juno"), "leaves": "otto"})], models)
    changes = [(one["status"], one["reason"]) for one in only(sent, "change")]
    assert changes == [("refused", "Juno could not join: llama.cpp could not load it")] * 2
    assert {one["seat"] for one in only(sent, "message")} == {0, 1}, "half a swap is never made"
    assert models.open == {"Otto", "Mira"}


def test_a_departure_is_refused_by_the_job_too_when_the_newcomer_before_it_stayed_out():
    asked_at = [(3, {"joins": told("Juno")}), (3, {"leaves": "otto"})]
    sent = conversed(asked_at, Models(broken="Juno"))
    assert [one["reason"] for one in only(sent, "change")][1] == group.FEWEST


def test_a_change_can_be_taken_back_until_it_is_made():
    asked_at = [(3, {"joins": told("Juno")}), (5, {"undoes": 0})]
    sent = conversed(asked_at, models := Models(slow_for=10_000))
    assert [(one["number"], one["status"]) for one in only(sent, "change")] == [(0, "withdrawn"), (1, "done")]
    assert models.open == {"Otto", "Mira"}
    late = conversed(asked_at, models := Models())
    assert [(one["number"], one["status"]) for one in only(late, "change")] == [(0, "done"), (1, "refused")]
    assert models.open == {"Otto", "Mira", "Juno"}


# The whole way, with the simulated models


def test_agents_join_leave_and_swap_while_they_talk(studio, worker, slow):  # noqa: F811
    name = ask(studio)
    before = read(studio, name)["agents"]
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 2)
    join(studio, name)
    assert asked(studio, name) == [("Juno", None)]
    assert names(studio, name) == ["Otto", "Mira"], "the group is what the job confirmed"
    wait_until(lambda: names(studio, name) == ["Otto", "Mira", "Juno"], 20)
    change(studio, name, joins=PIP_ID, leaves=MIRA_ID)
    wait_until(lambda: names(studio, name) == ["Otto", "Juno", "Pip"], 20)
    swapped = read(studio, name)["came"][-1]["before"]
    wait_until(lambda: said(studio, name) >= swapped + 2, 20)
    desk.pause(studio.connection, name)
    working.join(timeout=20)
    after = read(studio, name)
    assert after["agents"][0] == before[0] and after["agents"][1] == {**before[1], "here": False}
    assert came(studio, name) == [("Juno", True), ("Mira", False), ("Pip", True)] and after["asked"] == []
    joined = after["came"][0]["before"]
    seats = {one["place"]: one["seat"] for one in after["messages"]}
    assert all(seat != 2 for place, seat in seats.items() if place < joined)
    assert all(seat != 3 for place, seat in seats.items() if place < swapped)
    assert all(seat != 1 for place, seat in seats.items() if place >= swapped)
    assert {2, 3} <= set(seats.values())


def test_a_change_asked_for_during_a_pause_waits_for_them_to_go_on(studio, monkeypatch):
    monkeypatch.setattr(desk, "TALK_MESSAGES", 6)
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    join(studio, name)
    leave(studio, name)
    join(studio, name, PIP_ID)
    desk.undo(studio.connection, name, 2)
    assert asked(studio, name) == [("Juno", None), (None, MIRA_ID)]
    assert names(studio, name) == ["Otto", "Mira"]
    desk.go_on(studio.connection, studio.trainer, name)
    assert names(studio, name) == ["Otto", "Juno"] and asked(studio, name) == []
    spec = desk._make_job(studio.connection, studio.trainer, desk._row(studio.connection, name)).spec
    assert spec["changes"] == [
        {"before": 6, "seat": 2, "joined": True},
        {"before": 6, "seat": 1, "joined": False},
    ]
    desk.work_one(studio.connection, studio.trainer, name)
    talk = read(studio, name)["messages"]
    later = talk[6:]
    assert len(later) == 6 and {one["seat"] for one in later} == {0, 2}
    called = talk[5]["text"].startswith("Otto,")
    first = later[1 if called else 0]
    assert (first["seat"], first["chosen"]) == (2, thread.NEW), "a newcomer waits only for one just named"


def test_a_change_is_taken_back_while_they_talk(studio, worker, slow):  # noqa: F811
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 1)
    join(studio, name)
    desk.undo(studio.connection, name, 0)
    assert asked(studio, name) == [], "the page shows it at once"
    seen = said(studio, name)
    wait_until(lambda: said(studio, name) > seen + 2, 20)
    assert names(studio, name) == ["Otto", "Mira"] and came(studio, name) == []
    with pytest.raises(Refused, match="already done"):
        desk.undo(studio.connection, name, 0)
    desk.stop(studio.connection, name)
    working.join(timeout=20)


def test_a_newcomer_that_does_not_fit_is_refused_with_both_figures_and_the_others_go_on(
    studio,
    worker,  # noqa: F811
    slow,  # noqa: F811
    monkeypatch,
):
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 1)
    monkeypatch.setattr(desk, "_free_gb", lambda _: 0.2)
    with pytest.raises(Refused, match=r"Juno needs \d\.\d GB of memory and this Mac has 0\.2 GB free"):
        join(studio, name)
    assert asked(studio, name) == []
    seen = said(studio, name)
    wait_until(lambda: said(studio, name) > seen + 1, 20)
    desk.stop(studio.connection, name)
    working.join(timeout=20)


def test_a_newcomer_that_no_longer_fits_at_its_turn_stays_out(studio, worker, slow, monkeypatch):  # noqa: F811
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "full")
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 1)
    join(studio, name)
    wait_until(lambda: read(studio, name)["refused"], 20)
    assert "0.5 GB free" in read(studio, name)["refused"][0]["reason"] and asked(studio, name) == []
    seen = said(studio, name)
    wait_until(lambda: said(studio, name) > seen + 1, 20)
    assert names(studio, name) == ["Otto", "Mira"]
    desk.stop(studio.connection, name)
    working.join(timeout=20)


def test_the_memory_of_one_that_leaves_counts_for_the_next_and_a_shared_file_costs_nothing():
    here_now = group.started([told("Otto", gb=2.0), told("Mira", gb=3.0), told("Juno", gb=1.0)])
    soon, _ = group.after(here_now, None, "mira")
    big, twin = told("Pip", gb=3.4), told("Dash", gb=9.0, file="Otto")
    desk._refuse_if_it_does_not_fit(big, here_now, soon, 0.5)
    desk._refuse_if_it_does_not_fit(twin, here_now, here_now, 0.0)
    with pytest.raises(Refused, match=r"needs 3\.4 GB of memory and this Mac has 0\.5 GB"):
        desk._refuse_if_it_does_not_fit(big, here_now, here_now, 0.5)
    waited_for, _ = group.after(here_now, told("Nora", gb=0.4), None)
    with pytest.raises(Refused, match=r"has 0\.1 GB"):
        desk._refuse_if_it_does_not_fit(big, here_now, waited_for, 0.5)


def test_one_conversation_has_a_limit_of_changes(studio, monkeypatch):
    monkeypatch.setattr(desk, "TALK_CHANGES", 2)
    name = ask(studio)
    join(studio, name)
    leave(studio, name, JUNO_ID)
    with pytest.raises(Refused, match="changed 2 times"):
        join(studio, name)


def test_a_conversation_that_is_full_takes_nobody_any_more(studio, monkeypatch):
    monkeypatch.setattr(desk, "TALK_ALL_MESSAGES", 4)
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    with pytest.raises(Refused, match="the most the studio keeps"):
        join(studio, name)


def test_an_agent_can_stand_somewhere_else_without_a_word_in_the_thread(studio):
    name = ask(studio, places=[3, 1])
    change(studio, name, joins=JUNO_ID, place=0)
    desk.move(studio.connection, name, OTTO_ID, 1)
    told_now = read(studio, name)
    assert [one["place"] for one in told_now["agents"]] == [1, 3]
    desk.move(studio.connection, name, JUNO_ID, 3)
    told_now = read(studio, name)
    assert [one["place"] for one in told_now["agents"]] == [1, 0]
    assert told_now["asked"][0]["joins"]["place"] == 3 and told_now["came"] == []
    with pytest.raises(Refused, match="isn't in"):
        desk.move(studio.connection, name, PIP_ID, 2)
    with pytest.raises(Refused, match="place of its own"):
        ask(studio, places=[1, 1])


def _begun(studio, name: str) -> dict:
    held = desk._begin(studio.connection, studio.trainer, desk._row(studio.connection, name))
    events = studio.paths.home / "fake-gpu" / held["job"]["id"] / "events.jsonl"
    wait_until(lambda: events.is_file() and '"message"' in events.read_text(), 20)
    return held


def test_a_studio_that_restarts_in_the_middle_of_a_join_finds_it_again(studio, slow):  # noqa: F811
    name = ask(studio)
    _begun(studio, name)
    join(studio, name)
    assert asked(studio, name) == [("Juno", None)], "the studio is closed, so nobody passes it on"

    def pause_once_it_is_there() -> None:
        with session(studio.paths.database) as connection:
            wait_until(lambda: len(desk.read(connection, name)["agents"]) == 3, 20)
            desk.pause(connection, name)

    other = threading.Thread(target=pause_once_it_is_there)
    other.start()
    desk.work_one(studio.connection, studio.trainer, name)
    other.join(timeout=20)
    assert came(studio, name) == [("Juno", True)]
    assert names(studio, name) == ["Otto", "Mira", "Juno"]


def test_the_events_of_a_job_read_twice_change_the_group_once(studio, slow):  # noqa: F811
    name = ask(studio)
    held = _begun(studio, name)
    join(studio, name)
    first = desk._Follower(studio.connection, studio.trainer, name, held)
    wait_until(lambda: first.read() and len(read(studio, name)["agents"]) == 3, 20)
    before = read(studio, name)
    desk._Follower(studio.connection, studio.trainer, name, held).read()
    after = read(studio, name)
    assert (after["agents"], after["came"]) == (before["agents"], before["came"])
    desk.stop(studio.connection, name)
    desk.work_one(studio.connection, studio.trainer, name)


def test_a_job_killed_during_a_join_keeps_the_saved_group(studio, slow, monkeypatch):  # noqa: F811
    name = ask(studio)
    held = _begun(studio, name)
    join(studio, name)
    os.kill(int(held["call_id"].removeprefix("fake-")), signal.SIGKILL)
    desk.work_one(studio.connection, studio.trainer, name)
    now = read(studio, name)
    assert (now["state"]["status"], now["state"]["reason"]) == ("stopped", desk.KILLED)
    assert names(studio, name) == ["Otto", "Mira"] and now["asked"] == []
    assert [one["reason"] for one in now["refused"]] == [desk.BROKE_OFF]
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    desk.go_on(studio.connection, studio.trainer, name)
    desk.work_one(studio.connection, studio.trainer, name)
    assert {one["seat"] for one in read(studio, name)["messages"]} == {0, 1}


def test_a_change_made_after_a_message_that_was_taken_back_moves_up_with_the_thread(studio, monkeypatch):
    monkeypatch.setattr(desk, "TALK_MESSAGES", 4)
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    join(studio, name)
    desk._make(studio.connection, name, 0, 4)
    desk._drop_after(studio.connection, name, 1)
    desk._end(studio.connection, name, "paused", desk.PAUSED)
    assert read(studio, name)["came"] == [{"before": 2, "seat": 2, "joined": True}]


def test_a_conversation_from_before_anybody_could_join_reads_as_it_was(studio):
    name = ask(studio)
    kept = json.loads(desk._row(studio.connection, name)["agents"])
    old = [{key: one[key] for key in desk.KEPT} | {"color": "cyan", "animal": "owl"} for one in kept]
    studio.connection.execute("UPDATE conversations SET agents = ? WHERE id = ?", (dumps(old), name))
    agents = read(studio, name)["agents"]
    assert [(one["here"], one["place"]) for one in agents] == [(True, 0), (True, 1)]
    assert agents[0]["color"] == "cyan" != agents[1]["color"]
    desk.stop(studio.connection, name)
    join(studio, name)
    desk.go_on(studio.connection, studio.trainer, name)
    assert read(studio, name)["agents"][:2] == agents, "nobody who was there changes color"


def test_the_page_asks_and_the_stream_tells_who_is_there(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "40")
    app = create_app(studio.paths, studio.trainer, None, with_worker=True)
    nobody = {"joins": None, "leaves": None, "place": None}
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:
        body = {"subject": SUBJECT, "seats": seated(studio, ORIGINALS)}
        path = f"/api/conversations/{client.post('/api/conversations', json=body).json()['id']}"
        name = path.rsplit("/", 1)[-1]
        wait_until(lambda: said(studio, name) >= 1, 20)
        assert client.post(f"{path}/change", json={**nobody, "joins": PIP_ID, "place": 3}).status_code == 200
        for wrong in ({"joins": "x:1"}, {"leaves": JUNO_ID}, {}):
            assert client.post(f"{path}/change", json={**nobody, **wrong}).status_code == 409
        assert client.post(f"{path}/move", json={"agent": OTTO_ID, "place": 4}).status_code == 422
        news = {"agents": []}
        with client.stream("GET", f"{path}/stream") as reply:
            for line in reply.iter_lines():
                if line.startswith('data: {"state"'):
                    news = json.loads(line[6:])
                    if len(news["agents"]) == 3:
                        break
        assert (news["agents"][2]["name"], news["agents"][2]["place"]) == ("Pip", 3)
        assert [(one["seat"], one["joined"]) for one in news["came"]] == [(2, True)]
        client.post(f"{path}/stop", json={})
        wait_until(lambda: read(studio, name)["state"]["status"] == "stopped", 20)
