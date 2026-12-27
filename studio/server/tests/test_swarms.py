from __future__ import annotations

import itertools
import json
import random
import threading

import pytest
from conftest import wait_until
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.db import now, session
from studio.errors import Refused, StudioError
from studio.swarms import cast, desk, group, limits, old, thread
from studio.swarms.thread import Agent, Said
from studio.trainer import swarm_job
from studio.trainer.swarm_job import Talk

from studio import engine, ledger

SUBJECT = "Let's plan a picnic for Sunday. What do we need?"
ORIGIN = "http://127.0.0.1:4600"
ORIGINALS = [f"original:{name}" for name in ("LiquidAI/LFM3-1.7B", "Qwen/Qwen3-1.7B")]


def agent(name: str, way: str = thread.WORDS) -> Agent:
    return Agent(name=name, character=f"{name} is calm. Likes tea.", way=way, system="Only this form.")


OTTO, MIRA, JUNO = agent("Otto"), agent("Mira"), agent("Juno")
MOMO, DASH = agent("Momo", thread.EMOJI), agent("Dash", thread.CALL)
FOUR = [OTTO, MIRA, JUNO, MOMO]
TIMER = '{"tool": "set_timer", "arguments": {"minutes": 9}}'
NO_TOOL = '{"tool": "no_tool", "arguments": {}}'


def thread_of(*spoken: tuple[int, str]) -> list[Said]:
    return [Said(place=place, seat=seat, text=text) for place, (seat, text) in enumerate(spoken)]


def turn(agents, said, seed=0, **options):
    return thread.next_speaker(agents, said, random.Random(seed), **options)


# Who speaks next


def test_an_agent_that_is_named_answers():
    said = thread_of((0, "Rain again."), (1, "Juno, what would you bring?"))
    assert all(turn(FOUR, said, seed) == (2, thread.NAMED) for seed in range(20))


def test_the_last_one_named_is_the_one_spoken_to():
    said = thread_of((1, "Otto is wrong. Juno, what do you think?"))
    assert turn(FOUR, said)[0] == 2


def test_the_name_a_message_opens_with_is_the_one_it_is_for():
    said = thread_of((1, "Juno, what do you make of Otto's boat?"))
    assert turn(FOUR, said) == (2, thread.NAMED)


def test_a_question_opens_with_the_name_of_whoever_was_silent_the_longest():
    said = thread_of((0, "a"), (1, "b"), (2, "c"), (3, "🍓"))
    assert thread.start_of(FOUR, 2, said, thread.ASK) == "Otto,"
    assert thread.start_of(FOUR, 2, said, "angle") == ""


def test_a_name_inside_a_word_or_without_its_capital_calls_nobody():
    assert thread.named_in([OTTO, DASH], "A dash of salt, and Dashes too", but=0) == []


def test_nobody_speaks_twice_in_a_row_or_is_left_out_for_long():
    for seed in range(30):
        rng, said = random.Random(seed), []
        for _ in range(60):
            seat, _ = thread.next_speaker(FOUR, said, rng)
            text = "Otto and Mira, you two." if seat in (0, 1) else "Well."
            said.append(Said(place=len(said), seat=seat, text=text))
        order = [one.seat for one in said]
        assert all(first != second for first, second in itertools.pairwise(order))
        most = thread.LEFT_OUT_AFTER * len(FOUR) + len(FOUR)
        for start in range(len(order) - most):
            assert set(order[start : start + most]) == {0, 1, 2, 3}, (
                "two agents can't keep the talk to themselves"
            )


def test_a_specialist_lets_the_others_talk_before_it_comes_back():
    said = thread_of((0, "a"), (3, "🍓"), (1, "Momo, more?"))
    assert all(turn(FOUR, said, seed)[0] != 3 for seed in range(30))


def test_the_first_word_goes_to_an_agent_that_can_talk():
    assert all(turn([MOMO, DASH, OTTO], [], seed)[0] == 2 for seed in range(10))


# One thread that everyone reads


def test_every_agent_reads_the_same_messages_with_names_and_knows_who_is_there():
    said = thread_of((0, "Rain again."), (3, "🌧️"), (1, "Bring a tent."))
    read = []
    for seat in (0, 1, 2):
        (system, asked), opening = thread.shown_to(FOUR, seat, SUBJECT, said, "")
        assert system["content"].startswith(f"You are {FOUR[seat].name}, in a group chat with")
        assert opening == f"{FOUR[seat].name}:"
        assert all(one.name in system["content"] for one in FOUR)
        read.append(asked["content"].split("\n\n")[1])
    assert read == ["Otto: Rain again.\nMomo: 🌧️\nMira: Bring a tent."] * 3


def test_a_specialist_reads_the_prompt_of_its_training_and_one_message():
    said = thread_of((0, "Rain again."), (1, "Bring a tent."), (3, "🌧️"))
    messages, opening = thread.shown_to([OTTO, MIRA, DASH, MOMO], 2, SUBJECT, said, "")
    assert messages == [
        {"role": "system", "content": "Only this form."},
        {"role": "user", "content": "Bring a tent."},
    ]
    assert opening == ""


def test_a_call_is_read_by_the_others_as_a_line_with_the_same_values():
    said = thread_of((1, TIMER))
    assert thread.remembered([OTTO, DASH], said) == ["Dash: [wants to set timer: minutes 9]"]


def test_the_memory_for_text_keeps_the_end_of_the_thread():
    said = thread_of(*((turn % 2, f"message {turn}") for turn in range(50)))
    lines = thread.remembered(FOUR, said)
    assert len(lines) == limits.TALK_MEMORY_MESSAGES and lines[-1].endswith("message 49")
    long = thread_of(*((turn % 2, "x" * 2500) for turn in range(5)))
    assert sum(map(len, thread.remembered(FOUR, long))) <= limits.TALK_MEMORY_CHARS


# Whom a message answers


@pytest.mark.parametrize(
    ("seat", "text", "why", "expected"),
    [
        (1, "I'd bring a tent.", thread.NAMED, (0, 2)),
        (1, "Otto, that is silly.", thread.WAITED, (0, 2)),
        (1, "Juno had a better idea.", thread.WAITED, (2, None)),
        (1, "Juno, is Otto right?", thread.WAITED, (2, None)),
        (1, "Juno, is Otto right?", thread.NAMED, (2, None)),
        (1, "Let Juno and Momo decide.", thread.WAITED, (None, None)),
        (1, "I'd bring a tent.", thread.WAITED, (None, None)),
        (3, "⛺", thread.WAITED, (0, 2)),
    ],
)
def test_a_message_says_whom_it_answers_only_when_that_is_sure(seat, text, why, expected):
    said = thread_of((2, "A boat!"), (3, "🚤"), (0, "Rain again."))
    assert thread.answered(FOUR, seat, text, said, why) == expected


# What stays out of the thread


def test_a_loop_is_found_with_its_piece_and_its_count():
    assert thread.loop_in("🍪🍰🍩🍩🍩🍩") == ("🍩", 4, 2)
    assert thread.loop_in("so good so good so good so good ")[1] == 4
    assert thread.loop_in("That costs 10000 euros... maybe") is None


@pytest.mark.parametrize(
    ("seat", "text", "why"),
    [
        (0, "Bring a big warm blanket for the cold grass.", "repeat"),
        (0, "I think we need music, loud music.", ""),
        (1, "As an AI, I can't eat.", "machine"),
        (0, "Paint the signs first. Ten words only.", "note"),
        (0, "Paint the signs first. (10 words)", "note"),
        (3, "🍓 yes", "form"),
        (3, "🍓🧺", "repeat"),
        (3, "🎈", ""),
        (0, "", "empty"),
    ],
)
def test_what_is_said_again_or_not_in_its_form_stays_out(seat, text, why):
    said = thread_of((1, "Bring a big warm blanket for the grass."), (3, "🍓🧺"))
    assert thread.trouble(FOUR, seat, text, said) == why


def test_an_emoji_agent_does_not_copy_another_one():
    pair = [OTTO, MOMO, agent("Vivi", thread.EMOJI)]
    said = thread_of((0, "Benches?"), (1, "👍🎨"))
    assert thread.trouble(pair, 2, "👍🎨", said) == "repeat"
    assert thread.trouble(pair, 2, "👍🌳", said) == ""


def test_a_message_loses_what_small_models_put_around_it():
    told = [
        ('*grins* Otto: "Bring *two* tents 🎈 now."', True, "Bring two tents now."),
        ("We meet at noon. Then we", False, "We meet at noon."),
        ("We meet at", False, ""),
        ("🎈! We meet at noon.", True, "We meet at noon."),
    ]
    for text, whole, expected in told:
        assert thread.tidy(OTTO, text, whole=whole) == expected


@pytest.mark.parametrize(
    "text",
    [
        'Skip the light show, I\'ll just seal it fast. (8 words) Wait, count: "Skip the light show."',
        "I'll just seal the leak fast. That's 15 words. Need ten or less.",
        "How much will a gutter kit cost? I\u2019ll grab the quote. (That\u2019s ten.)",
        "Let's see if the roof's more severe than we think. (one more)",
    ],
)
def test_a_message_that_counts_its_words_aloud_is_refused(text):
    assert thread.trouble(FOUR, 0, text, []) == "note"


@pytest.mark.parametrize(
    "text",
    ["That's ten euros for one more pot.", "Two pots (one for rice) and twelve plates.", "Bring (10) tents."],
)
def test_a_number_that_is_part_of_the_talk_stays(text):
    assert thread.trouble(FOUR, 0, text, []) == ""


def talking(agents, answers, said=(), seed=1) -> tuple[Talk, list]:
    """`answers` gives what each seat writes, as a function of the number of the call."""
    calls = []

    def write(seat, messages, opening, sampling, go_on):
        calls.append((seat, messages, sampling))
        text = ""
        for piece in answers(seat, len(calls)):
            text += piece
            if not go_on(text):
                return text, False
        return text, True

    return Talk(agents, SUBJECT, list(said), seed=seed, write=write), calls


def fresh(call: int) -> str:
    return " ".join(
        random.Random(call).sample(["tent", "boat", "cheese", "rope", "music", "bread", "map"], 5)
    ) + str(call)


def test_a_loop_is_stopped_as_it_is_written_shown_once_and_never_read_by_the_others():
    pieces = []

    def answers(seat, call):
        for piece in ["🍪"] + ["🍩"] * 60 if seat == 1 else [fresh(call)]:
            pieces.append(piece)
            yield piece

    talk, calls = talking([OTTO, MOMO], answers)
    first, cut, after = talk.next(), talk.next(), talk.next()
    assert first["ending"] == "done"
    assert (cut["text"], cut["ending"], cut["piece"], cut["times"]) == ("🍪🍩", "looped", "🍩", 4)
    assert pieces.count("🍩") == 4 * limits.TALK_TRIES, "it is stopped at the fourth, not at the sixtieth"
    assert after is None or after["seat"] != 1
    assert all("🍩" not in message["content"] for _, messages, _ in calls for message in messages)


def test_an_agent_that_only_repeats_itself_lets_another_speak():
    said = [{"seat": 0, "text": "Bring a tent and a rope for the boat", "ending": "done"}]
    talk, _ = talking(
        [OTTO, MIRA, JUNO],
        lambda seat, call: ["Bring a tent and a rope for the boat"] if seat == 1 else [fresh(call)],
        said,
    )
    for seed in range(5):
        talk._seed = seed
        assert talk.next()["seat"] != 1
    assert {"repeat"} == {one["why"] for one in talk.dropped}


def test_a_message_keeps_what_the_studio_told_its_agent_and_the_tries_it_refused():
    said = [{"seat": 1, "text": "Bring a tent and a rope for the boat", "ending": "done"}]
    talk, calls = talking(
        [OTTO, MIRA],
        lambda seat, call: ["Bring a tent and a rope for the boat"] if call < 2 else [fresh(call)],
        said,
    )
    message = talk.next()
    assert [one["why"] for one in message["refused"]] == ["repeat"] * len(message["refused"]) != []
    assert message["note"] and message["told"]
    assert calls[-1][1][-1]["content"].endswith(message["told"]), "the very words that the model read"
    assert message["chosen"] == thread.WAITED


def test_a_tool_that_has_nothing_to_do_passes_after_one_try():
    said = [{"seat": 0, "text": "Hello", "ending": "done"}]
    talk, calls = talking([OTTO, DASH], lambda seat, call: [NO_TOOL], said)
    assert talk.next() is None
    assert len(calls) == 1


# Limits, on a clock that the test holds


class Always:
    """Models that are all open."""

    def look_ahead(self, _agents: list[dict]) -> None:
        pass

    def ready(self, _agents: list[dict]) -> bool:
        return True

    def settle(self, _agents: list[dict]) -> None:
        pass


def spoken(
    most_messages=200, most_seconds=1800, answers=None, agents=("Otto", "Mira")
) -> tuple[dict, list[dict], list[float]]:
    sent, clock, count = [], [0.0], itertools.count()
    spec = {
        "agents": [
            {"name": name, "character": "Calm.", "way": thread.WORDS, "system": "", "here": True}
            for name in agents
        ],
        **{"subject": SUBJECT, "said": [], "changes": [], "seed": 1},
        **{"most_messages": most_messages, "most_seconds": most_seconds},
    }
    vocabulary = [
        f"{a}{b}" for a in "bdfgklmnprstvz" for b in ("abo", "eki", "ilu", "ona", "ure", "ysa", "oti")
    ]

    def write(seat, messages, opening, sampling, go_on):
        return (answers or " ".join(random.Random(next(count)).sample(vocabulary, 8))), True

    def wait(seconds):
        clock[0] += seconds

    ended = swarm_job.converse(
        spec,
        write,
        lambda kind, **event: sent.append({"type": kind, **event}),
        wait,
        lambda: None,
        lambda: clock[0],
        list,
        Always(),
    )
    return ended, sent, clock


def test_it_ends_at_the_limit_of_messages():
    ended, sent, _ = spoken(most_messages=12)
    assert ended["ended"] == "messages"
    assert sum(event["type"] == "message" for event in sent) == 12


def test_it_ends_at_the_limit_of_time():
    ended, _, clock = spoken(most_seconds=60)
    assert ended["ended"] == "time" and 60 < clock[0] < 75


def test_it_ends_when_nobody_has_anything_new_to_say():
    ended, sent, _ = spoken(answers="Bring the big blanket and the cheese.")
    assert ended["ended"] == "silence"
    assert sum(event["type"] == "message" for event in sent) == 1


def test_who_writes_and_whom_it_answers_are_known_before_the_first_word():
    _, sent, _ = spoken(most_messages=5)
    for writing, message in zip(sent[::2], sent[1::2], strict=True):
        assert (writing["type"], message["type"]) == ("writing", "message")
        assert all(writing[key] == message[key] for key in ("place", "seat", "to", "answers"))


# The whole way, with the simulated models


def ask(studio, agents=ORIGINALS, subject=SUBJECT, places=None) -> str:
    seats = seated(studio, agents, places)
    return desk.ask(studio.connection, studio.paths, studio.trainer, subject=subject, seats=seats)


def seated(studio, agents, places=None) -> list[dict]:
    known = {
        one["id"]: one["color"] for one in cast.everyone(studio.connection, studio.paths, studio.trainer)
    }
    given = zip(agents, places or range(len(agents)), strict=True)
    return [{"agent": name, "place": place, "color": known.get(name, "blue")} for name, place in given]


def read(studio, name: str) -> dict:
    return desk.read(studio.connection, name)


@pytest.fixture
def worker(studio):
    """The studio's own worker, on another connection, as when the page is closed."""
    threads = []

    def begin(name: str) -> threading.Thread:
        def work() -> None:
            with session(studio.paths.database) as connection:
                desk.work_one(connection, studio.trainer, name)

        threads.append(threading.Thread(target=work))
        threads[-1].start()
        return threads[-1]

    yield begin
    for one in threads:
        one.join(timeout=20)
        assert not one.is_alive()


@pytest.fixture
def slow(monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "40")


def said(studio, name: str) -> int:
    return read(studio, name)["state"]["said"]


def test_a_conversation_goes_on_with_nobody_watching_until_its_limit(studio):
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)
    assert told["state"]["status"] == "ended"
    assert told["state"]["reason"] == desk.ENDINGS["messages"]
    assert [one["place"] for one in told["messages"]] == list(range(limits.TALK_MESSAGES))
    assert not [entry for entry in studio.ledger() if entry["state"] != "settled"]
    assert sum(entry["spent_usd"] for entry in studio.ledger() if entry["step"] == desk.KIND) == 0


def test_stop_cuts_at_once_and_go_on_continues_the_same_thread(studio, worker, slow, monkeypatch):
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 3)
    desk.stop(studio.connection, name)
    working.join(timeout=20)
    before = read(studio, name)
    assert (before["state"]["status"], before["state"]["reason"]) == ("stopped", desk.STOPPED)
    assert before["state"]["writing"] is None and before["state"]["can_go_on"]
    monkeypatch.setattr(desk, "TALK_MESSAGES", 10)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    desk.go_on(studio.connection, studio.trainer, name)
    desk.work_one(studio.connection, studio.trainer, name)
    after = read(studio, name)
    kept = len(before["messages"])
    assert after["messages"][:kept] == before["messages"]
    assert len(after["messages"]) == kept + 10, "going on gives a new limit"


@pytest.mark.parametrize(
    "error", [PermissionError("no access to the model"), StudioError("no access to the model")]
)
def test_a_conversation_that_cant_be_prepared_ends_with_its_reason_and_can_go_on(studio, monkeypatch, error):
    def broken(*_):
        raise error

    name = ask(studio)
    with monkeypatch.context() as patch:
        patch.setattr(desk, "_make_job", broken)
        desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)["state"]
    assert (told["status"], told["reason"]) == ("stopped", "It could not start: no access to the model")
    assert told["can_go_on"] and desk.next_asked(studio.connection) is None, "the worker is free again"


def test_pause_lets_the_agent_finish_and_frees_the_mac(studio, worker, slow):
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 2)
    desk.pause(studio.connection, name)
    working.join(timeout=20)
    told = read(studio, name)
    assert (told["state"]["status"], told["state"]["reason"]) == ("paused", desk.PAUSED)
    assert all(one["ending"] == "done" for one in told["messages"])
    assert not [entry for entry in studio.ledger() if entry["state"] != "settled"]
    desk.stop(studio.connection, name)
    assert read(studio, name)["state"]["status"] == "stopped"


def test_what_was_not_shown_yet_when_it_stopped_is_not_kept(studio):
    name = ask(studio)
    row = desk._row(studio.connection, name)
    words = "one two three four five"
    keys = "conversation, place, seat, text, ending, piece, times, chosen, note, told, refused, seconds, at"
    for place, at in enumerate((100.0, 200.0)):
        studio.connection.execute(
            f"""INSERT INTO conversation_messages ({keys})
                VALUES (?, ?, 0, ?, 'done', '', 0, '', '', '', '[]', 0.8, ?)""",
            (name, place, words, at),
        )
    desk._keep_what_was_shown(studio.connection, row, 200.4)
    last = read(studio, name)["messages"][-1]
    assert (last["text"], last["ending"]) == ("one two three", "stopped")
    desk._keep_what_was_shown(studio.connection, row, 199.0)
    assert [one["text"] for one in read(studio, name)["messages"]] == [words, "one two three"]


def test_a_conversation_gives_way_to_a_run(studio, worker, slow):
    name = ask(studio)
    working = worker(name)
    wait_until(lambda: said(studio, name) >= 1)
    studio.create()
    working.join(timeout=20)
    told = read(studio, name)["state"]
    assert (told["status"], told["reason"]) == ("paused", desk.GAVE_WAY)
    with pytest.raises(Refused, match="busy"):
        desk.go_on(studio.connection, studio.trainer, name)


def test_a_studio_that_restarts_takes_the_conversation_back(studio, slow, monkeypatch):
    name = ask(studio)
    held = desk._begin(studio.connection, studio.trainer, desk._row(studio.connection, name))
    wait_until(lambda: (studio.paths.home / "fake-gpu" / held["job"]["id"] / "events.jsonl").is_file())
    assert desk.next_asked(studio.connection) == name
    threading.Timer(1.0, lambda: _pause_from_elsewhere(studio, name)).start()
    desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)
    assert told["state"]["status"] == "paused"
    assert [one["place"] for one in told["messages"]] == list(range(len(told["messages"])))


def _pause_from_elsewhere(studio, name: str) -> None:
    with session(studio.paths.database) as connection:
        desk.pause(connection, name)


def test_one_that_closed_while_starting_can_go_on(studio):
    name = ask(studio)
    studio.connection.execute("UPDATE conversations SET status = 'running' WHERE id = ?", (name,))
    desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)["state"]
    assert (told["status"], told["reason"], told["can_go_on"]) == ("paused", desk.CLOSED, True)


def test_a_failure_says_why_and_keeps_the_messages(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "crash")
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)
    assert told["state"]["status"] == "stopped" and "out of memory" in told["state"]["reason"]
    assert told["messages"]


def test_the_whole_thread_has_a_limit_too(studio, monkeypatch):
    monkeypatch.setattr(desk, "TALK_ALL_MESSAGES", 15)
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    told = read(studio, name)["state"]
    assert (told["said"], told["can_go_on"]) == (15, False)
    with pytest.raises(Refused, match="15 messages"):
        desk.go_on(studio.connection, studio.trainer, name)


def test_only_two_to_four_agents_that_are_here_can_start_and_one_talk_at_a_time(studio):
    for wrong, why in (
        (ORIGINALS[:1], "Choose 2 to 4"),
        ([ORIGINALS[0]] * 2, "different"),
        ([ORIGINALS[0], "x:1"], "no model"),
    ):
        with pytest.raises(Refused, match=why):
            ask(studio, wrong)
    with pytest.raises(Refused, match="characters"):
        ask(studio, subject="  ")
    ask(studio)
    with pytest.raises(Refused, match="busy"):
        ask(studio)


def test_it_never_starts_beside_another_job(studio):
    ledger.reserve_gpu(
        studio.connection, account="fake", job_id="x", pipeline_id="x", loop=0, step="score", worst_usd=0.0
    )
    with pytest.raises(Refused, match="busy"):
        ask(studio)


class Mac:
    """This Mac, where models that don't fit together are refused before the first one is loaded."""

    name = "mac"

    def unavailable(self, _machine: str) -> str:
        return ""


def test_models_that_do_not_fit_together_are_refused_before_the_start_with_the_figures(monkeypatch):
    chosen = [{"file": size, "memory_gb": size, "here": True} for size in (2.2, 3.3)]
    needed = 5.5
    monkeypatch.setattr("studio.memory.available_gb", lambda _: needed + group.KEPT_FREE_GB - 0.5)
    with pytest.raises(
        Refused, match=f"need {needed:.1f} GB of memory and this Mac has {needed - 0.5:.1f} GB"
    ):
        desk._refuse_if_no_room(Mac(), chosen)
    monkeypatch.setattr("studio.memory.available_gb", lambda _: needed + group.KEPT_FREE_GB)
    desk._refuse_if_no_room(Mac(), chosen)


def test_a_conversation_that_goes_on_is_checked_for_memory_again(studio, monkeypatch):
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    monkeypatch.setattr("studio.memory.available_gb", lambda _: 5.0)
    with pytest.raises(Refused, match=r"has 1\.0 GB free"):
        desk.go_on(studio.connection, Mac(), name)


# The live page


def test_the_stream_brings_each_message_and_closing_it_stops_nothing(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "40")
    monkeypatch.setattr("studio.limits.STREAM_MAX_SECONDS", 1.5)
    app = create_app(studio.paths, studio.trainer, None, with_worker=True)
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:
        name = client.post(
            "/api/conversations", json={"subject": SUBJECT, "seats": seated(studio, ORIGINALS)}
        ).json()["id"]
        wait_until(lambda: said(studio, name) >= 1)
        seen: dict[int, dict] = {}
        with client.stream("GET", f"/api/conversations/{name}/stream") as reply:
            for line in reply.iter_lines():
                if line.startswith("data: {") and len(line) > len("data: {}"):
                    seen |= {one["place"]: one for one in json.loads(line[6:])["messages"]}
        assert len(seen) >= 2 and sorted(seen) == list(range(len(seen)))
        closed_at = said(studio, name)
        wait_until(lambda: said(studio, name) > closed_at + 2)
        client.post(f"/api/conversations/{name}/stop", json={})
        wait_until(lambda: read(studio, name)["state"]["status"] == "stopped")
        with client.stream("GET", f"/api/conversations/{name}/stream") as reply:
            told = [line for line in reply.iter_lines() if line.startswith('data: {"state"')]
        assert len(told) <= 2, "a conversation where nothing changes is not sent again and again"
        assert client.get("/api/conversations/none/stream").status_code == 409


# The agents


def test_the_agents_come_with_different_names_and_the_page_suggests_some_that_can_talk(studio):
    pipeline_id = studio.to_training(examples=100)
    assert studio.advance(pipeline_id) == "done"
    page = desk.start_page(studio.connection, studio.paths, studio.trainer)
    names = [one["name"] for one in page["agents"]]
    assert len(set(names)) == len(names)
    chosen = [one for one in page["agents"] if one["id"] in page["suggested"]]
    assert sum(one["talks"] for one in chosen) == 3 and [one["way"] for one in chosen].count("emoji") == 1
    assert len({one["animal"] for one in chosen}) == 4
    assert len({one["color"] for one in chosen}) == 4


def test_only_the_newest_version_of_a_specialist_is_in_front_and_none_has_an_invented_character(studio):
    for _ in range(2):
        assert studio.advance(studio.to_training(examples=100)) == "done"
    page = desk.start_page(studio.connection, studio.paths, studio.trainer)
    trained = [one for one in page["agents"] if one["way"] == "emoji"]
    assert [one["older"] for one in trained] == [False] + [True] * (len(trained) - 1) and len(trained) > 1
    assert not any(one["older"] for one in page["agents"] if one["talks"])
    assert not any(one["character"] for one in trained)


def test_a_character_that_the_person_wrote_reaches_the_others_and_an_empty_one_leaves_no_trace():
    written = thread.Agent(
        name="Momo", character="Loves cats. Hates rain.", way=thread.EMOJI, system="Emoji."
    )
    bare = thread.Agent(name="Nora", character="", way=thread.WORDS)

    def told(*agents, seat):
        return thread.shown_to(list(agents), seat, SUBJECT, [], "")[0][0]["content"]

    assert "Loves cats" in told(OTTO, written, seat=0)
    assert "Nora:" not in told(OTTO, bare, seat=0) and "character" not in told(OTTO, bare, seat=1)


def test_a_call_is_told_as_a_wish_because_nobody_runs_it():
    call = json.dumps({"tool": "set_light", "arguments": {"room": "whole house", "percent": 100}})
    assert thread.as_read(DASH, call) == "[wants to set light: room whole house, percent 100]"
    said = [thread.Said(place=0, seat=1, text=call)]
    assert "hasn't happened" in thread.note_for([OTTO, DASH], 0, SUBJECT, said, [], random.Random(1))[1]


def test_an_agent_keeps_its_color_and_shares_it_with_the_fewest_of_its_animal(studio):
    def looks(*kinds):
        agents = [{"id": name, "animal": animal} for name, animal in kinds]
        cast._add_colors(studio.connection, agents)
        return {one["id"]: one["color"] for one in agents}

    many = [(f"hare {number}", "hare") for number in range(len(cast.COLORS))]
    first = looks(("mira", "hedgehog"), *many)
    assert {first[name] for name, _ in many} == set(cast.COLORS)
    later = looks(("dash", "hedgehog"), ("mira", "hedgehog"), *many[3:])
    assert later["dash"] != later["mira"]
    assert all(later[name] == first[name] for name in later if name in first)


def test_the_example_of_an_agent_is_an_answer_it_really_gave(studio):
    pipeline_id = studio.to_training(examples=100)
    assert studio.advance(pipeline_id) == "done"
    given = {
        (one.get("question"), one["answer"])
        for row in studio.connection.execute("SELECT answers FROM measurements").fetchall()
        for one in json.loads(row["answers"])
    }
    agents = desk.start_page(studio.connection, studio.paths, studio.trainer)["agents"]
    shown = [one["heard"] for one in agents if one["heard"]]
    assert shown and all((one["asked"], one["answered"]) in given for one in shown)
    assert next(one for one in agents if one["way"] == "emoji")["heard"]
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    talker = desk.start_page(studio.connection, studio.paths, studio.trainer)["agents"][0]
    own = [one["text"] for one in read(studio, name)["messages"] if one["seat"] == 0]
    assert talker["heard"] == {"asked": SUBJECT, "answered": own[0]}


def test_the_example_on_a_card_is_in_plain_words_when_there_is_one(studio):
    def shown(*answers: str) -> str | None:
        told = [{"question": "Hi?", "answer": answer, "finished": True} for answer in answers]
        studio.connection.execute("DELETE FROM measurements")
        columns = [row["name"] for row in studio.connection.execute("PRAGMA table_info(measurements)")]
        given = {"variant": "original", "model": "small", "answers": json.dumps(told), "metrics": "{}"}
        values = [given.get(name, 1 if name in ("loop", "rule") else "x") for name in columns]
        marks = ", ".join("?" * len(columns))
        studio.connection.execute(f"INSERT INTO measurements VALUES ({marks})", values)
        agent = {"id": "original:small", "version": None, "way": thread.WORDS}
        return (cast._scored(studio.connection, agent) or {}).get("answered")

    code = "```python\nprint('hi')\n```"
    plain = "It snows, so bring a coat."
    for marked in (code, "- a coat\n- a hat", "**Bring** a coat", "Use `print`.", "1. A coat"):
        assert shown(marked, plain, marked) == plain
    assert shown(code, "$x^2$ is it") is None, "no example is better than marks nobody can read"


def test_what_steered_a_message_is_kept_with_it(studio):
    name = ask(studio)
    desk.work_one(studio.connection, studio.trainer, name)
    messages = read(studio, name)["messages"]
    assert all(one["told"] and one["note"] and one["chosen"] for one in messages)
    assert all(isinstance(one["refused"], list) for one in messages)


def test_a_name_an_animal_and_a_character_can_be_changed_and_put_back(studio):
    def everyone():
        return cast.everyone(studio.connection, studio.paths, studio.trainer)

    before = everyone()
    told = {"name": "Zelda", "animal": "bird", "character": "Loud."}
    cast.change(studio.connection, before, ORIGINALS[0], **told)
    after = next(one for one in everyone() if one["id"] == ORIGINALS[0])
    assert {key: after[key] for key in told} == told and after["changed"]
    for wrong, why in (("zelda", "already called"), ("Two Words", "one word"), ("A", "one word")):
        with pytest.raises(Refused, match=why):
            cast.change(studio.connection, everyone(), ORIGINALS[1], name=wrong, animal="owl", character="x")
    cast.forget(studio.connection, ORIGINALS[0])
    assert everyone() == before


# Swarms from before


def old_swarm(studio, status: str) -> None:
    seats = json.dumps([{"id": "19", "label": "Version 19"}, {"id": "18", "label": "Version 18"}])
    studio.connection.execute(
        """INSERT INTO swarms (id, project, subject, seats, settings, status, created_at)
           VALUES ('old', 'emoji', ?, ?, '{}', ?, ?)""",
        (SUBJECT, seats, status, now()),
    )
    for thread_number, place in itertools.product(range(2), range(2)):
        studio.connection.execute(
            "INSERT INTO swarm_messages VALUES ('old', ?, ?, ?, '🧺', 1, 0.1)", (thread_number, place, place)
        )


def test_a_swarm_from_before_can_still_be_read(studio):
    old_swarm(studio, "done")
    assert [
        one["id"] for one in desk.start_page(studio.connection, studio.paths, studio.trainer)["swarms"]
    ] == ["old"]
    told = old.read(studio.connection, "old")
    assert told["models"] == ["Version 19", "Version 18"]
    assert [(one["thread"], one["seat"]) for one in told["messages"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_a_swarm_that_the_update_interrupted_is_closed(studio):
    old_swarm(studio, "running")
    engine._work_once(studio.paths, studio.trainer)
    status = studio.connection.execute("SELECT status, reason FROM swarms").fetchone()
    assert tuple(status) == ("stopped", old.REPLACED)
