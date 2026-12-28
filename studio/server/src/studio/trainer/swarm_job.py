"""Lets agents talk in one thread until someone stops them: `python -m studio.trainer.swarm_job <folder>`."""

from __future__ import annotations

import math
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from studio_gpu.report import FolderReport

from studio.errors import Refused, StudioError
from studio.forms import emoji
from studio.llama import LlamaServer
from studio.power import Gate
from studio.swarms import group, thread
from studio.swarms.limits import (
    TALK_CONTEXT_TOKENS,
    TALK_EMOJI_TOKENS,
    TALK_FORM_TOKENS,
    TALK_PASSES,
    TALK_TRIES,
    TALK_WORD_TOKENS,
)
from studio.swarms.thread import Agent, Change, Said
from studio.trainer.answering import run
from studio.trainer.local import asked_in

TOKENS = {thread.WORDS: TALK_WORD_TOKENS, thread.EMOJI: TALK_EMOJI_TOKENS}
HEAT = {thread.WORDS: 0.8, thread.EMOJI: 0.7, thread.CALL: 0.1, thread.LABEL: 0.1}
WARMER = 0.1
SAMPLING = {"top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.05, "repeat_last_n": 256}
DRY = {"dry_multiplier": 0.6, "dry_base": 1.75, "dry_allowed_length": 3, "dry_penalty_last_n": 1024}
SEEDS_APART = 1000
DONE, LOOPED = "done", "looped"
CUT_CHARS = 120
REFUSED_CHARS = 400
THINK_SECONDS, REST_SECONDS = 1.1, 0.9
PIECE_SECONDS = {thread.WORDS: 0.16, thread.EMOJI: 0.3}
CALL_SECONDS = 1.0
LOOK_SECONDS = 0.5
AGENT_FIELDS = ("name", "character", "way", "system", "here")

Write = Callable[[int, list[dict], str, dict, Callable[[str], bool]], tuple[str, bool]]


def pieces(way: str, text: str) -> list[str]:
    """What the page shows one after the other: words with the space after them, emoji, or a whole call."""
    if way == thread.EMOJI:
        return emoji.split(text)[0]
    return re.findall(r"\S+\s*", text) if way == thread.WORDS else [text]


def reading_seconds(way: str, text: str) -> float:
    """How long the page takes to show a message. A model writes one in less than a second, so without this
    nobody could follow."""
    return PIECE_SECONDS.get(way, CALL_SECONDS) * max(1, len(pieces(way, text)))


def shown_after(way: str, text: str, seconds: float) -> str:
    """The part of a message that the page has shown by then."""
    return "".join(pieces(way, text)[: int(seconds / PIECE_SECONDS.get(way, CALL_SECONDS)) + 1]).strip()


class Talk:
    """The conversation so far, and how the next message is made. `write` asks the model of one seat."""

    def __init__(
        self,
        agents: list[Agent],
        subject: str,
        said: list[dict],
        *,
        seed: int,
        write: Write,
        changes: Sequence[Change] = (),
    ) -> None:
        self.changes = list(changes)
        self.agents, self.subject, self.places = agents, subject, len(said)
        self.said = [
            Said(place=place, seat=one["seat"], text=one["text"])
            for place, one in enumerate(said)
            if one["ending"] == DONE
        ]
        self._seed, self._write, self._notes = seed, write, []
        self._passed: frozenset[int] = frozenset()
        self.dropped: list[dict] = []

    def change(self, agents: list[Agent], changes: list[Change]) -> None:
        """Somebody joined or left between two messages. Those who had nothing to say may have now."""
        self.agents, self._passed = agents, frozenset()
        self.changes += changes

    def _sampling(self, seat: int, attempt: int) -> dict:
        way = self.agents[seat].way
        names = [f"{one.name}:" for one in self.agents]
        return {
            **SAMPLING,
            **(DRY if way == thread.WORDS else {}),
            "temperature": HEAT[way] + WARMER * attempt,
            "n_predict": TOKENS.get(way, TALK_FORM_TOKENS),
            "seed": self._seed + self.places * SEEDS_APART + attempt,
            "stop": ["\n", "</think>", *names] if way == thread.WORDS else ["\n"],
        }

    def _try(self, seat: int, kind: str, note: str, attempt: int) -> tuple[str, str]:
        """One message and why it stays out, or an empty reason. One that loops is stopped at once."""
        start = thread.start_of(self.agents, seat, self.said, kind)
        messages, opening = thread.shown_to(
            self.agents, seat, self.subject, self.said, note, start, self.changes
        )
        text, whole = self._write(
            seat, messages, opening, self._sampling(seat, attempt), lambda so_far: not thread.loop_in(so_far)
        )
        if thread.loop_in(text):
            return text.strip(), thread.LOOPED
        text = thread.tidy(self.agents[seat], start + text, whole=whole)
        return text, thread.trouble(self.agents, seat, text, self.said)

    def _message(self, seat: int, text: str, *, why: str, note: tuple[str, str], ending: str) -> dict:
        to, answers = thread.answered(self.agents, seat, text, self.said, why)
        place, self.places = self.places, self.places + 1
        told = {"place": place, "seat": seat, "text": text, "to": to, "answers": answers, "ending": ending}
        refused = [
            {key: one[key] for key in ("seat", "text", "why")}
            for one in self.dropped
            if one["place"] == place
        ]
        steered = {"chosen": why, "note": note[0], "told": note[1], "refused": refused}
        return {**told, "piece": "", "times": 0, **steered}

    def _looped(self, seat: int, text: str, *, why: str, note: tuple[str, str]) -> dict:
        """What the page shows of a message that went in circles: its start, and the piece with its count."""
        piece, times, start = thread.loop_in(text)
        shown = text[: start + len(piece)][:CUT_CHARS]
        told = self._message(seat, shown, why=why, note=note, ending=LOOPED)
        return {**told, "piece": piece.strip(), "times": times}

    def next(self) -> dict | None:
        """The next message. An agent that finds nothing new after a few tries lets the others speak. One that
        only loops is shown once, cut, and the thread that the others read never holds it. Nothing at all when
        nobody has anything left to say."""
        rng = random.Random(self._seed + self.places)
        last = self.said[-1].seat if self.said else None
        for _ in range(TALK_PASSES):
            here = [seat for seat, agent in enumerate(self.agents) if agent.here]
            if all(seat == last or seat in self._passed for seat in here):
                return None
            seat, why = thread.next_speaker(
                self.agents, self.said, rng, passed=self._passed, changes=self.changes
            )
            text = refused = ""
            note = ("", "")
            for attempt in range(TALK_TRIES):
                note = thread.note_for(self.agents, seat, self.subject, self.said, self._notes, rng)
                text, refused = self._try(seat, *note, attempt)
                if not refused:
                    message = self._message(seat, text, why=why, note=note, ending=DONE)
                    self._notes.append(note[0])
                    self.said.append(Said(place=message["place"], seat=seat, text=text))
                    self._passed = frozenset()
                    return message
                self.dropped.append(
                    {"place": self.places, "seat": seat, "text": text[:REFUSED_CHARS], "why": refused}
                )
                if refused == thread.NOTHING:
                    break
            self._passed |= {seat}
            if refused == thread.LOOPED:
                return self._looped(seat, text, why=why, note=note)
        return None


def _agents(told: list[dict]) -> list[Agent]:
    return [Agent(**{key: one[key] for key in AGENT_FIELDS}) for one in told]


class Models(Protocol):
    """What holds the models of those who talk, one for each file."""

    def look_ahead(self, agents: list[dict]) -> None:
        """Starts to open what this group will need, and returns at once."""
        ...

    def ready(self, agents: list[dict]) -> bool:
        """Whether nothing of this group is still opening. A failure counts as ready."""
        ...

    def settle(self, agents: list[dict]) -> None:
        """This group talks from now on, and the other models close. Raises when one of them didn't open."""
        ...


class Group:
    """Those who talk. A change that was asked for is made between two messages, in the order they were asked.
    A newcomer's model opens while the others go on, and when it can't, they go on without it."""

    def __init__(self, talk: Talk, agents: list[dict], models: Models, send: Callable[..., None]) -> None:
        self._talk, self._agents, self._models, self._send = talk, agents, models, send
        self._handled: set[int] = set()

    def _told(self, number: int, status: str, **more) -> None:
        self._handled.add(number)
        self._send("change", number=number, status=status, **more)

    def _next(self, asked: list[dict]) -> list[dict]:
        """What is left to do. A change taken back in time is never made, and one made already stays."""
        left = [one for one in asked if one["number"] not in self._handled]
        numbers = {one["number"] for one in left}
        for one in [one for one in left if one["undoes"] is not None]:
            if one["undoes"] in numbers:
                self._told(one["undoes"], "withdrawn")
                self._models.settle(self._agents)
                self._told(one["number"], "done", before=self._talk.places, moved=[])
            else:
                self._told(one["number"], "refused", reason="")
        return [one for one in left if one["number"] not in self._handled]

    def look_ahead(self, asked: list[dict]) -> None:
        for one in self._next(asked)[:1]:
            with suppress(StudioError):
                self._models.look_ahead(group.after(self._agents, one["joins"], one["leaves"])[0])

    def change(self, asked: list[dict]) -> None:
        for one in self._next(asked):
            try:
                agents, moved = group.after(self._agents, one["joins"], one["leaves"])
                if not self._models.ready(agents):
                    return
                self._models.settle(agents)
            except (OSError, StudioError) as error:
                self._models.settle(self._agents)
                broken = one["joins"] is not None and not isinstance(error, Refused)
                reason = f"{one['joins']['name']} could not join: {error}" if broken else str(error)
                self._told(one["number"], "refused", reason=reason)
                continue
            self._agents = agents
            changes = [Change(before=self._talk.places, **move) for move in moved]
            self._talk.change(_agents(agents), changes)
            self._told(one["number"], "done", before=self._talk.places, moved=moved)


def converse(
    spec: dict,
    write: Write,
    send: Callable[..., None],
    wait: Callable[[float], None],
    before_each: Callable[[], None],
    spent: Callable[[], float],
    asked: Callable[[], list[dict]],
    models: Models,
) -> dict:
    """Talks until a limit. `wait` and `spent` hold the clock, so the simulation runs the same code fast.
    `asked` gives the changes of the group that the person asked for since the start."""
    changes = [Change(**one) for one in spec["changes"]]
    given = {"seed": spec["seed"], "write": write, "changes": changes}
    talk = Talk(_agents(spec["agents"]), spec["subject"], spec["said"], **given)
    those = Group(talk, spec["agents"], models, send)

    def show(seconds: float) -> None:
        for part in range(math.ceil(seconds / LOOK_SECONDS)):
            wait(min(LOOK_SECONDS, seconds - part * LOOK_SECONDS))
            those.look_ahead(asked())

    for _ in range(spec["most_messages"]):
        before_each()
        those.change(asked())
        if spent() > spec["most_seconds"]:
            return {"ended": "time", "dropped": len(talk.dropped)}
        message = talk.next()
        if message is None:
            return {"ended": "silence", "dropped": len(talk.dropped)}
        send("writing", **{key: message[key] for key in ("place", "seat", "to", "answers")})
        wait(THINK_SECONDS)
        seconds = round(reading_seconds(talk.agents[message["seat"]].way, message["text"]), 2)
        send("message", **message, seconds=seconds, at=time.time())
        show(seconds + REST_SECONDS)
    return {"ended": "messages", "dropped": len(talk.dropped)}


class Opening:
    """A model that opens while the others talk. It ends by itself, because llama.cpp has a limit of time to
    start. One that nobody waits for any more closes as soon as it is open. `turn` lets one model open at a
    time, so each one finds the memory that the one before it really left."""

    def __init__(self, open_one: Callable[[], LlamaServer], turn: threading.Lock) -> None:
        self._open_one, self._turn, self._lock = open_one, turn, threading.Lock()
        self._server: LlamaServer | None = None
        self._unwanted = False
        self.error: Exception | None = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        with self._turn:
            if self._unwanted:
                return
            try:
                server = self._open_one()
            except (OSError, StudioError) as error:
                self.error = error
                return
            except Exception as error:
                self.error = StudioError(f"{type(error).__name__}: {error}")
                return
            with self._lock:
                self._server = server
                if self._unwanted:
                    server.close()

    def done(self) -> bool:
        return not self._thread.is_alive()

    def taken(self) -> LlamaServer:
        self._thread.join()
        if self.error is not None:
            raise self.error
        assert self._server is not None, "a model that opened without an error is there"
        return self._server

    def drop(self) -> None:
        with self._lock:
            self._unwanted = True
            if self._server is not None:
                self._server.close()

    def wait(self) -> None:
        self._thread.join()


class OpenModels:
    """The models of this job on this Mac. They all end with it."""

    def __init__(self, spec: dict, folder: Path, *, life_seconds: int) -> None:
        self._spec, self._folder, self._life_seconds = spec, folder, life_seconds
        self._open: dict[str, LlamaServer] = {}
        self._opening: dict[str, Opening] = {}
        self._dropped: list[Opening] = []
        self._turn = threading.Lock()
        self._started = 0
        self._agents: list[dict] = []

    def _server(self, agent: dict, log: Path) -> LlamaServer:
        server = LlamaServer(
            self._spec["server"],
            Path(agent["file"]),
            life_seconds=self._life_seconds,
            log=log,
            mark=self._spec["mark"],
            talks=1,
            context=TALK_CONTEXT_TOKENS,
        )
        try:
            server.warm_up()
        except BaseException:
            server.close()
            raise
        return server

    def _next_log(self) -> Path:
        self._started += 1
        return self._folder / f"llama-server-{self._started - 1}.txt"

    def start(self, agent: dict) -> None:
        if agent["file"] not in self._open:
            self._open[agent["file"]] = self._server(agent, self._next_log())

    def look_ahead(self, agents: list[dict]) -> None:
        """The memory is read again, because another app may have taken it since the person asked."""
        for agent in group.here(agents):
            if agent["file"] in self._open or agent["file"] in self._opening:
                continue
            log = self._next_log()

            def open_one(agent: dict = agent, log: Path = log) -> LlamaServer:
                group.refuse_if_too_big(agent, group.free_gb())
                return self._server(agent, log)

            self._opening[agent["file"]] = Opening(open_one, self._turn)

    def ready(self, agents: list[dict]) -> bool:
        self.look_ahead(agents)
        return all(self._opening[file].done() for file in group.files(agents) if file in self._opening)

    def settle(self, agents: list[dict]) -> None:
        needed = group.files(agents)
        try:
            for file in [file for file in self._opening if file in needed]:
                self._open[file] = self._opening.pop(file).taken()
            self._agents = agents
        finally:
            self._keep(set(group.files(self._agents)))

    def _keep(self, files: set[str]) -> None:
        for file in [file for file in self._open if file not in files]:
            self._open.pop(file).close()
        for file in [file for file in self._opening if file not in files]:
            self._dropped.append(self._opening.pop(file))
            self._dropped[-1].drop()

    def write(self, seat: int, *asked) -> tuple[str, bool]:
        return self._open[self._agents[seat]["file"]].write(*asked)

    def close(self) -> None:
        self._keep(set())
        for one in self._dropped:
            one.wait()


def talk(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    gate = Gate(report.send)
    models = OpenModels(spec, folder, life_seconds=max_seconds)
    try:
        for agent in group.here(spec["agents"]):
            gate.phase(f"Waking up {agent['name']}")
            gate.wait()
            models.start(agent)
        models.settle(spec["agents"])
        gate.phase("Talking")
        started = time.monotonic()
        return converse(
            spec,
            models.write,
            report.send,
            time.sleep,
            gate.wait,
            lambda: time.monotonic() - started - gate.paused_seconds,
            lambda: asked_in(folder),
            models,
        )
    finally:
        models.close()


if __name__ == "__main__":
    run(talk)
