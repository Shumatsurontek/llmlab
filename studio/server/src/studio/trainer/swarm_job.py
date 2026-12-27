"""Lets agents talk in one thread until someone stops them: `python -m studio.trainer.swarm_job <folder>`."""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from pathlib import Path

from studio_gpu.report import FolderReport

from studio.forms import emoji
from studio.llama import LlamaServer
from studio.power import Gate
from studio.swarms import thread
from studio.swarms.limits import (
    TALK_CONTEXT_TOKENS,
    TALK_EMOJI_TOKENS,
    TALK_FORM_TOKENS,
    TALK_PASSES,
    TALK_TRIES,
    TALK_WORD_TOKENS,
)
from studio.swarms.thread import Agent, Said
from studio.trainer.answering import run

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
        self, agents: list[Agent], subject: str, said: list[dict], *, seed: int, write: Write
    ) -> None:
        self.agents, self.subject, self.places = agents, subject, len(said)
        self.said = [
            Said(place=place, seat=one["seat"], text=one["text"])
            for place, one in enumerate(said)
            if one["ending"] == DONE
        ]
        self._seed, self._write, self._notes = seed, write, []
        self._passed: frozenset[int] = frozenset()
        self.dropped: list[dict] = []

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
        messages, opening = thread.shown_to(self.agents, seat, self.subject, self.said, note, start)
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
            if all(seat == last or seat in self._passed for seat in range(len(self.agents))):
                return None
            seat, why = thread.next_speaker(self.agents, self.said, rng, passed=self._passed)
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


def converse(
    spec: dict,
    write: Write,
    send: Callable[..., None],
    wait: Callable[[float], None],
    before_each: Callable[[], None],
    spent: Callable[[], float],
) -> dict:
    """Talks until a limit. `wait` and `spent` hold the clock, so the simulation runs the same code fast."""
    fields = ("name", "character", "way", "system")
    agents = [Agent(**{key: one[key] for key in fields}) for one in spec["agents"]]
    talk = Talk(agents, spec["subject"], spec["said"], seed=spec["seed"], write=write)
    for _ in range(spec["most_messages"]):
        before_each()
        if spent() > spec["most_seconds"]:
            return {"ended": "time", "dropped": len(talk.dropped)}
        message = talk.next()
        if message is None:
            return {"ended": "silence", "dropped": len(talk.dropped)}
        send("writing", **{key: message[key] for key in ("place", "seat", "to", "answers")})
        wait(THINK_SECONDS)
        seconds = round(reading_seconds(agents[message["seat"]].way, message["text"]), 2)
        send("message", **message, seconds=seconds, at=time.time())
        wait(seconds + REST_SECONDS)
    return {"ended": "messages", "dropped": len(talk.dropped)}


def talk(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    gate, servers = Gate(report.send), []
    try:
        for number, agent in enumerate(spec["agents"]):
            gate.phase(f"Waking up {agent['name']}")
            gate.wait()
            log = folder / f"llama-server-{number}.txt"
            servers.append(
                LlamaServer(
                    spec["server"],
                    Path(agent["file"]),
                    life_seconds=max_seconds,
                    log=log,
                    mark=spec["mark"],
                    talks=1,
                    context=TALK_CONTEXT_TOKENS,
                )
            )
            servers[-1].warm_up()
        gate.phase("Talking")
        started = time.monotonic()
        return converse(
            spec,
            lambda seat, *asked: servers[seat].write(*asked),
            report.send,
            time.sleep,
            gate.wait,
            lambda: time.monotonic() - started - gate.paused_seconds,
        )
    finally:
        for server in servers:
            server.close()


if __name__ == "__main__":
    run(talk)
