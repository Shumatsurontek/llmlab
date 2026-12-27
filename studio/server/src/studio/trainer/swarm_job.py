"""Lets models talk to each other, one message at a time: `python -m studio.trainer.swarm_job <folder>`."""

from __future__ import annotations

import random
import time
from pathlib import Path

from studio_gpu.report import FolderReport

from studio.llama import LlamaServer
from studio.power import Gate
from studio.trainer.answering import run

SILENCE = "…"


def orders(seats: int, rounds: int, *, mixed: bool, seed: int) -> list[int]:
    """Who speaks at each turn. In a mixed order nobody speaks twice in a row."""
    rng, spoken = random.Random(seed), []
    for _ in range(rounds):
        order = list(range(seats))
        if mixed:
            rng.shuffle(order)
            if spoken and order[0] == spoken[-1]:
                order.append(order.pop(0))
        spoken += order
    return spoken


def seen_by(seat: int, subject: str, said: list[tuple[int, str]]) -> dict:
    """The thread as one model reads it: its own messages are its answers, and what the others said in
    between is one message from a person. Names are not sent."""
    history: list[dict] = []
    heard = [subject]
    for speaker, text in said:
        if speaker != seat:
            heard.append(text)
            continue
        history += [_heard(heard), {"role": "assistant", "content": text}]
        heard = []
    return {"history": history, "prompt": _heard(heard)["content"]}


def _heard(texts: list[str]) -> dict:
    return {"role": "user", "content": "\n".join(text for text in texts if text) or SILENCE}


def talk(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    gate, servers, count = Gate(report.send), [], 0
    seats = spec["seats"]
    try:
        for number, seat in enumerate(seats):
            gate.phase(f"Loading {seat['label']}")
            gate.wait()
            log = folder / f"llama-server-{number}.txt"
            server = LlamaServer(spec["server"], Path(seat["gguf"]), life_seconds=max_seconds, log=log)
            servers.append(server)
            server.warm_up()
        gate.phase("Talking")
        variant = {"system": spec["system"], "examples": [], "thinking_tokens": 0, "grammar": ""}
        for thread in range(spec["times"]):
            said: list[tuple[int, str]] = []
            order = orders(len(seats), spec["rounds"], mixed=spec["order"] == "mixed", seed=thread)
            for turn, seat in enumerate(order):
                gate.wait()
                started = time.monotonic()
                sampling = {**spec["sampling"], "seed": spec["seeds"][thread] + turn}
                reply = servers[seat].ask(variant, seen_by(seat, spec["subject"], said), sampling)
                said.append((seat, reply["answer"]))
                report.send(
                    "message",
                    thread=thread,
                    turn=turn,
                    seat=seat,
                    text=reply["answer"],
                    finished=reply["finished"],
                    seconds=round(time.monotonic() - started, 3),
                )
                count += 1
    finally:
        for server in servers:
            server.close()
    return {"messages": count}


if __name__ == "__main__":
    run(talk)
