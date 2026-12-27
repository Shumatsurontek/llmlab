"""Simulated activations: a plausible shape for the page, all made up."""

from __future__ import annotations

import random

LOAD_SECONDS = 10
MESSAGE_SECONDS = 2
CONTROL = 0.05
WIDTH = 1024
ANSWERS = ("6️⃣3️⃣", "🎉🥳", "🐱")


def _tokens(text: str, part: str) -> list[dict]:
    return [
        {
            "text": letter if len(letter.encode()) == 1 else "",
            "bytes": f"{byte:02X}",
            "part": part,
            "special": False,
        }
        for letter in text
        for byte in letter.encode()
    ]


def _mark(text: str, part: str) -> dict:
    return {"text": text, "bytes": "", "part": part, "special": True}


def activations(machine, kinds: list[str]) -> dict:
    spec, count = machine.spec, len(kinds)
    machine.send("phase", name="Loading both models")
    machine.spend(LOAD_SECONDS)
    machine.send("model", kinds=kinds, window=None, conv=3, width=WIDTH, loading_seconds=LOAD_SECONDS)
    machine.send("phase", name="Reading and answering")
    for index, message in enumerate(spec["messages"]):
        machine.spend(MESSAGE_SECONDS)
        if machine.fault == "crash" and index == len(spec["messages"]) - 1:
            raise RuntimeError("out of memory (simulated)")
        rng = random.Random(message["question"])
        end = _mark("<|im_end|>", "answer")
        said, own = rng.choice(ANSWERS), "Sure!"
        made = [*_tokens(said, "answer"), end]
        marks = [_mark("<|im_end|>", "mark"), _mark("<|im_start|>", "mark")]
        tokens = [*_tokens(message["question"], "message"), *marks, *made]

        def grid(least: float, most: float, tall: int = count, wide: int = len(tokens), rng=rng) -> list:
            return [
                [
                    round(least + (most - least) * (row + 1) / tall * rng.uniform(0.6, 1), 4)
                    for _ in range(wide)
                ]
                for row in range(tall)
            ]

        def loop(text: str, grid=grid, end=end) -> dict:
            written = [*_tokens(text, "answer"), end]
            return {
                "tokens": written,
                "text": text,
                "finished": True,
                "added": grid(0.3, 0.9, count, len(written)),
            }

        machine.send(
            "message",
            index=index,
            question=message["question"],
            before_tokens=40,
            tokens=tokens,
            before=grid(0.3, 0.9),
            after=grid(0.3, 0.9),
            size_before=grid(0.2, 4),
            size_after=grid(0.2, 4),
            difference=grid(0.02, 0.9),
            same_direction=grid(1, 0.7),
            moved=[[[[7, 0.1, -0.2]] for _ in tokens] for _ in kinds],
            loop={"original": loop(own), "trained": loop(said)},
            control=grid(0.01, CONTROL),
            seconds=MESSAGE_SECONDS,
        )
    return {
        "messages": len(spec["messages"]),
        "loading_seconds": LOAD_SECONDS,
        "job_seconds": round(machine.elapsed, 1),
        "memory_gb": 9.0,
    }
