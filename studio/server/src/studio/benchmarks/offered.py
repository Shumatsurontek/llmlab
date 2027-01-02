"""The benchmarks on offer, how each question is asked and how code scores each answer."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from studio import catalogue
from studio.benchmarks import followed
from studio.checks import grams, nearly_the_same, normalise
from studio.db import dumps
from studio.errors import Refused
from studio.forms.number import last_number
from studio.games import opening, player, worlds
from studio.projects import read_lines

FOLDER = "checks"
HUB = "https://huggingface.co/datasets/"
LETTERS = "ABCD"
ONCE, FOUR_WAYS = 1, 2
RIGHT_TIMES = ("Never right", "Right once in 4", "Right twice in 4", "Right 3 times in 4", "")
SAMPLING = {"temperature": 0, "top_k": 1, "repetition_penalty": 1.0}
PLAIN = {"system": "", "examples": [], "grammar": "", "thinking_tokens": 0, "after_thinking": ""}
CUT = "Cut before its end"
WRONG_NUMBER = "Wrong number"
STEPS = "\n\nThink step by step. End with one line: Answer: <number>"
CHOICE = "{question}\n\nA. {o[0]}\nB. {o[1]}\nC. {o[2]}\nD. {o[3]}\n\nAnswer with one letter."
SAME_FOR_ALL = (
    "The original and the version get the same questions, with the same instructions if there are any, and "
    "always give their most likely answer. These are part of the benchmark, so don't compare with scores "
    "published elsewhere."
)


@dataclass(frozen=True, kw_only=True)
class Benchmark:
    """`question_seconds` is a first guess for a model of 1.7B on this Mac. Real measures replace it.
    `words` marks those that need a written answer: a model trained to answer otherwise falls on them."""

    id: str
    name: str
    source: str
    measures: str
    scored: str
    kind: Literal["choice", "number", "rules", "game"]
    most_tokens: int
    question_seconds: float
    guessing: float
    words: bool
    link: str
    licence: str
    licence_link: str


GENERAL = Benchmark(
    id="arc-easy",
    name="General questions",
    source="ARC-Easy",
    measures="School science, four choices. Shows if it scores lower after training.",
    scored="The letter has to be the right one. Both models see 8 solved questions first.",
    kind="choice",
    most_tokens=2,
    question_seconds=0.05,
    guessing=0.25,
    words=False,
    link="https://huggingface.co/datasets/allenai/ai2_arc",
    licence="CC BY-SA 4.0",
    licence_link="https://creativecommons.org/licenses/by-sa/4.0/",
)
BENCHMARKS = (
    Benchmark(
        id="mmlu",
        name="Broad knowledge",
        source="MMLU",
        measures="School and university questions in 57 subjects, four choices.",
        scored="The letter has to be the right one. Both models see 5 solved questions first.",
        kind="choice",
        most_tokens=2,
        question_seconds=0.03,
        guessing=0.25,
        words=False,
        link="https://huggingface.co/datasets/cais/mmlu",
        licence="MIT",
        licence_link="https://github.com/hendrycks/test/blob/master/LICENSE",
    ),
    Benchmark(
        id="belebele",
        name="Reading in French",
        source="Belebele",
        measures="A short text in French, then a question with four choices.",
        scored="The letter has to be the right one. Both models see 3 solved questions first.",
        kind="choice",
        most_tokens=2,
        question_seconds=0.05,
        guessing=0.25,
        words=False,
        link="https://huggingface.co/datasets/facebook/belebele",
        licence="CC BY-SA 4.0",
        licence_link="https://creativecommons.org/licenses/by-sa/4.0/",
    ),
    Benchmark(
        id="gsm8k",
        name="Arithmetic",
        source="GSM8K",
        measures="Word problems. Code compares the number it finds.",
        scored="The last number of the answer has to be the right one.",
        kind="number",
        most_tokens=512,
        question_seconds=0.4,
        guessing=0.0,
        words=True,
        link="https://huggingface.co/datasets/openai/gsm8k",
        licence="MIT",
        licence_link="https://github.com/openai/grade-school-math/blob/master/LICENSE",
    ),
    Benchmark(
        id="ifeval",
        name="Following instructions",
        source="IFEval",
        measures="Rules such as “three paragraphs”, verified by code.",
        scored="Every rule of the request has to be followed. What the answer says is not judged.",
        kind="rules",
        most_tokens=768,
        question_seconds=0.5,
        guessing=0.0,
        words=True,
        link="https://huggingface.co/datasets/google/IFEval",
        licence="Apache 2.0",
        licence_link="https://github.com/google-research/google-research/blob/master/LICENSE",
    ),
    Benchmark(
        id="crafting",
        name="Crafting game",
        source="TextCraft-Synth's rules",
        measures="An agent makes an item with tools, over several turns. Shows what training adds.",
        scored="A game counts when the item is made. Both models get the rules and 2 solved games.",
        kind="game",
        most_tokens=160,
        question_seconds=1.0,
        guessing=0.0,
        words=False,
        link="https://huggingface.co/datasets/apurvaga/textcraft-synth",
        licence="MIT",
        licence_link="https://huggingface.co/datasets/apurvaga/textcraft-synth",
    ),
)
GAMES_SEED, GAMES = 22, 60
EVERY = (GENERAL, *BENCHMARKS)
IDS = tuple(benchmark.id for benchmark in BENCHMARKS)
MEASURED_AGAIN = tuple(benchmark.id for benchmark in EVERY)


def one(name: str) -> Benchmark:
    found = next((benchmark for benchmark in EVERY if benchmark.id == name), None)
    if found is None:
        raise Refused(f"There is no benchmark called {name}")
    return found


def game_of(suggested: Iterable[str]) -> Benchmark | None:
    """The whole games that compare the versions of a use case made from games. One right call says little
    about winning, so the test of the next call never decides there."""
    return next((benchmark for benchmark in chosen(suggested) if benchmark.kind == "game"), None)


def chosen(names: Iterable[str]) -> tuple[Benchmark, ...]:
    """In the order of the list, each one once."""
    wanted = {one(name).id for name in names}
    return tuple(benchmark for benchmark in EVERY if benchmark.id in wanted)


def rows(projects: Path, benchmark: Benchmark) -> tuple[dict, ...]:
    """The questions with what scores them. Games are made by code, always the same ones."""
    if benchmark.kind == "game":
        made = worlds.batch(GAMES_SEED, GAMES)
        return tuple({"question": opening.first_message(game["task"]), **game} for game in made)
    return read_lines(projects / FOLDER / f"{benchmark.id}.jsonl")


def shown(projects: Path, benchmark: Benchmark) -> tuple[dict, ...]:
    """Solved questions put before each question with choices, so that a letter measures knowledge."""
    return read_lines(projects / FOLDER / f"{benchmark.id}-shown.jsonl") if benchmark.kind == "choice" else ()


@lru_cache(maxsize=len(EVERY))
def _normalised(projects: Path, name: str) -> tuple[str, ...]:
    return tuple(normalise(row["question"]) for row in rows(projects, one(name)))


def in_both(projects: Path, benchmark: Benchmark, tests: frozenset[str]) -> int:
    """How many of its questions a use case already asks in its own tests, given as normalised messages."""
    return sum(question in tests for question in _normalised(projects, benchmark.id)) if tests else 0


def rule(benchmark: Benchmark) -> int:
    """How a benchmark is asked and scored today. Scores made by two rules never meet in one gap."""
    return FOUR_WAYS if benchmark.kind == "choice" else ONCE


def places(benchmark: Benchmark, asked_by: int | None = None) -> int:
    """How many times each question is asked: once in every place its right answer can take."""
    return len(LETTERS) if (asked_by or rule(benchmark)) == FOUR_WAYS else 1


def asked(benchmark: Benchmark, row: dict, turn: int = 0) -> str:
    if benchmark.kind == "choice":
        options = row["options"][turn:] + row["options"][:turn]
        return CHOICE.format(question=row["question"], o=options)
    return row["question"] + (STEPS if benchmark.kind == "number" else "")


def right_letters(benchmark: Benchmark, row: dict) -> list[str]:
    """The letter of the right answer each time the question is asked."""
    first = LETTERS.index(row["right"])
    return [LETTERS[(first - turn) % len(LETTERS)] for turn in range(places(benchmark))]


def games(benchmark: Benchmark, played: Iterable[dict], *, name: str, label: str) -> dict:
    """Whole games to play, asked the same way whichever they are."""
    return {
        "id": name,
        "name": label,
        "kind": benchmark.kind,
        "variant": {
            **PLAIN,
            "system": opening.RULES,
            "examples": [list(turn) for turn in opening.solved()],
            "grammar": opening.GRAMMAR,
        },
        "sampling": {**SAMPLING, "max_tokens": benchmark.most_tokens},
        "questions": [
            {"prompt": opening.first_message(game["task"]), "book": game["book"], "task": game["task"]}
            for game in played
        ],
        "shown": [],
    }


def games_key(task: dict, *, model: str, train_job: str) -> str:
    """The same key means the same games, asked the same way, to the same weights."""
    put = {name: value for name, value in task.items() if name != "name"}
    held = [model, catalogue.model(model).revision, train_job, put]
    return hashlib.sha256(dumps(held).encode()).hexdigest()[:20]


def task(projects: Path, benchmark: Benchmark, asked_by: int | None = None) -> dict:
    """What a machine needs to ask every question. The right answers stay here."""
    if benchmark.kind == "game":
        return games(benchmark, rows(projects, benchmark), name=benchmark.id, label=benchmark.name)
    turns = range(places(benchmark, asked_by))
    return {
        "id": benchmark.id,
        "name": benchmark.name,
        "kind": benchmark.kind,
        "variant": PLAIN,
        "sampling": {**SAMPLING, "max_tokens": benchmark.most_tokens},
        "questions": [
            {"prompt": asked(benchmark, row, turn), "history": []}
            for row in rows(projects, benchmark)
            for turn in turns
        ],
        "shown": [[asked(benchmark, row), row["right"]] for row in shown(projects, benchmark)],
    }


def key(
    projects: Path, benchmark: Benchmark, *, model: str, train_job: str, asked_by: int | None = None
) -> str:
    """The same key means the same questions, asked and scored the same way, to the same weights. With `ONCE`
    it also names what was measured until 27 December 2026, when a question with choices was asked once."""
    by = asked_by or rule(benchmark)
    weights = [model, catalogue.model(model).revision, train_job]
    if benchmark is GENERAL and by == ONCE:
        held = [*weights, benchmark.id, [list(shown(projects, benchmark)), list(rows(projects, benchmark))]]
    else:
        put = {name: value for name, value in task(projects, benchmark, ONCE).items() if name != "name"}
        held = [*weights, put, list(rows(projects, benchmark)), by]
    return hashlib.sha256(dumps(held).encode()).hexdigest()[:20]


def reason(benchmark: Benchmark, row: dict, answer: dict) -> str:
    """Why an answer is wrong, or nothing when it is right."""
    said = answer["answer"]
    if benchmark.kind == "game":
        return player.outcome(row["book"], row["task"], said.split("\n")).why
    if not answer["finished"]:
        return CUT
    if benchmark.kind == "choice":
        return "" if said == row["right"] else f"{said}, not {row['right']}"
    if benchmark.kind == "number":
        return "" if last_number(said) == Decimal(row["right"]) else WRONG_NUMBER
    return ". ".join(followed.broken(said, row["rules"]))


def _in_every_place(row: dict, answers: list[dict]) -> dict:
    """One question asked four times is still one question. Its score is the share of right answers, and each
    letter is brought back to the answer it stood for."""
    given = [
        LETTERS[(LETTERS.index(answer["answer"]) + turn) % len(LETTERS)]
        if answer["answer"] in tuple(LETTERS)
        else answer["answer"]
        for turn, answer in enumerate(answers)
    ]
    times = sum(letter == row["right"] for letter in given)
    return {
        "answer": Counter(given).most_common(1)[0][0],
        "given": given,
        "finished": all(answer["finished"] for answer in answers),
        "share": times / len(given),
        "why": RIGHT_TIMES[times],
    }


def grade(benchmark: Benchmark, asked_rows: tuple[dict, ...], answers: list[dict]) -> list[dict]:
    """One line for each question, however many times it was asked."""
    each = places(benchmark)
    count = each * len(asked_rows)
    assert len(answers) == count, f"{len(answers)} answers, and {count} were asked"
    if each > 1:
        return [
            _in_every_place(row, answers[each * at : each * (at + 1)]) for at, row in enumerate(asked_rows)
        ]
    found = []
    for row, answer in zip(asked_rows, answers, strict=True):
        why = reason(benchmark, row, answer)
        found.append({**answer, "share": float(not why), "why": why})
    return found


def studied(benchmark: Benchmark, asked_rows: tuple[dict, ...], train: Iterable[dict]) -> list[int]:
    """The questions that the training examples hold, word for word or almost. They don't count. Two games
    start with almost the same words, so only the same game counts as one."""
    if benchmark.kind == "game":
        said = {turn["content"] for example in train for turn in example.get("history", ())}
        return [at for at, row in enumerate(asked_rows) if row["question"] in said]
    held = [(normalise(row["question"]), grams(normalise(row["question"]))) for row in asked_rows]
    found: set[int] = set()
    for example in train:
        text = normalise(example["question"])
        own = grams(text)
        found |= {
            at for at, (other, theirs) in enumerate(held) if text == other or nearly_the_same(own, theirs)
        }
    return sorted(found)
