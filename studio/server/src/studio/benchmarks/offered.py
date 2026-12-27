"""The benchmarks on offer, how each question is asked and how code scores each answer."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from studio import catalogue
from studio.benchmarks import followed
from studio.checks import grams, nearly_the_same, normalise
from studio.db import dumps
from studio.errors import Refused
from studio.forms.number import last_number
from studio.projects import read_lines

FOLDER = "checks"
LETTERS = "ABCD"
GRADING = 1
SAMPLING = {"temperature": 0, "top_k": 1, "repetition_penalty": 1.0}
PLAIN = {"system": "", "examples": [], "grammar": "", "thinking_tokens": 0, "after_thinking": ""}
CUT = "Cut before its end"
WRONG_NUMBER = "Wrong number"
STEPS = "\n\nThink step by step. End with one line: Answer: <number>"
CHOICE = "{question}\n\nA. {o[0]}\nB. {o[1]}\nC. {o[2]}\nD. {o[3]}\n\nAnswer with one letter."
SAME_FOR_ALL = (
    "The original and the version get the same questions, with no instruction, and always give their most "
    "likely answer. These are part of the benchmark, so don't compare with scores published elsewhere."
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
    kind: Literal["choice", "number", "rules"]
    most_tokens: int
    question_seconds: float
    guessing: float
    words: bool
    link: str
    licence: str
    licence_link: str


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
)
IDS = tuple(benchmark.id for benchmark in BENCHMARKS)


def one(name: str) -> Benchmark:
    found = next((benchmark for benchmark in BENCHMARKS if benchmark.id == name), None)
    if found is None:
        raise Refused(f"There is no benchmark called {name}")
    return found


def chosen(names: Iterable[str]) -> tuple[Benchmark, ...]:
    """In the order of the list, each one once."""
    wanted = {one(name).id for name in names}
    return tuple(benchmark for benchmark in BENCHMARKS if benchmark.id in wanted)


def rows(projects: Path, benchmark: Benchmark) -> tuple[dict, ...]:
    return read_lines(projects / FOLDER / f"{benchmark.id}.jsonl")


def shown(projects: Path, benchmark: Benchmark) -> tuple[dict, ...]:
    """Solved questions put before each question with choices, so that a letter measures knowledge."""
    return read_lines(projects / FOLDER / f"{benchmark.id}-shown.jsonl") if benchmark.kind == "choice" else ()


def asked(benchmark: Benchmark, row: dict) -> str:
    if benchmark.kind == "choice":
        return CHOICE.format(question=row["question"], o=row["options"])
    return row["question"] + (STEPS if benchmark.kind == "number" else "")


def task(projects: Path, benchmark: Benchmark) -> dict:
    """What a machine needs to ask every question. The right answers stay here."""
    return {
        "id": benchmark.id,
        "name": benchmark.name,
        "kind": benchmark.kind,
        "variant": PLAIN,
        "sampling": {**SAMPLING, "max_tokens": benchmark.most_tokens},
        "questions": [{"prompt": asked(benchmark, row), "history": []} for row in rows(projects, benchmark)],
        "shown": [[asked(benchmark, row), row["right"]] for row in shown(projects, benchmark)],
    }


def key(projects: Path, benchmark: Benchmark, *, model: str, train_job: str) -> str:
    """The same key means the same questions, asked and scored the same way, to the same weights."""
    put = {name: value for name, value in task(projects, benchmark).items() if name != "name"}
    held = [
        model,
        catalogue.model(model).revision,
        train_job,
        put,
        list(rows(projects, benchmark)),
        GRADING,
    ]
    return hashlib.sha256(dumps(held).encode()).hexdigest()[:20]


def reason(benchmark: Benchmark, row: dict, answer: dict) -> str:
    """Why an answer is wrong, or nothing when it is right."""
    said = answer["answer"]
    if not answer["finished"]:
        return CUT
    if benchmark.kind == "choice":
        return "" if said == row["right"] else f"{said}, not {row['right']}"
    if benchmark.kind == "number":
        return "" if last_number(said) == Decimal(row["right"]) else WRONG_NUMBER
    return ". ".join(followed.broken(said, row["rules"]))


def grade(benchmark: Benchmark, asked_rows: tuple[dict, ...], answers: list[dict]) -> list[dict]:
    assert len(asked_rows) == len(answers), f"{len(answers)} answers for {len(asked_rows)} questions"
    found = []
    for row, answer in zip(asked_rows, answers, strict=True):
        why = reason(benchmark, row, answer)
        found.append({**answer, "share": float(not why), "why": why})
    return found


def studied(asked_rows: tuple[dict, ...], train: Iterable[dict]) -> list[int]:
    """The questions that the training examples hold, word for word or almost. They don't count."""
    held = [(normalise(row["question"]), grams(normalise(row["question"]))) for row in asked_rows]
    found: set[int] = set()
    for example in train:
        text = normalise(example["question"])
        own = grams(text)
        found |= {
            at for at, (other, theirs) in enumerate(held) if text == other or nearly_the_same(own, theirs)
        }
    return sorted(found)
