"""The 300 questions of the test, rebuilt from their worlds and their seed."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import ontology
from ontology import questions, score, worlds

HERE = Path(ontology.__file__).parent
FROZEN = json.loads((HERE / "test-questions.json").read_text(encoding="utf-8"))
WORLDS = worlds.read(HERE / "test-worlds.txt")


def test_the_seed_and_the_worlds_give_the_same_300_questions():
    rows = FROZEN["questions"]
    assert len(rows) == sum(FROZEN["counts"].values()) == 300
    drawn = questions.draw(WORLDS, FROZEN["counts"], FROZEN["seed"])
    for row, (name, graph, question) in zip(rows, drawn, strict=True):
        assert (row["world"], row["kind"], row["right"]) == (name, question.kind, question.right), row["id"]
        assert all(name in row["question"] for name in question.named), row["id"]
        assert score.won(graph, question, score.meant(question)), row["id"]


def test_the_questions_are_shared_out_evenly_between_the_worlds():
    assert Counter(row["world"] for row in FROZEN["questions"]) == dict.fromkeys(WORLDS, 300 // len(WORLDS))
