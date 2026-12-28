"""Scores a reader by code. A question is won when the answers are exactly the right ones."""

from __future__ import annotations

import math

from ontology.questions import Question
from ontology.walker import Path, run
from ontology.worlds import Graph

Z_95 = 1.96


def meant(question: Question) -> dict[str, Path | None]:
    """The path that the question was made from, for each named thing."""
    gone = question.lacks
    return {
        start: None if gone and any(name == gone for name, _ in steps) else Path(tuple(steps), question.group)
        for start, steps in question.sides
    }


def won(graph: Graph, question: Question, paths: dict[str, Path | None]) -> bool:
    """A thing that isn't in the graph needs no path. Any other named thing does."""
    if any(name not in paths for name in question.named if name in graph.sort):
        return False
    return run(graph, {name: paths.get(name) for name in question.named}).answers == question.right


def share(wins: int, total: int) -> tuple[float, float, float]:
    """The share won, with its 95% range (Wilson)."""
    rate, z = wins / total, Z_95
    centre = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    size = 1 + z * z / total
    return rate, (centre - spread) / size, (centre + spread) / size


def gap(first: list[bool], second: list[bool]) -> tuple[float, float, float]:
    """The gap between two readers on the same questions, with its paired 95% range."""
    gaps = [int(a) - int(b) for a, b in zip(first, second, strict=True)]
    count = len(gaps) + 2
    centre = sum(gaps) / count
    spread = Z_95 * math.sqrt(((sum(g * g for g in gaps) + 1) / count - centre**2) / count)
    return sum(gaps) / len(gaps), max(-1.0, centre - spread), min(1.0, centre + spread)
