"""Automatic checks every example passes before a person reads it."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

from studio.limits import NEAR_DUPLICATE_SIMILARITY
from studio.projects import Project

GRAM = 3
QUOTED_WORDS = 4


def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (c if c.isalnum() else " " for c in decomposed if not unicodedata.combining(c))
    return " ".join("".join(kept).split())


def grams(text: str) -> frozenset[str]:
    padded = f" {text} "
    return frozenset(padded[i : i + GRAM] for i in range(max(1, len(padded) - GRAM + 1)))


def similarity(left: frozenset[str], right: frozenset[str]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0


class Checker:
    def __init__(self, project: Project) -> None:
        self._project = project
        self._test = [(prompt, normalise(prompt)) for prompt in project.test_prompts()]
        self._test_grams = [(prompt, grams(text)) for prompt, text in self._test]
        self._test_exact = {text for _, text in self._test}

    def overlap(self, question: str) -> str | None:
        text = normalise(question)
        own = grams(text)
        for prompt, other in self._test_grams:
            if text in self._test_exact or similarity(own, other) >= NEAR_DUPLICATE_SIMILARITY:
                return prompt
        return None

    def quotes_a_test(self, text: str) -> bool:
        """Whether a free text holds a test message, whole or almost. Short ones are too common to count."""
        held = f" {normalise(text)} "
        quoted = any(f" {test} " in held for _, test in self._test if test.count(" ") + 1 >= QUOTED_WORDS)
        return quoted or self.overlap(text) is not None

    def problems(self, question: str, answer: str, earlier: Iterable[str]) -> list[str]:
        """`earlier` holds normalised questions already kept."""
        found = []
        if not question.strip():
            found.append("The message is empty")
        if len(question) > self._project.question_chars:
            found.append(f"Message over {self._project.question_chars} characters")
        if len(answer) > self._project.answer_chars:
            found.append(f"Answer over {self._project.answer_chars} characters")
        if self.overlap(question) is not None:
            found.append("Too close to a test question")
        if normalise(question) in earlier:
            found.append("Duplicate message")
        return found + self._project.problems(question, answer)
