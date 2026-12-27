"""Automatic checks every example passes before a person reads it."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from typing import TYPE_CHECKING

from studio.asked import PERSON
from studio.limits import NEAR_DUPLICATE_SIMILARITY

if TYPE_CHECKING:
    from studio.projects import Project

GRAM = 3
QUOTED_WORDS = 4
SAME_MEANING = "Same meaning as a test question"


def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (c if c.isalnum() else " " for c in decomposed if not unicodedata.combining(c))
    return " ".join("".join(kept).split())


def grams(text: str) -> frozenset[str]:
    padded = f" {text} "
    return frozenset(padded[i : i + GRAM] for i in range(max(1, len(padded) - GRAM + 1)))


def similarity(left: frozenset[str], right: frozenset[str]) -> float:
    shared = len(left & right)
    union = len(left) + len(right) - shared
    return shared / union if union else 0.0


def nearly_the_same(left: frozenset[str], right: frozenset[str]) -> bool:
    """Texts of very different sizes can't be: the smaller one is at most all of what they share."""
    small, large = sorted((len(left), len(right)))
    return small >= NEAR_DUPLICATE_SIMILARITY * large and similarity(left, right) >= NEAR_DUPLICATE_SIMILARITY


def everything_asked(question: str, history: Iterable[dict]) -> str:
    """A message inside a conversation is only the same as another when what came before is the same."""
    return " ".join([*(said["content"] for said in history), question])


class Asked:
    """The messages of a test, to find those that say almost the same. Each piece of three letters in the test
    is one bit of a number, so that comparing two long texts takes one operation."""

    def __init__(self, rows: Iterable[dict]) -> None:
        self._alone, self._whole = [], []
        for row in rows:
            if row.get("speaker", PERSON) == PERSON:
                self._alone.append((row["prompt"], normalise(row["prompt"])))
            if row.get("history"):
                whole = everything_asked(row["prompt"], row["history"])
                self._whole.append((whole, normalise(whole)))
        self._places: dict[str, int] = {}
        self._grams = [
            [(asked, *self._bits(text)) for asked, text in part] for part in (self._alone, self._whole)
        ]
        self.exact = {text for _, text in self._alone}

    def _bits(self, text: str) -> tuple[int, int]:
        """For a text of the test: its pieces as a number, and how many there are."""
        held = grams(text)
        return self._number(self._places.setdefault(gram, len(self._places)) for gram in held), len(held)

    @staticmethod
    def _number(places: Iterable[int]) -> int:
        places = list(places)
        bits = bytearray(max(places, default=0) // 8 + 1)
        for place in places:
            bits[place >> 3] |= 1 << (place & 7)
        return int.from_bytes(bits, "little")

    def closest(self, question: str, history: Iterable[dict] = ()) -> str | None:
        text = normalise(everything_asked(question, history))
        held = grams(text)
        size, own = len(held), self._number(self._places[gram] for gram in held if gram in self._places)
        for asked, other, others in [*self._grams[0], *self._grams[1]] if history else self._grams[0]:
            shared = (own & other).bit_count()
            if text in self.exact or shared / (size + others - shared) >= NEAR_DUPLICATE_SIMILARITY:
                return asked
        return None


class Checker:
    def __init__(self, project: Project) -> None:
        self._project = project
        self._asked = Asked(row for test in project.tests for row in test.rows)

    def overlap(self, question: str, history: Iterable[dict] = ()) -> str | None:
        return self._asked.closest(question, history)

    def from_a_test(self, question: str, answer: str, history: Iterable[dict] = ()) -> bool:
        return self.overlap(question, history) is not None or bool(self._project.asked_in_tests(answer))

    def quotes_a_test(self, text: str) -> bool:
        """Whether a free text holds a test message, whole or almost. Short ones are too common to count."""
        held = f" {normalise(text)} "
        quoted = any(f" {test} " in held for test in self._asked.exact if test.count(" ") + 1 >= QUOTED_WORDS)
        return quoted or self.overlap(text) is not None

    def problems(
        self, question: str, answer: str, earlier: Iterable[str], history: Iterable[dict] = ()
    ) -> list[str]:
        """`earlier` holds normalised questions already kept."""
        found = []
        if not question.strip():
            found.append("The message is empty")
        if len(question) > self._project.question_chars:
            found.append(f"Message over {self._project.question_chars} characters")
        if len(answer) > self._project.answer_chars:
            found.append(f"Answer over {self._project.answer_chars} characters")
        if self.overlap(question, history) is not None:
            found.append("Too close to a test question")
        elif asked := self._project.asked_in_tests(answer):
            found.append(f"{SAME_MEANING}: {asked}")
        if normalise(everything_asked(question, history)) in earlier:
            found.append("Duplicate message")
        return found + self._project.problems(question, answer)
