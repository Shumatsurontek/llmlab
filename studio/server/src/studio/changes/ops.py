"""The few things that can be done to many examples. Claude only fills them in, and code carries them out.

In a text to look for, `*` stands for anything on one line. There are no other patterns.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from studio.errors import Refused
from studio.examples import is_validation

MOST_STEPS = 4
MOST_STARS = 3
ANYTHING_CHARS = 200
TEXT_CHARS = 200
MOST_KEPT = 10_000
SPACES = re.compile(r"[ \t]{2,}")
FIELDS = {"message": "message", "answer": "answer", "either": "message or answer"}


class Step(BaseModel):
    """One change. The fields that a kind of change doesn't use stay empty."""

    model_config = ConfigDict(extra="forbid")

    do: Literal["remove", "replace", "at_most", "keep"]
    field: Literal["message", "answer", "either"]
    test: Literal["", "contains", "is", "longer_than", "shorter_than"]
    text: Annotated[str, Field(max_length=TEXT_CHARS)]
    put: Annotated[str, Field(max_length=TEXT_CHARS)]
    count: Annotated[int, Field(ge=0, le=MOST_KEPT)]

    @model_validator(mode="after")
    def _makes_sense(self) -> Step:
        by_length = self.test in ("longer_than", "shorter_than")
        if self.do == "remove" and not (self.test and (self.count > 0 if by_length else self.text)):
            raise ValueError("a removal needs what to look for")
        if self.do == "replace" and not self.text:
            raise ValueError("a replacement needs the text to look for")
        if self.do in ("at_most", "keep") and self.count < 1:
            raise ValueError("a number of examples to keep starts at 1")
        if self.text and not self.text.replace("*", "").strip():
            raise ValueError("a text to look for needs more than stars")
        if self.text.count("*") > MOST_STARS:
            raise ValueError(f"a text to look for has at most {MOST_STARS} stars")
        return self


@dataclass(frozen=True, kw_only=True)
class After:
    """What is left of the rows: the changed ones with their new texts, and the ones taken out."""

    changed: dict[int, dict] = field(default_factory=dict)
    removed: tuple[int, ...] = ()


def in_words(step: Step) -> str:
    where, what = FIELDS[step.field], f"“{step.text}”"
    if step.do == "at_most":
        return f"Keep at most {step.count:,} of each kind to learn from, drawn at random"
    if step.do == "keep":
        return f"Keep {step.count:,} in all to learn from, drawn at random"
    if step.do == "replace":
        change = f"Replace {what} with “{step.put}”" if step.put else f"Take out {what}"
        return f"{change} in the {'messages and answers' if step.field == 'either' else f'{where}s'}"
    tests = {
        "contains": f"contains {what}",
        "is": f"is {what}",
        "longer_than": f"is longer than {step.count:,} characters",
        "shorter_than": f"is shorter than {step.count:,} characters",
    }
    return f"Leave out the examples whose {where} {tests[step.test]}"


def _spans(text: str, sought: str) -> Iterator[tuple[int, int]]:
    """Where `sought` is in the text. After each part, the nearest next one counts, so a search never goes
    back and its time grows with the text alone."""
    first, *others = sought.split("*")
    start = 0
    while start < len(text) and (begin := text.find(first, start)) >= 0:
        end = begin + len(first)
        for part in others:
            line = text.find("\n", end)
            limit = min(end + ANYTHING_CHARS + len(part), len(text) if line < 0 else line)
            place = text.find(part, end, limit)
            if place < 0:
                end = -1
                break
            end = place + len(part)
        if end > begin:
            yield begin, end
        start = end if end > begin else begin + 1


def _is(text: str, sought: str) -> bool:
    first, *others = sought.split("*")
    if not others:
        return text == first
    *middle, last = others
    if len(text) < len(first) + len(last) or not (text.startswith(first) and text.endswith(last)):
        return False
    place, limit = len(first), len(text) - len(last)
    for part in middle:
        found = text.find(part, place, limit)
        if found < 0:
            return False
        place = found + len(part)
    return True


def _texts(row: dict, name: str) -> list[str]:
    return [row[key] for key in ("question", "answer") if name in ("either", _said(key))]


def _said(key: str) -> str:
    return "message" if key in ("question", "user") else "answer"


def _matches(row: dict, step: Step) -> bool:
    texts = _texts(row, step.field)
    if step.test == "longer_than":
        return any(len(text) > step.count for text in texts)
    if step.test == "shorter_than":
        return any(len(text) < step.count for text in texts)
    sought = step.text.casefold()
    if step.test == "is":
        return any(_is(text.strip().casefold(), sought) for text in texts)
    return any(next(_spans(text.casefold(), sought), None) is not None for text in texts)


def _replaced(row: dict, step: Step) -> dict:
    def new(text: str) -> str:
        parts, place = [], 0
        for begin, end in _spans(text, step.text):
            parts += [text[place:begin], step.put]
            place = end
        return SPACES.sub(" ", "".join([*parts, text[place:]])).strip() if parts else text

    texts = {key: new(row[key]) for key in ("question", "answer") if step.field in ("either", _said(key))}
    history = [
        {**turn, "content": new(turn["content"])}
        if isinstance(turn.get("content"), str) and step.field in ("either", _said(turn.get("role", "")))
        else turn
        for turn in row["history"]
    ]
    return {**row, **texts, "history": history}


def _drawn(row: dict) -> str:
    """The same rows are always drawn, so the preview and the change agree."""
    return hashlib.sha256(f"{row['id']} {row['question']}".encode()).hexdigest()


def kept_aside(row: dict) -> bool:
    """Whether training never studies this example. It then decides when to stop, so no draw removes it."""
    return is_validation(row["question"], row["conversation"])


def carry_out(rows: list[dict], steps: list[Step]) -> After:
    if not 1 <= len(steps) <= MOST_STEPS:
        raise Refused(f"One change holds 1 to {MOST_STEPS} steps")
    first = {row["id"]: row for row in rows}
    aside = {row["id"] for row in rows if kept_aside(row)}
    held = list(rows)
    for step in steps:
        if step.do == "remove":
            held = [row for row in held if not _matches(row, step)]
        elif step.do == "replace":
            held = [_replaced(row, step) for row in held]
            held = [row for row in held if row["question"] and row["answer"]]
        else:
            groups: dict[str, list[dict]] = defaultdict(list)
            for row in held:
                if row["id"] not in aside:
                    groups[row["topic"] if step.do == "at_most" else ""].append(row)
            kept = {row["id"] for group in groups.values() for row in sorted(group, key=_drawn)[: step.count]}
            held = [row for row in held if row["id"] in kept | aside]
    left = {row["id"] for row in held}
    texts = ("question", "answer", "history")
    return After(
        changed={
            row["id"]: {name: row[name] for name in texts}
            for row in held
            if any(row[name] != first[row["id"]][name] for name in texts)
        },
        removed=tuple(row["id"] for row in rows if row["id"] not in left),
    )
