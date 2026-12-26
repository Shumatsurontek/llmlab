"""Chooses what is learned and what is the test. A conversation is on one side only, and so is a person."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from studio.checks import Asked
from studio.examples import is_validation
from studio.limits import (
    LEAST_TEST,
    MAX_EXAMPLES_PER_PROJECT,
    MIN_TRAIN_EXAMPLES,
    TOKENS_KEPT_FREE,
    TRAIN_TOKENS,
)
from studio.traces import lengths

RATINGS = ("good_or_unrated", "good", "all")
ANSWERS = ("every", "last")
USABLE, NO_ANSWER, REPEATED, TOO_LONG, UNREADABLE = (
    "usable",
    "no_answer",
    "repeated",
    "too_long",
    "unreadable",
)
GROUPS = (USABLE, NO_ANSWER, REPEATED, TOO_LONG, UNREADABLE)


@dataclass(frozen=True, kw_only=True)
class Item:
    """One answer to learn, or one message of the test, with everything said before it."""

    conversation: str
    history: tuple[dict, ...]
    question: str
    answer: str


@dataclass(frozen=True, kw_only=True)
class Shares:
    learn: list[Item]
    aside: list[Item]
    test: list[Item]
    conversations: dict[str, int]
    newest: bool
    people_known: bool
    left_out: dict[str, int] = field(default_factory=dict)


def answers_in(messages: list[dict]) -> list[int]:
    """Where a person asks and the model answers in words. Answers that follow a tool are not learned yet."""
    return [
        place
        for place in range(1, len(messages))
        if messages[place]["role"] == "assistant" and messages[place - 1]["role"] == "user"
    ]


def fits(record: dict, place: int, system_tokens: int) -> bool:
    """The instructions of the trace are replaced by the use case's own, so they don't count."""
    said = [message["tokens"] for message in record["messages"][: place + 1] if message["role"] != "system"]
    return lengths.of_messages([system_tokens, *said]) <= TRAIN_TOKENS - TOKENS_KEPT_FREE


def group_of(record: dict, seen: set[str], system_tokens: int) -> str:
    if record["problem"]:
        return UNREADABLE
    places = answers_in(record["messages"])
    if not places:
        return NO_ANSWER
    if record["same"] in seen:
        return REPEATED
    seen.add(record["same"])
    return USABLE if any(fits(record, place, system_tokens) for place in places) else TOO_LONG


def group(records: list[dict], system_tokens: int) -> None:
    """The newest of two identical conversations stays."""
    seen: set[str] = set()
    for record in sorted(records, key=lambda record: record["at"], reverse=True):
        record["group"] = group_of(record, seen, system_tokens)


def _item(record: dict, place: int) -> Item:
    said = [
        {"role": message["role"], "content": message["text"]}
        for message in record["messages"][: place - 1]
        if message["role"] != "system"
    ]
    return Item(
        conversation=record["id"],
        history=tuple(said),
        question=record["messages"][place - 1]["text"],
        answer=record["messages"][place]["text"],
    )


def _items(record: dict, answers: str, system_tokens: int, learnt: Callable[[str], bool]) -> list[Item]:
    places = [place for place in answers_in(record["messages"]) if learnt(record["messages"][place]["text"])]
    wanted = places[-1:] if answers == "last" else places
    return [_item(record, place) for place in wanted if fits(record, place, system_tokens)]


def _wanted(record: dict, rated: str) -> bool:
    if rated == "all":
        return True
    return record["rated"] == "good" or (rated == "good_or_unrated" and not record["rated"])


def _by_chance(identifier: str) -> int:
    return int(hashlib.sha256(identifier.encode()).hexdigest(), 16)


def split(
    records: list[dict],
    *,
    rated: str,
    answers: str,
    test: int,
    system_tokens: int,
    learnt: Callable[[str], bool] = lambda _: True,
) -> Shares:
    """The newest conversations become the test when every one has a date, or else a fixed draw does.
    `learnt` says which answers are of the kind to learn."""
    assert rated in RATINGS and answers in ANSWERS, f"unknown choice {rated!r} or {answers!r}"
    usable = [record for record in records if record["group"] == USABLE]
    chosen = [record for record in usable if _wanted(record, rated)]
    left_out = Counter(rating=len(usable) - len(chosen))
    found = {record["id"]: _items(record, answers, system_tokens, learnt) for record in chosen}
    left_out["not_fitting"] = sum(not items for items in found.values())
    chosen = [record for record in chosen if found[record["id"]]]
    newest = bool(chosen) and all(record["at"] for record in chosen)
    chosen.sort(
        key=(lambda r: (r["at"], r["id"])) if newest else (lambda r: _by_chance(r["id"])), reverse=True
    )
    tests, rest = chosen[:test], chosen[test:]
    asked_in_tests = [found[record["id"]][-1] for record in tests]
    held = Asked({"prompt": item.question, "history": item.history} for item in asked_in_tests)
    people = {record["person"] for record in tests if record["person"]}
    parts: dict[str, list[Item]] = {"learn": [], "aside": []}
    counted = Counter(test=len(tests))
    for record in rest:
        items = found[record["id"]]
        if record["person"] in people:
            left_out["same_person"] += 1
        elif any(held.closest(item.question, item.history) is not None for item in items):
            left_out["close_to_test"] += 1
        elif len(parts["learn"]) + len(parts["aside"]) + len(items) > MAX_EXAMPLES_PER_PROJECT:
            left_out["too_many"] += 1
        else:
            part = "aside" if is_validation("", record["id"]) else "learn"
            parts[part] += items
            counted[part] += 1
    return Shares(
        **parts,
        test=asked_in_tests,
        conversations={name: counted[name] for name in ("learn", "aside", "test")},
        newest=newest,
        people_known=any(record["person"] for record in chosen),
        left_out=dict(left_out),
    )


def refusal(shares: Shares) -> str:
    """Why these choices can't make a use case."""
    if len(shares.test) < LEAST_TEST:
        return f"The test needs at least {LEAST_TEST} conversations. There are {len(shares.test)}."
    if len(shares.learn) < MIN_TRAIN_EXAMPLES:
        return (
            f"Training needs at least {MIN_TRAIN_EXAMPLES} answers to learn. There are {len(shares.learn)}."
        )
    return "" if shares.aside else "No conversation is left to follow the training. Take a smaller test."
