"""Chooses what is learned and what is the test. A conversation is on one side only, and so is a person."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from studio_gpu.train import WHOLE_TOKENS

from studio.asked import PERSON, TOOL, before, taught
from studio.checks import Asked, normalise
from studio.examples import is_validation
from studio.limits import (
    LEAST_TEST,
    MAX_EXAMPLES_PER_PROJECT,
    MIN_TRAIN_EXAMPLES,
    TOKENS_KEPT_FREE,
)
from studio.traces import lengths

TEST = "test"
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
    """What one conversation teaches, or one message of the test, with everything said before it. `learned`
    says which of the earlier messages are answers to learn too."""

    conversation: str
    history: tuple[dict, ...]
    question: str
    answer: str
    speaker: str
    tokens: int
    learned: tuple[int, ...] = ()
    about: str = ""


@dataclass(frozen=True, kw_only=True)
class Shares:
    learn: list[Item]
    aside: list[Item]
    test: list[Item]
    conversations: dict[str, int]
    newest: bool
    published: bool
    people_known: bool
    left_out: dict[str, int] = field(default_factory=dict)
    cut: int = 0


def answers_in(messages: list[dict]) -> list[int]:
    """Where the model answers a person, or goes on after the result of a tool."""
    return [
        place
        for place in range(1, len(messages))
        if messages[place]["role"] == "assistant" and messages[place - 1]["role"] in (PERSON, TOOL)
    ]


def tokens_to(record: dict, place: int, system_tokens: int) -> int:
    """The instructions of the trace are replaced by the use case's own, so they don't count."""
    said = [
        (message["role"], message["tokens"])
        for message in record["messages"][: place + 1]
        if message["role"] != "system"
    ]
    return lengths.of_messages([("system", system_tokens), *said]) + TOKENS_KEPT_FREE


def fits(record: dict, place: int, system_tokens: int) -> bool:
    return tokens_to(record, place, system_tokens) < WHOLE_TOKENS


def that_fit(said: list[list[dict]], system_tokens: int) -> list[bool]:
    """The same test for messages that were never counted, each list ending with the answer to learn. A text
    has at most one token for each byte, so a short one needs no count."""
    counted = [
        {"messages": [{**m, "tokens": len(m["text"].encode())} for m in messages]} for messages in said
    ]
    places = [len(messages) - 1 for messages in said]
    found = [fits(record, place, system_tokens) for record, place in zip(counted, places, strict=True)]
    unsure = [
        message
        for record, sure in zip(counted, found, strict=True)
        if not sure
        for message in record["messages"]
    ]
    if unsure:
        for message, tokens in zip(
            unsure, lengths.most([message["text"] for message in unsure]), strict=True
        ):
            message["tokens"] = tokens
    return [
        sure or fits(record, place, system_tokens)
        for record, place, sure in zip(counted, places, found, strict=True)
    ]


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
    """The newest of two identical conversations stays, and the one of the test before any other."""
    seen: set[str] = set()
    for record in sorted(records, key=lambda r: (r.get("part") == TEST, r["at"]), reverse=True):
        record["group"] = group_of(record, seen, system_tokens)


def _item(record: dict, place: int, system_tokens: int) -> Item:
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
        speaker=record["messages"][place - 1]["role"],
        tokens=tokens_to(record, place, system_tokens),
        about=record.get("about", ""),
    )


def _places(record: dict, answers: str, learnt: Callable[[str], bool]) -> list[int]:
    places = [place for place in answers_in(record["messages"]) if learnt(record["messages"][place]["text"])]
    return places[-1:] if answers == "last" else places


def as_one(items: list[Item]) -> Item:
    """The answers of one conversation, from the first to the last, as one example that teaches them all. It
    is read once, when one example for each answer would read its start again every time."""
    assert len({item.conversation for item in items}) == 1, "one example holds one conversation"
    last = items[-1]
    learned = tuple(len(item.history) + 1 for item in items[:-1])
    assert all(
        last.history[place]["content"] == item.answer for place, item in zip(learned, items, strict=False)
    )
    return replace(last, learned=learned)


def _wanted(record: dict, rated: str) -> bool:
    if rated == "all":
        return True
    return record["rated"] == "good" or (rated == "good_or_unrated" and not record["rated"])


def _by_chance(identifier: str) -> int:
    return int(hashlib.sha256(identifier.encode()).hexdigest(), 16)


def _one_of(items: list[Item], identifier: str) -> Item:
    """One answer of a test conversation, drawn once. The last ones would all be the same kind of ending."""
    return items[_by_chance(f"answer {identifier}") % len(items)]


def split(
    records: list[dict],
    *,
    rated: str,
    answers: str,
    test: int,
    system_tokens: int,
    learnt: Callable[[str], bool] = lambda _: True,
    kept_out: tuple[str, ...] = (),
) -> Shares:
    """The test comes from what the authors kept for one. Without that, the newest conversations become the
    test when every one has a date, or else a fixed draw does.
    `learnt` says which answers are of the kind to learn. `kept_out` holds the messages of other tests."""
    assert rated in RATINGS and answers in ANSWERS, f"unknown choice {rated!r} or {answers!r}"
    usable = [record for record in records if record["group"] == USABLE]
    chosen = [record for record in usable if _wanted(record, rated)]
    left_out = Counter(rating=len(usable) - len(chosen))
    places = {record["id"]: _places(record, answers, learnt) for record in chosen}
    found = {
        record["id"]: [
            _item(record, place, system_tokens)
            for place in places[record["id"]]
            if fits(record, place, system_tokens)
        ]
        for record in chosen
    }
    left_out["not_fitting"] = sum(not items for items in found.values())
    chosen = [record for record in chosen if found[record["id"]]]
    newest = bool(chosen) and all(record["at"] for record in chosen)
    chosen.sort(
        key=(lambda r: (r["at"], r["id"])) if newest else (lambda r: _by_chance(r["id"])), reverse=True
    )
    published = [record for record in chosen if record.get("part") == TEST]
    tests = (published or chosen)[:test]
    taken = {record["id"] for record in (*published, *tests)}
    cut = 0
    rest = [record for record in chosen if record["id"] not in taken]
    asked_in_tests = [_one_of(found[record["id"]], record["id"]) for record in tests]
    asked = [{"prompt": item.question, **before(vars(item))} for item in asked_in_tests]
    held = Asked([*asked, *({"prompt": prompt} for prompt in kept_out)])
    people = {record["person"] for record in tests if record["person"]}
    parts: dict[str, list[Item]] = {"learn": [], "aside": []}
    counted = Counter(test=len(tests))
    for record in rest:
        items = found[record["id"]]
        if record["person"] in people:
            left_out["same_person"] += 1
        elif any(held.closest(item.question, item.history) is not None for item in items):
            left_out["close_to_test"] += 1
        elif len(parts["learn"]) + len(parts["aside"]) == MAX_EXAMPLES_PER_PROJECT:
            left_out["too_many"] += 1
        else:
            part = "aside" if is_validation("", record["id"]) else "learn"
            parts[part].append(as_one(items))
            cut += len(items) < len(places[record["id"]])
            counted[part] += 1
    return Shares(
        **parts,
        test=asked_in_tests,
        conversations={name: counted[name] for name in ("learn", "aside", "test")},
        newest=newest and not published,
        published=bool(published),
        people_known=any(record["person"] for record in chosen),
        left_out=dict(left_out),
        cut=cut,
    )


def evened(shares: Shares) -> Shares:
    """At most as many answers of each label to learn as the second most common one has. What is kept aside
    and the test stay as they are: a score on another balance would say nothing about real messages."""
    labels = [Counter(map(normalise, taught(vars(item)))) for item in shares.learn]
    held = sum(labels, Counter()).most_common(2)
    if len(held) < 2:
        return shares
    most, seen, kept = held[1][1], Counter(), []
    for item, own in zip(shares.learn, labels, strict=True):
        if all(seen[label] + count <= most for label, count in own.items()):
            seen += own
            kept.append(item)
    learned = len({item.conversation for item in kept})
    return replace(
        shares,
        learn=kept,
        conversations={**shares.conversations, "learn": learned},
        left_out={**shares.left_out, "evened": shares.conversations["learn"] - learned},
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
