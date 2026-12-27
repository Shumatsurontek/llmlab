"""What code can count in a swarm: whether each model keeps the rule, repeats itself, or moves on. No model
is called the best one: a swarm shows a behaviour, and the benchmark says which version is better."""

from __future__ import annotations

import re
from collections.abc import Callable

from studio.forms import emoji
from studio.projects import Project

SAME = 0.8
OFTEN = 0.8
SOLID = 0.9
CUT = "never ended"
SKIN = re.compile("[\ufe0f\U0001f3fb-\U0001f3ff]")
WORD = re.compile(r"\w+")
NUMBERS = ("no", "one", "two", "three", "four")
TIMES = {1: "once", 2: "twice"}


def units_of(project: Project) -> tuple[str, Callable[[str], set[str]]]:
    """What two messages are compared by."""
    if project.form.name == "emoji":
        return "emoji", lambda text: {SKIN.sub("", item) for item in emoji.split(text)[0]}
    return "words", lambda text: set(WORD.findall(text.casefold()))


def _alike(first: set[str], second: set[str]) -> float:
    return len(first & second) / len(first | second) if first | second else 0.0


def _read(thread: list[dict], seats: int, keeps: Callable[[str], bool], units: Callable[[str], set]) -> None:
    """Adds to each message of a thread what code can say about it."""
    opening: set[str] = set().union(*(units(turn["text"]) for turn in thread[:seats]))
    said: dict[int, list[tuple[str, set[str]]]] = {}
    for turn in thread:
        text, held = turn["text"], units(turn["text"])
        before = said.setdefault(turn["seat"], [])
        turn["round"] = turn["turn"] // seats
        turn["kept"] = turn["finished"] and keeps(text)
        turn["repeats"] = any(text == old or (held and _alike(held, was) >= SAME) for old, was in before)
        turn["left"] = len(held & opening) / len(held) if held else 0.0
        before.append((text, held))


def _by_round(mine: list[dict], rounds: int) -> list[float]:
    found = []
    for number in range(rounds):
        left = [turn["left"] for turn in mine if turn["round"] == number]
        if not left:
            break
        found.append(sum(left) / len(left))
    return found


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _name(label: str) -> str:
    return f"the {label[0].lower()}{label[1:]}" if label.startswith("Original") else label.lower()


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _why(loose: list[dict], broken: str) -> str:
    """What is wrong with the messages that broke the rule: their form, no end, or both."""
    cut = sum(fact["cut"] for fact in loose)
    if cut == 0:
        return broken
    return CUT if cut == sum(fact["messages"] - fact["kept"] for fact in loose) else f"{broken}, or {CUT}"


def headline(facts: list[dict], *, broken: str) -> tuple[str, str]:
    """The first of three rules that applies. Always in the past and about this swarm: one subject doesn't
    prove a habit. `broken` says what a finished message that breaks the rule is."""
    everyone = "Both" if len(facts) == 2 else f"All {NUMBERS[len(facts)]}"
    told = f"{everyone} models were told the same rule."
    loud = [fact for fact in facts if fact["later"] and fact["repeats"] / fact["later"] >= OFTEN]
    loose = [fact for fact in facts if fact["messages"] and fact["kept"] / fact["messages"] < SOLID]
    if loud:
        names = _listed([_name(fact["label"]) for fact in loud])
        counts = _listed(
            [f"{fact['repeats']} of {fact['later']} messages from {_name(fact['label'])}" for fact in loud]
        )
        return (
            f"In this swarm, {names} kept saying the same thing",
            f"After the first round, {counts} repeat an earlier one. {told}",
        )
    if loose:
        broke = {fact["label"]: fact["messages"] - fact["kept"] for fact in facts}
        names = [
            f"{_name(fact['label'])} {'' if place else 'broke the rule '}"
            f"{TIMES.get(broke[fact['label']], str(broke[fact['label']]) + ' times')}"
            for place, fact in enumerate(loose)
        ]
        counts = _listed(
            [
                f"{broke[fact['label']]} of {fact['messages']} messages from {_name(fact['label'])}"
                for fact in loose
            ]
        )
        others = [fact for fact in facts if fact not in loose]
        rest = ""
        if others:
            who = "model" if len(others) == 1 else NUMBERS[len(others)]
            rest = (
                f", against {sum(broke[fact['label']] for fact in others)} of "
                f"{sum(fact['messages'] for fact in others)} from the other {who}"
            )
        return f"In this swarm, {_listed(names)}", f"{_upper(counts)} {_why(loose, broken)}{rest}. {told}"
    return (
        "In this swarm, no model stood out",
        f"None repeated itself in most of its messages, or broke the rule more than once in ten. {told}",
    )


def study(project: Project, seats: list[str], messages: list[dict], *, rounds: int) -> dict:
    """`messages` come in order: {thread, turn, seat, text, finished}. A last thread may be unfinished."""
    keeps, (unit, units) = project.has_the_form, units_of(project)
    threads: dict[int, list[dict]] = {}
    for message in messages:
        threads.setdefault(message["thread"], []).append(dict(message))
    for thread in threads.values():
        _read(thread, len(seats), keeps, units)
    everything = [turn for thread in threads.values() for turn in thread]
    facts = []
    for seat, label in enumerate(seats):
        mine = [turn for turn in everything if turn["seat"] == seat]
        later = [turn for turn in mine if turn["round"] > 0]
        facts.append(
            {
                "label": label,
                "messages": len(mine),
                "kept": sum(turn["kept"] for turn in mine),
                "cut": sum(not turn["finished"] for turn in mine),
                "later": len(later),
                "repeats": sum(turn["repeats"] for turn in later),
                "left": _by_round(mine, rounds),
            }
        )
    broken = "are not only emoji" if project.form.name == "emoji" else "don't have the form of an answer"
    title, line = headline(facts, broken=broken) if everything else ("", "")
    return {"threads": list(threads.values()), "facts": facts, "unit": unit, "title": title, "line": line}
