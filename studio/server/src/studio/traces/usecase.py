"""Makes a use case from the conversations of an import: its folder of data, and its examples to approve."""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from studio_gpu.train import WHOLE_TOKENS

from studio import catalogue, examples
from studio.asked import before, marked, taught
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.forms import number, tool_call, tool_calls
from studio.judging import rules as judging
from studio.limits import (
    LEAST_THOUGHT_TOKENS,
    LONG_TOKENS,
    SHORT_TOKENS,
    THOUGHT_TOKENS,
    WRITTEN_ANSWER_TOKENS,
)
from studio.llama import CONTEXT_TOKENS, PARALLEL
from studio.projects import EXACT, PROJECT_ID, RULED, load_project
from studio.traces import drops, lengths, share

CALLS, LABELS, MANY_LABELS, NUMBERS, TEXT = "calls", "labels", "many_labels", "numbers", "text"
FORMS = {
    CALLS: "One tool call",
    LABELS: "One label from a list",
    MANY_LABELS: "Too many labels",
    NUMBERS: "A number at the end",
    TEXT: "Free text",
}
SEVERAL = "One or more tool calls"
MOST_TOOLS = 40
SEVERAL_CALLS = "Some answers call several tools, and the messages don't say which tools exist."
KINDS_NAMED = 6
MOST_LABELS = 50
LEAST_KEPT = 0.5
EACH_SCORED_LABEL_AT_LEAST = 5
OTHER_LABELS = "Other labels"
STEPS = ((2, "1 or 2 steps"), (4, "3 or 4 steps"), (math.inf, "5 steps or more"))
MOST_LISTED_VALUES = 12
MOST_LABEL_CHARS = 80
MOST_VALUE_CHARS = 40
EACH_LABEL_AT_LEAST = 5
SHOWN_EXAMPLES = 6
SHOWN_CHARS = 200
SHOWN_TEXT_CHARS = 1500
LENGTHS = ((15, "Short answers"), (60, "Medium answers"), (math.inf, "Long answers"))
MOST_ID_CHARS = 40
MOST_NAME_CHARS = 60
MOST_PROMPT_CHARS = 4000
ANSWER_MARGIN = 1.3
MOST_ANSWER_TOKENS = 512
SHORT_PROMPT_TOKENS = 110
TOOL_NAME = re.compile(r"^[A-Za-z][\w.:-]{0,79}$")
NUMBER_OF_CALLS = ((1, "1 call"), (2, "2 calls"), (math.inf, "3 calls or more"))
TEST_ID, TEST_FILE = "traces", "tests/traces.jsonl"
CALL_LINE = 'Answer with one tool call in JSON, and write nothing else: {"tool": name, "arguments": {}}'
CALLS_LINE = (
    "Answer with the calls to make, as a JSON list, and write nothing else: "
    '[{"tool": name, "arguments": {}}]. The tools are in the message.'
)
LABEL_LINE = "Answer with one of these labels, and write nothing else:"
SHORT_LABEL_LINE = "Answer with the right label, and write nothing else."
NUMBER_LINE = "Answer with the number, and write nothing else."
TEXT_LINE = "Answer the message, and write nothing else."
SUM_LINE = "Work step by step. End with a last line: {} and the number."
BASELINE_LABELS = {
    "original": "Original, no prompt",
    "prompt": "Plain prompt",
    "grammar": "Forced format",
    "examples": "Examples, forced format",
    "thinking": "Examples, forced format, thinking",
}


@dataclass(frozen=True, kw_only=True)
class Shape:
    """The form of the answers, read from the answers themselves."""

    kind: str
    tools: dict[str, dict[str, str]]
    values: dict[str, dict[str, tuple[str, ...]]]
    labels: tuple[str, ...]
    problem: str
    named: tuple[str, ...] = ()
    marker: str = ""
    tools_in_message: bool = False
    means: dict[str, str] = field(default_factory=dict)


def _call(answer: str) -> dict | None:
    try:
        found = json.loads(answer)
    except (ValueError, RecursionError):
        return None
    right = isinstance(found, dict) and set(found) == {"tool", "arguments"}
    return (
        found if right and isinstance(found["tool"], str) and isinstance(found["arguments"], dict) else None
    )


def calls_in(answer: str) -> list[dict]:
    """The calls of an answer that makes one, or several in a list. Empty when it is anything else."""
    call = _call(answer)
    if call is not None:
        return [call]
    return tool_calls.read(answer)[0] or []


def is_call(answer: str) -> bool:
    return bool(calls_in(answer))


def _tidy(answer: str) -> str:
    """An argument that is null says the same as one left out."""
    call = _call(answer)
    if call is None:
        return answer
    kept = {name: value for name, value in call["arguments"].items() if value is not None}
    return json.dumps({"tool": call["tool"], "arguments": kept}, ensure_ascii=False)


def in_form(shape: Shape, answer: str) -> str:
    """The answer as this use case writes it. Tools that come with the message are always called in a list."""
    if not shape.tools_in_message:
        return _tidy(answer)
    return json.dumps(calls_in(answer), ensure_ascii=False)


def _tools(calls: list[dict]) -> tuple[dict[str, dict[str, str]], str]:
    seen: dict[str, dict[str, list]] = {}
    used = Counter(call["tool"] for call in calls)
    for call in calls:
        arguments = seen.setdefault(call["tool"], {})
        for name, value in call["arguments"].items():
            arguments.setdefault(name, []).append(value)
    if len(seen) > MOST_TOOLS:
        return {}, f"These answers use {len(seen)} tools. The studio takes {MOST_TOOLS} at most."
    tools = {}
    for tool, arguments in sorted(seen.items()):
        if not TOOL_NAME.match(tool):
            return {}, "The name of a tool has signs that the studio doesn't take"
        tools[tool] = {}
        for name, values in arguments.items():
            kind = tool_call.kind_of(values)
            if kind is None:
                return {}, f"In the tool {tool}, {name} is sometimes a text and sometimes something else"
            tools[tool][name] = kind if len(values) == used[tool] else kind + tool_call.CAN_BE_LEFT_OUT
    return tools, ""


def usual_values(calls: list[dict]) -> dict[str, dict[str, tuple[str, ...]]]:
    """The values of an argument that takes few of them, so that the prompt can say which ones exist."""
    seen: dict[str, dict[str, Counter]] = {}
    for call in calls:
        for name, value in call["arguments"].items():
            if isinstance(value, str):
                seen.setdefault(call["tool"], {}).setdefault(name, Counter())[value] += 1
    return {
        tool: {
            name: tuple(value for value, _ in used.most_common())
            for name, used in arguments.items()
            if len(used) <= MOST_LISTED_VALUES
            and used.total() >= EACH_LABEL_AT_LEAST * len(used)
            and all(len(value) <= MOST_VALUE_CHARS for value in used)
        }
        for tool, arguments in seen.items()
    }


def with_usual_values(shape: Shape, answers: list[str]) -> Shape:
    if shape.kind != CALLS or shape.tools_in_message or shape.problem:
        return shape
    return replace(shape, values=usual_values([_call(_tidy(answer)) for answer in answers]))


def _message_brings_tools(asked: list[tuple[list[dict], str]]) -> bool:
    """True when each message names every tool to call, so that no list of tools has to be learned."""
    return all(call["tool"] and call["tool"] in message for calls, message in asked for call in calls)


def shape_of(answers: list[str], messages: list[str] | None = None) -> Shape:
    """`messages` holds what was said before each answer, where the tools to call may be written."""
    assert messages is None or len(messages) == len(answers), "each answer has its message"
    calls = [calls_in(_tidy(answer)) for answer in answers]
    calling = sum(map(bool, calls))
    if answers and calling == len(answers):
        several = sum(len(made) > 1 for made in calls)
        tools, problem = _tools([made[0] for made in calls]) if not several else ({}, SEVERAL_CALLS)
        if problem and messages and _message_brings_tools(list(zip(calls, messages, strict=True))):
            return Shape(kind=CALLS, tools={}, values={}, labels=(), problem="", tools_in_message=True)
        return Shape(kind=CALLS, tools=tools, values={}, labels=(), problem=problem)
    if calling:
        problem = (
            f"{calling} of these {len(answers)} answers are tool calls and the others are text. "
            "Choose which kind to learn."
        )
        return Shape(kind=TEXT, tools={}, values={}, labels=(), problem=problem)
    short = all(len(answer) <= MOST_LABEL_CHARS for answer in answers)
    used = Counter(normalise(answer) for answer in answers) if short else Counter()
    repeated = len(answers) >= EACH_LABEL_AT_LEAST * len(used)
    if 2 <= len(used) <= MOST_LABELS and short and repeated:
        labels = {}
        for answer in answers:
            labels.setdefault(normalise(answer), answer.strip())
        every = tuple(sorted(labels.values()))
        return Shape(kind=LABELS, tools={}, values={}, labels=every, problem="", named=every)
    marker = number.marker_of(answers)
    if marker is not None:
        return Shape(kind=NUMBERS, tools={}, values={}, labels=(), problem="", marker=marker)
    if short and repeated and len(used) > MOST_LABELS:
        problem = (
            f"These answers have {len(used)} different values. The studio takes up to {MOST_LABELS} labels."
        )
        return Shape(kind=MANY_LABELS, tools={}, values={}, labels=(), problem=problem)
    return Shape(kind=TEXT, tools={}, values={}, labels=(), problem="")


def one_answer(answers: list[str]) -> str:
    """Why nothing can be learned when each answer says the same thing. Empty when they differ."""
    if len(answers) < 2 or any(normalise(answer) != normalise(answers[0]) for answer in answers[1:]):
        return ""
    said = " ".join(answers[0].split())
    said = said if len(said) <= MOST_LABEL_CHARS else f"{said[:MOST_LABEL_CHARS].rsplit(' ', 1)[0]}…"
    return f'Every answer is "{said}". There is nothing to learn.'


def most_common_labels(held: dict[str, int]) -> list[str]:
    """The labels that the studio keeps when there are too many. None when they would leave out most rows."""
    ordered = sorted(held, key=lambda name: (-held[name], name))[:MOST_LABELS]
    return ordered if sum(held[name] for name in ordered) >= LEAST_KEPT * sum(held.values()) else []


def answer_room(shape: Shape, longest: int) -> int:
    """The tokens that an answer may take before it is stopped, and then counts as wrong. The steps before a
    final number aren't judged and prompts write more of them than the examples do, so they get all the room.
    A label, a call or a number alone that runs on isn't one, and stops early."""
    if shape.kind == NUMBERS and shape.marker:
        return WRITTEN_ANSWER_TOKENS
    most = WRITTEN_ANSWER_TOKENS if shape.kind == TEXT else MOST_ANSWER_TOKENS
    return min(most, math.ceil(longest * ANSWER_MARGIN) + 8)


def thought_room(
    prompt: str, shown: list[tuple[str, str]], *, message: int, answer: int
) -> tuple[int, list[tuple[str, str]]]:
    """The tokens that a thought may take, and the solved examples that leave it enough. The prompt, the
    longest `message`, the thought and the `answer` share what llama.cpp holds for one answer. No room at all
    when a thought would have too little: cut short, it makes the best prompt look weaker than it is. The
    examples then only leave its place to the answer."""
    free = CONTEXT_TOKENS // PARALLEL - message - answer
    left, kept = _leaving(LEAST_THOUGHT_TOKENS, free, prompt, shown)
    if left >= LEAST_THOUGHT_TOKENS:
        return min(THOUGHT_TOKENS, left), kept
    return 0, _leaving(0, free, prompt, shown)[1]


def left_free(prompt: str, shown: list[tuple[str, str]], *, message: int) -> int:
    """What llama.cpp still holds for a thought and an answer, after the longest `message` of a use case that
    keeps all its solved examples."""
    return _leaving(-CONTEXT_TOKENS, CONTEXT_TOKENS // PARALLEL - message, prompt, shown)[0]


def _leaving(
    least: int, free: int, prompt: str, shown: list[tuple[str, str]]
) -> tuple[int, list[tuple[str, str]]]:
    """What stays free, and the examples once the longest ones went to leave `least` tokens. One stays."""
    kept = list(shown)
    while True:
        said = [("system", prompt)]
        for question, reply in kept:
            said += [("user", question), ("assistant", reply)]
        counts = lengths.most([text for _, text in said])
        taken = lengths.of_messages([(role, count) for (role, _), count in zip(said, counts, strict=True)])
        if free - taken >= least or len(kept) <= 1:
            return free - taken, kept
        kept.remove(max(kept, key=lambda pair: len(pair[0]) + len(pair[1])))


def suggested_goal(shape: Shape) -> str:
    """A first sentence for the goal. The person changes it before anything is created."""
    kinds = list(shape.tools) or list(shape.labels)
    named = ", ".join(kinds[:KINDS_NAMED]) + (
        f" and {len(kinds) - KINDS_NAMED} more" if len(kinds) > KINDS_NAMED else ""
    )
    if shape.tools_in_message:
        return "Choose the right tools among those in the message, and fill in their values."
    if shape.kind == CALLS:
        tools = "tool" if len(kinds) == 1 else "tools"
        return f"Choose the right tool and fill in its values, among {len(kinds)} {tools}: {named}."
    if shape.kind == NUMBERS:
        return "Solve each problem and give the right number."
    if shape.kind == TEXT:
        return "Answer each message the way the examples do."
    return f"Answer each message with one of {len(kinds)} labels: {named}." if kinds else ""


def _signature(tool: str, arguments: dict[str, str]) -> str:
    return f"{tool}({', '.join(arguments)})"


def short_prompt(shape: Shape) -> str:
    """What the trained model gets each time. A long list of tools is left out: the examples teach it."""
    if shape.kind == TEXT:
        return TEXT_LINE
    if shape.tools_in_message:
        return CALLS_LINE
    if shape.kind == NUMBERS:
        return SUM_LINE.format(shape.marker) if shape.marker else NUMBER_LINE
    listed, short = (
        (f"{LABEL_LINE} {', '.join(shape.labels)}", SHORT_LABEL_LINE)
        if shape.kind == LABELS
        else (f"{CALL_LINE}\n{', '.join(_signature(*tool) for tool in shape.tools.items())}", CALL_LINE)
    )
    return listed if lengths.count([listed], catalogue.DEFAULT_MODEL)[0] <= SHORT_PROMPT_TOKENS else short


def _one_of(values: tuple[str, ...]) -> str:
    return f", one of: {', '.join(values)}" if values else ""


def _told(shape: Shape, name: str) -> str:
    means = shape.means.get(name)
    return f"{name} ({means})" if means else name


def long_prompt(shape: Shape, goal: str) -> str:
    """What the original gets: everything that can be said without an example."""
    if shape.kind in (NUMBERS, TEXT) or shape.tools_in_message:
        return f"{goal}\n{short_prompt(shape)}"
    if shape.kind == LABELS:
        return f"{goal}\n{LABEL_LINE}\n" + "\n".join(f"- {_told(shape, label)}" for label in shape.labels)
    lines = []
    for tool, arguments in shape.tools.items():
        said = [
            f"{name} ({kind.removesuffix('?')}{', can be left out' if kind.endswith('?') else ''}"
            f"{_one_of(shape.values.get(tool, {}).get(name, ()))})"
            for name, kind in arguments.items()
        ]
        lines.append(f"- {_told(shape, tool)}: {', '.join(said) or 'no arguments'}")
    return f"{goal}\n{CALL_LINE}\nThe tools:\n" + "\n".join(lines)


def _grammar(shape: Shape) -> str:
    if shape.tools_in_message:
        return tool_calls.GRAMMAR
    if shape.kind == CALLS:
        return tool_call.grammar(shape.tools)
    if shape.kind == TEXT:
        return ""
    if shape.kind == NUMBERS:
        return number.grammar(shape.marker)
    return "root ::= " + " | ".join(json.dumps(label, ensure_ascii=False) for label in shape.labels) + "\n"


def kind_of_answer(shape: Shape, answer: str) -> str:
    """What the scores are detailed by. A long list of labels would leave one or two questions to each."""
    if shape.tools_in_message:
        return next(name for most, name in NUMBER_OF_CALLS if len(calls_in(answer)) <= most)
    if shape.kind == CALLS:
        return _call(answer)["tool"]
    if shape.kind == TEXT:
        return next(name for most, name in LENGTHS if len(answer.split()) <= most)
    if shape.kind == NUMBERS:
        steps = sum(bool(line.strip()) for line in answer.splitlines()) - 1
        return next(name for most, name in STEPS if steps <= most) if steps > 0 else "Numbers"
    return next((label for label in shape.named if normalise(label) == normalise(answer)), OTHER_LABELS)


def type_of(shape: Shape, answer: str, about: str) -> str:
    """The subject of a written reply says more than its length. Other answers have types of their own."""
    return about if about and shape.kind == TEXT else kind_of_answer(shape, answer)


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list | tuple):
        return f"[{', '.join(_toml(item) for item in value)}]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml(name)} = {_toml(held)}" for name, held in value.items()) + " }"
    return repr(value)


def _document(tables: dict[str, dict]) -> str:
    """The file `project.toml`. The table without a name comes first."""
    parts = []
    for title, table in tables.items():
        lines = [f"{_toml(name)} = {_toml(value)}" for name, value in table.items()]
        parts.append("\n".join([f"[{title}]", *lines] if title else lines))
    return "\n\n".join(parts) + "\n"


def shares_of(topics: list[str]) -> list[dict]:
    """Whole percents that add up to 100, for a list that only describes the examples."""
    used = Counter(topics)
    floor = {name: 100 * count // len(topics) for name, count in used.items()}
    for name, _ in used.most_common(100 - sum(floor.values())):
        floor[name] += 1
    floor[used.most_common(1)[0][0]] += 100 - sum(floor.values())
    return [{"name": name, "label": name, "share": percent, "exact": True} for name, percent in floor.items()]


def _identifier(name: str, paths: Paths) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold()
    base = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[: MOST_ID_CHARS - 4]
    if not PROJECT_ID.match(base):
        raise StudioError("Give the use case a name that starts with a letter")
    if (paths.holding(base) / base).exists():
        raise Refused(f"There is already a use case named {name}")
    return base


def name_import(connection: sqlite3.Connection, paths: Paths, drop_id: str, name: str) -> str:
    """Keeps the name chosen at the drop. A refused one is not saved, so the last good one stays."""
    name = " ".join(name.split())
    held = drops.known(connection, drop_id)
    if held["project"]:
        raise Refused("These conversations already made a use case")
    if name:
        _identifier(name, paths)
    with transaction(connection):
        connection.execute("UPDATE traces SET name = ? WHERE id = ?", (name, drop_id))
    return name


@contextmanager
def new_folder(paths: Paths, name: str) -> Iterator[tuple[Path, str]]:
    """The folder of a new use case. It takes its place only once it is whole and loads."""
    project_id = _identifier(name, paths)
    staging = paths.own_projects / ".new"
    shutil.rmtree(staging, ignore_errors=True)
    folder = staging / project_id
    (folder / "tests").mkdir(parents=True, mode=0o700)
    yield folder, project_id
    load_project(staging, project_id)
    folder.rename(paths.own_projects / project_id)


def shown_from(shape: Shape, items: list[share.Item]) -> list[tuple[str, str]]:
    """A few solved examples for the original model, never from the test. Every kind has one: a prompt that
    never shows some answers would lose on them, and training would look better than it is."""
    most = SHOWN_TEXT_CHARS if shape.kind == TEXT else SHOWN_CHARS
    alone = [item for item in items if not item.history and len(item.question) + len(item.answer) <= most]
    longest = sorted(alone, key=lambda item: len(item.question) + len(item.answer), reverse=True)
    return every_kind(shape, [], [(item.question, item.answer) for item in longest])


def every_kind(shape: Shape, agreed: list[tuple[str, str]], more: list[tuple[str, str]]) -> list:
    """The examples already agreed, then one for each kind they miss, then others up to the usual number."""
    seen = {_shown_as(shape, answer) for _, answer in agreed}
    first, others = [], []
    for question, answer in more:
        kind = _shown_as(shape, answer)
        (others if kind in seen else first).append((question, answer))
        seen.add(kind)
    known = [*agreed, *first]
    return [*known, *others[: max(0, SHOWN_EXAMPLES - len(known))]]


def _shown_as(shape: Shape, answer: str) -> str:
    return normalise(answer) if shape.kind == LABELS else kind_of_answer(shape, answer)


def _of_kind(kind: str | None) -> Callable[[str], bool]:
    """Which answers to learn, when the conversations mix tool calls and text."""
    return lambda answer: kind is None or is_call(answer) == (kind == CALLS)


def _often_enough(shape: Shape, test: list[share.Item]) -> tuple[str, ...]:
    """The labels with enough messages in the test to have a score of their own. The others share one."""
    asked = Counter(normalise(item.answer) for item in test)
    return tuple(label for label in shape.labels if asked[normalise(label)] >= EACH_SCORED_LABEL_AT_LEAST)


def _asked(item: share.Item) -> list[str]:
    """What was said before each answer to learn."""
    turns = [turn["content"] for turn in item.history]
    return ["\n".join(turns[:place]) for place in item.learned] + ["\n".join([*turns, item.question])]


def _with_common_labels(
    split: Callable[[Callable[[str], bool]], share.Shares], wanted: Callable[[str], bool], first: share.Shares
) -> share.Shares:
    """The same split with the most common labels only, in what is learned and in the test."""
    held = Counter(map(normalise, _answers((*first.learn, *first.aside, *first.test))))
    kept = set(most_common_labels(held))
    if not kept:
        return first
    shares = split(lambda answer: wanted(answer) and normalise(answer) in kept)
    others = shares.left_out["not_fitting"] - first.left_out["not_fitting"]
    left_out = {**shares.left_out, "not_fitting": first.left_out["not_fitting"], "other_labels": others}
    return replace(shares, left_out=left_out)


def prepared(
    paths: Paths,
    drop_id: str,
    *,
    rated: str,
    answers: str,
    test: int,
    kind: str | None,
    system: str,
    even: bool = False,
) -> tuple[share.Shares, Shape]:
    def split(learnt: Callable[[str], bool]) -> share.Shares:
        return drops.shares(
            paths, drop_id, rated=rated, answers=answers, test=test, system=system, learnt=learnt
        )

    def read(shares: share.Shares) -> Shape:
        everything = (*shares.learn, *shares.aside, *shares.test)
        return shape_of(_answers(everything), [said for item in everything for said in _asked(item)])

    shares = split(_of_kind(kind))
    shape = read(shares)
    if shape.kind == MANY_LABELS:
        shares = _with_common_labels(split, _of_kind(kind), shares)
        shape = read(shares)
    if shape.kind == LABELS and even:
        shares = share.evened(shares)
    if shape.kind == LABELS:
        return shares, replace(shape, named=_often_enough(shape, shares.test))
    return shares, with_usual_values(shape, _answers((*shares.learn, *shares.aside)))


def _refused(shares: share.Shares, shape: Shape) -> str:
    every = [item.answer for item in (*shares.learn, *shares.aside, *shares.test)]
    return one_answer(every) or share.refusal(shares) or shape.problem


def _by_label(shares: share.Shares) -> list[dict]:
    """How many examples of each label the model learns from, the most common first."""
    names, held = {}, Counter()
    for answer in _answers(shares.learn):
        label = normalise(answer)
        names.setdefault(label, answer.strip())
        held[label] += 1
    return [{"name": names[label], "count": count} for label, count in held.most_common()]


def plan(
    paths: Paths,
    drop_id: str,
    *,
    rated: str,
    answers: str,
    test: int,
    kind: str | None,
    system: str,
    even: bool = False,
) -> dict:
    """What these choices would make, before anything is written."""
    asked = {"rated": rated, "answers": answers, "test": test, "kind": kind, "even": even}
    shares, shape = prepared(paths, drop_id, **asked, system=system)
    suggested = "" if shape.problem or not shares.test else short_prompt(shape)
    if suggested and not system:
        shares, shape = prepared(paths, drop_id, **asked, system=suggested)
    parts = {"learn": shares.learn, "aside": shares.aside, "test": shares.test}
    calls = sum(is_call(answer) for part in parts.values() for answer in _answers(part))
    return {
        "answers": {part: len(_answers(items)) for part, items in parts.items()},
        "cut": shares.cut,
        "conversations": shares.conversations,
        "left_out": {name: count for name, count in shares.left_out.items() if count},
        "learns": _by_label(shares) if shape.kind == LABELS else [],
        "newest": shares.newest,
        "published": shares.published,
        "people_known": shares.people_known,
        "form": shape.kind,
        "form_name": SEVERAL if shape.tools_in_message else FORMS[shape.kind],
        "mixed": bool(calls) and shape.kind == TEXT,
        "kinds": list(shape.tools) or list(shape.labels),
        "marker": shape.marker,
        "labels_without_a_score": len(shape.labels) - len(shape.named) if shape.kind == LABELS else 0,
        "training_prompt": system or suggested,
        "goal": "" if shape.problem else suggested_goal(shape),
        "refusal": _refused(shares, shape),
    }


def create(
    connection: sqlite3.Connection,
    paths: Paths,
    drop_id: str,
    *,
    name: str,
    goal: str,
    training_prompt: str,
    rated: str,
    answers: str,
    test: int,
    kind: str | None,
    even: bool = False,
) -> dict:
    """Writes the folder of the use case, then its examples. They wait for approval like any other."""
    name, goal, system = name.strip(), goal.strip(), training_prompt.strip()
    if not name or not goal or not system:
        raise StudioError("A use case needs a name, a goal and a prompt")
    if len(name) > MOST_NAME_CHARS or max(len(goal), len(system)) > MOST_PROMPT_CHARS:
        raise Refused(f"A name has at most {MOST_NAME_CHARS} characters, and a prompt {MOST_PROMPT_CHARS}")
    held = drops.known(connection, drop_id)
    if held["project"]:
        raise Refused("These conversations already made a use case")
    shares, shape = prepared(
        paths, drop_id, rated=rated, answers=answers, test=test, kind=kind, system=system, even=even
    )
    refused = _refused(shares, shape)
    if refused:
        raise Refused(refused)
    learned = [_tidied(shape, item) for item in (*shares.learn, *shares.aside)]
    with new_folder(paths, name) as (folder, project_id):
        _write(folder, shape, shares, learned, name=name, goal=goal, system=system, origin=held["origin"])
    target = paths.own_projects / project_id
    try:
        project = load_project(paths.own_projects, project_id)
        rows = [
            {
                "question": item.question,
                "answer": item.answer,
                **before(vars(item)),
                **marked(vars(item)),
                "conversation": item.conversation,
                "language": "",
                "topic": type_of(shape, item.answer, item.about),
            }
            for item in learned
        ]
        source = examples.DATASET if held["origin"] else examples.TRACES
        batch = f"{source}-{drop_id}"
        with transaction(connection):
            connection.execute(
                "INSERT INTO batches VALUES (?, ?, NULL, NULL, ?, '', '', 0, ?, 0, ?)",
                (batch, project_id, source, len(rows), now()),
            )
            examples.add(connection, project_id, batch_id=batch, source=source, rows=rows)
            checked = examples.recheck(connection, project, writer="claude")
            connection.execute("UPDATE traces SET project = ? WHERE id = ?", (project_id, drop_id))
    except BaseException:
        shutil.rmtree(target)
        raise
    return {"project": project_id, "added": len(rows), "test": len(shares.test), **checked}


def _score(shape: Shape, source: str) -> tuple[dict[str, str], str]:
    """The scores of this form with their names, and the rule in words."""
    if shape.kind == TEXT:
        return {"success": "Good answers"}, ""
    code = "Code compares them: no model judges."
    if shape.kind == CALLS:
        return {
            "success": "Right call",
            "valid": "Valid call",
            "right_content": "Right content",
            "right_tool": "Right tool",
            "right_values": "Right values",
        }, (
            f"An answer scores when it makes the same calls as in {source}, with every value right, in any "
            f"order. {code} Right content counts the right tools and values in any form, when the answer is "
            "finished."
            if shape.tools_in_message
            else f"An answer scores when it is valid JSON with the right tool and every value right, as in "
            f"{source}. {code} Right content counts the right tool and values in any form, when the answer "
            "is finished."
        )
    if shape.kind == NUMBERS:
        agreed = f"after {shape.marker} on its last line" if shape.marker else "and nothing else"
        return {"success": "Right as agreed", "right_form": "Agreed form", "right_content": "Right number"}, (
            f"An answer scores when it gives the number of {source}, {agreed}. {code} Right number counts "
            "the last number of the answer, however it is written."
        )
    return {
        "success": "Right label",
        "right_form": "A label of the list",
        "right_content": "Right content",
    }, (
        f"An answer scores when it is the label of {source}. {code} Right content counts the right label "
        "inside a longer answer too."
    )


def _form(shape: Shape) -> dict:
    if shape.tools_in_message:
        return {"name": "tool_calls"}
    if shape.kind == CALLS:
        return {"name": "tool_call", "tools": shape.tools, "same_call_is_a_copy": False}
    if shape.kind == NUMBERS:
        return {"name": "number", "marker": shape.marker}
    return {"name": "text"} if shape.kind == TEXT else {"name": "text", "one_of": list(shape.labels)}


SAME_DATASET = "The test comes from the same dataset as the examples: real messages may score lower."


def _note(shares: share.Shares, origin: dict) -> str:
    unchecked = "Their answers were not checked one by one."
    if shares.published:
        part = origin["test_split"]
        return f"Drawn once from the part named {part}, kept for tests by the authors. {unchecked}"
    if origin:
        return f"Drawn once from the rows of the dataset, which has no usable test of its own. {unchecked}"
    drawn = "the newest" if shares.newest else "drawn once, since some have no date"
    return f"{len(shares.test):,} from your own files, {drawn}. {unchecked}"


def _write(
    folder: Path,
    shape: Shape,
    shares: share.Shares,
    learned: list[share.Item],
    *,
    name: str,
    goal: str,
    system: str,
    origin: dict,
) -> None:
    everything = [*learned, *shares.test]
    save(
        folder,
        shape,
        name=name,
        goal=goal,
        about={"privacy": {"stays_here": not origin}, **({"source": origin} if origin else {})},
        writing={
            "examples": 0,
            "languages": [],
            "instructions": goal,
            "themes": [],
            "topics": shares_of([type_of(shape, item.answer, item.about) for item in learned]),
        },
        question_chars=max(len(item.question) for item in everything),
        tokens=room_for(max(item.tokens for item in everything)),
        system=system,
        prompt=long_prompt(shape, goal),
        shown=shown_from(shape, learned),
        types=[type_of(shape, item.answer, item.about) for item in learned],
        learnt=_answers(learned),
        test=[
            {
                "prompt": item.question,
                **before(vars(item)),
                "reference": in_form(shape, item.answer),
                "cat": type_of(shape, item.answer, item.about),
            }
            for item in shares.test
        ],
        source="the dataset" if origin else "your own files",
        test_name="Dataset test" if origin else "Private test",
        note=_note(shares, origin),
        caution=SAME_DATASET if origin else "",
    )


def save(
    folder: Path,
    shape: Shape,
    *,
    name: str,
    goal: str,
    about: dict[str, dict],
    writing: dict,
    question_chars: int,
    tokens: int,
    system: str,
    prompt: str,
    shown: list[tuple[str, str]],
    learnt: list[str],
    test: list[dict],
    source: str,
    test_name: str,
    note: str,
    caution: str,
    types: list[str] | None = None,
) -> None:
    """Writes `project.toml`, the grammar and the test. `learnt` holds the answers of the examples, and
    `types` those of the examples when their answers don't tell them."""
    answers = [*learnt, *(row["reference"] for row in test)]
    longest = max(lengths.count(answers, catalogue.DEFAULT_MODEL))
    room = answer_room(shape, longest)
    thought, shown = thought_room(prompt, shown, message=tokens, answer=room)
    labels, rule = _score(shape, source)
    tests = [
        {"id": number, "cat": kind_of_answer(shape, row["reference"]), **row}
        for number, row in enumerate(test, 1)
    ]
    tables = {
        "": {"name": name, "goal": goal},
        **about,
        "writing": writing,
        "limits": {
            "question_chars": question_chars,
            "answer_chars": max(len(answer) for answer in answers),
            "tokens": tokens,
        },
        "form": _form(shape),
        "answer": {
            "max_tokens": room,
            "temperature": 0.1,
            "top_k": 50,
            "repetition_penalty": 1.0,
        },
        "training": {"system_prompt": system},
        "baselines": {
            "system_prompt": prompt,
            "grammar": "answers.gbnf",
            "thinking_tokens": thought,
            "examples": shown,
            "labels": {
                key: said.replace(", forced format", "") if shape.kind == TEXT else said
                for key, said in BASELINE_LABELS.items()
            },
        },
        "score": {
            "meaning": RULED if shape.kind == TEXT else EXACT,
            "main": "success",
            "main_test": TEST_ID,
            "columns": [key for key in labels if key in ("valid", "right_form", "right_content")],
            "rule_version": 1,
            "correction": "",
            "rule": rule,
            "categories": {
                kind: kind
                for kind in sorted(
                    {*(types or (kind_of_answer(shape, a) for a in answers)), *(row["cat"] for row in tests)}
                )
            },
            "labels": labels,
        },
        **({"judge": judging.MODEL} if shape.kind == TEXT else {}),
    }
    if shape.kind == TEXT:
        judging.save(folder, judging.Held(rules=(judging.SAME_MEANING,)))
    entry = {"id": TEST_ID, "name": test_name, "file": TEST_FILE, "note": note, "caution": caution}
    (folder / "answers.gbnf").write_text(_grammar(shape), encoding="utf-8")
    (folder / TEST_FILE).write_text("".join(dumps(row) + "\n" for row in tests), encoding="utf-8")
    text = (
        _document(tables) + "\n[[tests]]\n" + "\n".join(f"{k} = {_toml(v)}" for k, v in entry.items()) + "\n"
    )
    (folder / "project.toml").write_text(text, encoding="utf-8")


def _tidied(shape: Shape, item: share.Item) -> share.Item:
    """Every answer to learn is written in the same way, the earlier ones of a conversation included."""
    said = [
        {**message, "content": in_form(shape, message["content"])} if place in item.learned else message
        for place, message in enumerate(item.history)
    ]
    return replace(item, history=tuple(said), answer=in_form(shape, item.answer))


def _answers(items: Iterable[share.Item]) -> list[str]:
    return [answer for item in items for answer in taught(vars(item))]


def room_for(tokens: int) -> int:
    """The smallest size of text that a training is prepared for and that holds the longest example."""
    return next(size for size in (SHORT_TOKENS, LONG_TOKENS, WHOLE_TOKENS) if tokens < size)
