"""Makes a use case from the conversations of an import: its folder of data, and its examples to approve."""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from studio import catalogue, examples
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.forms import tool_call
from studio.projects import PROJECT_ID, load_project
from studio.traces import drops, lengths, share

CALLS, LABELS, TEXT = "calls", "labels", "text"
FORMS = {CALLS: "One tool call", LABELS: "One label from a list", TEXT: "Free text"}
MOST_TOOLS = 40
MOST_LABELS = 20
MOST_LABEL_CHARS = 40
EACH_LABEL_AT_LEAST = 5
SHOWN_EXAMPLES = 6
SHOWN_CHARS = 200
MOST_ID_CHARS = 40
MOST_NAME_CHARS = 60
MOST_PROMPT_CHARS = 4000
ANSWER_MARGIN = 1.3
MOST_ANSWER_TOKENS = 512
SHORT_PROMPT_TOKENS = 110
TOOL_NAME = re.compile(r"^[A-Za-z][\w.:-]{0,79}$")
TEST_ID, TEST_FILE = "traces", "tests/traces.jsonl"
CALL_LINE = 'Answer with one tool call in JSON, and write nothing else: {"tool": name, "arguments": {}}'
LABEL_LINE = "Answer with one of these labels, and write nothing else:"
BASELINE_LABELS = {
    "original": "Original, no prompt",
    "prompt": "Prompt only",
    "grammar": "Forced format",
    "examples": "Examples, forced format",
    "thinking": "Examples, forced format, thinking",
}


@dataclass(frozen=True, kw_only=True)
class Shape:
    """The form of the answers, read from the answers themselves."""

    kind: str
    tools: dict[str, dict[str, str]]
    labels: tuple[str, ...]
    problem: str


def _call(answer: str) -> dict | None:
    try:
        found = json.loads(answer)
    except (ValueError, RecursionError):
        return None
    right = isinstance(found, dict) and set(found) == {"tool", "arguments"}
    return (
        found if right and isinstance(found["tool"], str) and isinstance(found["arguments"], dict) else None
    )


def is_call(answer: str) -> bool:
    return _call(answer) is not None


def _tidy(answer: str) -> str:
    """An argument that is null says the same as one left out."""
    call = _call(answer)
    if call is None:
        return answer
    kept = {name: value for name, value in call["arguments"].items() if value is not None}
    return json.dumps({"tool": call["tool"], "arguments": kept}, ensure_ascii=False)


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


def shape_of(answers: list[str]) -> Shape:
    calls = [call for answer in answers if (call := _call(_tidy(answer))) is not None]
    if answers and len(calls) == len(answers):
        tools, problem = _tools(calls)
        return Shape(kind=CALLS, tools=tools, labels=(), problem=problem)
    if calls:
        problem = (
            f"{len(calls)} of these {len(answers)} answers are tool calls and the others are text. "
            "Choose which kind to learn."
        )
        return Shape(kind=TEXT, tools={}, labels=(), problem=problem)
    used = Counter(normalise(answer) for answer in answers)
    short = all(len(answer) <= MOST_LABEL_CHARS for answer in answers)
    if 2 <= len(used) <= MOST_LABELS and short and len(answers) >= EACH_LABEL_AT_LEAST * len(used):
        labels = {}
        for answer in answers:
            labels.setdefault(normalise(answer), answer.strip())
        return Shape(kind=LABELS, tools={}, labels=tuple(sorted(labels.values())), problem="")
    problem = (
        "Free text needs a judge that compares each answer with the right one. The studio can't do it yet."
    )
    return Shape(kind=TEXT, tools={}, labels=(), problem=problem)


def _signature(tool: str, arguments: dict[str, str]) -> str:
    return f"{tool}({', '.join(arguments)})"


def _short_prompt(shape: Shape) -> str:
    """What the trained model gets each time. A long list of tools is left out: the examples teach it."""
    if shape.kind == LABELS:
        return f"{LABEL_LINE} {', '.join(shape.labels)}"
    listed = f"{CALL_LINE}\n{', '.join(_signature(*tool) for tool in shape.tools.items())}"
    return listed if lengths.count([listed], catalogue.DEFAULT_MODEL)[0] <= SHORT_PROMPT_TOKENS else CALL_LINE


def _long_prompt(shape: Shape, goal: str) -> str:
    """What the original gets: everything that can be said without an example."""
    if shape.kind == LABELS:
        return f"{goal}\n{LABEL_LINE}\n" + "\n".join(f"- {label}" for label in shape.labels)
    lines = []
    for tool, arguments in shape.tools.items():
        said = [
            f"{name} ({kind.removesuffix('?')}{', can be left out' if kind.endswith('?') else ''})"
            for name, kind in arguments.items()
        ]
        lines.append(f"- {tool}: {', '.join(said) or 'no arguments'}")
    return f"{goal}\n{CALL_LINE}\nThe tools:\n" + "\n".join(lines)


def _grammar(shape: Shape) -> str:
    if shape.kind == CALLS:
        return tool_call.grammar(shape.tools)
    return "root ::= " + " | ".join(json.dumps(label, ensure_ascii=False) for label in shape.labels) + "\n"


def _kind_of_answer(shape: Shape, answer: str) -> str:
    if shape.kind == CALLS:
        return _call(answer)["tool"]
    return next(label for label in shape.labels if normalise(label) == normalise(answer))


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


def _shares_of(topics: list[str]) -> list[dict]:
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


def _shown(shape: Shape, items: list[share.Item]) -> list[tuple[str, str]]:
    """A few solved examples for the original model, one of each kind first, never from the test."""
    alone = [
        item for item in items if not item.history and len(item.question) + len(item.answer) <= SHOWN_CHARS
    ]
    seen, first, others = set(), [], []
    for item in sorted(alone, key=lambda item: len(item.question) + len(item.answer), reverse=True):
        kind = _kind_of_answer(shape, item.answer)
        (others if kind in seen else first).append((item.question, item.answer))
        seen.add(kind)
    return [*first, *others][:SHOWN_EXAMPLES]


def _of_kind(kind: str | None) -> Callable[[str], bool]:
    """Which answers to learn, when the conversations mix tool calls and text."""
    return lambda answer: kind is None or (_call(answer) is not None) == (kind == CALLS)


def prepared(
    paths: Paths, drop_id: str, *, rated: str, answers: str, test: int, kind: str | None, system: str
) -> tuple[share.Shares, Shape]:
    shares = drops.shares(
        paths, drop_id, rated=rated, answers=answers, test=test, system=system, learnt=_of_kind(kind)
    )
    return shares, shape_of([item.answer for item in (*shares.learn, *shares.aside, *shares.test)])


def plan(
    paths: Paths, drop_id: str, *, rated: str, answers: str, test: int, kind: str | None, system: str
) -> dict:
    """What these choices would make, before anything is written."""
    asked = {"rated": rated, "answers": answers, "test": test, "kind": kind}
    shares, shape = prepared(paths, drop_id, **asked, system=system)
    suggested = "" if shape.problem or not shares.test else _short_prompt(shape)
    if suggested and not system:
        shares, shape = prepared(paths, drop_id, **asked, system=suggested)
    calls = sum(_call(item.answer) is not None for item in (*shares.learn, *shares.aside, *shares.test))
    return {
        "answers": {"learn": len(shares.learn), "aside": len(shares.aside), "test": len(shares.test)},
        "conversations": shares.conversations,
        "left_out": {name: count for name, count in shares.left_out.items() if count},
        "newest": shares.newest,
        "people_known": shares.people_known,
        "form": shape.kind,
        "form_name": FORMS[shape.kind],
        "mixed": bool(calls) and shape.kind == TEXT,
        "kinds": list(shape.tools) or list(shape.labels),
        "training_prompt": system or suggested,
        "refusal": share.refusal(shares) or shape.problem,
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
) -> dict:
    """Writes the folder of the use case, then its examples. They wait for approval like any other."""
    name, goal, system = name.strip(), goal.strip(), training_prompt.strip()
    if not name or not goal or not system:
        raise StudioError("A use case needs a name, a goal and a prompt")
    if len(name) > MOST_NAME_CHARS or max(len(goal), len(system)) > MOST_PROMPT_CHARS:
        raise Refused(f"A name has at most {MOST_NAME_CHARS} characters, and a prompt {MOST_PROMPT_CHARS}")
    if next(row for row in drops.listed(connection) if row["id"] == drop_id)["project"]:
        raise Refused("These conversations already made a use case")
    shares, shape = prepared(
        paths, drop_id, rated=rated, answers=answers, test=test, kind=kind, system=system
    )
    refused = share.refusal(shares) or shape.problem
    if refused:
        raise Refused(refused)
    project_id = _identifier(name, paths)
    staging = paths.own_projects / ".new"
    shutil.rmtree(staging, ignore_errors=True)
    folder = staging / project_id
    (folder / "tests").mkdir(parents=True, mode=0o700)
    learned = [*shares.learn, *shares.aside]
    _write(folder, shape, shares, learned, name=name, goal=goal, system=system)
    load_project(staging, project_id)
    target = paths.own_projects / project_id
    folder.rename(target)
    try:
        project = load_project(paths.own_projects, project_id)
        rows = [
            {
                "question": item.question,
                "answer": _tidy(item.answer),
                "history": list(item.history),
                "conversation": item.conversation,
                "language": "",
                "topic": _kind_of_answer(shape, _tidy(item.answer)),
            }
            for item in learned
        ]
        batch = f"{examples.TRACES}-{drop_id}"
        with transaction(connection):
            connection.execute(
                "INSERT INTO batches VALUES (?, ?, NULL, NULL, ?, '', '', 0, ?, 0, ?)",
                (batch, project_id, examples.TRACES, len(rows), now()),
            )
            examples.add(connection, project_id, batch_id=batch, source=examples.TRACES, rows=rows)
            checked = examples.recheck(connection, project, writer="claude")
            connection.execute("UPDATE traces SET project = ? WHERE id = ?", (project_id, drop_id))
    except BaseException:
        shutil.rmtree(target)
        raise
    return {"project": project_id, "added": len(rows), "test": len(shares.test), **checked}


def _write(
    folder: Path,
    shape: Shape,
    shares: share.Shares,
    learned: list[share.Item],
    *,
    name: str,
    goal: str,
    system: str,
) -> None:
    tests = [
        {
            "id": number,
            "prompt": item.question,
            "history": list(item.history),
            "cat": _kind_of_answer(shape, _tidy(item.answer)),
            "reference": _tidy(item.answer),
        }
        for number, item in enumerate(shares.test, 1)
    ]
    everything = [*learned, *shares.test]
    longest = max(lengths.count([item.answer for item in everything], catalogue.DEFAULT_MODEL))
    kinds = sorted({_kind_of_answer(shape, _tidy(item.answer)) for item in everything})
    exact_calls = shape.kind == CALLS
    labels = (
        {
            "success": "Right call",
            "valid": "Valid call",
            "right_content": "Right content",
            "right_tool": "Right tool",
            "right_values": "Right values",
        }
        if exact_calls
        else {"success": "Right label", "right_form": "A label of the list", "right_content": "Right content"}
    )
    rule = (
        "An answer scores when it is valid JSON with the right tool and every value right, as in your "
        "traces. Code compares them: no model judges. Right content counts the right tool and values in any "
        "form, when the answer is finished."
        if exact_calls
        else "An answer scores when it is the label of your traces. Code compares them: no model judges. "
        "Right content counts the right label inside a longer answer too."
    )
    origin = "the newest" if shares.newest else "drawn once, since some have no date"
    note = (
        f"{len(tests)} conversations from your traces, {origin}. Their answers were not checked one by one."
    )
    tables = {
        "": {"name": name, "goal": goal},
        "privacy": {"stays_here": True},
        "writing": {
            "examples": 0,
            "languages": [],
            "instructions": goal,
            "themes": [],
            "topics": _shares_of([_kind_of_answer(shape, _tidy(item.answer)) for item in learned]),
        },
        "limits": {
            "question_chars": max(len(item.question) for item in everything),
            "answer_chars": max(len(_tidy(item.answer)) for item in everything),
        },
        "form": {"name": "tool_call", "tools": shape.tools, "same_call_is_a_copy": False}
        if exact_calls
        else {"name": "text", "one_of": list(shape.labels)},
        "answer": {
            "max_tokens": min(MOST_ANSWER_TOKENS, math.ceil(longest * ANSWER_MARGIN) + 8),
            "temperature": 0.1,
            "top_k": 50,
            "repetition_penalty": 1.0,
        },
        "training": {"system_prompt": system},
        "baselines": {
            "system_prompt": _long_prompt(shape, goal),
            "grammar": "answers.gbnf",
            "thinking_tokens": 2048,
            "examples": _shown(shape, [_tidied(item) for item in learned]),
            "labels": BASELINE_LABELS,
        },
        "score": {
            "meaning": "exact",
            "main": "success",
            "main_test": TEST_ID,
            "columns": [key for key in labels if key in ("valid", "right_form", "right_content")],
            "rule_version": 1,
            "correction": "",
            "rule": rule,
            "categories": {kind: kind for kind in kinds},
            "labels": labels,
        },
    }
    test = {"id": TEST_ID, "name": "Traces test", "file": TEST_FILE, "note": note}
    (folder / "answers.gbnf").write_text(_grammar(shape), encoding="utf-8")
    (folder / TEST_FILE).write_text("".join(dumps(row) + "\n" for row in tests), encoding="utf-8")
    text = (
        _document(tables) + "\n[[tests]]\n" + "\n".join(f"{k} = {_toml(v)}" for k, v in test.items()) + "\n"
    )
    (folder / "project.toml").write_text(text, encoding="utf-8")


def _tidied(item: share.Item) -> share.Item:
    return share.Item(
        conversation=item.conversation,
        history=item.history,
        question=item.question,
        answer=_tidy(item.answer),
    )
