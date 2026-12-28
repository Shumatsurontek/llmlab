"""Answers that are one or more tool calls, as a JSON list: [{"tool": name, "arguments": {...}}, ...].

The tools are written in each message, so there is no list of them here. Code compares the calls: the same
tools with the same values, in any order.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace

from studio.errors import StudioError
from studio.forms import tool_call
from studio.forms.looks import Look, Looks, Mark

METRICS = tool_call.METRICS
MOST_CALLS = 20
CUT = "Cut by the length limit"
CALL = r'"{\"tool\": " text ", \"arguments\": " object "}"'
GRAMMAR = f'root ::= "[" call (", " call)* "]"\ncall ::= {CALL}\n{tool_call.VALUES}'
Call = tuple[str, str]


def read(answer: str) -> tuple[list[dict] | None, str]:
    """The calls, or why they can't be read."""
    try:
        calls = json.loads(answer, object_pairs_hook=tool_call._no_twice)
    except (ValueError, RecursionError):
        return None, "Not valid JSON"
    if not isinstance(calls, list) or not 1 <= len(calls) <= MOST_CALLS:
        return None, f"Not a list of 1 to {MOST_CALLS} tool calls"
    for call in calls:
        whole = isinstance(call, dict) and set(call) == set(tool_call.PARTS)
        if not whole or not isinstance(call["tool"], str) or not isinstance(call["arguments"], dict):
            return None, "Not a tool call: it needs a tool and its arguments, and nothing else"
    return calls, ""


def _same(call: dict) -> Call:
    """Two calls with the same key are the same call, whatever the order of their values."""
    return call["tool"], json.dumps(_level(call["arguments"]), sort_keys=True, ensure_ascii=False)


def _level(value: object) -> object:
    """1 and 1.0 are the same number. Case and spaces don't count in a text."""
    if isinstance(value, dict):
        return {name: _level(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_level(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return tool_call._plain(value)


def _differences(right: list[dict], given: list[dict]) -> list[str]:
    missing = Counter(map(_same, right)) - Counter(map(_same, given))
    extra = Counter(map(_same, given)) - Counter(map(_same, right))
    wrong_tools = Counter(name for name, _ in extra.elements())
    said = []
    for name, _ in missing.elements():
        if wrong_tools[name]:
            wrong_tools[name] -= 1
            said.append(f"Wrong values: {name[: tool_call.QUOTED_CHARS]}")
        else:
            said.append(f"Missing call: {name[: tool_call.QUOTED_CHARS]}")
    return said + [f"Extra call: {name[: tool_call.QUOTED_CHARS]}" for name in wrong_tools.elements()]


def _tools(calls: list[dict]) -> Counter:
    return Counter(call["tool"] for call in calls)


def _content(right: list[dict], answer: str) -> bool:
    """Every right tool and value, however they are written. A readable list is compared call by call."""
    given = read(answer)[0]
    if given is not None:
        return not _differences(right, given)
    text = tool_call._plain(answer)
    wanted = [
        str(tool_call._plain(value)) for call in right for value in tool_call._values(call["arguments"])
    ]
    return _all_named(right, answer) and all(_holds(text, value) for value in wanted)


def _holds(text: str, value: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def _all_named(right: list[dict], answer: str) -> bool:
    return all(_holds(answer, call["tool"]) for call in right)


def _grade(reference: str, answer: str, finished: bool) -> dict[str, bool]:
    right = read(reference)[0]
    assert right is not None, "the right answer is a list of valid calls"
    calls = read(answer)[0] if finished else None
    return {
        "tool_in_any_form": _all_named(right, answer),
        "tool_right": calls is not None and _tools(calls) == _tools(right),
        "call_valid": calls is not None,
        "call_right": calls is not None and not _differences(right, calls),
    }


def _mark(reference: str, answer: str, finished: bool) -> Mark:
    found = _grade(reference, answer, finished)
    if found["call_right"]:
        return Mark(right=True)
    return Mark(right=None, note="right tools") if found["tool_in_any_form"] else Mark(right=False)


TITLES = {
    "tool_in_any_form": "Right tools, however they're written",
    "tool_right": "Right tools, in valid calls",
    "call_valid": "Valid calls",
}


def _titled(look: Look) -> Look:
    return replace(look, title=TITLES.get(look.name, look.title))


LOOKS = {
    **tool_call.LOOKS,
    "groups": tuple(
        replace(group, looks=tuple(_titled(look) for look in group.looks))
        for group in tool_call.LOOKS["groups"]
    ),
    "no_sign": "No sign that it finds the right tools more often",
    "written": "In valid calls, as agreed",
    "generous": "each right tool only has to be named somewhere in the answer",
}


def build(options: dict) -> dict:
    if options:
        raise StudioError(f"The tool calls form has no options, found {sorted(options)}")

    def problems(question: str, answer: str) -> list[str]:
        why = read(answer)[1]
        return [why] if why else []

    def settled(reference: str, answer: str) -> bool:
        right, why = read(reference)
        assert right is not None, f"the right answer is not a list of valid calls: {why}"
        given = read(answer)[0]
        return given is not None and not _differences(right, given)

    def content(row: dict) -> bool:
        return row["finished"] and _content(read(row["reference"])[0], row["answer"])

    def score(rows: list[dict]) -> dict:
        assert rows, "a score needs at least one answer"
        verdicts, valid, right_tool, right_values = [], 0, 0, 0.0
        for row in rows:
            right, broken = read(row["reference"])
            assert right is not None, f"the right answer is not a list of valid calls: {broken}"
            given, why = read(row["answer"])
            found = [why] if given is None else _differences(right, given)
            if not row["finished"]:
                found = [CUT, *found]
            if given is not None:
                valid += 1
                right_tool += _tools(given) == _tools(right)
                same = Counter(map(_same, right)) & Counter(map(_same, given))
                right_values += same.total() / max(len(right), len(given))
            verdicts.append({"passed": not found, "why": found, "share": 0.0 if found else 1.0})
        return {
            "metrics": {
                "success": sum(verdict["share"] for verdict in verdicts) / len(rows),
                "valid": valid / len(rows),
                "right_content": sum(map(content, rows)) / len(rows),
                "right_tool": right_tool / len(rows),
                "right_values": right_values / len(rows),
            },
            "verdicts": verdicts,
        }

    return {
        "looks": Looks(grade=_grade, mark=_mark, **LOOKS),
        "problems": problems,
        "notices": lambda rows: [],
        "shown": str.strip,
        "score": score,
        "content": content,
        "settled": settled,
        "same_request": lambda reference, answer: False,
    }
