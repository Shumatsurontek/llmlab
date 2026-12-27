"""Answers that are one tool call in JSON: {"tool": name, "arguments": {...}}. Code compares every value."""

from __future__ import annotations

import json
import re
from collections import Counter

from studio.errors import StudioError
from studio.forms.looks import Group, Look, Looks, Mark

METRICS = frozenset({"success", "valid", "right_content", "right_tool", "right_values"})
KINDS: dict[str, tuple[type, ...]] = {
    "text": (str,),
    "integer": (int,),
    "number": (int, float),
    "yes or no": (bool,),
    "list": (list,),
    "object": (dict,),
}
CAN_BE_LEFT_OUT = "?"
PARTS = ("tool", "arguments")
FREQUENT_SHARE = 0.4
VALUES = r"""value ::= text | number | yes-or-no | "null" | list | object
text ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
integer ::= "-"? ("0" | [1-9] [0-9]{0,15})
number ::= integer ("." [0-9]{1,15})?
yes-or-no ::= "true" | "false"
list ::= "[" (value (", " value)*)? "]"
object ::= "{" (text ": " value (", " text ": " value)*)? "}"
"""
QUOTED_CHARS = 30


def _tools(options: dict) -> dict[str, dict[str, str]]:
    if set(options) != {"tools", "same_call_is_a_copy"} or not options["tools"]:
        raise StudioError("The tool call form needs `tools`, with at least one, and `same_call_is_a_copy`")
    for name, arguments in options["tools"].items():
        unknown = {kind.removesuffix(CAN_BE_LEFT_OUT) for kind in arguments.values()} - set(KINDS)
        if unknown:
            raise StudioError(f"Tool {name}: an argument is {' or '.join(KINDS)}, not {sorted(unknown)}")
    return options["tools"]


def _no_twice(pairs: list[tuple[str, object]]) -> dict:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a name is given twice")
    return found


def _read(answer: str, tools: dict[str, dict[str, str]]) -> tuple[dict | None, str]:
    """The call, or why it isn't one."""
    try:
        call = json.loads(answer, object_pairs_hook=_no_twice)
    except (ValueError, RecursionError):
        return None, "Not valid JSON"
    if not isinstance(call, dict) or set(call) != set(PARTS) or not isinstance(call["arguments"], dict):
        return None, "Not a tool call: it needs a tool and its arguments, and nothing else"
    if not isinstance(call["tool"], str) or call["tool"] not in tools:
        return None, f"Unknown tool: {str(call['tool'])[:QUOTED_CHARS]}"
    wanted = tools[call["tool"]]
    for name, kind in wanted.items():
        if name not in call["arguments"] and not kind.endswith(CAN_BE_LEFT_OUT):
            return None, f"Missing value: {name}"
    for name, value in call["arguments"].items():
        if name not in wanted:
            return None, f"Unknown value: {name[:QUOTED_CHARS]}"
        kind = wanted[name].removesuffix(CAN_BE_LEFT_OUT)
        if type(value) not in KINDS[kind]:
            return None, f"Wrong type for {name}: it must be {kind}"
    return call, ""


def _plain(value: object) -> object:
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return {name: _plain(item) for name, item in value.items()} if isinstance(value, dict) else value


def _differences(right: dict, given: dict) -> list[str]:
    if right["tool"] != given["tool"]:
        return [f"Wrong tool: {given['tool']}"]
    wanted, found = right["arguments"], given["arguments"]
    return [
        f"Wrong {name}: {str(found.get(name, 'left out'))[:QUOTED_CHARS]}"
        for name in dict.fromkeys((*wanted, *found))
        if name not in wanted or name not in found or _plain(wanted[name]) != _plain(found[name])
    ]


def kind_of(values: list[object]) -> str | None:
    """The kind that fits every value seen for one argument, or nothing when no kind does."""
    return next(
        (kind for kind, types in KINDS.items() if all(type(value) in types for value in values)), None
    )


def _quoted(text: str) -> str:
    """A text as a grammar writes it."""
    return json.dumps(text, ensure_ascii=False)


def grammar(tools: dict[str, dict[str, str]]) -> str:
    """Allows the calls that `problems` accepts, and nothing else."""
    rules = ['root ::= "{\\"tool\\": " (' + " | ".join(f"tool-{n}" for n in range(len(tools))) + ') "}"']
    for number, (tool, wanted) in enumerate(tools.items()):
        needed = [name for name, kind in wanted.items() if not kind.endswith(CAN_BE_LEFT_OUT)]
        optional = [name for name in wanted if name not in needed]

        def written(name: str, wanted: dict[str, str] = wanted) -> str:
            kind = wanted[name].removesuffix(CAN_BE_LEFT_OUT).replace(" ", "-")
            return f"{_quoted(json.dumps(name, ensure_ascii=False) + ': ')} {kind}"

        if needed:
            parts = f" {_quoted(', ')} ".join(written(name) for name in needed)
            parts += "".join(f" ({_quoted(', ')} {written(name)})?" for name in optional)
        else:
            chains = [
                written(name)
                + "".join(f" ({_quoted(', ')} {written(other)})?" for other in optional[place + 1 :])
                for place, name in enumerate(optional)
            ]
            parts = f"({' | '.join(chains)})?" if chains else ""
        start = f'{json.dumps(tool, ensure_ascii=False)}, "arguments": {{'
        rules.append(" ".join(f'tool-{number} ::= {_quoted(start)} {parts} "}}"'.split(" ")))
    return "\n".join([*rules, VALUES])


def _named_alone(right: str, answer: str, tools: dict[str, dict[str, str]]) -> bool:
    """The right tool is named somewhere in the answer, and no other tool is."""
    return [name for name in tools if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", answer)] == [right]


def _values(value: object) -> list[object]:
    if isinstance(value, dict):
        value = list(value.values())
    return [found for item in value for found in _values(item)] if isinstance(value, list) else [value]


def _content(right: dict, answer: str, tools: dict[str, dict[str, str]]) -> bool:
    """The right tool and every right value, however they are written. A valid call is compared value by
    value. In any other text, the tool has to be named alone, and each value has to be somewhere."""
    given = _read(answer, tools)[0]
    if given is not None:
        return not _differences(right, given)
    text = _plain(answer)
    return _named_alone(right["tool"], answer, tools) and all(
        re.search(rf"(?<!\w){re.escape(str(_plain(value)))}(?!\w)", text)
        for value in _values(right["arguments"])
    )


LOOKS = {
    "rule": 1,
    "groups": (
        Group(
            id="tool",
            name="Tool",
            questions="messages",
            looks=(
                Look(
                    name="tool_in_any_form",
                    title="Right tool, however it's written",
                    short="However it's written",
                    knows=True,
                ),
                Look(
                    name="tool_right",
                    title="Right tool, in a valid call",
                    short="In a valid call",
                    knows=False,
                ),
            ),
        ),
        Group(
            id="call",
            name="Whole call",
            questions="messages",
            looks=(
                Look(name="call_valid", title="Valid call", short="Valid call", knows=False),
                Look(name="call_right", title="And every value is right", short="All right", knows=True),
            ),
        ),
    ),
    "known": "tool_in_any_form",
    "agreed": ("tool_right",),
    "things": "right tools",
    "no_sign": "No sign that it finds the right tool more often",
    "written": "In a valid call, as agreed",
    "generous": "the right tool only has to be named somewhere in the answer, and no other one",
}


def build(options: dict) -> dict:
    tools = _tools(options)

    def problems(question: str, answer: str) -> list[str]:
        why = _read(answer, tools)[1]
        return [why] if why else []

    def notices(rows: list[dict]) -> list[str]:
        used = Counter(call["tool"] for row in rows if (call := _read(row["answer"], tools)[0]) is not None)
        missing = [name for name in tools if name not in used]
        often = [(name, n / len(rows)) for name, n in used.items() if n / len(rows) > FREQUENT_SHARE]
        return [
            *(f"{name} is in {share:.0%} of the answers" for name, share in often),
            *(f"No example uses {name}" for name in missing),
        ]

    def settled(reference: str, answer: str) -> bool:
        right, why = _read(reference, tools)
        assert right is not None, f"the right answer is not a valid call: {why}"
        given = _read(answer, tools)[0]
        return given is not None and not _differences(right, given)

    def same_request(reference: str, answer: str) -> bool:
        named = options["same_call_is_a_copy"] and _read(reference, tools)[0]["arguments"]
        return bool(named) and settled(reference, answer)

    def content(row: dict) -> bool:
        return row["finished"] and _content(_read(row["reference"], tools)[0], row["answer"], tools)

    def score(rows: list[dict]) -> dict:
        assert rows, "a score needs at least one answer"
        verdicts, valid, right_tool, right_values = [], 0, 0, 0.0
        for row in rows:
            right, broken = _read(row["reference"], tools)
            assert right is not None, f"the right answer is not a valid call: {broken}"
            given, why = _read(row["answer"], tools)
            found = [why] if given is None else _differences(right, given)
            if not row["finished"]:
                found = ["Cut by the length limit", *found]
            if given is not None:
                valid += 1
                if given["tool"] == right["tool"]:
                    right_tool += 1
                    count = len(right["arguments"])
                    wrong = len(_differences(right, given))
                    right_values += max(0.0, 1 - wrong / count) if count else float(not wrong)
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

    def grade(reference: str, answer: str, finished: bool) -> dict[str, bool]:
        right = _read(reference, tools)[0]
        assert right is not None, "the right answer is a valid call"
        call = _read(answer, tools)[0] if finished else None
        return {
            "tool_in_any_form": _named_alone(right["tool"], answer, tools),
            "tool_right": call is not None and call["tool"] == right["tool"],
            "call_valid": call is not None,
            "call_right": call is not None and not _differences(right, call),
        }

    def mark(reference: str, answer: str, finished: bool) -> Mark:
        found = grade(reference, answer, finished)
        if found["call_right"]:
            return Mark(right=True)
        return Mark(right=None, note="right tool") if found["tool_in_any_form"] else Mark(right=False)

    return {
        "looks": Looks(grade=grade, mark=mark, **LOOKS),
        "problems": problems,
        "notices": notices,
        "shown": str.strip,
        "score": score,
        "content": content,
        "settled": settled,
        "same_request": same_request,
    }
