"""Tool calls as datasets write them, turned into the studio's own. Nothing here runs what it reads.

Known ways: a JSON or Python list of calls, `<tool_call>` tags, and `[name(value="x"), other()]`.
"""

from __future__ import annotations

import ast
import json
import re

from studio.traces.conversation import call_text

MOST_WRITTEN_CHARS = 200_000
MOST_CALLS = 20
VALUES = ("arguments", "parameters")
AROUND = {"id", "type"}
TAGGED = re.compile(r"<(tool_?calls?)>\s*(.*?)\s*</\1>", re.IGNORECASE | re.DOTALL)
CALLED = re.compile(r"(^\[|\)\s*,)\s*([^()\[\]\"'=,]{1,120}?)\s*\(")
STAND_IN = "tool_{}"


def written(text: str) -> object:
    """What a text holds when it is a list or an object, written as JSON or the way Python prints it."""
    if not text.startswith(("[", "{")) or len(text) > MOST_WRITTEN_CHARS:
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        return None


def _one(held: object) -> tuple[str, dict] | None:
    if not isinstance(held, dict) or not isinstance(held.get("name"), str):
        return None
    given = [key for key in VALUES if key in held]
    if len(given) != 1 or set(held) - {"name", *given} - AROUND:
        return None
    values = held[given[0]]
    values = written(values) if isinstance(values, str) else values
    return (held["name"], values) if isinstance(values, dict) else None


def _listed(held: object) -> list[tuple[str, dict]] | None:
    found = [_one(item) for item in (held if isinstance(held, list) else [held])]
    return found if found and all(found) else None


def _as_functions(text: str) -> list[tuple[str, dict]] | None:
    """`[Tool name(value="x")]`. Names can hold spaces, so each one is set aside before the text is parsed."""
    if not (text.startswith("[") and text.endswith(")]")) or len(text) > MOST_WRITTEN_CHARS:
        return None
    names: list[str] = []

    def stand_in(match: re.Match) -> str:
        names.append(match[2])
        return f"{match[1]} {STAND_IN.format(len(names) - 1)}("

    try:
        tree = ast.parse(CALLED.sub(stand_in, text), mode="eval").body
        found = []
        for place, call in enumerate(tree.elts if isinstance(tree, ast.List) else []):
            if not isinstance(call, ast.Call) or call.args or not isinstance(call.func, ast.Name):
                return None
            if call.func.id != STAND_IN.format(place) or any(part.arg is None for part in call.keywords):
                return None
            found.append((names[place], {part.arg: ast.literal_eval(part.value) for part in call.keywords}))
    except (ValueError, SyntaxError, RecursionError, MemoryError):
        return None
    return found or None


def read(text: str) -> list[tuple[str, dict]] | None:
    """The calls of this answer in their order, or nothing when it holds anything else."""
    text = text.strip()
    tagged = TAGGED.findall(text)
    if tagged:
        if TAGGED.sub("", text).strip():
            return None
        parts = [_listed(written(inside)) or _as_functions(inside) for _, inside in tagged]
        found = [call for part in parts for call in part] if all(parts) else None
    else:
        found = _listed(written(text)) or _as_functions(text)
    return found if found and len(found) <= MOST_CALLS else None


def in_studio_form(text: str) -> str:
    """One call as {"tool", "arguments"}, several as a list of them. Another list or object becomes JSON."""
    found = read(text)
    try:
        if found:
            calls = [call_text(name, values) for name, values in found]
            return calls[0] if len(calls) == 1 else f"[{', '.join(calls)}]"
        held = written(text)
        return text if held is None else json.dumps(held, ensure_ascii=False)
    except (TypeError, ValueError):
        return text
