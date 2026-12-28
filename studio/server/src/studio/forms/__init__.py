"""The forms an answer can take, and what the code can check about each. A use case names one of them and
gives its options as data. It never brings code of its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from studio.errors import StudioError
from studio.forms import emoji, number, sql, text, tool_call, tool_calls
from studio.forms.looks import Looks


@dataclass(frozen=True, kw_only=True)
class Form:
    """`problems` checks one example, `notices` checks a set, `shown` is what a judge may see, `score` grades
    answers, `settled` compares an answer with the right one, or returns None when only a judge can,
    `same_request` says whether two right answers can only come from the same request, and `looks` is what can
    be counted inside a model, or None when it takes a judge. `content` says whether one graded answer, with
    its `reference`, holds what was asked however it is written, or is None when the form never counts
    that. `filled` says whether an answer took all the room of a forced format, or is None when that room has
    no end to reach. `ended` says that what an answer goes on to write won't be read."""

    name: str
    problems: Callable[[str, str], list[str]]
    notices: Callable[[list[dict]], list[str]]
    shown: Callable[[str], str]
    score: Callable[[list[dict]], dict]
    settled: Callable[[str, str], bool | None]
    same_request: Callable[[str, str], bool]
    metrics: frozenset[str]
    looks: Looks | None
    content: Callable[[dict], bool] | None
    filled: Callable[[str], bool] | None = None
    ended: Callable[[str], bool] | None = None


def _emoji(options: dict) -> dict:
    if options:
        raise StudioError(f"The emoji form has no options, found {sorted(options)}")
    names = ("problems", "notices", "shown", "score", "settled", "same_request")
    return {**{name: getattr(emoji, name) for name in names}, "looks": emoji.LOOKS, "content": None}


BUILDERS: dict[str, tuple[Callable[[dict], dict], frozenset[str]]] = {
    "emoji": (_emoji, frozenset({"success", "meaning", "only_emoji", "no_loop", "variety"})),
    "tool_call": (tool_call.build, tool_call.METRICS),
    "tool_calls": (tool_calls.build, tool_calls.METRICS),
    "text": (text.build, text.METRICS),
    "number": (number.build, number.METRICS),
    "sql": (sql.build, sql.METRICS),
}


def load(name: str, options: dict) -> Form:
    if name not in BUILDERS:
        raise StudioError(f"There is no form named {name!r}. The studio knows {', '.join(BUILDERS)}.")
    build, metrics = BUILDERS[name]
    return Form(name=name, metrics=metrics, **build(options))
