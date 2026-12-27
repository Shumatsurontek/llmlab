"""Which rows of a dataset are learned: by the values of its columns, by their length, and with or without the
reasoning written before each answer. Every row left out is counted, with the reason.

Nothing here knows a dataset by its name, and nothing reaches the network.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
from statistics import median

from studio_gpu.train import WHOLE_TOKENS

from studio.bring.teach import TOO_LONG
from studio.checks import normalise
from studio.errors import Refused
from studio.limits import LONG_TOKENS, WRITTEN_ANSWER_TOKENS
from studio.traces import columns, drops, lengths, share
from studio.traces.calls import in_studio_form
from studio.traces.columns import LABEL, NUMBER, TEXT, Column
from studio.traces.conversation import Message
from studio.traces.messages import Unreadable

LIMITS = (LONG_TOKENS, 2 * LONG_TOKENS, WHOLE_TOKENS)
MOST_FACETS = 8
MOST_VALUES = 40
MOST_VALUE_CHARS = 80
EACH_VALUE_AT_LEAST = 5
COUNTED_CHARS = 40_000
YES, NO = "yes", "no"
NO_ANSWER, REPEATED = "It holds no answer", "It repeats another one"
MOST_HILLS = 12
SHOWN_EACH, SHOWN_ALL = 4, 12
SHOWN_CHARS = 420
FAILED, YOURS, LONG, AGAIN, UNUSABLE = "failed", "yours", "long", "repeated", "unusable"
THOUGHT = re.compile(r"\A\s*<(think|thinking|reasoning)>.*?</\1>\s*", re.DOTALL)
PASSED = {
    "passed",
    "is_passed",
    "success",
    "is_success",
    "succeeded",
    "correct",
    "is_correct",
    "resolved",
    "is_resolved",
    "solved",
    "is_solved",
}
MAY_JUDGE = {"reward", "rewards", "score", "rating", "quality", "grade", "verified", "valid", "invalid"}
MAY_JUDGE |= {"error", "errors", "fail", "failed", "failure", "pass", "accepted"}
ABOUT_THE_ROW = {"id", "uuid", "index", "idx", "row", "hash", "url"}
PAIR = {"chosen", "rejected"}


@dataclass(frozen=True, kw_only=True)
class Selection:
    """What the person asked for. `keep` holds the values kept of some columns, `tokens` the longest example,
    and 0 leaves it to the studio. `thoughts` keeps the reasoning too."""

    keep: dict[str, tuple[str, ...]] = field(default_factory=dict)
    tokens: int = 0
    thoughts: bool = False


@dataclass(frozen=True, kw_only=True)
class Said:
    """A row up to its first answer. `tokens` counts all that is read, and `answer` the answer alone."""

    messages: tuple[Message, ...]
    tokens: int
    answer: int
    asked: str

    @cached_property
    def key(self) -> tuple[str, str]:
        """Two rows with the same one teach the same thing. Both forms of a row share `asked`."""
        return self.asked, normalise(self.messages[-1].text)


@dataclass(frozen=True, kw_only=True)
class Row:
    """`plain` has no reasoning, and `whole` is the row as it was written: the same when it has none. Both
    stop at the first answer. `talk` is a conversation with several answers, up to the last one, and `longest`
    counts all its tokens."""

    place: str
    row: dict
    values: dict[str, str]
    plain: Said | None
    whole: Said | None
    problem: str
    longest: int = 0
    talk: tuple[Message, ...] = ()

    def said(self, thoughts: bool) -> Said | None:
        return self.whole if thoughts else self.plain


@dataclass(frozen=True, kw_only=True)
class Facet:
    """A column with few values. `judges` says that it may tell the good rows from the others, `good` is the
    value to keep when that is certain, and `middle` cuts numbers in two when there are too many. `named` says
    that its values are words."""

    column: str
    judges: bool = False
    good: str = ""
    middle: float | None = None
    named: bool = False

    def value(self, column: Column, row: dict) -> str:
        held = row.get(self.column)
        if held is None:
            return ""
        if self.middle is not None:
            return f"{self.middle:g} or more" if held >= self.middle else f"under {self.middle:g}"
        try:
            return columns._text(column, held)
        except Unreadable:
            return ""


EVERY_ROW = Selection(tokens=WHOLE_TOKENS, thoughts=True)


def without_thoughts(text: str) -> str:
    return THOUGHT.sub("", text, count=1)


def _words(name: str) -> set[str]:
    return set(re.split(r"[^a-z]+", name.casefold()))


def _may_judge(name: str) -> bool:
    return bool(_words(name) & MAY_JUDGE) and not PAIR & {name.casefold()}


def to_read(known: list[Column], chosen: dict, first: dict, counted: Iterable[str]) -> list[str]:
    """The columns that could sort the rows, found before reading them: none that holds long texts."""
    used, counted, found = set(columns.used(chosen)), set(counted), []
    for column in known:
        if column.name in used or column.name.casefold() in ABOUT_THE_ROW:
            continue
        short = len(str(first.get(column.name) or "")) <= MOST_VALUE_CHARS
        if column.kind in (LABEL, NUMBER) or (column.kind == TEXT and (column.name in counted or short)):
            found.append(column.name)
    return found


def facets(known: list[Column], chosen: dict, rows: list[dict]) -> list[Facet]:
    """The columns with a few values, the one that judges the rows first."""
    used, found = set(columns.used(chosen)), []
    for column in known:
        held = [row[column.name] for row in rows if row.get(column.name) is not None]
        if column.name in used or column.name.casefold() in ABOUT_THE_ROW or not held:
            continue
        judges, truth = _may_judge(column.name), all(isinstance(value, bool) for value in held)
        sure = truth and column.name.casefold() in PASSED
        named = column.kind in (TEXT, LABEL)
        facet = Facet(column=column.name, judges=judges or sure, good=YES if sure else "", named=named)
        values = Counter(facet.value(column, row) for row in rows)
        values.pop("", None)
        if len(values) > MOST_VALUES and judges and column.kind == NUMBER:
            facet = replace(facet, middle=median(held))
            values = Counter(facet.value(column, row) for row in rows)
        few = 2 <= len(values) <= MOST_VALUES and values.total() >= EACH_VALUE_AT_LEAST * len(values)
        if few and max(map(len, values)) <= MOST_VALUE_CHARS and column.kind in (TEXT, LABEL, NUMBER):
            found.append(facet)
    found.sort(key=lambda facet: (not facet.good, not facet.judges))
    return found[:MOST_FACETS]


def _counted(texts: list[str]) -> list[int]:
    """The tokens of each text. A very long one is cut first, and counted whole only when the cut one fits."""
    found = lengths.most([text[:COUNTED_CHARS] for text in texts]) if texts else []
    unsure = [
        place
        for place, (text, tokens) in enumerate(zip(texts, found, strict=True))
        if len(text) > COUNTED_CHARS and tokens < WHOLE_TOKENS
    ]
    for place, tokens in zip(unsure, lengths.most([texts[p] for p in unsure]) if unsure else [], strict=True):
        found[place] = tokens
    return found


def _answers_in(messages: tuple[Message, ...]) -> list[int]:
    return share.answers_in([vars(message) for message in messages])


def _up_to_answer(messages: tuple[Message, ...]) -> tuple[Message, ...]:
    places = _answers_in(messages)
    return messages[: places[0] + 1] if places else ()


def plain(messages: tuple[Message, ...]) -> tuple[Message, ...]:
    return tuple(
        replace(message, text=in_studio_form(without_thoughts(message.text)))
        if message.role == "assistant"
        else message
        for message in messages
    )


def _all_said(every: list[tuple[Message, ...]], known: dict[str, str]) -> list[Said | None]:
    """Each conversation with its tokens, all counted at once. `known` keeps what was already compared."""
    texts = [message.text for messages in every for message in messages if message.role != "system"]
    counted, found = iter(_counted(texts)), []
    for messages in every:
        spoken = [(message.role, next(counted)) for message in messages if message.role != "system"]
        if not spoken or not messages[-1].text.strip():
            found.append(None)
            continue
        asked = "\n".join(message.text for message in messages[:-1] if message.role != "system")
        if asked not in known:
            known[asked] = normalise(asked)
        found.append(
            Said(
                messages=messages,
                tokens=lengths.of_messages([("system", drops.SYSTEM_TOKENS_GUESSED), *spoken])
                + share.TOKENS_KEPT_FREE,
                answer=spoken[-1][1],
                asked=known[asked],
            )
        )
    return found


def prepared(
    known: list[Column],
    chosen: dict,
    rows: Iterable[tuple[str, dict]],
    sorting: list[Facet] | None = None,
) -> tuple[list[Row], list[Facet]]:
    """Every row as it could be learned, and the columns that can sort them. Those of the examples are given
    again for the test, whose few rows would show others."""
    rows, by_name = list(rows), {column.name: column for column in known}
    held, problems, talks, known_asked = [], [], {}, {}
    for number, (_, row) in enumerate(rows):
        try:
            said = columns.messages(row, by_name, chosen)
            held.append(_up_to_answer(said))
            problems.append("")
        except Unreadable as error:
            held.append(())
            problems.append(str(error))
            continue
        places = _answers_in(said)
        if len(places) > 1:
            talks[number] = said[: places[-1] + 1]
    longest = {
        number: talk.tokens
        for number, talk in zip(talks, _all_said(list(talks.values()), known_asked), strict=True)
        if talk is not None
    }
    whole = _all_said(held, known_asked)
    thinks = [place for place, messages in enumerate(held) if messages and THOUGHT.match(messages[-1].text)]
    bare = dict(zip(thinks, _all_said([plain(held[place]) for place in thinks], known_asked), strict=True))
    sorting = facets(known, chosen, [row for _, row in rows]) if sorting is None else sorting
    return [
        Row(
            place=place,
            row=row,
            values={facet.column: facet.value(by_name[facet.column], row) for facet in sorting},
            plain=bare.get(number, whole[number]),
            whole=whole[number],
            problem=problems[number],
            longest=longest.get(number, 0),
            talk=talks.get(number, ()),
        )
        for number, (place, row) in enumerate(rows)
    ], sorting


def shortened(messages: tuple[Message, ...], limit: int) -> tuple[Message, ...]:
    """The conversation up to its last answer that fits. Whole when none does, so that it says why."""
    places = _answers_in(messages)
    tokens = lengths.most([message.text for message in messages]) if len(places) > 1 else []
    for place in reversed(places[1:] if tokens else []):
        spoken = [
            (message.role, count)
            for message, count in zip(messages[: place + 1], tokens, strict=False)
            if message.role != "system"
        ]
        said = lengths.of_messages([("system", drops.SYSTEM_TOKENS_GUESSED), *spoken])
        if said + share.TOKENS_KEPT_FREE < limit:
            return messages[: place + 1]
    return messages[: places[0] + 1] if places else messages


def in_words(selection: Selection) -> str:
    """The selection as one line that stays with what was made from it."""
    kept = [f"{column}: {', '.join(values)}" for column, values in selection.keep.items()]
    if selection.tokens < WHOLE_TOKENS:
        kept.append(f"up to {selection.tokens:,} tokens")
    if not selection.thoughts:
        kept.append("without reasoning")
    return "; ".join(kept)


def asked_of(sorting: list[Facet], keep: dict[str, tuple[str, ...]]) -> str:
    """The column that may judge the rows, when only the person can say how. Empty when nothing is unclear."""
    if any(facet.good for facet in sorting):
        return ""
    unclear = next((facet.column for facet in sorting if facet.judges), "")
    return unclear if unclear not in keep else ""


def settled(
    selection: Selection,
    sorting: list[Facet],
    rows: list[Row],
    suits: Callable[[Selection, list[Row]], bool] = lambda _asked, _kept: True,
) -> Selection:
    """The same selection with what the studio chooses when the person didn't: the rows that passed, and the
    longest limit whose training `suits`, or the shortest one when none does."""
    known = {facet.column for facet in sorting}
    if unknown := set(selection.keep) - known:
        raise Refused(f"The rows can't be sorted by {min(unknown)}")
    if selection.tokens not in (0, *LIMITS):
        raise Refused(f"An example is limited to {', '.join(f'{limit:,}' for limit in LIMITS)} tokens")
    keep = {facet.column: (facet.good,) for facet in sorting if facet.good} | selection.keep
    found = replace(selection, keep=keep)
    if found.tokens:
        return found
    every = [replace(found, tokens=limit) for limit in reversed(LIMITS)]
    return next((asked for asked in every if suits(asked, kept(rows, asked))), every[-1])


def matches(row: Row, selection: Selection) -> bool:
    return all(row.values.get(column) in values for column, values in selection.keep.items())


def problem_of(row: Row, selection: Selection) -> str:
    """Why this row can't be learned, or nothing."""
    if row.problem:
        return row.problem
    said = row.said(selection.thoughts)
    if said is None:
        return NO_ANSWER
    return TOO_LONG if said.tokens >= selection.tokens else ""


def _why(row: Row, selection: Selection, seen: set) -> str:
    """The first reason that leaves a row out, or nothing. A column stands for its own reason."""
    if not matches(row, selection):
        return next(name for name, values in selection.keep.items() if row.values.get(name) not in values)
    if problem := problem_of(row, selection):
        return problem
    key = row.said(selection.thoughts).key
    if key in seen:
        return REPEATED
    seen.add(key)
    return ""


def kept(rows: list[Row], selection: Selection) -> list[Row]:
    seen: set = set()
    return [row for row in rows if not _why(row, selection, seen)]


def left_out(rows: list[Row], selection: Selection) -> dict[str, int]:
    seen: set = set()
    return dict(Counter(why for row in rows if (why := _why(row, selection, seen))))


def _values(rows: list[Row], selection: Selection, column: str) -> list[dict]:
    """How many rows each value would bring, with everything else as it is chosen."""
    others = {name: values for name, values in selection.keep.items() if name != column}
    brought = Counter(row.values[column] for row in kept(rows, replace(selection, keep=others)))
    every = Counter(row.values[column] for row in rows)
    chosen = selection.keep.get(column)
    return [
        {"name": name, "rows": count, "examples": brought[name], "kept": chosen is None or name in chosen}
        for name, count in sorted(every.items(), key=lambda entry: (-entry[1], entry[0]))
    ]


def main_of(rows: list[Row], sorting: list[Facet]) -> str:
    """The column that the hills stand for: the first one whose few values are words. Empty without one."""
    for facet in sorting:
        values = {row.values[facet.column] for row in rows} - {""}
        if facet.named and not facet.judges and 2 <= len(values) <= MOST_HILLS:
            return facet.column
    return ""


def _kind(why: str, sorting: list[Facet]) -> str:
    """What the page says of a row left out: the reason in one word."""
    facet = next((facet for facet in sorting if facet.column == why), None)
    if facet:
        return FAILED if facet.good else YOURS
    return {TOO_LONG: LONG, REPEATED: AGAIN}.get(why, UNUSABLE)


def _short(text: str) -> str:
    text = text.strip()
    return text if len(text) <= SHOWN_CHARS else f"{text[:SHOWN_CHARS].rstrip()}…"


def shown(rows: list[Row], sorting: list[Facet], selection: Selection) -> list[dict]:
    """A few rows kept and a few left out for each value of the main column, in the order they were read.
    Each text is cut: a page shows how the rows look, not all that they hold."""
    main, seen, taken, found = main_of(rows, sorting), set(), Counter(), []
    each = SHOWN_EACH if main else SHOWN_ALL
    for row in rows:
        why = _why(row, selection, seen)
        place = (row.values.get(main, ""), bool(why))
        said = row.said(selection.thoughts)
        if said is None or taken[place] == each:
            continue
        taken[place] += 1
        thought = THOUGHT.match(row.whole.messages[-1].text)
        answer = without_thoughts(said.messages[-1].text)
        other = row.row.get("rejected")
        found.append(
            {
                "id": row.place,
                "message": _short(next((m.text for m in reversed(said.messages) if m.role == "user"), "")),
                "answer": _short(answer),
                "thought": _short(re.sub(r"</?\w+>", "", thought.group())) if thought else "",
                "rejected": _short(without_thoughts(other)) if isinstance(other, str) else "",
                "tokens": said.tokens,
                "kind": _kind(why, sorting) if why else "",
                "why": why,
                "values": row.values,
            }
        )
    return found


def told(rows: list[Row], sorting: list[Facet], selection: Selection, lost: int) -> dict:
    """What the page shows of a settled selection. `lost` rows were too long even to be read."""
    found = kept(rows, selection)
    thinks = sum(row.whole is not row.plain for row in rows)
    either = {
        name: len(kept(rows, replace(selection, thoughts=keeps)))
        for name, keeps in (("without", False), ("with", True))
    }
    out = left_out(rows, selection)
    out[TOO_LONG] = out.get(TOO_LONG, 0) + lost
    over = sum(row.said(selection.thoughts).answer > WRITTEN_ANSWER_TOKENS for row in found)
    return {
        "read": len(rows) + lost,
        "examples": len(found),
        "tokens": selection.tokens,
        "limits": [
            {"tokens": limit, "examples": len(kept(rows, replace(selection, tokens=limit)))}
            for limit in LIMITS
        ],
        "thoughts": {"kept": selection.thoughts, "rows": thinks, **either} if thinks else None,
        "columns": [
            {
                "name": facet.column,
                "judges": facet.judges,
                "sure": bool(facet.good),
                "values": _values(rows, selection, facet.column),
            }
            for facet in sorting
        ],
        "main": main_of(rows, sorting),
        "asks": asked_of(sorting, selection.keep),
        "rows": shown(rows, sorting, selection),
        "left_out": [
            {"why": why, "kind": _kind(why, sorting), "rows": count}
            for why, count in sorted(out.items(), key=lambda entry: -entry[1])
            if count
        ],
        "shortened": sum(row.longest >= selection.tokens for row in found),
        "answers_cut": over,
        "answer_tokens": WRITTEN_ANSWER_TOKENS,
    }
