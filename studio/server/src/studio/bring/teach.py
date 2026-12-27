"""What some rows would teach a model, whatever they come from: Hugging Face, a file or conversations.

Every number is counted, on different examples when all the rows were read. Nothing here reaches the network.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property

from studio_gpu.train import WHOLE_TOKENS

from studio.bring import counts, watch
from studio.bring.counts import Counted
from studio.checks import normalise
from studio.forms.number import last_line
from studio.traces import usecase

ROWS_OF_EACH = 6
MIXED_ROWS = 24
SHOWN_CHARS = 420
RARE_IS_ENOUGH, RARE_IS_LITTLE = 50, 10
UNEVEN = 0.7
MOSTLY_ONE = 0.95
GOOD, FAIR, POOR = "good", "fair", "poor"
EASY = "Easy to check"
CALLS_SHARE = 0.2
JSON_SHARE = 0.9
TOO_LONG = "It is too long"
WORDS_AT_MOST = int(WHOLE_TOKENS * 0.7) // 100 * 100
JUDGED = "A judge on this Mac reads each answer."
NOTHING = "These columns hold nothing to learn"
A_SUBJECT = "type"
LABELLED = (usecase.LABELS, usecase.MANY_LABELS)
A_LABEL, A_LENGTH, SOME_STEPS, SOME_CALLS, A_TOOL = (
    "label",
    "answer length",
    "number of steps",
    "number of calls",
    "tool",
)


@dataclass(frozen=True, kw_only=True)
class Read:
    """One row as this answer would teach it. What is found in its words is found once, however many times
    the person changes the selection."""

    message: str
    asked: str
    answer: str
    marked: tuple[str, str] | None = None
    said: tuple[str, str] | None = None
    about: str = ""

    @property
    def shown(self) -> tuple[str, str]:
        """What a page may show: hidden words are marked there, and invented in what is learned."""
        return self.marked or (self.message, self.answer)

    @cached_property
    def key(self) -> tuple[str, str]:
        """Two rows with the same one teach the same thing."""
        return self.said or (normalise(self.asked), normalise(self.answer))

    @cached_property
    def blanks(self) -> tuple[str, str]:
        return watch.blank_in(self.message), watch.blank_in(self.answer)

    @cached_property
    def private(self) -> frozenset[str]:
        return watch.private_in(f"{self.message}\n{self.answer}")

    @cached_property
    def crude(self) -> bool:
        return watch.is_crude(f"{self.message}\n{self.answer}")


@dataclass(frozen=True, kw_only=True)
class Held:
    """The rows that can be learned. `every` says that no row of the source was left unread, and `labels` how
    many rows have each label when someone counted them all. `repeated` rows are no longer in `read`."""

    rows: list[Read]
    problems: list[str]
    read: int
    every: bool
    choices: bool = False
    labels: Counted | None = None
    repeated: int = 0

    @property
    def before(self) -> int:
        """The rows read, with those that repeat another one."""
        return self.read + self.repeated


def different(rows: list[Read]) -> list[Read]:
    """The first of each example: the same words with the same answer teach nothing twice."""
    seen: dict[tuple[str, str], Read] = {}
    for row in rows:
        seen.setdefault(row.key, row)
    return list(seen.values())


def _counted_labels(held: Held) -> usecase.Shape | None:
    """Labels that were counted on the whole are labels, even when the rows read show too few of each."""
    if held.labels is None or held.choices:
        return None
    names = [name for name, count in held.labels.values.items() if count]
    short = all(len(name) <= usecase.MOST_LABEL_CHARS for name in names)
    if len(names) < 2 or not short or held.labels.rows < usecase.EACH_LABEL_AT_LEAST * len(names):
        return None
    kind = usecase.LABELS if len(names) <= usecase.MOST_LABELS else usecase.MANY_LABELS
    every = tuple(sorted(names))
    return usecase.Shape(kind=kind, tools={}, values={}, labels=every, problem="", named=every)


def _shape(held: Held) -> tuple[usecase.Shape, list[Read], str | None]:
    """When some answers call tools and others don't, one kind is learned: the calls, unless they are few."""
    counted = _counted_labels(held)
    if counted is not None:
        return counted, held.rows, None
    calls = [row for row in held.rows if usecase.is_call(row.answer)]
    learned = "calls" if len(calls) >= CALLS_SHARE * len(held.rows) else "text"
    kept = calls if learned == "calls" else [row for row in held.rows if not usecase.is_call(row.answer)]
    shape = usecase.shape_of([row.answer for row in kept], [row.asked for row in kept])
    if shape.kind == usecase.CALLS and not shape.problem:
        kept = [replace(row, answer=usecase.in_form(shape, row.answer)) for row in kept]
    return shape, kept, learned if 0 < len(calls) < len(held.rows) else None


def _uneven(hills: list[tuple[str, int]]) -> str:
    """How often a model that always gives the same answer would be right, when that is too often."""
    name, top = hills[0]
    share = top / sum(count for _, count in hills)
    if share <= UNEVEN:
        return ""
    times = min(99, round(100 * share)) if len(hills) > 1 else 100
    return f"Uneven: always answering {name} would be right {times} times in 100."


def _labels_fit(hills: list[tuple[str, int]], use: str) -> tuple[str, str]:
    name, rarest = hills[-1]
    said = f"{rarest:,} example{'' if rarest == 1 else 's'}"
    uneven = _uneven(hills)
    if rarest < RARE_IS_LITTLE:
        why = f"Its rarest label, {name}, has only {said}: too few to learn it."
        return POOR, f"{uneven} {why}".strip()
    if uneven:
        return FAIR, uneven
    if rarest < RARE_IS_ENOUGH:
        return FAIR, f"Usable for {use}, but the rarest label, {name}, has {said}."
    kind = "label" if use == "sorting" else "answer"
    return GOOD, f"{EASY}. Each message has one {kind}, and the rarest has {said}."


def _too_many(hills: list[tuple[str, int]], counted: Counted, every: bool) -> tuple[list[str], str, str]:
    """The labels kept when there are more than the studio takes, how well they fit, and what is lost."""
    kept, most = usecase.most_common_labels(dict(hills)), usecase.MOST_LABELS
    first = f"It has {len(hills)} labels, and the studio takes {most} at most."
    if not kept:
        return [], POOR, first
    held = dict(hills)
    out = counted.rows - sum(held[name] for name in kept)
    among = f"its {counted.rows:,} examples" if counted.whole or every else f"the {counted.rows:,} rows read"
    rarest = held[kept[-1]]
    rare = f" The rarest one kept has {rarest:,}." if rarest < RARE_IS_ENOUGH else ""
    lost = f"The {most} most common are kept, and {out:,} of {among} are left out.{rare}"
    return kept, POOR if rarest < RARE_IS_LITTLE else FAIR, f"{first} {lost}"


def _labels(held: Held, rows: list[Read]) -> tuple[dict, Counted]:
    counted = held.labels or Counted(
        **{**vars(counts.of_values(row.answer for row in rows)), "whole": held.every}
    )
    hills = in_order(counted.values)
    yes_or_no = {name for name, _ in hills} == {"yes", "no"}
    sorts = not held.choices and not yes_or_no
    many = len(hills) > usecase.MOST_LABELS
    keeps, stop = [], ""
    if many:
        keeps, fit, why = _too_many(hills, counted, held.every)
        stop = "" if keeps else why
        counted = (
            replace(counted, values={name: counted.values[name] for name in keeps}) if keeps else counted
        )
    else:
        fit, why = _labels_fit(hills, "sorting" if sorts else "answering")
    size = len(keeps) or len(hills)
    says, learns = f"One of {len(hills)} labels", f"sort messages into {size} labels"
    if held.choices:
        says, learns = "The right choice", "choose the right answer"
        fit, why = GOOD, f"{EASY}: code compares each choice with the right one."
    elif yes_or_no:
        says, learns = "Yes or no", "answer yes or no"
    return {
        "kind": usecase.MANY_LABELS if many and not keeps else usecase.LABELS,
        "stop": stop,
        "goal": "sort" if sorts else "answer",
        "says": says,
        "title": "It has too many labels to sort" if stop else f"It would learn to {learns}",
        "fit": fit,
        "why": why,
        "keeps": keeps,
        "uneven": not held.choices and not many and bool(_uneven(hills)),
    }, counted


def in_order(values: dict[str, int]) -> list[tuple[str, int]]:
    return sorted(values.items(), key=lambda label: (-label[1], label[0]))


def _left_out(kept: int, held: Held, learned: str | None) -> str:
    """How many of the rows read can't be learned, and the main reason. Those too long have their own line."""
    problems = [problem for problem in held.problems if problem != TOO_LONG]
    lost = held.read - kept - (len(held.problems) - len(problems))
    if lost < max(1, watch.RARE * held.before):
        return ""
    told = watch.part_of(lost, held.before, "row", "is left out", "are left out")
    if lost > 2 * len(problems):
        return f"{told}: {'no tool' if learned == 'calls' else 'a tool'} is called"
    main = max(set(problems), key=problems.count)
    return f"{told}: {main[0].lower()}{main[1:]}"


def _too_long(held: Held) -> str:
    lost = held.problems.count(TOO_LONG)
    if lost < max(1, watch.RARE * held.before):
        return ""
    return watch.part_of(lost, held.before, "row", "is too long", "are too long")


def _is_json(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict | list)
    except (ValueError, RecursionError):
        return False


def _types(shape: usecase.Shape, rows: list[Read]) -> tuple[str, list[tuple[str, int]]]:
    """What the hills stand for, and the types of answer that the Data page counts, in their own order."""
    if shape.kind == usecase.TEXT and any(row.about for row in rows):
        return A_SUBJECT, in_order(Counter(usecase.type_of(shape, row.answer, row.about) for row in rows))
    held = Counter(usecase.kind_of_answer(shape, row.answer) for row in rows)
    stands, ordered = {
        usecase.TEXT: (A_LENGTH, usecase.LENGTHS),
        usecase.NUMBERS: (SOME_STEPS, usecase.STEPS),
    }.get(shape.kind, (SOME_CALLS, usecase.NUMBER_OF_CALLS) if shape.tools_in_message else (A_TOOL, ()))
    if not ordered:
        return stands, in_order(held)
    names = [name for _, name in ordered]
    return stands, [(name, held[name]) for name in (*names, *(set(held) - set(names))) if held[name]]


def _worked(rows: list[Read]) -> str:
    """Two parts of a dataset can hold the same problems, one with a question written before each step."""
    asking = sum("?" in "".join(row.answer.splitlines()[:-1]) for row in rows)
    return (
        "A question before each step, then a number" if asking > len(rows) / 2 else "The steps, then a number"
    )


def _taught(shape: usecase.Shape, rows: list[Read]) -> dict:
    """What these answers teach when they aren't labels, and whether code can check them."""
    size = sorted(len(row.answer) for row in rows)[len(rows) // 2]
    about = f"about {round(size, -1) or size:,} characters"
    if shape.kind == usecase.CALLS:
        many = len(shape.tools) > 1
        return {
            "goal": "call tools",
            "says": "One or more calls" if shape.tools_in_message else "A tool and its values",
            "title": f"It would learn to call {len(shape.tools)} tools"
            if many
            else "It would learn to call tools",
            "why": f"{EASY}: code compares each tool and every value.",
        }
    if shape.kind == usecase.NUMBERS:
        steps = sum("\n" in row.answer for row in rows) > len(rows) / 2
        return {
            "goal": "answer",
            "says": _worked(rows) if steps else "A number",
            "title": "It would learn to find the right number",
            "why": f"{EASY}: code compares each number.",
        }
    if sum(_is_json(row.answer) for row in rows) >= JSON_SHARE * len(rows):
        return {
            "goal": "extract",
            "says": "The details, as JSON",
            "title": "It would learn to extract details as JSON",
            "why": f"Each message has its details, in {about} of JSON. {JUDGED}",
        }
    return {
        "goal": "write",
        "says": "A written reply",
        "title": "It would learn to write an answer",
        "why": f"Each message has one written reply, of {about}. {JUDGED}",
    }


def nothing(problems: list[str]) -> dict:
    main = max(set(problems), key=problems.count) if problems else "None holds an answer"
    stop = f"No example can be used. {main}."
    if main == TOO_LONG:
        many = "Every example is" if set(problems) == {TOO_LONG} else "Its examples are"
        stop = f"{many} too long. The studio takes about {WORDS_AT_MOST:,} words, with the answer."
    return {
        **{"kind": "", "goal": "", "says": "Nothing to learn", "fit": POOR, "why": stop, "stop": stop},
        "title": NOTHING,
        **{
            "keeps": [],
            "uneven": False,
            "learned": None,
            "hills_are": "",
            "one_kind": True,
            "hills": [],
            "examples": [],
        },
        "counted": {"rows": 0, "whole": False},
        "watch": [],
    }


def answer_of(held: Held) -> tuple[dict, list[Read]]:
    """One thing that these rows can teach, and the rows that teach it."""
    if not held.rows:
        return nothing(held.problems), []
    shape, kept, learned = _shape(held)
    alone = (
        "" if held.labels and len(held.labels.values) > 1 else usecase.one_answer([r.answer for r in kept])
    )
    notes = [
        _too_long(held),
        watch.blanks([row.blanks[0] for row in kept], "message"),
        watch.blanks([row.blanks[1] for row in kept], "answer") if shape.kind == usecase.TEXT else "",
        _left_out(len(kept), held, learned),
    ]
    if shape.kind in LABELLED:
        said, held_by = _labels(held, kept)
        stands, hills = A_LABEL, in_order(held_by.values)
        counted = {"rows": held_by.rows, "whole": held_by.whole}
    else:
        said = {"kind": shape.kind, "stop": shape.problem, "fit": GOOD, "keeps": [], "uneven": False}
        said |= _taught(shape, kept)
        if shape.problem:
            said |= {"fit": POOR, "why": shape.problem}
        if alone:
            said |= {"title": NOTHING, "fit": POOR, "why": alone, "stop": alone}
        stands, hills = _types(shape, kept) if not shape.problem else ("", [])
        counted = {"rows": len(kept), "whole": held.every}
    top = max((count for _, count in hills), default=0)
    return {
        **said,
        "learned": learned,
        "hills_are": stands,
        "one_kind": top > MOSTLY_ONE * sum(count for _, count in hills) or len(hills) < 2,
        "hills": [{"name": name, "count": count} for name, count in hills],
        "counted": counted,
        "watch": [note for note in notes if note],
        "examples": _shown(kept, shape, {normalise(name) for name in said["keeps"]}) if hills else [],
    }, kept


def cut(text: str, most: int = SHOWN_CHARS) -> str:
    said = " ".join(text.split())
    return said if len(said) <= most else f"{said[:most].rsplit(' ', 1)[0]}…"


def result_of(answer: str) -> str:
    """The number at the end of a worked answer, without the sign that announces it."""
    return last_line(answer).lstrip("#*= ").strip() or answer


def prepared(held: Held) -> Held:
    """When every row was read, the same example counts once."""
    if not held.every:
        return held
    rows = different(held.rows)
    repeated = held.repeated + len(held.rows) - len(rows)
    return replace(held, rows=rows, read=len(rows) + len(held.problems), repeated=repeated)


def _shown(rows: Iterable[Read], shape: usecase.Shape, keeps: set[str]) -> list[dict]:
    """Some rows of every type, then some of each one, always the same. A sum shows its last line. Rows with
    a crude word are never put on a page."""
    seen: dict[str, int] = defaultdict(int)
    kept, clean = [], 0
    for row in rows:
        if keeps and normalise(row.answer) not in keeps:
            continue
        kind = row.answer if shape.kind in LABELLED else usecase.kind_of_answer(shape, row.answer)
        mixed = clean < MIXED_ROWS
        if (not mixed and seen[kind] >= ROWS_OF_EACH) or row.crude:
            continue
        seen[kind] += 1
        clean += 1
        message, answer = row.shown
        answer = result_of(answer) if shape.kind == usecase.NUMBERS else answer
        kept.append({"message": cut(message), "answer": cut(answer), "type": kind, "mixed": mixed})
    return kept


def size_of(rows: int, held: Held) -> dict:
    """How many examples there are to show, and what to say when some of them are the same."""
    unique = len(different(held.rows))
    repeats = len(held.rows) - unique
    note = ""
    if held.every and repeats:
        usable = len(held.rows)
        among = f"its {rows:,} examples" if usable == rows else f"the {usable:,} that can be learned"
        said = "Only " if unique < usable / 2 else ""
        note = f"{said}{unique:,} of {among} are different. The others repeat them."
    elif repeats > watch.RARE * max(1, held.read):
        note = f"{repeats:,} of the {held.read:,} rows read repeat another one"
    examples = unique if held.every else rows
    few = examples < watch.FEW
    return {"examples": examples, "few": few, "repeats": note}
