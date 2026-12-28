"""Answers that end with a number, as in a calculation. The code reads the number, no model judges."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from studio.errors import StudioError
from studio.forms.looks import Group, Look, Looks, Mark

METRICS = frozenset({"success", "right_form", "right_content"})
OPTIONS = {"marker"}
MOST_MARKER_CHARS = 40
NUMBER = r"[-+]?[$€£]?\s?\d[\d,]*(?:\.\d+)?"
ANY_NUMBER = re.compile(rf"(?<![\w.]){NUMBER}")
LAST_LINE = re.compile(rf"^(?P<marker>[^\d\n]*?)\s*(?P<number>{NUMBER})$")
WRONG_NUMBER = "Wrong number"
NOT_AS_AGREED = "Right number, not written as agreed"

LOOKS = {
    "rule": 1,
    "groups": (
        Group(
            id="number",
            name="Number",
            questions="questions",
            looks=(
                Look(
                    name="number_in_any_form",
                    title="Right number, however it's written",
                    short="However it's written",
                    knows=True,
                ),
                Look(name="number_right", title="Right number, as agreed", short="As agreed", knows=False),
            ),
        ),
        Group(
            id="form",
            name="All answers",
            looks=(Look(name="number_given", title="A number, as agreed", short="As agreed", knows=False),),
        ),
    ),
    "known": "number_in_any_form",
    "agreed": ("number_right",),
    "things": "right numbers",
    "no_sign": "No sign that it finds the right number more often",
    "written": "As agreed",
    "generous": "the last number of the answer only has to be the right one",
}


def value_of(text: str) -> Decimal | None:
    try:
        return Decimal(re.sub(r"[\s,$€£]", "", text))
    except InvalidOperation:
        return None


def last_line(answer: str) -> str:
    return next((line.strip() for line in reversed(answer.splitlines()) if line.strip()), "")


def last_number(answer: str) -> Decimal | None:
    found = ANY_NUMBER.findall(answer)
    return value_of(found[-1]) if found else None


def marker_of(answers: list[str]) -> str | None:
    """What every one of these answers writes before its final number, or None when they don't agree."""
    found = [LAST_LINE.match(last_line(answer)) for answer in answers]
    if not found or not all(found):
        return None
    markers = {match["marker"].strip() for match in found}
    if len(markers) != 1:
        return None
    marker = markers.pop()
    alone = all(len(answer.strip().splitlines()) == 1 for answer in answers)
    return marker if len(marker) <= MOST_MARKER_CHARS and (marker or alone) else None


def written(answer: str, marker: str) -> Decimal | None:
    """The number of an answer written as agreed: after the marker on the last line, or all alone."""
    line = last_line(answer) if marker else answer.strip()
    if not line.startswith(marker):
        return None
    left = line[len(marker) :].strip()
    return value_of(left) if re.fullmatch(NUMBER, left) else None


def grammar(marker: str) -> str:
    number = 'number ::= "-"? [0-9] [0-9,]{0,18} ("." [0-9]{1,8})?\n'
    if not marker:
        return f"root ::= number\n{number}"
    quoted = marker.replace("\\", "\\\\").replace('"', '\\"')
    first = re.escape(marker[0]) if marker[0] in "]\\^-" else marker[0]
    return f'root ::= line{{0,60}} "{quoted} " number\nline ::= [^{first}\\n] [^\\n]* "\\n"\n{number}'


def build(options: dict) -> dict:
    unknown = set(options) - OPTIONS
    marker = options.get("marker")
    if unknown or not isinstance(marker, str):
        raise StudioError("The number form has one option, `marker`, which can be an empty text")
    agreed = f"No last line with {marker} and the number" if marker else "Not a number alone"

    def problems(question: str, answer: str) -> list[str]:
        return [] if written(answer, marker) is not None else [agreed]

    def right(reference: str) -> Decimal:
        found = written(reference, marker)
        assert found is not None, f"the right answer has no number as agreed: {reference[-60:]!r}"
        return found

    def settled(reference: str, answer: str) -> bool:
        return written(answer, marker) == right(reference)

    def score(rows: list[dict]) -> dict:
        assert rows, "a score needs at least one answer"
        verdicts, formed, content = [], 0, 0
        for row in rows:
            number, given = right(row["reference"]), written(row["answer"], marker)
            as_agreed = row["finished"] and given is not None
            found = row["finished"] and last_number(row["answer"]) == number
            formed += as_agreed
            content += found
            passed = as_agreed and given == number
            why = "Cut by the length limit" if not row["finished"] else WRONG_NUMBER
            why = NOT_AS_AGREED if found and not passed else why
            verdicts.append({"passed": passed, "why": [] if passed else [why], "share": float(passed)})
        return {
            "metrics": {
                "success": sum(verdict["share"] for verdict in verdicts) / len(rows),
                "right_form": formed / len(rows),
                "right_content": content / len(rows),
            },
            "verdicts": verdicts,
        }

    def grade(reference: str, answer: str, finished: bool) -> dict[str, bool]:
        given = written(answer, marker) if finished else None
        return {
            "number_in_any_form": last_number(answer) == right(reference),
            "number_right": given is not None and given == right(reference),
            "number_given": given is not None,
        }

    def mark(reference: str, answer: str, finished: bool) -> Mark:
        found = grade(reference, answer, finished)
        if found["number_right"]:
            return Mark(right=True)
        return Mark(right=None, note="right number") if found["number_in_any_form"] else Mark(right=False)

    return {
        "looks": Looks(grade=grade, mark=mark, **LOOKS),
        "problems": problems,
        "notices": lambda rows: [],
        "shown": str.strip,
        "score": score,
        "content": lambda row: row["passed"] or NOT_AS_AGREED in row["why"],
        "settled": settled,
        "same_request": lambda reference, answer: False,
    }
