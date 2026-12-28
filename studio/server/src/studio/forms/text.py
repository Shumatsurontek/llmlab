"""Answers in plain text, free or chosen from a list, with a limit on their length."""

from __future__ import annotations

import re
from collections import Counter

from studio.errors import StudioError
from studio.forms.looks import Group, Look, Looks, Mark

METRICS = frozenset({"success", "meaning", "right_content", "right_form"})
OPTIONS = {"one_of", "most_words"}
FREQUENT_SHARE = 0.4


LOOKS = {
    "rule": 1,
    "groups": (
        Group(
            id="value",
            name="Value",
            questions="messages",
            looks=(
                Look(
                    name="value_in_any_form",
                    title="Right value, however it's written",
                    short="However it's written",
                    knows=True,
                ),
                Look(name="value_right", title="Right value, alone", short="Alone", knows=False),
            ),
        ),
        Group(
            id="form",
            name="All answers",
            looks=(
                Look(name="value_allowed", title="One of the values", short="One of the values", knows=False),
            ),
        ),
    ),
    "known": "value_in_any_form",
    "agreed": ("value_right",),
    "things": "right values",
    "no_sign": "No sign that it finds the right value more often",
    "written": "Alone, as agreed",
    "generous": "the right value only has to be named somewhere in the answer, and no other one",
}


def _plain(value: str) -> str:
    return " ".join(value.casefold().split())


def build(options: dict) -> dict:
    unknown = set(options) - OPTIONS
    if unknown:
        raise StudioError(f"The text form has no option {sorted(unknown)}")
    choices, most = options.get("one_of"), options.get("most_words")
    if choices is not None and (len(choices) < 2 or len({_plain(c) for c in choices}) != len(choices)):
        raise StudioError("`one_of` needs at least two different values")
    if most is not None and most < 1:
        raise StudioError("`most_words` is at least 1")
    allowed = None if choices is None else {_plain(choice) for choice in choices}

    def problems(question: str, answer: str) -> list[str]:
        found = [] if answer.strip() else ["The answer is empty"]
        if allowed is not None and _plain(answer) not in allowed:
            found.append(f"Not one of the {len(allowed)} values")
        if most is not None and len(answer.split()) > most:
            found.append(f"More than {most} words")
        return found

    def notices(rows: list[dict]) -> list[str]:
        if allowed is None:
            return []
        used = Counter(_plain(row["answer"]) for row in rows)
        often = [(value, n / len(rows)) for value, n in used.items() if n / len(rows) > FREQUENT_SHARE]
        return [
            *(f"{value} is in {share:.0%} of the answers" for value, share in often),
            *(f"No example answers {choice}" for choice in choices or () if _plain(choice) not in used),
        ]

    def settled(reference: str, answer: str) -> bool | None:
        same = _plain(reference) == _plain(answer)
        return same if allowed is not None or same else None

    def same_request(reference: str, answer: str) -> bool:
        return False

    def said(reference: str, answer: str) -> bool:
        """The right value is named somewhere in the answer, and no other value is."""
        named = [c for c in allowed or () if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", _plain(answer))]
        return named == [_plain(reference)]

    def content(row: dict) -> bool:
        return row["finished"] and said(row["reference"], row["answer"])

    def score(rows: list[dict]) -> dict:
        assert rows, "a score needs at least one answer"
        assert all(row["meaning"] is not None for row in rows), "every answer in text is compared or judged"
        verdicts = []
        for row in rows:
            why = problems(row["question"], row["answer"])
            if not row["finished"]:
                why = ["Cut by the length limit", *why]
            formed = not why
            if row["meaning"] < 1:
                wrong = "The meaning is wrong" if allowed is None else "Wrong label"
                broken = [f"Breaks rule {rule}" for rule in row["broken"]] if row.get("broken") else []
                why = [*why, *(broken or [wrong if row["meaning"] == 0 else "The meaning is unclear"])]
            verdicts.append(
                {"passed": not why, "why": why, "share": row["meaning"] if formed else 0.0, "formed": formed}
            )
        formed_count = sum(verdict.pop("formed") for verdict in verdicts)
        found = [content(row) for row in rows if allowed]
        return {
            "metrics": {
                "success": sum(verdict["share"] for verdict in verdicts) / len(rows),
                "meaning": sum(row["meaning"] for row in rows) / len(rows),
                "right_form": formed_count / len(rows),
                **({"right_content": sum(found) / len(rows)} if allowed else {}),
            },
            "verdicts": verdicts,
        }

    def grade(reference: str, answer: str, finished: bool) -> dict[str, bool]:
        assert allowed is not None, "only answers from a list are graded without a reader"
        return {
            "value_in_any_form": said(reference, answer),
            "value_right": finished and settled(reference, answer) is True,
            "value_allowed": finished and not problems("", answer),
        }

    def mark(reference: str, answer: str, finished: bool) -> Mark:
        found = grade(reference, answer, finished)
        if found["value_right"]:
            return Mark(right=True)
        return Mark(right=None, note="right value") if found["value_in_any_form"] else Mark(right=False)

    return {
        "looks": None if allowed is None else Looks(grade=grade, mark=mark, **LOOKS),
        "problems": problems,
        "notices": notices,
        "shown": str.strip,
        "score": score,
        "content": None if allowed is None else content,
        "settled": settled,
        "same_request": same_request,
    }
