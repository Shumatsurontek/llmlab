"""Answers made only of emoji."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from studio.forms.looks import Group, Look, Looks, Mark

LOOP_RUN = 4
MAX_CYCLE = 5
MAX_EMOJI = 6
FREQUENT_SHARE = 0.05
FREQUENT_ALLOWED = ("✅", "❌")
SUM = re.compile(r"(?<![\d.,])(\d{1,4})\s*([+\-\u2212x\u00d7*])\s*(\d{1,4})(?![\d.,])")
KEYCAP_TAIL = "\ufe0f\u20e3"
VARIATION_SELECTOR_MISSING = "unqualified"
YES_NO = ("✅", "❌")
KEYCAP = re.compile("([0-9])\ufe0f?\u20e3")
WHOLE = re.compile(r"[0-9]+")


def _load() -> tuple[frozenset[str], frozenset[str]]:
    qualified, unqualified = set(), set()
    for line in Path(__file__).with_name("emoji-test.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        codepoints, rest = line.split(";", 1)
        text = "".join(chr(int(code, 16)) for code in codepoints.split())
        status = rest.split("#")[0].strip()
        if status in ("fully-qualified", "minimally-qualified"):
            qualified.add(text)
        elif status == VARIATION_SELECTOR_MISSING:
            unqualified.add(text)
    return frozenset(qualified), frozenset(unqualified)


QUALIFIED, UNQUALIFIED = _load()
LONGEST = max(map(len, QUALIFIED))


def split(text: str) -> tuple[list[str], str, int]:
    """The emoji found, every other visible character, and how many emoji lack their variation selector."""
    found, rest, incomplete, index = [], [], 0, 0
    while index < len(text):
        for size in range(min(LONGEST, len(text) - index), 0, -1):
            piece = text[index : index + size]
            if piece in QUALIFIED or piece in UNQUALIFIED:
                found.append(piece)
                incomplete += piece in UNQUALIFIED
                index += size
                break
        else:
            if not text[index].isspace():
                rest.append(text[index])
            index += 1
    return found, "".join(rest), incomplete


def shown(answer: str) -> str:
    """What the judge sees of an answer: its emoji and nothing else."""
    return "".join(split(answer)[0])


def _loops(emoji: list[str]) -> bool:
    run = 0
    previous = None
    for item in emoji:
        run = run + 1 if item == previous else 1
        previous = item
        if run >= LOOP_RUN:
            return True
    return any(
        len(emoji) >= 3 * size and emoji[-size:] == emoji[-2 * size : -size] == emoji[-3 * size : -2 * size]
        for size in range(2, MAX_CYCLE + 1)
    )


def _wrong_sum(question: str, emoji: list[str]) -> str | None:
    """The right result when the message holds one sum and the answer is another number."""
    sums = SUM.findall(question)
    digits = "".join(item[0] for item in emoji if item.endswith(KEYCAP_TAIL))
    if len(sums) != 1 or not digits.isdigit() or len(digits) != len(emoji):
        return None
    left, sign, right = int(sums[0][0]), sums[0][1], int(sums[0][2])
    result = left + right if sign == "+" else left - right if sign in "-\u2212" else left * right
    return None if int(digits) == result else str(result)


def _number(emoji: list[str]) -> int | None:
    digits = "".join("10" if item == "\U0001f51f" else item[0] for item in emoji)
    alone = all(item.endswith(KEYCAP_TAIL) or item == "\U0001f51f" for item in emoji)
    return int(digits) if emoji and alone and digits.isdigit() else None


def settled(reference: str, answer: str) -> bool | None:
    """Two numbers need no judge: they are equal or not. None when a reader has to decide."""
    right, given = _number(split(reference)[0]), _number(split(answer)[0])
    return None if right is None or given is None else right == given


def same_request(reference: str, answer: str) -> bool:
    return False


def notices(rows: list[dict]) -> list[str]:
    """Remarks on the whole set. rows: {question, answer}."""
    seen = Counter(item for row in rows for item in set(split(row["answer"])[0]))
    return [
        f"{item} is in {count / len(rows):.0%} of the answers"
        for item, count in seen.most_common(5)
        if count / len(rows) > FREQUENT_SHARE and item not in FREQUENT_ALLOWED
    ]


def _form(answer: str) -> list[str]:
    emoji, rest, incomplete = split(answer)
    found = []
    if not emoji:
        found.append("No emoji in the answer")
    if rest:
        found.append(f"Not only emoji: it also says “{rest[:20]}”")
    if incomplete:
        found.append("An emoji is malformed (missing variation selector)")
    if _loops(emoji):
        found.append("The answer repeats itself")
    return found


def problems(question: str, answer: str) -> list[str]:
    emoji = split(answer)[0]
    found = _form(answer)
    if len(emoji) > MAX_EMOJI:
        found.append(f"More than {MAX_EMOJI} emoji")
    result = _wrong_sum(question, emoji)
    if result is not None:
        found.append(f"Wrong sum: the result is {result}")
    return found


def score(rows: list[dict]) -> dict:
    """rows: {question, answer, finished, meaning}. `meaning` is the share of readings that found the right
    meaning, or None when nobody judged the row.

    Returns metrics between 0 and 1, and one verdict per row. `share` is what the row adds to the main metric.
    """
    assert rows, "a score needs at least one answer"
    judged = [row for row in rows if row["meaning"] is not None]
    assert len(judged) in (0, len(rows)), "either every answer is judged or none is"
    verdicts, used, only_count, clean = [], [], 0, 0
    for row in rows:
        emoji, rest, incomplete = split(row["answer"])
        only = bool(emoji) and not rest and not incomplete and row["finished"]
        loop = _loops(emoji)
        only_count += only
        clean += not loop
        used += emoji
        why = [] if only else _form(row["answer"]) or ["Cut by the length limit"]
        if loop and "The answer repeats itself" not in why:
            why.append("The answer repeats itself")
        meaning = 1.0 if row["meaning"] is None else row["meaning"]
        if meaning < 1:
            why.append("The meaning is wrong" if meaning == 0 else "The meaning is unclear")
        verdicts.append({"passed": not why, "why": why, "share": meaning if only else 0.0})
    meaning = {
        "success": sum(verdict["share"] for verdict in verdicts) / len(rows),
        "meaning": sum(row["meaning"] for row in judged) / len(rows),
    }
    return {
        "metrics": {
            **(meaning if judged else {}),
            "only_emoji": only_count / len(rows),
            "no_loop": clean / len(rows),
            "variety": len(set(used)) / len(used) if used else 0.0,
        },
        "verdicts": verdicts,
    }


def _numbers_in(text: str) -> set[int]:
    """Every whole number of the text, in digits or in keycap emoji."""
    return {int(found) for found in WHOLE.findall(KEYCAP.sub(r"\1", text).replace("\U0001f51f", "10"))}


def _grade(reference: str, answer: str, finished: bool) -> dict[str, bool]:
    graded = score([{"answer": answer, "finished": finished, "meaning": None}])
    found = {"only_emoji": graded["metrics"]["only_emoji"] == 1}
    if reference in YES_NO:
        found |= {"yes_no_given": answer in YES_NO, "yes_no_right": answer == reference}
    if _number(split(reference)[0]) is not None:
        found |= {
            "number_right": answer == reference,
            "number_in_any_form": _numbers_in(reference) <= _numbers_in(answer),
        }
    return found


def _mark(reference: str, answer: str, finished: bool) -> Mark | None:
    found = _grade(reference, answer, finished)
    if "yes_no_given" in found:
        if not found["yes_no_given"]:
            return Mark(right=None, note="no ✅ or ❌")
        return Mark(right=found["yes_no_right"])
    if "number_right" in found:
        if found["number_in_any_form"] and not found["number_right"]:
            return Mark(right=None, note="right number")
        return Mark(right=found["number_right"])
    return None


LOOKS = Looks(
    rule=1,
    groups=(
        Group(
            id="number",
            name="Numbers",
            questions="numbers",
            looks=(
                Look(
                    name="number_in_any_form",
                    title="Right number, however it's written",
                    short="However it's written",
                    knows=True,
                ),
                Look(
                    name="number_right",
                    title="Right number, written in emoji",
                    short="Written in emoji",
                    knows=False,
                ),
            ),
        ),
        Group(
            id="yes",
            name="Yes or no",
            questions="yes or no questions",
            silent="So nothing here says whether it knew the yes or no answers.",
            looks=(
                Look(name="yes_no_given", title="Answers with ✅ or ❌", short="✅ or ❌", knows=False),
                Look(name="yes_no_right", title="And it's the right one", short="The right one", knows=True),
            ),
        ),
        Group(
            id="form",
            name="All answers",
            looks=(Look(name="only_emoji", title="Only emoji", short="Only emoji", knows=False),),
        ),
    ),
    known="number_in_any_form",
    agreed=("number_right", "yes_no_given"),
    things="right numbers",
    no_sign="No sign that it knows more numbers",
    written="Written in emoji, as agreed",
    generous="the right number only has to appear somewhere in the answer",
    grade=_grade,
    mark=_mark,
)
