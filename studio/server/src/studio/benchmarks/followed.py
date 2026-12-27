"""Whether an answer follows a rule that code can check. The rules, and the way each one is read, are those of
IFEval (Zhou et al., 2023): `tests/test_benchmarks.py` keeps verdicts of its own program to compare with."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

FENCES = ("```json", "```Json", "```JSON", "```")
FIXED_ANSWERS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
STOPS_A_WORD = frozenset(".,?!'\"")
WORD = re.compile(r"\w+")


def _enough(found: int, relation: str, wanted: int) -> bool:
    assert relation in ("less than", "at least"), f"{relation!r} is not a way to compare"
    return found < wanted if relation == "less than" else found >= wanted


def _keywords(answer: str, *, keywords: list[str]) -> bool:
    return all(re.search(keyword, answer, re.IGNORECASE) for keyword in keywords)


def _frequency(answer: str, *, keyword: str, relation: str, frequency: int) -> bool:
    return _enough(len(re.findall(keyword.strip(), answer, re.IGNORECASE)), relation, frequency)


def _forbidden(answer: str, *, forbidden_words: list[str]) -> bool:
    return not any(re.search(rf"\b{word}\b", answer, re.IGNORECASE) for word in forbidden_words)


def _letters(answer: str, *, letter: str, let_relation: str, let_frequency: int) -> bool:
    return _enough(answer.lower().count(letter.lower()), let_relation, let_frequency)


def _words(answer: str, *, relation: str, num_words: int) -> bool:
    return _enough(len(WORD.findall(answer)), relation, num_words)


def _paragraphs(answer: str, *, num_paragraphs: int) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", answer)
    if any(not part.strip() for part in parts[1:-1]):
        return False
    return sum(bool(part.strip()) for part in parts) == num_paragraphs


def _first_word(answer: str, *, num_paragraphs: int, nth_paragraph: int, first_word: str) -> bool:
    parts = answer.split("\n\n")
    written = sum(bool(part.strip()) for part in parts)
    if nth_paragraph > written or not parts[nth_paragraph - 1].strip():
        return False
    start = parts[nth_paragraph - 1].split()[0].lstrip("'").lstrip('"')
    word = start[: next((at for at, letter in enumerate(start) if letter in STOPS_A_WORD), len(start))]
    return written == num_paragraphs and word.lower() == first_word.lower()


def _placeholders(answer: str, *, num_placeholders: int) -> bool:
    return len(re.findall(r"\[.*?\]", answer)) >= num_placeholders


def _postscript(answer: str, *, postscript_marker: str) -> bool:
    shapes = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}
    return re.search(shapes.get(postscript_marker, postscript_marker.lower()), answer.lower()) is not None


def _bullets(answer: str, *, num_bullets: int) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", answer, re.MULTILINE)
    return len(stars) + len(re.findall(r"^\s*-.*$", answer, re.MULTILINE)) == num_bullets


def _one_of(answer: str) -> bool:
    return any(fixed in answer for fixed in FIXED_ANSWERS)


def _highlights(answer: str, *, num_highlights: int) -> bool:
    once = [part for part in re.findall(r"\*[^\n\*]*\*", answer) if part.strip("*").strip()]
    twice = [
        part
        for part in re.findall(r"\*\*[^\n\*]*\*\*", answer)
        if part.removeprefix("**").removesuffix("**").strip()
    ]
    return len(once) + len(twice) >= num_highlights


def _sections(answer: str, *, section_spliter: str, num_sections: int) -> bool:
    return len(re.split(rf"\s?{section_spliter.strip()}\s?\d+\s?", answer)) - 1 >= num_sections


def _json(answer: str) -> bool:
    text = answer.strip()
    for fence in FENCES:
        text = text.removeprefix(fence)
    try:
        json.loads(text.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def _title(answer: str) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", answer))


def _two(answer: str) -> bool:
    parts = answer.split("******")
    if any(not part.strip() for part in parts[1:-1]):
        return False
    written = [part.strip() for part in parts if part.strip()]
    return len(written) == 2 and written[0] != written[1]


def _repeats(answer: str, *, prompt_to_repeat: str) -> bool:
    return answer.strip().lower().startswith(prompt_to_repeat.strip().lower())


def _ends(answer: str, *, end_phrase: str) -> bool:
    return answer.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def _quoted(answer: str) -> bool:
    text = answer.strip()
    return len(text) > 1 and text[0] == text[-1] == '"'


def _no_comma(answer: str) -> bool:
    return "," not in answer


RULES: dict[str, tuple[str, Callable[..., bool]]] = {
    "keywords:existence": ("A word is missing", _keywords),
    "keywords:frequency": ("A word isn't used the right number of times", _frequency),
    "keywords:forbidden_words": ("It uses a forbidden word", _forbidden),
    "keywords:letter_frequency": ("A letter isn't used the right number of times", _letters),
    "length_constraints:number_words": ("Not the right number of words", _words),
    "length_constraints:number_paragraphs": ("Not the right number of paragraphs", _paragraphs),
    "length_constraints:nth_paragraph_first_word": ("A paragraph starts with another word", _first_word),
    "detectable_content:number_placeholders": ("Too few blanks to fill in", _placeholders),
    "detectable_content:postscript": ("No postscript", _postscript),
    "detectable_format:number_bullet_lists": ("Not the right number of points", _bullets),
    "detectable_format:constrained_response": ("None of the allowed answers", _one_of),
    "detectable_format:number_highlighted_sections": ("Too few highlighted parts", _highlights),
    "detectable_format:multiple_sections": ("Too few sections", _sections),
    "detectable_format:json_format": ("Not JSON", _json),
    "detectable_format:title": ("No title", _title),
    "combination:two_responses": ("Not two answers", _two),
    "combination:repeat_prompt": ("It doesn't repeat the request first", _repeats),
    "startend:end_checker": ("It ends with other words", _ends),
    "startend:quotation": ("Not between quotes", _quoted),
    "punctuation:no_comma": ("It uses a comma", _no_comma),
}


def broken(answer: str, rules: list[dict]) -> list[str]:
    """The rules that this answer breaks, in words. An empty answer breaks them all."""
    found = []
    for entry in rules:
        told, follows = RULES[entry["rule"]]
        if not answer.strip() or not follows(
            answer, **{name: value for name, value in entry.items() if name != "rule"}
        ):
            found.append(told)
    return list(dict.fromkeys(found))
