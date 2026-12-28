"""What to know about these rows before learning from them. Rules on the rows read, never a model."""

from __future__ import annotations

import re
import sys
from collections import Counter

from studio.hub import LANGUAGES
from studio.traces import privacy

BLANK = re.compile(r"\{\{[^{}\n]{1,60}\}\}|\[(?:[A-Z][A-Z0-9]*[ _-]?){1,5}\](?!\()|<[A-Z][A-Z_]{2,30}>")
PRIVATE = {"email": "an email", "phone": "a phone number", "card": "a card number", "iban": "a bank account"}
READ_FOR_LANGUAGE = 200
LEAST_CHARS = 12
MIXED_SHARE = 0.1
FEW = 500
RARE = 0.02
CRUDE_SHARE = 0.01
CRUDE = re.compile(
    r"(?<!\w)(?:fuck\w*|motherfuck\w*|shit\w*|bullshit|bitch\w*|bastards?|asshole\w*|dickhead\w*|cunts?|"
    r"god\s?damn\w*|damn|goddam|whores?|sluts?|nigg\w+|fag\w*|porn\w*|sex|sexual\w*|sexy|nudes?|nsfw|hentai|"
    r"escorts?|rape[ds]?|rapist|milf|dildo\w*|xxx|suicid\w+|merde\w*|putain\w*|putes?|salopes?|connards?|"
    r"connasses?|encul\w+|bordel|bites?(?=\W+(?:de|à|dans))|niquer?|sexe|sexuel\w*|viol(?:er|é|ée)?)(?!\w)",
    re.IGNORECASE,
)


def part_of(part: int, whole: int, what: str, one: str, several: str) -> str:
    """A share in words: "1 message in 4 has", "2 rows in 3 are". Never said to be all when it is not."""
    assert 0 < part <= whole, f"{part} of {whole} is not a share"
    share = part / whole
    if share > 0.9:
        return f"{'Every' if part == whole else 'Nearly every'} {what} {one}"
    if share > 0.58:
        return f"{'2' if share < 0.71 else '3'} {what}s in {'3' if share < 0.71 else '4'} {several}"
    return f"1 {what} in {round(1 / share)} {one}"


def blank_in(text: str) -> str:
    """The first place to fill, that a model would copy as it is."""
    match = BLANK.search(text)
    return match.group() if match else ""


def blanks(each: list[str], what: str) -> str:
    """`each` holds the first blank of every text, or nothing."""
    found = [blank for blank in each if blank]
    if len(found) < max(1, RARE * len(each)):
        return ""
    usual = Counter(found).most_common(1)[0][0]
    return f"{part_of(len(found), len(each), what, 'has', 'have')} a blank to fill, like {usual}"


def private_in(text: str) -> frozenset[str]:
    """The kinds of personal detail that this text seems to hold."""
    return frozenset(place.kind for place in privacy.find(text, [], (), {}, frozenset(PRIVATE)))


def private(each: list[frozenset[str]]) -> str:
    found = Counter(kind for kinds in each for kind in sorted(kinds))
    kinds = [kind for kind, count in found.most_common(2) if count >= max(1, RARE * len(each))]
    if not kinds:
        return ""
    said = f"Some rows hold what looks like {' or '.join(PRIVATE[kind] for kind in kinds)}"
    return f"{said}. Emails are replaced when you take them" if "email" in kinds else said


def is_crude(text: str) -> bool:
    """A list of words, not a reading: it misses some, and it stops some that are harmless."""
    return CRUDE.search(text) is not None


def crude(each: list[bool]) -> str:
    found = sum(each)
    if found < max(1, CRUDE_SHARE * len(each)):
        return ""
    return f"{part_of(found, len(each), 'row', 'has', 'have')} a crude word"


def languages(texts: list[str]) -> list[str]:
    """The languages that these texts are written in, the most used first, read by macOS on this Mac."""
    if sys.platform != "darwin":
        return []
    try:
        import NaturalLanguage as language
    except ImportError:
        return []
    long = [text for text in texts if len(text) >= LEAST_CHARS][:READ_FOR_LANGUAGE]
    seen = Counter(str(language.NLLanguageRecognizer.dominantLanguageForString_(text)) for text in long)
    return [
        LANGUAGES.get(code.split("-")[0], code)
        for code, count in seen.most_common()
        if count >= MIXED_SHARE * len(long)
    ]
