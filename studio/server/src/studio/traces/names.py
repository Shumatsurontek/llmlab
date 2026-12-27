"""Names of people, found by the language model that comes with macOS, and by the words around them.

Nothing leaves the Mac. `tests/test_traces.py` measures how many it finds on 60 messages written for that.
"""

from __future__ import annotations

import re
import sys


def in_words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


LETTER = r"[^\W\d_]"
WORD = rf"{LETTER}[\w'\u2019-]*"
CAPITAL = r"(?-i:[^\W\d_a-zß-öø-ÿ])[\w'\u2019-]*"
FULL = rf"{CAPITAL}(?:[ ]{CAPITAL}){{0,3}}"
LOOSE = rf"{WORD}(?:[ ]{CAPITAL}|[ ]{WORD}(?=\s*(?:[,.!?\n]|$)))?"
SAYS_NAME = (
    rf"(?:my name is|my name's|name's|je m['\u2019]appelle|mon nom est)\s+(?P<name>{LOOSE})",
    rf"(?:mr|mrs|ms|miss|dr|madame|monsieur|mme|mlle|mademoiselle|docteur)\.?\s+(?P<name>{FULL})",
    rf"(?:^|[\n.!?]\s*)(?:hello|hi|hey|dear|thanks|thank you|bonjour|bonsoir|salut|cher|chère|merci|coucou)"
    rf"\s+(?P<name>{FULL})(?=\s*[,.!?:\n]|\s*$)",
    rf"(?:regards|cheers|sincerely|best|signed|cordialement|bien à vous|à bientôt|bises)[ ]*[,.\n]\s*"
    rf"(?P<name>{FULL})\s*(?:$|\n)",
    rf"(?:i['\u2019]m|i am|this is|je suis|ici)\s+(?P<name>{CAPITAL}(?:[ ]{CAPITAL}){{1,3}})",
)
PATTERNS = tuple(re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in SAYS_NAME)
TITLES = re.compile(
    r"^(?:mr|mrs|ms|miss|dr|madame|monsieur|mme|mlle|mademoiselle|docteur)\.?\s+", re.IGNORECASE
)
NOT_NAMES = in_words(
    """
    a all an and again any are back but everyone for guys here how i in it je la le les merci my no
    not ok sir so still sorry support team that the there this to tous toutes très un une very vous
    we what when where who why yes you your monday tuesday wednesday thursday friday saturday sunday
    lundi mardi mercredi jeudi vendredi samedi dimanche siri google claude chatgpt madame monsieur
    beaucoup bien pour d'avance
    """
)
MIN_CHARS = 2
FOUND, TRIED, FALSE_ALARMS = 31, 41, 1


def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import NaturalLanguage  # noqa: F401
    except ImportError:
        return False
    return True


def _by_the_model(text: str) -> list[str]:
    import NaturalLanguage as language

    found: list[str] = []
    tagger = language.NLTagger.alloc().initWithTagSchemes_([language.NLTagSchemeNameType])
    tagger.setString_(text)
    held = text.encode("utf-16-le")

    def keep(tag, place, _stop) -> None:
        if tag == language.NLTagPersonalName:
            start, end = 2 * place.location, 2 * (place.location + place.length)
            found.append(held[start:end].decode("utf-16-le", errors="ignore"))

    tagger.enumerateTagsInRange_unit_scheme_options_usingBlock_(
        (0, len(held) // 2),
        language.NLTokenUnitWord,
        language.NLTagSchemeNameType,
        language.NLTaggerOmitPunctuation | language.NLTaggerOmitWhitespace | language.NLTaggerJoinNames,
        keep,
    )
    return found


def _by_the_words_around(text: str) -> list[str]:
    return [match["name"] for pattern in PATTERNS for match in pattern.finditer(text)]


def _clean(name: str) -> str:
    return TITLES.sub("", name.strip(" .,;:!?'\u2019\"\n")).strip()


def _holds(name: str, word: str) -> bool:
    return name != word and re.search(rf"(?<!\w){re.escape(word)}(?!\w)", name) is not None


def said_as_a_name(texts: list[str], word: str) -> bool:
    """ "My name is Emma": someone is called so in this conversation, whatever the word means elsewhere."""
    return any(_clean(name).casefold() == word for text in texts for name in _by_the_words_around(text))


def people(texts: list[str], shown: frozenset[str] = frozenset()) -> list[str]:
    """The names in one conversation, longest first. A name found once is known in all its messages. `shown`
    holds, in lower case, the words that the person says are nobody's name. One of them stays masked where
    someone is called so, or where it is part of a longer name that is still masked."""
    found = {_clean(name) for text in texts for name in (*_by_the_model(text), *_by_the_words_around(text))}
    kept = {
        name
        for name in found
        if len(name) >= MIN_CHARS and not all(word.casefold() in NOT_NAMES for word in name.split())
    }
    for word in sorted(shown, key=len, reverse=True):
        if any(_holds(name.casefold(), word) for name in kept) or said_as_a_name(texts, word):
            continue
        kept = {name for name in kept if name.casefold() != word}
    parts = {part for name in kept for part in name.split() if len(part) > MIN_CHARS and part[0].isupper()}
    parts = {part for part in parts if part.casefold() not in NOT_NAMES}
    return sorted(kept | parts, key=lambda name: (-len(name), name))
