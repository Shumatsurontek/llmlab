"""Finds private details and replaces each by an invented one, the same all through a conversation.

A pattern finds what has a form. Names have none: `names.py` finds most of them, never all.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace

from studio.traces import names
from studio.traces.conversation import Conversation, Message

LABELS = {
    "secret": "Passwords and keys",
    "email": "Emails",
    "card": "Card numbers",
    "iban": "Bank accounts",
    "phone": "Phone numbers",
    "address": "Addresses",
    "order": "Order numbers",
    "folder": "Names in folder paths",
    "name": "Names",
    "word": "Words you added",
}
BY_FORM, CAN_MISS, BY_YOU = "By their form", "Misses some, read a few", "Every time they appear"
HOW_SURE = {"name": CAN_MISS, "address": CAN_MISS, "secret": CAN_MISS, "word": BY_YOU}
STREETS_FR = "rue|avenue|av\\.|boulevard|bd|place|chemin|impasse|allée|allées|quai|route|cours|square"
STREETS_EN = "street|st|road|rd|avenue|ave|lane|ln|drive|dr|court|ct|boulevard|blvd|way|terrace|close"
PATTERNS = (
    ("secret", r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
    (
        "secret",
        r"\b(?:sk-(?:ant-|proj-|or-)?[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}"
        r"|xox[abeoprs]-[\w-]{10,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{30,}|ya29\.[\w-]{20,}|hf_\w{20,}"
        r"|lsv2_\w{10,}|(?:sk|rk|pk)_(?:live|test)_\w{10,}|npm_\w{20,}|SG\.[\w-]{10,}\.[\w-]{10,}"
        r"|eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*)",
    ),
    ("secret", r"(?i:\bbearer\s+)(?P<value>[\w.~+/=-]{16,})"),
    (
        "secret",
        r"(?i:\b[\w-]*(?:password|passwd|passphrase|secret|api[_ -]?key|access[_ -]?key|token|mot de passe"
        r"|mdp|pwd)\b[\"']?\s*(?:is|est|:|=)\s*[\"']?)(?P<value>[^\s\"',;]{4,})",
    ),
    ("secret", r"(?<=://)(?P<value>[^\s/:@]+:[^\s/@]+)(?=@)"),
    ("email", r"\b[\w.+%-]+@[\w-]+(?:\.[\w-]+)+\b"),
    ("iban", r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    ("card", r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.])"),
    ("phone", r"(?<![\w.+])\+\d{1,3}[ .-]?(?:\(0\)[ ]?)?\(?\d{1,4}\)?(?:[ .-]?\d{2,4}){2,5}(?!\d)"),
    ("phone", r"(?<![\w.])0[1-9](?:[ .-]?\d{2}){4}(?!\d)"),
    ("phone", r"(?<![\w.])\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)"),
    ("phone", r"(?<![\w.])0\d{3,4}[ ]\d{3}[ ]?\d{3,4}(?!\d)"),
    (
        "address",
        rf"\b\d{{1,4}}(?:[ ]?(?:bis|ter|[a-dA-D]))?,?[ ](?i:{STREETS_FR})[ ][^\n,;.!?]{{2,50}}"
        r"(?:,?[ ]\d{5}(?:[ ][^\W\d_][\w'\u2019-]*(?:[ -][A-Z][\w'\u2019-]*)*)?)?",
    ),
    (
        "address",
        rf"\b\d{{1,5}}[ ](?:[A-Z][\w'\u2019-]*[ ]){{1,4}}(?i:{STREETS_EN})\b\.?"
        r"(?:,?[ ][A-Z][\w'\u2019 -]{2,30})?(?:,?[ ](?:[A-Z]{2}[ ]\d{5}|[A-Z]{1,2}\d[A-Z\d]?[ ]\d[A-Z]{2}))?",
    ),
    ("order", r"(?<!\w)#[ ]?(?P<value>[A-Z]{0,4}-?\d{4,12})\b"),
    (
        "order",
        r"(?i:\b(?:order|commande|invoice|facture|ticket|parcel|colis|tracking)\b"
        r"[ ]*(?:number|num[ée]ro|no\.?|n°|nº)?[ ]*:?[ ]*)"
        r"(?P<value>(?=[A-Z\d-]*\d{3})[A-Z\d][A-Z\d-]{4,24})\b",
    ),
    ("folder", r"(?:/Users/|/home/|\\Users\\)(?P<value>[^/\\\s\"'<>:]+)"),
)
COMPILED = tuple((kind, re.compile(pattern, re.DOTALL)) for kind, pattern in PATTERNS)
FIRST_NAMES = names.in_words(
    """
    Alix Andrea Ariel Billie Camille Charlie Dominique Eden Elia Gaby Inès Jamie Jules Kim Lou Mael
    Marin Maxime Morgan Nour Noa Robin Sacha Sam Taylor
    """
)
LAST_NAMES = names.in_words(
    """
    Arnaud Bailey Benoit Carter Dumas Ellis Faure Garnier Hughes Jensen Keller Lambert Marchand
    Novak Olsen Perrin Quinn Renard Silva Turner Vidal Weber
    """
)
STREET_NAMES = ("des Tilleuls", "du Moulin", "des Écoles", "de la Fontaine", "du Stade")
CARD_LENGTHS = range(13, 20)


@dataclass(frozen=True, kw_only=True)
class Found:
    start: int
    end: int
    kind: str


def _luhn(digits: str) -> bool:
    doubled = [int(digit) * (2 if place % 2 else 1) for place, digit in enumerate(reversed(digits))]
    return sum(value - 9 if value > 9 else value for value in doubled) % 10 == 0


def _iban(text: str) -> bool:
    joined = text.replace(" ", "")
    turned = "".join(str(int(char, 36)) for char in joined[4:] + joined[:4])
    return int(turned) % 97 == 1


def _is_real(kind: str, text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    if kind == "card":
        return len(digits) in CARD_LENGTHS and _luhn(digits)
    return kind != "iban" or _iban(text)


def _by_form(text: str, only: frozenset[str] | None) -> Iterator[Found]:
    for kind, pattern in COMPILED:
        if only is not None and kind not in only:
            continue
        for match in pattern.finditer(text):
            start, end = match.span("value") if "value" in pattern.groupindex else match.span()
            if _is_real(kind, text[start:end]):
                yield Found(start=start, end=end, kind=kind)


def _candidates(
    text: str,
    people: list[str],
    words: tuple[str, ...],
    known: dict[str, str],
    only: frozenset[str] | None,
) -> Iterator[Found]:
    for word in words:
        for match in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE):
            yield Found(start=match.start(), end=match.end(), kind="word")
    yield from _by_form(text, only)
    for value, kind in known.items():
        for match in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text):
            yield Found(start=match.start(), end=match.end(), kind=kind)
    for name in people:
        flags = 0 if name[0].isupper() and " " not in name else re.IGNORECASE
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags):
            yield Found(start=match.start(), end=match.end(), kind="name")


def find(
    text: str,
    people: list[str],
    words: tuple[str, ...],
    known: dict[str, str],
    only: frozenset[str] | None,
) -> list[Found]:
    """In the order of the text. Where two overlap, the first of the list above wins, and grows if needed."""
    kept: list[Found] = []
    for found in _candidates(text, people, words, known, only):
        if not any(found.start < other.end and other.start < found.end for other in kept):
            kept.append(found)
    return sorted(kept, key=lambda found: found.start)


def _number(*parts: str) -> int:
    return int(hashlib.sha256("\0".join(parts).encode()).hexdigest(), 16)


def _digits(text: str, seed: int) -> str:
    """The same form with other digits, so that the text still looks like itself. A number stays a number."""
    changed, left = [], seed
    for char in text:
        if char.isdigit():
            left, digit = divmod(left, 9)
            first = not any(done.isdigit() for done in changed)
            char = str((int(char) + 1 + digit) % 10)
            char = "7" if first and char == "0" else char
        changed.append(char)
    return "".join(changed)


def _invented(kind: str, text: str, seed: int) -> str:
    first, last = FIRST_NAMES[seed % len(FIRST_NAMES)], LAST_NAMES[seed // 97 % len(LAST_NAMES)]
    if kind == "secret":
        return "[SECRET]"
    if kind == "word":
        return "[HIDDEN]"
    if kind == "email":
        return f"{first}.{last}@example.com".casefold()
    if kind == "card":
        return "0000 0000 0000 0000"
    if kind == "iban":
        return "FR00 0000 0000 0000 0000 0000 000"
    if kind == "phone":
        return f"06 39 98 {seed // 7 % 100:02d} {seed // 700 % 100:02d}"
    if kind == "address":
        return f"{1 + seed % 90} rue {STREET_NAMES[seed // 90 % len(STREET_NAMES)]}"
    if kind == "folder":
        return "someone"
    if kind == "order":
        return _digits(text, seed)
    return " ".join([first, last][: len(text.split())])


class Mask:
    """The replacements of one conversation. What is found once is replaced in every message, so an answer
    agrees with its question. A first name keeps the same invented one, alone or with a last."""

    def __init__(
        self,
        conversation: str,
        texts: list[str],
        words: tuple[str, ...],
        *,
        find_names: bool,
        only: frozenset[str] | None,
        shown: frozenset[str] = frozenset(),
    ) -> None:
        self._conversation, self._words, self._only = conversation, words, only
        self._people = names.people(texts, shown) if find_names else []
        self._known = {
            text[found.start : found.end]: found.kind for text in texts for found in _by_form(text, only)
        }
        self._first = {}
        for name in self._people:
            for place, part in enumerate(name.split()):
                self._first.setdefault(part.casefold(), place == 0)

    def _name(self, text: str) -> str:
        """Each part has its own invented one, so that "Camille Roy" and "Camille" stay the same person."""
        parts = []
        for part in text.split():
            seed = _number(self._conversation, "name", part.casefold())
            pool = FIRST_NAMES if self._first.get(part.casefold(), True) else LAST_NAMES
            parts.append(pool[seed % len(pool)])
        return " ".join(parts)

    def places(self, text: str) -> list[Found]:
        return find(text, self._people, self._words, self._known, self._only)

    def pieces(self, text: str) -> list[dict]:
        """The text cut where something is replaced, for the page to show both."""
        pieces, at = [], 0
        for found in self.places(text):
            if found.start > at:
                pieces.append({"text": text[at : found.start]})
            real = text[found.start : found.end]
            seed = _number(self._conversation, found.kind, " ".join(real.casefold().split()))
            new = self._name(real) if found.kind == "name" else _invented(found.kind, real, seed)
            pieces.append({"text": real, "kind": found.kind, "instead": new})
            at = found.end
        if at < len(text):
            pieces.append({"text": text[at:]})
        return pieces


def mask(
    conversation: Conversation,
    words: tuple[str, ...],
    *,
    find_names: bool,
    only: frozenset[str] | None = None,
    shown: frozenset[str] = frozenset(),
) -> tuple[Conversation, list[list[dict]], Counter]:
    """The masked conversation, the pieces of each message, and how many details of each kind. `only` names
    the kinds to look for. Without it, all of them. `shown` are words that the
    person says are nobody's name."""
    texts = [message.text for message in conversation.messages]
    hidden = Mask(conversation.id, texts, words, find_names=find_names, only=only, shown=shown)
    pieces = [hidden.pieces(text) for text in texts]
    counts = Counter(piece["kind"] for message in pieces for piece in message if "kind" in piece)
    messages = tuple(
        Message(role=message.role, text="".join(piece.get("instead", piece["text"]) for piece in parts))
        for message, parts in zip(conversation.messages, pieces, strict=True)
    )
    return replace(conversation, messages=messages), pieces, counts
