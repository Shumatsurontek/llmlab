"""One masked name at a time: what it hides, and the person's word that it is nobody's name.

`reveal` is the only place where a real detail goes to the page. It holds one name, after one click, and the
other details in its excerpts stay masked. It is never logged, saved, or given to Claude.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from studio.config import Paths
from studio.db import dumps, transaction
from studio.errors import Refused, StudioError
from studio.limits import MAX_SHOWN_WORDS
from studio.traces import drops, names, privacy
from studio.traces.conversation import Conversation

EXCERPTS, EXCERPT_CHARS = 3, 60
NOT_A_NAME = "This word is not masked as a name"


@dataclass(frozen=True, kw_only=True)
class Place:
    """One message that holds the name, and where it would show again in it."""

    text: str
    mask: privacy.Mask
    free: list[privacy.Found]


def _mask(conversation: Conversation, held: dict, shown: frozenset[str]) -> privacy.Mask:
    return privacy.Mask(
        conversation.id,
        [message.text for message in conversation.messages],
        tuple(held["words"]),
        find_names=names.available(),
        only=None,
        shown=shown,
    )


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def _changeable(held: dict) -> None:
    if held["origin"]:
        raise Refused("A public dataset keeps its names")
    if held["project"]:
        raise Refused("These conversations already made a use case. Start a new import to change this.")


def _with(folder: Path, word: str) -> Iterator[Conversation]:
    for row in drops.rows_of(folder / drops.REAL):
        conversation = Conversation.from_dict(row)
        if any(word in _plain(message.text) for message in conversation.messages):
            yield conversation


def _name_at(folder: Path, held: dict, conversation: str, message: int, piece: int) -> str:
    row = next((row for row in drops.rows_of(folder / drops.REAL) if row["id"] == conversation), None)
    if row is None:
        raise StudioError("This conversation is not in the import")
    found = Conversation.from_dict(row)
    if message >= len(found.messages):
        raise StudioError(NOT_A_NAME)
    pieces = _mask(found, held, drops.shown_words(held["shown"])).pieces(found.messages[message].text)
    if piece >= len(pieces) or pieces[piece].get("kind") != "name":
        raise StudioError(NOT_A_NAME)
    return " ".join(pieces[piece]["text"].split())


def _look(folder: Path, held: dict, word: str) -> tuple[dict, list[Place]]:
    """How often the name is masked, how often it would show again, and why it would not elsewhere."""
    now = drops.shown_words(held["shown"]) - {word}
    counts = {"conversations": 0, "times": 0, "free": 0, "changed": 0, "said": 0, "longer": 0}
    places = []
    for conversation in _with(folder, word):
        texts = [message.text for message in conversation.messages]
        before, after = _mask(conversation, held, now), _mask(conversation, held, now | {word})
        here = []
        for text in texts:
            masked = [
                found
                for found in before.places(text)
                if found.kind == "name" and _plain(text[found.start : found.end]) == word
            ]
            still = after.places(text)
            free = [f for f in masked if not any(f.start < s.end and s.start < f.end for s in still)]
            counts["times"] += len(masked)
            counts["changed"] += len(free)
            here.append((len(masked), Place(text=text, mask=after, free=free)))
        if not any(masked for masked, _ in here):
            continue
        counts["conversations"] += 1
        shows = [place for _, place in here if place.free]
        counts["free"] += bool(shows)
        if shows:
            places.append(shows[0])
        else:
            counts["said" if names.said_as_a_name(texts, word) else "longer"] += 1
    return counts, places


def _excerpt(place: Place) -> list[dict]:
    """The words around the name. What is masked near it stays masked, and is never cut in the middle."""
    real = place.free[0]
    cuts = [*place.mask.places(place.text), *place.free]
    start, end = max(0, real.start - EXCERPT_CHARS), min(len(place.text), real.end + EXCERPT_CHARS)
    for cut in cuts:
        start = cut.end if cut.start < start < cut.end else start
        end = cut.start if cut.start < end < cut.end else end
    pieces, at, free = [], 0, {found.start for found in place.free}
    for piece in place.mask.pieces(place.text):
        begins, at = at, at + len(piece["text"])
        if "kind" in piece:
            if start <= begins and at <= end:
                pieces.append({"text": piece["instead"], "kind": piece["kind"]})
            continue
        edges = [begins, at]
        edges += [edge for found in place.free for edge in (found.start, found.end) if begins <= edge <= at]
        edges = sorted({min(max(edge, start), end) for edge in edges if start < at and begins < end})
        pieces += [
            {"text": place.text[a:b], **({"real": True} if a in free else {})}
            for a, b in pairwise(edges)
            if a < b
        ]
    before = [{"text": "… "}] if start else []
    return [*before, *pieces, *([{"text": " …"}] if end < len(place.text) else [])]


def reveal(
    connection: sqlite3.Connection,
    paths: Paths,
    drop_id: str,
    *,
    conversation: str,
    message: int,
    piece: int,
) -> dict:
    """The one name masked at this place, and what would show if it were nobody's."""
    held, folder = drops.known(connection, drop_id), paths.traces / drop_id
    _changeable(held)
    name = _name_at(folder, held, conversation, message, piece)
    counts, places = _look(folder, held, _plain(name))
    different = {
        _plain(place.text[place.free[0].start :][:EXCERPT_CHARS]): place for place in reversed(places)
    }
    shows = [place for place in places if place in different.values()][:EXCERPTS]
    return {"name": name, **counts, "excerpts": [_excerpt(place) for place in shows]}


def change(connection: sqlite3.Connection, paths: Paths, drop_id: str, word: str, *, show: bool) -> dict:
    """Shows one word again because the person says it is nobody's name, or masks it again. Everything is made
    again from the real text, so masking it again gives back the same invented names."""
    word = " ".join(word.split())
    plain, folder = _plain(word), paths.traces / drop_id
    with drops.changing:
        held = drops.known(connection, drop_id)
        _changeable(held)
        already = plain in drops.shown_words(held["shown"])
        if show and len(word) < drops.MIN_WORD_CHARS:
            raise StudioError(f"Choose at least {drops.MIN_WORD_CHARS} characters")
        if show == already:
            raise Refused("This word already shows" if show else "This word is already masked")
        if show and len(held["shown"]) >= MAX_SHOWN_WORDS:
            raise Refused(f"At most {MAX_SHOWN_WORDS} words can be shown again")
        if show:
            counts, places = _look(folder, held, plain)
            if not counts["times"]:
                raise StudioError(NOT_A_NAME)
            if not places:
                raise Refused("This word would show nowhere: someone is called so in each conversation")
        others = [one for one in held["shown"] if _plain(one) != plain]
        after = [*others, word] if show else others
        touched = {conversation.id: conversation for conversation in _with(folder, plain)}
        drops.write_rows(
            folder / drops.MASKED,
            [
                drops.masked(
                    drop_id,
                    touched[row["id"]],
                    tuple(held["words"]),
                    find_names=names.available(),
                    only=None,
                    shown=drops.shown_words(after),
                )
                if row["id"] in touched
                else row
                for row in drops.rows_of(folder / drops.MASKED)
            ],
        )
        with transaction(connection):
            connection.execute("UPDATE traces SET shown = ? WHERE id = ?", (dumps(after), drop_id))
    return drops.report(connection, paths, drop_id)
