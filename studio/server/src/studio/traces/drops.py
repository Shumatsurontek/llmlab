"""What the person dropped: read once by code, masked, and kept on this Mac until they delete it."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from studio import catalogue
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import (
    LEAST_TEST,
    MAX_CONVERSATIONS,
    MAX_MASKED_WORDS,
    MAX_TRACE_DROPS,
    MAX_TRACE_FILES,
    TRAIN_TOKENS,
)
from studio.traces import lengths, names, privacy, share, terms
from studio.traces.conversation import Conversation
from studio.traces.formats import read_file

REAL, MASKED = "conversations.jsonl", "masked.jsonl"
SYSTEM_TOKENS_GUESSED = 40
MIN_WORD_CHARS = 2
FIRST_MESSAGE_CHARS = 160
CONVERSATIONS_PER_PAGE = 100
TEST_SIZES = (100, 150, 300)
USUAL_CHOICES = {"rated": "good_or_unrated", "answers": "every", "test": 150}
_changing = threading.Lock()


def _date(value: str) -> str:
    """The same form for every source, so that dates can be put in order. Empty when it isn't a date."""
    try:
        at = (
            datetime.fromtimestamp(float(value) / (1000 if float(value) > 1e11 else 1), UTC)
            if value.replace(".", "", 1).isdigit()
            else datetime.fromisoformat(value.replace("Z", "+00:00"))
        )
        at = at if at.tzinfo else at.replace(tzinfo=UTC)
        return at.astimezone(UTC).isoformat(timespec="milliseconds")
    except (ValueError, OverflowError, OSError):
        return ""


def _masked(conversation: Conversation, words: tuple[str, ...], *, find_names: bool) -> dict:
    hidden, pieces, counts = privacy.mask(conversation, words, find_names=find_names)
    kinds = [
        " ".join(f"<{piece['kind']}>" if "kind" in piece else piece["text"] for piece in parts)
        for parts in pieces
    ]
    said = [
        f"{message.role} {normalise(kind)}"
        for message, kind in zip(hidden.messages, kinds, strict=True)
        if message.role != "system"
    ]
    tokens = lengths.count([message.text for message in hidden.messages], catalogue.DEFAULT_MODEL)
    return {
        "id": hidden.id,
        "at": _date(hidden.at),
        "rated": hidden.rated,
        "written_by": hidden.written_by,
        "person": hidden.person,
        "source": hidden.source,
        "problem": hidden.problem,
        "counts": dict(counts),
        "same": "\n".join(said),
        "messages": [
            {
                "role": message.role,
                "text": message.text,
                "tokens": count,
                "pieces": [
                    {"text": piece["instead"], "kind": piece["kind"]} if "kind" in piece else piece
                    for piece in parts
                ],
            }
            for message, count, parts in zip(hidden.messages, tokens, pieces, strict=True)
        ],
    }


def _write(path: Path, rows: list[dict]) -> None:
    partial = path.with_suffix(".partial")
    with open(partial, "w", encoding="utf-8", opener=_private) as out:
        out.writelines(dumps(row) + "\n" for row in rows)
    partial.replace(path)


def _private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as held:
        return [json.loads(line) for line in held]


def known(connection: sqlite3.Connection, drop_id: str) -> dict:
    row = connection.execute("SELECT * FROM traces WHERE id = ?", (drop_id,)).fetchone()
    if row is None:
        raise StudioError("These conversations are no longer here")
    return {**row, "files": json.loads(row["files"]), "words": json.loads(row["words"])}


def records(paths: Paths, drop_id: str) -> list[dict]:
    """The masked conversations, each with the group it falls in."""
    found = _read(paths.traces / drop_id / MASKED)
    share.group(found, SYSTEM_TOKENS_GUESSED)
    return found


def add_file(
    connection: sqlite3.Connection,
    paths: Paths,
    path: Path,
    name: str,
    *,
    drop_id: str | None,
    only_whole: bool,
) -> dict:
    """Reads one file, alone or with those already dropped. Nothing is kept when it can't be read."""
    reading = read_file(path, name, only_whole=only_whole)
    if not reading.conversations:
        raise StudioError(f"There is no conversation in {name}")
    with _changing:
        held = known(connection, drop_id) if drop_id else None
        if held is None and len(listed(connection)) >= MAX_TRACE_DROPS:
            raise Refused(f"The studio keeps {MAX_TRACE_DROPS} imports. Delete one first.")
        if held is not None and held["project"]:
            raise Refused("These conversations already made a use case. Start a new import.")
        files = held["files"] if held else []
        if len(files) >= MAX_TRACE_FILES:
            raise Refused(f"An import holds at most {MAX_TRACE_FILES} files")
        own = drop_id or uuid.uuid4().hex[:12]
        folder = paths.traces / own
        real = _read(folder / REAL) if held else []
        masked = _read(folder / MASKED) if held else []
        taken = {row["id"] for row in real}
        new = [
            {
                **conversation.as_dict(),
                "id": f"{len(files) + 1}/{conversation.id}" if conversation.id in taken else conversation.id,
            }
            for conversation in reading.conversations
        ]
        if len(real) + len(new) > MAX_CONVERSATIONS:
            raise Refused(f"An import holds at most {MAX_CONVERSATIONS:,} conversations. Export fewer days.")
        words, by_model = tuple(held["words"]) if held else (), names.available()
        masked += [_masked(Conversation.from_dict(row), words, find_names=by_model) for row in new]
        paths.traces.mkdir(mode=0o700, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        _write(folder / REAL, real + new)
        _write(folder / MASKED, masked)
        files.append(
            {
                "name": name,
                "bytes": path.stat().st_size,
                "format": reading.format,
                "conversations": len(new),
                "fields": reading.fields,
                "not_used": reading.not_used,
            }
        )
        with transaction(connection):
            connection.execute(
                """INSERT INTO traces VALUES (?, ?, '[]', '', ?)
                   ON CONFLICT (id) DO UPDATE SET files = excluded.files""",
                (own, dumps(files), now()),
            )
    return report(connection, paths, own)


def listed(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute("SELECT id, files, project, created_at FROM traces ORDER BY created_at DESC")
    return [{**row, "files": json.loads(row["files"])} for row in rows.fetchall()]


def hide(connection: sqlite3.Connection, paths: Paths, drop_id: str, word: str) -> dict:
    """Masks a word the person noticed, in every conversation where it appears."""
    word = " ".join(word.split())
    with _changing:
        held = known(connection, drop_id)
        if held["project"]:
            raise Refused("These conversations already made a use case. Edit its examples instead.")
        if len(word) < MIN_WORD_CHARS:
            raise StudioError(f"Choose at least {MIN_WORD_CHARS} characters")
        if word.casefold() in {known.casefold() for known in held["words"]}:
            raise Refused("This word is already masked")
        if len(held["words"]) >= MAX_MASKED_WORDS:
            raise Refused(f"At most {MAX_MASKED_WORDS} words can be added")
        words, folder = (*held["words"], word), paths.traces / drop_id
        by_model, count, changed = names.available(), 0, []
        for row, before in zip(_read(folder / REAL), _read(folder / MASKED), strict=True):
            conversation = Conversation.from_dict(row)
            if not any(word.casefold() in message.text.casefold() for message in conversation.messages):
                changed.append(before)
                continue
            after = _masked(conversation, words, find_names=by_model)
            count += after["counts"].get("word", 0) > before["counts"].get("word", 0)
            changed.append(after)
        if not count:
            raise StudioError(
                f"“{word}” is in no conversation as a whole word. Invented words can't be masked."
            )
        _write(folder / MASKED, changed)
        with transaction(connection):
            connection.execute("UPDATE traces SET words = ? WHERE id = ?", (dumps(words), drop_id))
    return {"masked_in": count, **report(connection, paths, drop_id)}


def report(connection: sqlite3.Connection, paths: Paths, drop_id: str) -> dict:
    held, found = known(connection, drop_id), records(paths, drop_id)
    usable = [record for record in found if record["group"] == share.USABLE]
    details = Counter()
    for record in found:
        details.update(record["counts"])
    written = Counter(record["written_by"] for record in usable if record["written_by"])
    return {
        **held,
        "conversations": len(found),
        "groups": {name: sum(record["group"] == name for record in found) for name in share.GROUPS},
        "unreadable": dict(
            Counter(record["problem"] for record in found if record["problem"]).most_common(5)
        ),
        "details": [
            {
                "kind": kind,
                "label": privacy.LABELS[kind],
                "found": details[kind],
                "sure": privacy.HOW_SURE.get(kind, privacy.BY_FORM),
            }
            for kind in privacy.LABELS
            if details[kind] or kind == "name"
        ],
        "names_found_by_model": names.available(),
        "names_measured": {"found": names.FOUND, "tried": names.TRIED},
        "rated": dict(Counter(record["rated"] or "unrated" for record in usable)),
        "written_by": dict(written.most_common()),
        "terms": terms.of(written),
        "most_tokens": TRAIN_TOKENS,
        "tokens_exact": lengths.exact(catalogue.DEFAULT_MODEL),
        "test_sizes": [
            size for size in (LEAST_TEST, 50, *TEST_SIZES) if size <= max(LEAST_TEST, len(usable) // 3)
        ],
        "usual": USUAL_CHOICES,
    }


def page(paths: Paths, drop_id: str, *, group: str, after: int) -> dict:
    kept = [record for record in records(paths, drop_id) if record["group"] == group]
    kept.sort(key=lambda record: record["at"], reverse=True)

    def first(record: dict) -> str:
        said = next((m["text"] for m in record["messages"] if m["role"] == "user"), "")
        return " ".join(said.split())[:FIRST_MESSAGE_CHARS]

    return {
        "total": len(kept),
        "rows": [
            {
                "id": record["id"],
                "first": first(record) or record["problem"],
                "turns": sum(message["role"] != "system" for message in record["messages"]),
                "rated": record["rated"],
                "at": record["at"],
                "details": sum(record["counts"].values()),
            }
            for record in kept[after : after + CONVERSATIONS_PER_PAGE]
        ],
    }


def conversation(paths: Paths, drop_id: str, conversation_id: str) -> dict:
    """What the page shows of one conversation. The real details never leave the server."""
    record = next((r for r in records(paths, drop_id) if r["id"] == conversation_id), None)
    if record is None:
        raise StudioError("This conversation is not in the import")
    answers = set(share.answers_in(record["messages"]))
    return {
        **{name: record[name] for name in ("id", "at", "rated", "written_by", "problem", "group", "counts")},
        "messages": [
            {
                "role": message["role"],
                "pieces": message["pieces"],
                "answer": place in answers,
                "fits": place in answers and share.fits(record, place, SYSTEM_TOKENS_GUESSED),
            }
            for place, message in enumerate(record["messages"])
        ],
    }


def system_tokens(system: str) -> int:
    return lengths.count([system], catalogue.DEFAULT_MODEL)[0] if system else SYSTEM_TOKENS_GUESSED


def shares(
    paths: Paths,
    drop_id: str,
    *,
    rated: str,
    answers: str,
    test: int,
    system: str,
    learnt: Callable[[str], bool],
) -> share.Shares:
    return share.split(
        records(paths, drop_id),
        rated=rated,
        answers=answers,
        test=test,
        system_tokens=system_tokens(system),
        learnt=learnt,
    )


def delete(connection: sqlite3.Connection, paths: Paths, drop_id: str) -> None:
    """Deletes the conversations. A use case made from them keeps its own masked examples and test."""
    with _changing:
        known(connection, drop_id)
        shutil.rmtree(paths.traces / drop_id)
        with transaction(connection):
            connection.execute("DELETE FROM traces WHERE id = ?", (drop_id,))
