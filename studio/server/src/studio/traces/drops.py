"""What the person dropped: read once by code, masked, and kept on this Mac until they delete it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from studio_gpu.train import WHOLE_TOKENS

from studio import catalogue, measure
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
)
from studio.projects import list_projects
from studio.traces import columns, lengths, names, naming, privacy, share, terms
from studio.traces.conversation import Conversation
from studio.traces.formats import read_file

REAL, MASKED, DATASET = "conversations.jsonl", "masked.jsonl", "dataset.jsonl"
SYSTEM_TOKENS_GUESSED = 40
MIN_WORD_CHARS = 2
NAME_COMES_BACK, ITS_SHARE = 5, 50
SHORT_ANSWER_TOKENS = 40
FIRST_MESSAGE_CHARS = 160
CONVERSATIONS_PER_PAGE = 100
TEST_SIZES = (100, 150, 300)
PUBLIC_KINDS = frozenset({"secret", "email"})
USUAL_CHOICES = {"rated": "good_or_unrated", "answers": "every", "test": 150}
changing = threading.Lock()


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


def _same(drop_id: str, name: str) -> str:
    """Tells two masked names apart without holding either."""
    return hashlib.sha256(f"{drop_id}\0{' '.join(name.casefold().split())}".encode()).hexdigest()[:12]


def _hidden_piece(drop_id: str, piece: dict) -> dict:
    if "kind" not in piece:
        return piece
    same = {"same": _same(drop_id, piece["text"])} if piece["kind"] == "name" else {}
    return {"text": piece["instead"], "kind": piece["kind"], **same}


def masked(
    drop_id: str,
    conversation: Conversation,
    words: tuple[str, ...],
    *,
    find_names: bool,
    only: frozenset[str] | None,
    shown: frozenset[str] = frozenset(),
) -> dict:
    hidden, pieces, counts = privacy.mask(conversation, words, find_names=find_names, only=only, shown=shown)
    kinds = [
        " ".join(f"<{piece['kind']}>" if "kind" in piece else piece["text"] for piece in parts)
        for parts in pieces
    ]
    said = [
        f"{message.role} {normalise(kind)}"
        for message, kind in zip(hidden.messages, kinds, strict=True)
        if message.role != "system"
    ]
    tokens = lengths.most([message.text for message in hidden.messages])
    return {
        "id": hidden.id,
        "at": _date(hidden.at),
        "rated": hidden.rated,
        "written_by": hidden.written_by,
        "person": hidden.person,
        "source": hidden.source,
        "problem": hidden.problem,
        "part": hidden.part,
        "about": hidden.about,
        "counts": dict(counts),
        "same": "\n".join(said),
        "messages": [
            {
                "role": message.role,
                "text": message.text,
                "tokens": count,
                "pieces": [_hidden_piece(drop_id, piece) for piece in parts],
            }
            for message, count, parts in zip(hidden.messages, tokens, pieces, strict=True)
        ],
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    partial = path.with_suffix(".partial")
    with open(partial, "w", encoding="utf-8", opener=_private) as out:
        out.writelines(dumps(row) + "\n" for row in rows)
    partial.replace(path)


def _private(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def rows_of(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as held:
        return [json.loads(line) for line in held]


def known(connection: sqlite3.Connection, drop_id: str) -> dict:
    row = connection.execute("SELECT * FROM traces WHERE id = ?", (drop_id,)).fetchone()
    if row is None:
        raise StudioError("These conversations are no longer here")
    return {**row, **{name: json.loads(row[name]) for name in ("files", "words", "origin", "shown")}}


def records(paths: Paths, drop_id: str) -> list[dict]:
    """The masked conversations, each with the group it falls in."""
    found = rows_of(paths.traces / drop_id / MASKED)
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
    chosen: dict | None = None,
) -> dict:
    """Reads one file, alone or with those already dropped. Nothing is kept when it can't be read."""
    began = time.monotonic()
    reading = read_file(path, name, only_whole=only_whole, chosen=chosen)
    read_seconds = time.monotonic() - began
    if not reading.conversations:
        raise StudioError(f"There is no conversation in {name}")
    with changing:
        held = known(connection, drop_id) if drop_id else None
        if held is not None and held["origin"]:
            raise Refused("This import holds a dataset. Start a new import for your files.")
        if held is None and len(listed(connection)) >= MAX_TRACE_DROPS:
            raise Refused(f"The studio keeps {MAX_TRACE_DROPS} imports. Delete one first.")
        if held is not None and held["project"]:
            raise Refused("These conversations already made a use case. Start a new import.")
        files = held["files"] if held else []
        if len(files) >= MAX_TRACE_FILES:
            raise Refused(f"An import holds at most {MAX_TRACE_FILES} files")
        own = drop_id or uuid.uuid4().hex[:12]
        folder = paths.traces / own
        real = rows_of(folder / REAL) if held else []
        hidden = rows_of(folder / MASKED) if held else []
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
        shown, began = shown_words(held["shown"] if held else []), time.monotonic()
        hidden += [
            masked(own, Conversation.from_dict(row), words, find_names=by_model, only=None, shown=shown)
            for row in new
        ]
        paths.traces.mkdir(mode=0o700, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        write_rows(folder / REAL, real + new)
        write_rows(folder / MASKED, hidden)
        files.append(
            {
                "name": name,
                "bytes": path.stat().st_size,
                "format": reading.format,
                "conversations": len(new),
                "fields": reading.fields,
                "not_used": reading.not_used,
                "read_seconds": round(read_seconds, 3),
                "mask_seconds": round(time.monotonic() - began, 3),
            }
        )
        with transaction(connection):
            connection.execute(
                """INSERT INTO traces (id, files, words, project, created_at) VALUES (?, ?, '[]', '', ?)
                   ON CONFLICT (id) DO UPDATE SET files = excluded.files""",
                (own, dumps(files), now()),
            )
    return report(connection, paths, own)


def add_dataset(
    connection: sqlite3.Connection,
    paths: Paths,
    rows: list[Conversation],
    *,
    file: dict,
    origin: dict,
    read_seconds: float,
    before_keeping: Callable[[], None] = lambda: None,
) -> dict:
    """Keeps a sample of a public dataset. Its rows are already published, so only keys and addresses that
    should not be there are masked. A number in it stays the number it is."""
    if len(rows) > MAX_CONVERSATIONS:
        raise Refused(f"An import holds at most {MAX_CONVERSATIONS:,} conversations")
    with changing:
        if len(listed(connection)) >= MAX_TRACE_DROPS:
            raise Refused(f"The studio keeps {MAX_TRACE_DROPS} imports. Delete one first.")
        own, began = uuid.uuid4().hex[:12], time.monotonic()
        hidden = [masked(own, row, (), find_names=False, only=PUBLIC_KINDS) for row in rows]
        before_keeping()
        folder = paths.traces / own
        folder.mkdir(mode=0o700, parents=True)
        write_rows(folder / REAL, [row.as_dict() for row in rows])
        write_rows(folder / MASKED, hidden)
        write_rows(folder / DATASET, [{"id": origin["id"]}])
        kept = {
            **file,
            "conversations": len(rows),
            "read_seconds": round(read_seconds, 3),
            "mask_seconds": round(time.monotonic() - began, 3),
        }
        with transaction(connection):
            connection.execute(
                "INSERT INTO traces (id, files, words, project, created_at, origin) "
                "VALUES (?, ?, '[]', '', ?, ?)",
                (own, dumps([kept]), now(), dumps(origin)),
            )
    return report(connection, paths, own)


def listed(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute(
        "SELECT id, files, project, created_at, origin FROM traces ORDER BY created_at DESC"
    )
    return [{**row, **{name: json.loads(row[name]) for name in ("files", "origin")}} for row in rows]


def hide(connection: sqlite3.Connection, paths: Paths, drop_id: str, word: str) -> dict:
    """Masks a word the person noticed, in every conversation where it appears."""
    word = " ".join(word.split())
    with changing:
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
        only = PUBLIC_KINDS if held["origin"] else None
        by_model, count, changed = names.available() and only is None, 0, []
        for row, before in zip(rows_of(folder / REAL), rows_of(folder / MASKED), strict=True):
            conversation = Conversation.from_dict(row)
            if not any(word.casefold() in message.text.casefold() for message in conversation.messages):
                changed.append(before)
                continue
            after = masked(
                drop_id, conversation, words, find_names=by_model, only=only, shown=shown_words(held["shown"])
            )
            count += after["counts"].get("word", 0) > before["counts"].get("word", 0)
            changed.append(after)
        if not count:
            raise StudioError(
                f"“{word}” is in no conversation as a whole word. Invented words can't be masked."
            )
        write_rows(folder / MASKED, changed)
        with transaction(connection):
            connection.execute("UPDATE traces SET words = ? WHERE id = ?", (dumps(words), drop_id))
    return {"masked_in": count, **report(connection, paths, drop_id)}


def _calls(record: dict) -> set[str]:
    texts = (message["text"] for message in record["messages"] if message["role"] == "assistant")
    return {tool for text in texts if (tool := naming.tool_of(text))}


def shown_words(words: list[str]) -> frozenset[str]:
    return frozenset(word.casefold() for word in words)


def names_that_come_back(found: list[dict], shown: set[str]) -> dict | None:
    """The names masked in many conversations: often a film or a place. Only where each one is, never the
    name. None for an import made before the studio kept what tells them apart."""
    inside, times, where = Counter(), Counter(), {}
    for record in found:
        here = Counter()
        for at, message in enumerate(record["messages"]):
            for place, piece in enumerate(message["pieces"]):
                if piece.get("kind") != "name":
                    continue
                if "same" not in piece:
                    return None
                here[piece["same"]] += 1
                where.setdefault(piece["same"], {"conversation": record["id"], "message": at, "piece": place})
        inside.update(here.keys())
        times.update(here)
    least = max(NAME_COMES_BACK, -(-len(found) // ITS_SHARE))
    often = [name for name, count in inside.most_common() if count >= least and name not in shown]
    return {
        "least": least,
        "times": sum(times[name] for name in often),
        "of": times.total(),
        "places": [{"name": name, **where[name]} for name in often],
    }


def usual_test(longest: int) -> int:
    """More questions show smaller gaps. Long answers would take too long to write on this Mac."""
    return TEST_SIZES[-1] if longest <= SHORT_ANSWER_TOKENS else USUAL_CHOICES["test"]


def test_sizes(most: int) -> list[int]:
    return [size for size in (LEAST_TEST, 50, *TEST_SIZES) if size <= max(LEAST_TEST, most)]


def most_test(usable: int) -> int:
    """The test takes a third of the rows at most, unless the authors kept one."""
    return usable // 3


def report(connection: sqlite3.Connection, paths: Paths, drop_id: str) -> dict:
    held, found = known(connection, drop_id), records(paths, drop_id)
    usable = [record for record in found if record["group"] == share.USABLE]
    details = Counter()
    for record in found:
        details.update(record["counts"])
    dates = [record["at"] for record in found if record["at"]]
    written = Counter(record["written_by"] for record in usable if record["written_by"])
    published = sum(record.get("part") == share.TEST for record in usable)
    longest = max((record["messages"][-1]["tokens"] for record in usable), default=0)
    return {
        **held,
        "conversations": len(found),
        "dates": [min(dates), max(dates)] if len(dates) == len(found) else ["", ""],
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
        "names_that_come_back": names_that_come_back(found, {_same(drop_id, word) for word in held["shown"]}),
        "suggested_name": naming.suggested(
            held["origin"], held["files"][0]["name"], [m for record in usable for m in _calls(record)]
        ),
        "names_measured": {"found": names.FOUND, "tried": names.TRIED},
        "rated": dict(Counter(record["rated"] or "unrated" for record in usable)),
        "written_by": dict(written.most_common()),
        "terms": terms.of(written),
        "most_tokens": WHOLE_TOKENS - 1,
        "tokens_exact": lengths.exact(catalogue.DEFAULT_MODEL),
        "test_sizes": test_sizes(published or most_test(len(usable))),
        "usual": {**USUAL_CHOICES, "test": usual_test(longest) if held["origin"] else USUAL_CHOICES["test"]},
        "published_test": published,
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
                "pieces": [{k: v for k, v in piece.items() if k != "same"} for piece in message["pieces"]],
                "answer": place in answers,
                "fits": place in answers and share.fits(record, place, SYSTEM_TOKENS_GUESSED),
            }
            for place, message in enumerate(record["messages"])
        ],
    }


def system_tokens(system: str) -> int:
    return lengths.most([system])[0] if system else SYSTEM_TOKENS_GUESSED


def _general_questions(paths: Paths) -> tuple[str, ...]:
    """The general questions, alone and with their choices: no training on their dataset may hold them."""
    rows = measure.general_rows(paths.projects)
    return tuple(
        said
        for row in rows
        for said in (row["question"], f"{row['question']}\n\n{columns.lettered(row['options'])}")
    )


def _other_tests(paths: Paths, drop_id: str) -> tuple[str, ...]:
    """The tests of the use cases already made from this dataset. Its parts often share messages, and what one
    use case is tested on would say too much about another that learned it."""
    file = paths.traces / drop_id / DATASET
    if not file.is_file():
        return ()
    name = rows_of(file)[0]["id"]
    same = [one for one in list_projects(paths.own_projects) if one.source.get("id") == name]
    return tuple(prompt for one in same for prompt in one.test_prompts())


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
        kept_out=(*_general_questions(paths), *_other_tests(paths, drop_id)),
    )


def delete(connection: sqlite3.Connection, paths: Paths, drop_id: str) -> None:
    """Deletes the conversations. A use case made from them keeps its own masked examples and test."""
    with changing:
        known(connection, drop_id)
        shutil.rmtree(paths.traces / drop_id)
        with transaction(connection):
            connection.execute("DELETE FROM traces WHERE id = ?", (drop_id,))
