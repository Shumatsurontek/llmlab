"""The pool of examples of a project: checks, edits, decisions, import, and the frozen data of a run."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path

from studio.checks import Checker, normalise
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import MAX_EXAMPLES_PER_PROJECT, MAX_IMPORT_BYTES, MAX_IMPORT_ROWS, VALIDATION_ONE_IN
from studio.projects import Project

STAND_IN = "stand-in"
QUESTION_KEYS = ("question", "prompt", "instruction", "user", "input")
ANSWER_KEYS = ("answer", "completion", "response", "assistant", "output")


def pool(connection: sqlite3.Connection, project_id: str, *, writer: str, status: str | None) -> list[dict]:
    """Stand-in examples are visible to stand-in pipelines only, so they can never reach a real training."""
    rows = connection.execute(
        f"""SELECT * FROM examples WHERE project = ? {"AND status = ?" if status else ""}
            {"" if writer == STAND_IN else "AND source != 'stand-in'"} ORDER BY id""",
        (project_id, status) if status else (project_id,),
    ).fetchall()
    return [
        {**dict(row), "problems": json.loads(row["problems"]), "edited": bool(row["edited"])} for row in rows
    ]


def add(
    connection: sqlite3.Connection, project_id: str, *, batch_id: str, source: str, rows: list[dict]
) -> int:
    held = connection.execute(
        "SELECT COUNT(*) AS n FROM examples WHERE project = ?", (project_id,)
    ).fetchone()["n"]
    if held + len(rows) > MAX_EXAMPLES_PER_PROJECT:
        raise Refused(f"A project holds at most {MAX_EXAMPLES_PER_PROJECT} examples. It has {held}.")
    connection.executemany(
        """INSERT INTO examples (project, batch_id, source, question, answer, language, topic, status,
           approved_by, problems, copy_of, wrong, reviewed, meaning, meaning_state, edited, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', '[]', '', '', 0, ?, 'unread', 0, ?)""",
        [
            (
                project_id,
                batch_id,
                source,
                row["question"].strip(),
                row["answer"].strip(),
                row["language"],
                row["topic"],
                row.get("meaning", "").strip(),
                now(),
            )
            for row in rows
        ],
    )
    return len(rows)


def recheck(connection: sqlite3.Connection, project: Project, *, writer: str) -> dict:
    """Checks every pending example against the test set, the approved ones and the pending ones before it."""
    checker = Checker(project)
    rows = [
        row for row in pool(connection, project.id, writer=writer, status=None) if row["status"] != "rejected"
    ]
    seen = {normalise(row["question"]) for row in rows if row["status"] == "approved"}
    counts: dict[str, int] = {}
    pending = clean = 0
    updates = []
    for row in rows:
        if row["status"] != "pending":
            continue
        problems = checker.problems(row["question"], row["answer"], seen)
        if row["copy_of"]:
            problems.insert(0, f"Same meaning as a test question: {row['copy_of']}")
        if row["wrong"]:
            problems.append(f"Claude thinks the answer is wrong: {row['wrong']}")
        if row["meaning_state"] == "unclear":
            problems.append(f"The emoji alone don't say: {row['meaning']}")
        seen.add(normalise(row["question"]))
        updates.append((dumps(problems), row["id"]))
        pending += 1
        clean += not problems
        for problem in problems:
            label = problem.split(":")[0]
            counts[label] = counts.get(label, 0) + 1
    connection.executemany("UPDATE examples SET problems = ? WHERE id = ?", updates)
    return {"pending": pending, "clean": clean, "flagged": pending - clean, "problems": counts}


def edit(
    connection: sqlite3.Connection,
    project: Project,
    example_id: int,
    *,
    writer: str,
    question: str | None,
    answer: str | None,
    status: str | None,
) -> dict:
    with transaction(connection):
        row = connection.execute(
            "SELECT * FROM examples WHERE id = ? AND project = ?", (example_id, project.id)
        ).fetchone()
        if row is None:
            raise StudioError(f"There is no example {example_id}")
        changed = question is not None or answer is not None
        if changed:
            connection.execute(
                """UPDATE examples SET question = ?, answer = ?, status = 'pending', approved_by = '',
                   edited = 1, wrong = '', meaning_state = 'clear',
                   copy_of = CASE WHEN question = ? THEN copy_of ELSE '' END,
                   reviewed = CASE WHEN question = ? THEN reviewed ELSE 0 END WHERE id = ?""",
                (
                    (question if question is not None else row["question"]).strip(),
                    (answer if answer is not None else row["answer"]).strip(),
                    (question or row["question"]).strip(),
                    (question or row["question"]).strip(),
                    example_id,
                ),
            )
        elif status is not None:
            connection.execute(
                "UPDATE examples SET status = 'pending', approved_by = '' WHERE id = ?", (example_id,)
            )
        recheck(connection, project, writer=writer)
        problems = json.loads(
            connection.execute("SELECT problems FROM examples WHERE id = ?", (example_id,)).fetchone()[
                "problems"
            ]
        )
        if status == "approved" and problems:
            raise Refused(f"This example can't be approved. {problems[0]}.")
        if status is not None:
            by = "person" if status == "approved" else ""
            connection.execute(
                "UPDATE examples SET status = ?, approved_by = ? WHERE id = ?", (status, by, example_id)
            )
            recheck(connection, project, writer=writer)
        return dict(
            connection.execute("SELECT id, status FROM examples WHERE id = ?", (example_id,)).fetchone()
        )


def _kept(connection: sqlite3.Connection, project_id: str, *, writer: str) -> list[dict]:
    rows = pool(connection, project_id, writer=writer, status=None)
    return [row for row in rows if row["status"] != "rejected"]


def unreviewed(connection: sqlite3.Connection, project_id: str, *, writer: str) -> list[dict]:
    """Examples nobody has compared by meaning with the test sets, nor checked for false answers."""
    return [row for row in _kept(connection, project_id, writer=writer) if not row["reviewed"]]


def save_review(
    connection: sqlite3.Connection, rows: list[dict], copies: list[str], wrong: list[str]
) -> None:
    """An example with a finding goes back to pending even when it was approved."""
    connection.executemany(
        """UPDATE examples SET copy_of = ?, wrong = ?, reviewed = 1,
           approved_by = CASE WHEN ? = '' THEN approved_by ELSE '' END,
           status = CASE WHEN ? = '' THEN status ELSE 'pending' END WHERE id = ?""",
        [
            (copy, reason, copy + reason, copy + reason, row["id"])
            for row, copy, reason in zip(rows, copies, wrong, strict=True)
        ],
    )


def unread(connection: sqlite3.Connection, project_id: str, *, writer: str) -> tuple[list[dict], list[dict]]:
    """Examples whose meaning was never guessed from the answer alone, then every meaning to mix them with."""
    rows = [row for row in _kept(connection, project_id, writer=writer) if row["meaning"]]
    return [row for row in rows if row["meaning_state"] == "unread"], rows


def save_guesses(connection: sqlite3.Connection, found: dict[int, bool]) -> None:
    connection.executemany(
        "UPDATE examples SET meaning_state = ? WHERE id = ?",
        [("clear" if clear else "unclear", example_id) for example_id, clear in found.items()],
    )


def approve_clean(connection: sqlite3.Connection, project: Project, *, writer: str, by: str) -> dict:
    """Approves every pending example without a problem and rejects the others."""
    assert by in ("person", "checks"), by
    recheck(connection, project, writer=writer)
    approved = rejected = 0
    for row in pool(connection, project.id, writer=writer, status="pending"):
        good = not row["problems"]
        approved += good
        rejected += not good
        connection.execute(
            "UPDATE examples SET status = ?, approved_by = ? WHERE id = ?",
            ("approved" if good else "rejected", by if good else "", row["id"]),
        )
    return {"approved_now": approved, "left_out": rejected}


def _pick(row: dict, keys: tuple[str, ...], line: int) -> str:
    for key in keys:
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key]
    raise StudioError(f"Line {line}: expected a text column named {' or '.join(keys[:3])}")


def parse_import(text: str) -> list[dict]:
    """JSONL or CSV. Chat-format rows with a `messages` list are accepted when they hold one exchange."""
    if len(text.encode()) > MAX_IMPORT_BYTES:
        raise Refused(f"The file is over {MAX_IMPORT_BYTES // 1_000_000} MB")
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not lines:
        raise StudioError("The file is empty")
    if lines[0].lstrip().startswith("{"):
        try:
            raw = [json.loads(line) for line in lines]
        except json.JSONDecodeError as error:
            raise StudioError(f"This is not valid JSONL: {error}") from error
    else:
        raw = list(csv.DictReader(io.StringIO("\n".join(lines))))
    if len(raw) > MAX_IMPORT_ROWS:
        raise Refused(f"One import holds at most {MAX_IMPORT_ROWS} rows. This file has {len(raw)}.")
    parsed = []
    for line, row in enumerate(raw, 1):
        if isinstance(row.get("messages"), list):
            turns = {message.get("role"): message.get("content") for message in row["messages"]}
            row = {**row, "question": turns.get("user"), "answer": turns.get("assistant")}
        parsed.append(
            {
                "question": _pick(row, QUESTION_KEYS, line),
                "answer": _pick(row, ANSWER_KEYS, line),
                "language": str(row.get("language") or row.get("lang") or ""),
                "topic": str(row.get("topic") or ""),
                "meaning": str(row.get("meaning") or ""),
            }
        )
    return parsed


def is_validation(question: str) -> bool:
    return int(hashlib.sha256(normalise(question).encode()).hexdigest(), 16) % VALIDATION_ONE_IN == 0


def balance(rows: list[dict]) -> dict[str, dict[str, int]]:
    """How many examples each topic and each language has, largest first."""
    return {
        name: dict(Counter(row[name] or "not given" for row in rows).most_common())
        for name in ("topic", "language")
    }


def freeze(connection: sqlite3.Connection, project: Project, *, writer: str, folder: Path) -> dict:
    """Saves the approved examples as a version that never changes. The same examples keep their version."""
    checker = Checker(project)
    rows = pool(connection, project.id, writer=writer, status="approved")
    leaked = [row["question"] for row in rows if checker.overlap(row["question"]) is not None]
    if leaked:
        raise Refused(f"{len(leaked)} approved examples are too close to a test set, first: {leaked[0]}")
    folder.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[dict]] = {"train": [], "validation": []}
    for row in rows:
        part = "validation" if is_validation(row["question"]) else "train"
        parts[part].append({key: row[key] for key in ("question", "answer", "meaning", "topic")})
    digest = hashlib.sha256()
    for name, kept in parts.items():
        text = "".join(dumps(row) + "\n" for row in kept)
        digest.update(text.encode())
        (folder / f"{name}.jsonl").write_text(text, encoding="utf-8")
    counts = {name: len(kept) for name, kept in parts.items()}
    sha, by_person = digest.hexdigest()[:12], sum(row["approved_by"] == "person" for row in rows)
    version = None
    if rows:
        version = _version(connection, project, rows, sha=sha, counts=counts, by_person=by_person)
    return {**counts, "sha": sha, "version": version, "approved_by_person": by_person}


def _version(
    connection: sqlite3.Connection,
    project: Project,
    rows: list[dict],
    *,
    sha: str,
    counts: dict,
    by_person: int,
) -> int:
    with transaction(connection):
        known = connection.execute(
            "SELECT version FROM datasets WHERE project = ? AND sha = ?", (project.id, sha)
        ).fetchone()
        if known is not None:
            return known["version"]
        last = connection.execute(
            "SELECT COALESCE(MAX(version), 0) AS n FROM datasets WHERE project = ?", (project.id,)
        ).fetchone()["n"]
        kept = [
            {key: row[key] for key in ("question", "answer", "topic", "language", "approved_by")}
            for row in rows
        ]
        connection.execute(
            "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                project.id,
                last + 1,
                sha,
                counts["train"],
                counts["validation"],
                by_person,
                dumps({**balance(rows), "notices": project.notices(rows)}),
                dumps(kept),
                now(),
            ),
        )
        return last + 1


def frozen(folder: Path, part: str) -> list[dict]:
    return [json.loads(line) for line in (folder / f"{part}.jsonl").read_text(encoding="utf-8").splitlines()]
