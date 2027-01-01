"""The pool of examples of a project: checks, edits, decisions, import, and the frozen data of a run."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path

from studio.asked import PERSON, before, marked
from studio.checks import SAME_MEANING, Checker, everything_asked, normalise
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import MAX_EXAMPLES_PER_PROJECT, MAX_IMPORT_BYTES, MAX_IMPORT_ROWS, VALIDATION_ONE_IN
from studio.projects import Project, read_lines

STAND_IN = "stand-in"
STARTER = "starter"
TRACES = "traces"
DATASET = "dataset"
NOT_READ = "The messages kept aside from this training can't be read on this Mac"
GAMES = "games"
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
        {
            **dict(row),
            "problems": json.loads(row["problems"]),
            "history": json.loads(row["history"]),
            "learned": json.loads(row["learned"]),
            "edited": bool(row["edited"]),
        }
        for row in rows
    ]


def count(connection: sqlite3.Connection, project_id: str, *, writer: str, status: str) -> int:
    """As many as `pool` holds. Every page asks for it, so it reads no example."""
    return connection.execute(
        f"""SELECT COUNT(*) AS n FROM examples WHERE project = ? AND status = ?
            {"" if writer == STAND_IN else "AND source != 'stand-in'"}""",
        (project_id, status),
    ).fetchone()["n"]


def _asked(row: dict) -> str:
    return normalise(everything_asked(row["question"], row["history"]))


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
           approved_by, problems, copy_of, wrong, reviewed, meaning, meaning_state, edited, created_at,
           history, conversation, speaker, learned)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', '[]', '', '', 0, ?, 'unread', 0, ?, ?, ?, ?, ?)""",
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
                dumps(row.get("history", [])),
                row.get("conversation", ""),
                row.get("speaker", PERSON),
                dumps(list(row.get("learned", ()))),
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
    seen = {_asked(row) for row in rows if row["status"] == "approved"}
    counts: dict[str, int] = {}
    pending = clean = 0
    updates = []
    for row in rows:
        if row["status"] != "pending":
            continue
        problems = checker.problems(row["question"], row["answer"], seen, row["history"], row["learned"])
        if row["copy_of"]:
            problems.insert(0, f"{SAME_MEANING}: {row['copy_of']}")
        if row["wrong"]:
            problems.append(f"Claude thinks the answer is wrong: {row['wrong']}")
        if row["meaning_state"] == "unclear":
            problems.append(f"The answer alone doesn't say: {row['meaning']}")
        seen.add(_asked(row))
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
        if changed and json.loads(row["learned"]):
            raise Refused("A whole conversation can't be edited. Leave it out instead")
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


def from_code(row: dict) -> bool:
    """Whether Claude has nothing to check: code wrote this answer, people published it with a dataset, or it
    comes from traces and stays here."""
    return row["source"] in (TRACES, DATASET, GAMES) or (row["source"] == STARTER and not row["edited"])


def to_learn(connection: sqlite3.Connection, project_id: str, *, writer: str) -> list[dict]:
    """The examples that a training started now would study, once the clean ones are approved. Every page and
    Saphira give the time of these."""
    return [
        row
        for row in pool(connection, project_id, writer=writer, status=None)
        if row["status"] != "rejected"
        and not row["problems"]
        and not is_validation(row["question"], row["conversation"])
    ]


def unchecked(connection: sqlite3.Connection, project_id: str, *, writer: str) -> int:
    """How many answers Claude still has to check."""
    return sum(not from_code(row) for row in unreviewed(connection, project_id, writer=writer))


def add_starters(connection: sqlite3.Connection, project: Project, *, writer: str) -> dict:
    """Adds the examples that come with a use case, once. They wait for approval like any other."""
    if not project.starters:
        raise Refused("This use case comes without examples")
    batch = f"{STARTER}-{project.id}"
    with transaction(connection):
        if connection.execute("SELECT 1 FROM batches WHERE id = ?", (batch,)).fetchone():
            raise Refused("The examples of this use case are already here")
        connection.execute(
            "INSERT INTO batches VALUES (?, ?, NULL, NULL, ?, '', '', 0, ?, 0, ?)",
            (batch, project.id, STARTER, len(project.starters), now()),
        )
        rows = [{**row, "meaning": ""} for row in project.starters]
        added = add(connection, project.id, batch_id=batch, source=STARTER, rows=rows)
        return {"added": added, **recheck(connection, project, writer=writer)}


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
    lines = [line for line in text.lstrip("\ufeff").replace("\r\n", "\n").split("\n") if line.strip()]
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
            said = [message.get("role") for message in row["messages"] if message.get("role") != "system"]
            if said != ["user", "assistant"]:
                raise StudioError(
                    f"Line {line} is a conversation of {len(said)} messages. Import it as traces, so that "
                    "nothing in it is lost."
                )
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


def is_validation(question: str, conversation: str = "") -> bool:
    """One in ten, always the same. All the answers of one conversation go to the same side."""
    drawn = conversation or normalise(question)
    return int(hashlib.sha256(drawn.encode()).hexdigest(), 16) % VALIDATION_ONE_IN == 0


def is_aside(row: dict) -> bool:
    return row["aside"] if "aside" in row else is_validation(row["question"], row.get("conversation", ""))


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
    leaked = [
        row["question"] for row in rows if checker.from_a_test(row["question"], row["answer"], row["history"])
    ]
    if leaked:
        raise Refused(f"{len(leaked)} approved examples are too close to a test set, first: {leaked[0]}")
    return keep(connection, project, rows, folder=folder)


def keep(connection: sqlite3.Connection, project: Project, rows: list[dict], *, folder: Path) -> dict:
    """Writes the examples of a training in its folder, and as a version. A row says itself whether it is kept
    aside when code chose, otherwise one in ten is."""
    folder.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[dict]] = {"train": [], "validation": []}
    for row in rows:
        part = "validation" if is_aside(row) else "train"
        kept = {key: row[key] for key in ("question", "answer", "meaning", "topic")}
        parts[part].append({**kept, **before(row), **marked(row)} if row["history"] else kept)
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
            | {key: row[key] for key in ("history", "conversation") if row[key]}
            | {key: row[key] for key in ("aside", "mistake") if key in row}
            | ({"speaker": row["speaker"]} if row["speaker"] != PERSON else {})
            | marked(row)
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
    return list(read_lines(folder / f"{part}.jsonl"))


def kept_aside(folder: Path) -> list[dict]:
    try:
        return frozen(folder, "validation")
    except OSError as error:
        raise StudioError(f"{NOT_READ}: {error.strerror}.") from error
