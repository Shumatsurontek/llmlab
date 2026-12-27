"""The changes of a use case: each one goes from a sentence to a proposal, then a click applies it or not.

A change only touches the examples of the next run. The sets that trained a version are frozen, and the tests
are never read here.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from studio import claude_cli, engine, examples, ledger
from studio.changes import voice as voices
from studio.changes.ops import After, Step, carry_out, in_words, kept_aside
from studio.checks import Checker
from studio.config import Paths
from studio.db import dumps, get_setting, now, session, transaction
from studio.errors import Refused, Stopped, StudioError
from studio.examples import STAND_IN
from studio.limits import CLAUDE_ASK_USD, MAX_QUESTION_CHARS
from studio.projects import Project, load_project
from studio.steps import CONFIG_DIR_SETTING

CENT = 0.01
SAMPLES_SENT, SAMPLES_SHOWN, SAMPLE_CHARS, CHANGES_LISTED = 8, 8, 300, 10
RESTORED = (
    "question",
    "answer",
    "status",
    "approved_by",
    "copy_of",
    "wrong",
    "reviewed",
    "meaning_state",
    "edited",
    "history",
)
SHOWN = ("reading", "proposed", "failed", "stopped")


@dataclass(frozen=True, kw_only=True)
class Work:
    change: str
    entry: str
    writer: str
    model: str
    worst_usd: float


def _known(connection: sqlite3.Connection, project: Project, change_id: str) -> dict:
    row = connection.execute(
        "SELECT * FROM changes WHERE id = ? AND project = ?", (change_id, project.id)
    ).fetchone()
    if row is None:
        raise StudioError("There is no such change")
    return {**dict(row), **{name: json.loads(row[name]) for name in ("wanted", "before", "after")}}


def _rows(connection: sqlite3.Connection, project: Project, writer: str) -> list[dict]:
    held = examples.pool(connection, project.id, writer=writer, status=None)
    return [row for row in held if row["status"] != "rejected"]


def _digest(rows: list[dict]) -> str:
    text = dumps([[row["id"], row["question"], row["answer"], row["history"]] for row in rows])
    return hashlib.sha256(text.encode()).hexdigest()


def _free(connection: sqlite3.Connection, project: Project) -> None:
    running = connection.execute(
        "SELECT 1 FROM pipelines WHERE project = ? AND status = 'running'", (project.id,)
    ).fetchone()
    if running:
        raise Refused("A run of this use case is going on. Change the examples once it ends.")


def told(project: Project, rows: list[dict], said: str) -> dict:
    """What Claude receives. For a use case made from traces: the sentence alone, and how many examples."""
    asked: dict = {"request": said, "examples": len(rows)}
    if project.stays_here:
        return asked
    every = max(1, len(rows) // SAMPLES_SENT)
    return asked | {
        "goal": project.goal,
        "kinds": dict(Counter(row["topic"] or "not given" for row in rows).most_common(50)),
        "samples": [
            {"message": row["question"][:SAMPLE_CHARS], "answer": row["answer"][:SAMPLE_CHARS]}
            for row in rows[::every][:SAMPLES_SENT]
        ],
    }


def ask(
    connection: sqlite3.Connection,
    project: Project,
    *,
    said: str,
    model: str,
    max_usd: float,
    writer: str,
    trainer: str,
) -> Work:
    said = " ".join(said.split())
    if not said:
        raise Refused("Say what to change first")
    if len(said) > MAX_QUESTION_CHARS:
        raise Refused(f"A sentence holds at most {MAX_QUESTION_CHARS} characters")
    if not _rows(connection, project, writer):
        raise Refused("There is no example to change yet")
    engine.check_writer(writer, trainer)
    worst = 0.0 if writer == STAND_IN else CLAUDE_ASK_USD[model]
    if abs(worst - max_usd) > CENT / 2:
        raise Refused(f"This can now cost up to ${worst:.2f}. Check it again.")
    entry, account = uuid.uuid4().hex, STAND_IN if writer == STAND_IN else "claude"
    ledger.reserve_question(connection, account=account, entry_id=entry, worst_usd=worst, kind=ledger.CHANGE)
    change_id = uuid.uuid4().hex
    with transaction(connection):
        _drop_proposals(connection, project)
        connection.execute(
            "INSERT INTO changes (id, project, said, model, state, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (change_id, project.id, said, model, "reading", now()),
        )
    return Work(change=change_id, entry=entry, writer=writer, model=model, worst_usd=worst)


def _drop_proposals(connection: sqlite3.Connection, project: Project) -> None:
    connection.execute(
        "UPDATE changes SET state = 'dropped' WHERE project = ? AND state = 'proposed'", (project.id,)
    )


def by_hand(connection: sqlite3.Connection, project: Project, *, steps: list[Step], writer: str) -> str:
    """Steps that the person chose. Free: nothing is sent."""
    if not _rows(connection, project, writer):
        raise Refused("There is no example to change yet")
    change_id = uuid.uuid4().hex
    wanted = {"steps": [step.model_dump() for step in steps], "note": "", "new_examples": 0, "focus": ""}
    with transaction(connection):
        _drop_proposals(connection, project)
        connection.execute(
            """INSERT INTO changes (id, project, said, model, state, wanted, created_at)
               VALUES (?, ?, '', '', 'proposed', ?, ?)""",
            (change_id, project.id, dumps(voices.checked(wanted).model_dump()), now()),
        )
    return change_id


def read(paths: Paths, work: Work, quitting: Callable[[], bool]) -> None:
    """Runs apart from the page, which can be closed."""
    with session(paths.database) as connection:
        spent, note, state, error, wanted, began = 0.0, "change", "failed", "", None, time.monotonic()

        def halted() -> bool:
            row = connection.execute(
                "SELECT stop_requested FROM changes WHERE id = ?", (work.change,)
            ).fetchone()
            return quitting() or bool(row["stop_requested"])

        try:
            row = connection.execute(
                "SELECT project, said FROM changes WHERE id = ?", (work.change,)
            ).fetchone()
            project = load_project(paths.holding(row["project"]), row["project"])
            reply = voices.VOICES[work.writer].hear(
                told(project, _rows(connection, project, work.writer), row["said"]),
                model=work.model,
                config_dir=get_setting(connection, CONFIG_DIR_SETTING) or "",
                max_usd=work.worst_usd,
                should_stop=halted,
            )
            spent = reply.cost_usd
            wanted, state = voices.checked(reply.data).model_dump(), "proposed"
        except claude_cli.ClaudeFailed as problem:
            spent, note, error = problem.cost_usd, "change, failed", str(problem)
        except Stopped:
            spent, note, error = work.worst_usd, "change, real cost unknown", "You stopped Claude"
            state = "stopped"
        except StudioError as problem:
            error = str(problem)
        except BaseException:
            spent, note, error = work.worst_usd, "change, real cost unknown", "Unexpected error in the studio"
            raise
        finally:
            with transaction(connection):
                connection.execute(
                    """UPDATE changes SET state = ?, error = ?, wanted = ?, cost_usd = ?, seconds = ?
                       WHERE id = ?""",
                    (state, error, dumps(wanted), spent, time.monotonic() - began, work.change),
                )
                ledger.settle(connection, work.entry, spent_usd=spent, note=note)


def _steps(change: dict) -> list[Step]:
    return [Step.model_validate(step) for step in change["wanted"]["steps"]]


def _preview(project: Project, rows: list[dict], done: After) -> dict:
    checker = Checker(project)
    gone, first = set(done.removed), {row["id"]: row for row in rows}

    def shown(row: dict) -> dict:
        return {"message": row["question"], "answer": row["answer"]}

    broken = sum(
        bool(checker.problems(new["question"], new["answer"], set(), new["history"]))
        and not first[number]["problems"]
        for number, new in done.changed.items()
    )
    again = sum(
        not examples.from_code({**first[number], "edited": True})
        and new["question"] != first[number]["question"]
        for number, new in done.changed.items()
    )
    half = SAMPLES_SHOWN // 2
    changed, removed = list(done.changed.items()), list(done.removed)
    most_removed = max(half, SAMPLES_SHOWN - len(changed))
    most_changed = max(half, SAMPLES_SHOWN - len(removed))
    left = [{**row, **done.changed.get(row["id"], {})} for row in rows if row["id"] not in gone]
    before = Counter(row["topic"] for row in rows if not kept_aside(row))
    after = Counter(row["topic"] for row in left if not kept_aside(row))
    return {
        "total": len(rows),
        "left": len(rows) - len(gone),
        "changed": len(changed),
        "removed": len(removed),
        "aside": {"before": sum(map(kept_aside, rows)), "after": sum(map(kept_aside, left))},
        "broken": broken,
        "checked_again": again,
        "kinds": [{"name": name, "before": n, "after": after[name]} for name, n in before.most_common()],
        "samples": [
            *(
                {"before": shown(first[number]), "after": shown(new)}
                for number, new in changed[:most_changed]
            ),
            *({"before": shown(first[number]), "after": None} for number in removed[:most_removed]),
        ],
        "sha": _digest(rows),
    }


def view(connection: sqlite3.Connection, project: Project, change_id: str, *, writer: str) -> dict:
    change = _known(connection, project, change_id)
    names = ("id", "said", "state", "model", "error", "cost_usd", "seconds", "created_at", "applied_at")
    wanted = change["wanted"]
    shown = {
        **{name: change[name] for name in names},
        "steps": [in_words(step) for step in _steps(change)] if wanted else [],
        "note": wanted["note"] if wanted else "",
        "new_examples": wanted["new_examples"] if wanted else 0,
        "focus": wanted["focus"] if wanted else "",
        "preview": None,
        "touched": len(change["before"] or []),
    }
    if change["state"] == "proposed" and wanted["steps"]:
        rows = _rows(connection, project, writer)
        shown["preview"] = _preview(project, rows, carry_out(rows, _steps(change)))
    return shown


def apply(connection: sqlite3.Connection, project: Project, change_id: str, *, sha: str, writer: str) -> dict:
    """Carries out exactly what was shown. Anything that moved since then stops it."""
    with transaction(connection):
        change = _known(connection, project, change_id)
        if change["state"] != "proposed" or not change["wanted"]["steps"]:
            raise Refused("There is nothing to apply here")
        _free(connection, project)
        rows = _rows(connection, project, writer)
        if _digest(rows) != sha:
            raise Refused("The examples changed since this was shown. Look at it again.")
        done = carry_out(rows, _steps(change))
        if not done.changed and not done.removed:
            raise Refused("This changes nothing")
        if len(done.removed) == len(rows):
            raise Refused("This would leave no example")
        touched = {*done.changed, *done.removed}
        before = [{name: row[name] for name in ("id", *RESTORED)} for row in rows if row["id"] in touched]
        connection.executemany(
            """UPDATE examples SET question = ?, answer = ?, history = ?, status = 'pending',
               approved_by = '', edited = 1, wrong = '', copy_of = '',
               meaning_state = CASE WHEN answer = ? THEN meaning_state
               ELSE 'unread' END, reviewed = CASE WHEN question = ? THEN reviewed ELSE 0 END WHERE id = ?""",
            [
                (
                    new["question"],
                    new["answer"],
                    dumps(new["history"]),
                    new["answer"],
                    new["question"],
                    number,
                )
                for number, new in done.changed.items()
            ],
        )
        connection.executemany(
            "UPDATE examples SET status = 'rejected', approved_by = '' WHERE id = ?",
            [(number,) for number in done.removed],
        )
        after = {
            **{number: [new["question"], new["answer"]] for number, new in done.changed.items()},
            **{number: None for number in done.removed},
        }
        connection.execute(
            "UPDATE changes SET state = 'applied', before = ?, after = ?, applied_at = ? WHERE id = ?",
            (dumps(before), dumps(after), now(), change_id),
        )
        examples.recheck(connection, project, writer=writer)
    return view(connection, project, change_id, writer=writer)


def _last_applied(connection: sqlite3.Connection, project: Project) -> str | None:
    row = connection.execute(
        "SELECT id FROM changes WHERE project = ? AND state = 'applied' ORDER BY applied_at DESC LIMIT 1",
        (project.id,),
    ).fetchone()
    return row["id"] if row else None


def undo(connection: sqlite3.Connection, project: Project, change_id: str, *, writer: str) -> dict:
    """Puts the last change back. A row that the person has edited since keeps their edit."""
    with transaction(connection):
        change = _known(connection, project, change_id)
        if change["state"] != "applied":
            raise Refused("This change isn't applied")
        if _last_applied(connection, project) != change_id:
            raise Refused("Undo the later changes first")
        _free(connection, project)
        today = {row["id"]: row for row in examples.pool(connection, project.id, writer=writer, status=None)}
        restored = []
        for old in change["before"]:
            row, made = today.get(old["id"]), change["after"][str(old["id"])]
            same = row is not None and (
                row["status"] == "rejected" if made is None else [row["question"], row["answer"]] == made
            )
            if same:
                restored.append(old)
        names = ", ".join(f"{name} = ?" for name in RESTORED)
        connection.executemany(
            f"UPDATE examples SET {names} WHERE id = ?",
            [
                (*(dumps(old[name]) if name == "history" else old[name] for name in RESTORED), old["id"])
                for old in restored
            ],
        )
        connection.execute("UPDATE changes SET state = 'undone' WHERE id = ?", (change_id,))
        examples.recheck(connection, project, writer=writer)
    return {"restored": len(restored), "kept": len(change["before"]) - len(restored)}


def stop(connection: sqlite3.Connection, project: Project, change_id: str, *, writer: str) -> dict:
    """Stops Claude, or puts a proposal aside."""
    change = _known(connection, project, change_id)
    if change["state"] == "proposed":
        connection.execute("UPDATE changes SET state = 'dropped' WHERE id = ?", (change_id,))
    elif change["state"] == "reading":
        connection.execute("UPDATE changes SET stop_requested = 1 WHERE id = ?", (change_id,))
    return view(connection, project, change_id, writer=writer)


def close_lost(connection: sqlite3.Connection) -> None:
    connection.execute(
        """UPDATE changes SET state = 'failed', error = 'The studio stopped while Claude was reading'
           WHERE state = 'reading'"""
    )


def next_set(connection: sqlite3.Connection, project: Project, *, writer: str) -> dict:
    """The examples that the next run would start from, and what was changed in them."""
    rows = _rows(connection, project, writer)
    newest = connection.execute(
        "SELECT id, state FROM changes WHERE project = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
        (project.id,),
    ).fetchone()
    applied = connection.execute(
        "SELECT id FROM changes WHERE project = ? AND state = 'applied' ORDER BY applied_at DESC LIMIT ?",
        (project.id, CHANGES_LISTED),
    ).fetchall()
    names = ("id", "question", "answer", "topic", "language", "history", "speaker", "problems", "status")
    return {
        "rows": [
            {
                **{name: row[name] for name in names},
                "validation": kept_aside(row),
            }
            for row in rows
        ],
        "waiting": sum(row["status"] == "pending" for row in rows),
        "now": view(connection, project, newest["id"], writer=writer)
        if newest and newest["state"] in SHOWN
        else None,
        "applied": [view(connection, project, row["id"], writer=writer) for row in applied],
        "private": project.stays_here,
    }
