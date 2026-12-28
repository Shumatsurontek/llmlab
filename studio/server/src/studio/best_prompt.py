"""Chooses the best prompt of an original model on messages kept aside from training, and never on a test.

A test that chose something can no longer judge it. The choice is one for each model and use case. It stays as
long as the prompts do, whatever examples are added: only the prompts that it names then meet the tests."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from studio import catalogue, examples, measure
from studio.asked import before
from studio.checks import normalise
from studio.db import dumps, now
from studio.judging import rules as judging
from studio.projects import FIRST_PLAIN_LABEL, Project
from studio.reader import judged_rows

PART = "prompts"
MOST_MESSAGES = 200
LEAST_MESSAGES = 20
ROOM = 0.10
ASKED = ("question", "answer", "topic", "history", "speaker")
ORDER = (measure.PLAIN, *measure.SCORED_AFTER)


def messages(connection: sqlite3.Connection, project: Project, *, writer: str) -> list[dict]:
    """A fixed draw among the messages kept aside, without those that the prompt already shows."""
    shown = {normalise(question) for question, _ in project.baseline_examples}
    held = [
        row
        for row in examples.pool(connection, project.id, writer=writer, status=None)
        if row["status"] != "rejected"
        and not row["problems"]
        and examples.is_validation(row["question"], row["conversation"])
        and normalise(row["question"]) not in shown
    ]
    held.sort(key=lambda row: hashlib.sha256(f"{row['id']} {row['question']}".encode()).hexdigest())
    return held[:MOST_MESSAGES]


def judged(connection: sqlite3.Connection, project: Project, rows: list[dict], *, writer: str) -> list[dict]:
    everyone = [
        row
        for row in examples.pool(connection, project.id, writer=writer, status=None)
        if row["status"] != "rejected" and not row["problems"]
    ]
    return judged_rows(project, rows, everyone)


def too_few(project: Project, rows: list[dict]) -> str:
    """What a page can check each time it is read."""
    if len(rows) < LEAST_MESSAGES:
        return (
            f"This needs {LEAST_MESSAGES} messages kept aside from training, and there are {len(rows)}. "
            "One example in ten is kept aside: add examples first."
        )
    return project.judge_refusal


def cannot(connection: sqlite3.Connection, project: Project, rows: list[dict], *, writer: str) -> str:
    if refusal := too_few(project, rows):
        return refusal
    if project.judged and not project.ruled and not judged(connection, project, rows, writer=writer):
        return "The judge needs the meaning of each example, and some have none."
    return ""


def _set_ups(project: Project, model: str) -> list[dict]:
    """How each prompt is asked. The plain one keeps its first name here, so that a new word on the pages
    never makes a saved measure old."""
    found = [measure.set_up(project, name, model) for name in measure.baselines(project, model)]
    return [{**one, "label": FIRST_PLAIN_LABEL} if one["name"] == measure.PLAIN else one for one in found]


def _hashed(parts: list) -> str:
    return hashlib.sha256(dumps(parts).encode()).hexdigest()[:20]


def digest(project: Project, model: str, rows: list[dict]) -> str:
    asked = [[row["question"], row["answer"], row["history"]] for row in rows]
    reader = [measure.reader_name(project), *project.rules]
    revision = catalogue.model(model).revision
    return _hashed([model, revision, _set_ups(project, model), project.answer, asked, reader])


def prompts_digest(project: Project, model: str) -> str:
    """Everything a choice depends on, except the messages that made it."""
    reader = [measure.reader_name(project), *project.rules]
    return _hashed([model, catalogue.model(model).revision, _set_ups(project, model), project.answer, reader])


def task(project: Project, model: str, name: str, *, rows: list[dict], read: list[dict], made: str) -> dict:
    """One prompt on all these messages. `made` is their digest: it names the answers on this disk."""
    ruled = f"-{judging.named(project.rules)}" if project.ruled else ""
    return {
        "key": name,
        "part": f"{PART}-{made}-{name}",
        "read_as": f"{PART}-{made}-{name}{ruled}",
        "rules": project.rules,
        "label": f"{len(rows)} messages kept aside",
        "variant": measure.set_up(project, name, model),
        "questions": [{"prompt": row["question"], **before(row)} for row in rows],
        "rows": read,
        "right": [row["answer"] for row in rows],
    }


def line(project: Project, name: str, rows: list[dict], measured: dict) -> dict:
    metrics, _ = measure.grade_aside(project, rows, measured)
    score = metrics[project.main_metric]
    low, high = measure.interval(score * len(rows), len(rows))
    label = measure.label(project, name)
    return {
        **{"name": name, "label": label, "score": score, "low": low, "high": high},
        "seconds": measured["seconds"],
        "timed": measure.way_timed(measured),
        "cut": measure.cut(measured["answers"], project.answer["max_tokens"]),
        "filled": measure.filled(project, name, measured["answers"]),
        "content": metrics.get("right_content"),
        "rule": project.rule_version,
    }


def _answers(parts: Path, made: str, name: str) -> list[dict] | None:
    path = parts / f"{PART}-{made}-{name}-answers.json"
    return json.loads(path.read_text(encoding="utf-8"))["answers"] if path.is_file() else None


def _ruled_again(project: Project, parts: Path, made: str, rows: list[dict], lines: list[dict]) -> list[dict]:
    """The saved answers under the rule of today, each beside the score that a person may have read before.
    All the lines move or none does, since two rules never meet in one table."""
    held = [_answers(parts, made, one["name"]) for one in lines]
    if any(answers is None or len(answers) != len(rows) for answers in held):
        return lines
    found = []
    for old, answers in zip(lines, held, strict=True):
        measured = {"answers": answers, "seconds": old["seconds"], "timed": measure.way_timed(old)}
        new = line(project, old["name"], rows, measured)
        before = old.get("before_rule", old["score"])
        found.append({**new, **({"before_rule": before} if before != new["score"] else {})})
    return found


def bring_up_to_date(connection: sqlite3.Connection, project: Project, parts: Path, *, writer: str) -> None:
    """A new scoring rule moves the choices already made too, from their saved answers and without a model.
    One whose messages have changed since keeps its scores: the page already asks to measure it again. This
    can take seconds, so nothing is locked meanwhile, and a newer measure is never written over."""
    if project.judged or project.ruled:
        return

    def behind(lines: list[dict]) -> bool:
        return any(one.get("rule", measure.FIRST_RULE) != project.rule_version for one in lines)

    rows = connection.execute(
        "SELECT model, result FROM prompt_checks WHERE project = ? AND result != 'null'", (project.id,)
    ).fetchall()
    for row in rows:
        result = json.loads(row["result"])
        if not behind(result["lines"]):
            continue
        asked = messages(connection, project, writer=writer)
        if digest(project, row["model"], asked) != result["digest"]:
            continue
        lines = _ruled_again(project, parts, result["digest"], asked, result["lines"])
        connection.execute(
            "UPDATE prompt_checks SET result = ? WHERE project = ? AND model = ? AND result = ?",
            (dumps({**result, "lines": lines, **_named(lines)}), project.id, row["model"], row["result"]),
        )
    for row in connection.execute("SELECT * FROM prompt_choices WHERE project = ?", (project.id,)).fetchall():
        lines = json.loads(row["lines"])
        if behind(lines):
            moved = _ruled_again(project, parts, row["digest"], json.loads(row["messages"]), lines)
            connection.execute(
                "UPDATE prompt_choices SET lines = ? WHERE project = ? AND model = ? AND lines = ?",
                (dumps(moved), project.id, row["model"], row["lines"]),
            )


def room(low: float, high: float) -> str:
    """Whether the best prompt leaves at least ten points to win, over the whole likely range of its score."""
    if 1 - high >= ROOM:
        return "room"
    return "little" if 1 - low < ROOM else "unclear"


def _strongest(lines: list[dict]) -> dict:
    return max(lines, key=lambda line: (line["score"], -line["seconds"]))


def _named(lines: list[dict]) -> dict:
    best = _strongest(lines)
    return {
        "best": best["name"],
        "fast": _strongest([one for one in lines if one["name"] in measure.WITHOUT_THINKING])["name"],
        "room": room(best["low"], best["high"]),
    }


def save(
    connection: sqlite3.Connection,
    project: Project,
    model: str,
    *,
    made: str,
    prompts: str,
    count: int,
    lines: list[dict],
    seconds: float,
) -> None:
    """The choice, where the page that measures the prompts before a training reads it too."""
    names = measure.baselines(project, model)
    assert {line["name"] for line in lines} == set(names), "a best prompt is named once all are measured"
    lines = sorted(lines, key=lambda line: names.index(line["name"]))
    result = {
        **{"digest": made, "prompts": prompts, "messages": count, "lines": lines},
        **_named(lines),
        "at": now(),
    }
    connection.execute(
        """INSERT INTO prompt_checks (project, model, status, result, seconds, created_at, ended_at)
           VALUES (?, ?, 'done', ?, ?, ?, ?)
           ON CONFLICT (project, model) DO UPDATE SET status = 'done', result = excluded.result,
           seconds = excluded.seconds, phase = '', reason = '', job = NULL, ended_at = excluded.ended_at""",
        (project.id, model, dumps(result), seconds, now(), now()),
    )


def _still_holds(connection: sqlite3.Connection, project: Project, model: str) -> dict | None:
    row = connection.execute(
        "SELECT result FROM prompt_checks WHERE project = ? AND model = ?", (project.id, model)
    ).fetchone()
    result = json.loads(row["result"]) if row else None
    return result if result and result.get("prompts") == prompts_digest(project, model) else None


def chosen(connection: sqlite3.Connection, project: Project, model: str) -> dict | None:
    """The choice that still holds for these prompts, or nothing."""
    result = _still_holds(connection, project, model)
    return result and {"on": measure.ASIDE, **{name: result[name] for name in ("best", "fast", "messages")}}


def paces(connection: sqlite3.Connection, project: Project, model: str) -> dict[str, float]:
    """Seconds per answer of each prompt measured on the messages kept aside, with the limits of today."""
    done, begun = _still_holds(connection, project, model), opened(connection, project, model)
    measured = [(done["lines"], done["messages"])] if done else []
    measured += [(begun["lines"], len(begun["messages"]))] if begun else []
    return {line["name"]: line["seconds"] / count for lines, count in measured for line in lines}


def said_where(test: dict) -> str:
    """For Claude: a best prompt chosen on the test looks a little better there than it is."""
    if test["chosen_on"] == measure.ASIDE:
        return f"{test['messages']} messages kept aside from training"
    return "the test itself, which helps this prompt a little"


# One prompt at a time, after a run: the same messages for all, whatever the person adds in between


def opened(connection: sqlite3.Connection, project: Project, model: str) -> dict | None:
    """The choice being made, unless a prompt changed since it began."""
    row = connection.execute(
        "SELECT * FROM prompt_choices WHERE project = ? AND model = ?", (project.id, model)
    ).fetchone()
    if row is None or row["prompts"] != prompts_digest(project, model):
        return None
    return {**dict(row), **{name: json.loads(row[name]) for name in ("messages", "read", "lines")}}


def open_one(connection: sqlite3.Connection, project: Project, model: str, *, writer: str) -> dict:
    rows = messages(connection, project, writer=writer)
    kept = [{name: row[name] for name in ASKED} for row in rows]
    read = judged(connection, project, rows, writer=writer)
    connection.execute(
        """INSERT OR REPLACE INTO prompt_choices (project, model, digest, prompts, messages, read, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            *(project.id, model, digest(project, model, rows), prompts_digest(project, model)),
            *(dumps(kept), dumps(read), now()),
        ),
    )
    return opened(connection, project, model)


def unmeasured(project: Project, model: str, choice: dict | None) -> list[str]:
    """The prompts still to try, the slowest last."""
    done = {line["name"] for line in choice["lines"]} if choice else set()
    return [name for name in ORDER if name in measure.baselines(project, model) and name not in done]


def keep(
    connection: sqlite3.Connection, project: Project, model: str, made: str, name: str, measured: dict
) -> None:
    """One more prompt is measured. The last one names the best. Nothing is kept of an earlier choice."""
    choice = opened(connection, project, model)
    if choice is None or choice["digest"] != made:
        return
    lines = [*choice["lines"], line(project, name, choice["messages"], measured)]
    if unmeasured(project, model, {"lines": lines}):
        connection.execute(
            "UPDATE prompt_choices SET lines = ? WHERE project = ? AND model = ?",
            (dumps(lines), project.id, model),
        )
        return
    save(
        connection,
        project,
        model,
        made=made,
        prompts=choice["prompts"],
        count=len(choice["messages"]),
        lines=lines,
        seconds=sum(line["seconds"] for line in lines),
    )
    connection.execute("DELETE FROM prompt_choices WHERE project = ? AND model = ?", (project.id, model))
