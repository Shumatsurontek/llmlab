"""What was spent, what is reserved, and the refusal when a job could pass the limit."""

from __future__ import annotations

import json
import sqlite3

from studio.config import PREVIEW_OFF, previewing
from studio.db import now, transaction
from studio.errors import Refused
from studio.limits import CLAUDE_LIMIT_USD, CLAUDE_READ_USD, gpu_budget_usd

GPU_ACCOUNTS = ("modal", "mac", "fake")
ESTIMATE = "estimate"
QUESTION = "ask"
DRAFT = "draft"
CHANGE = "change"
BUSY = {
    QUESTION: "Claude is still answering another question. One at a time.",
    DRAFT: "Claude is still working on a new use case. One at a time.",
    CHANGE: "Claude is still reading another change. One at a time.",
}

NOTES = {QUESTION: "question", DRAFT: "use case", CHANGE: "change"}


def committed(connection: sqlite3.Connection, account: str) -> tuple[float, float]:
    """Settled dollars, then dollars held by jobs that may still be running."""
    row = connection.execute(
        """SELECT COALESCE(SUM(CASE WHEN state = 'settled' THEN spent_usd ELSE 0 END), 0) AS spent,
                  COALESCE(SUM(CASE WHEN state != 'settled' THEN reserved_usd ELSE 0 END), 0) AS held
           FROM ledger WHERE account = ?""",
        (account,),
    ).fetchone()
    return row["spent"], row["held"]


def estimated(connection: sqlite3.Connection, account: str) -> float:
    """The part of what was spent that the machine's owner could not confirm."""
    row = connection.execute(
        "SELECT COALESCE(SUM(spent_usd), 0) AS usd FROM ledger WHERE account = ? AND note = ?",
        (account, ESTIMATE),
    ).fetchone()
    return row["usd"]


def reserve_gpu(
    connection: sqlite3.Connection,
    *,
    account: str,
    job_id: str,
    pipeline_id: str,
    loop: int,
    step: str,
    worst_usd: float,
) -> None:
    assert account in GPU_ACCOUNTS, f"{account} is not a GPU account"
    assert worst_usd > 0 or account != "modal", "a job at Modal is never free"
    budget = gpu_budget_usd()
    with transaction(connection):
        busy = connection.execute(
            "SELECT pipeline_id, step, state FROM ledger WHERE account = ? AND state != 'settled'", (account,)
        ).fetchone()
        if busy is not None:
            detail = "may still be running" if busy["state"] == "unconfirmed" else "is running"
            raise Refused(
                f"Another GPU job {detail} ({busy['step']} in {busy['pipeline_id']}). One at a time."
            )
        spent, _ = committed(connection, account)
        if spent + worst_usd > budget:
            raise Refused(
                f"This job could cost ${worst_usd:.2f} and ${spent:.2f} is already spent. "
                f"That could pass the ${budget:.2f} limit."
            )
        connection.execute(
            "INSERT INTO ledger VALUES (?, ?, ?, ?, ?, 'open', ?, 0, '', ?, NULL)",
            (job_id, account, pipeline_id, loop, step, worst_usd, now()),
        )


def sent(connection: sqlite3.Connection, job_id: str) -> None:
    """The age of a job counts from here: preparing its machine's image is not its time."""
    connection.execute("UPDATE ledger SET created_at = ? WHERE id = ?", (now(), job_id))


def update_spent(connection: sqlite3.Connection, job_id: str, spent_usd: float) -> None:
    connection.execute(
        "UPDATE ledger SET spent_usd = MAX(spent_usd, ?) WHERE id = ? AND state != 'settled'",
        (spent_usd, job_id),
    )


def settle(connection: sqlite3.Connection, job_id: str, *, spent_usd: float, note: str) -> None:
    connection.execute(
        """UPDATE ledger SET state = 'settled', spent_usd = MAX(spent_usd, ?), note = ?, settled_at = ?
           WHERE id = ? AND state != 'settled'""",
        (spent_usd, note, now(), job_id),
    )


def add_download(connection: sqlite3.Connection, job_id: str, usd: float) -> None:
    """Comes after the job is settled, and stays inside what was approved for it."""
    connection.execute("UPDATE ledger SET spent_usd = spent_usd + ? WHERE id = ?", (usd, job_id))


def mark_unconfirmed(connection: sqlite3.Connection, job_id: str, note: str) -> None:
    connection.execute(
        "UPDATE ledger SET state = 'unconfirmed', note = ? WHERE id = ? AND state != 'settled'",
        (note, job_id),
    )


def record_claude(
    connection: sqlite3.Connection,
    *,
    account: str,
    entry_id: str,
    pipeline_id: str,
    loop: int,
    step: str,
    ceiling_usd: float,
    spent_usd: float,
    note: str,
) -> None:
    connection.execute(
        "INSERT INTO ledger VALUES (?, ?, ?, ?, ?, 'settled', ?, ?, ?, ?, ?)",
        (entry_id, account, pipeline_id, loop, step, ceiling_usd, spent_usd, note, now(), now()),
    )


def _promised(connection: sqlite3.Connection, account: str) -> float:
    """What the runs already approved may still use. After the writing, only the proposal is left to pay."""
    writer = "claude" if account == "claude" else "stand-in"
    rows = connection.execute(
        """SELECT p.loop, p.max_loops, p.config, c.status AS checked,
                  (SELECT COALESCE(SUM(spent_usd), 0) FROM ledger
                   WHERE pipeline_id = p.id AND account = ?) AS spent
           FROM pipelines p JOIN steps c ON c.pipeline_id = p.id AND c.loop = p.loop AND c.name = 'check'
           WHERE p.writer = ? AND p.status IN ('running', 'waiting')""",
        (account, writer),
    ).fetchall()
    total = 0.0
    for row in rows:
        config = json.loads(row["config"])
        left = max(0.0, config["claude_ceiling_usd"] - row["spent"])
        if row["loop"] == row["max_loops"] and row["checked"] == "done":
            left = min(left, CLAUDE_READ_USD[config["pilot_model"]])
        total += left
    return total


def claude_left(connection: sqlite3.Connection, account: str) -> float:
    """What a new run or a new question may still use, once everything already approved is set aside."""
    if previewing():
        return 0.0
    spent, held = committed(connection, account)
    return max(0.0, CLAUDE_LIMIT_USD - spent - held - _promised(connection, account))


def claude_refusal(connection: sqlite3.Connection, *, account: str, worst_usd: float) -> str:
    """Why a new run may not start, or nothing. A run already approved keeps the limit it was given."""
    left = claude_left(connection, account)
    if worst_usd <= left + 1e-9:
        return ""
    if previewing():
        return PREVIEW_OFF
    return (
        f"Claude could use up to ${worst_usd:.2f} for this version, and only ${left:.2f} is left of the "
        f"studio's ${CLAUDE_LIMIT_USD:.2f} limit. Ask for fewer new examples, or none."
    )


def question_open(connection: sqlite3.Connection, kind: str = QUESTION) -> bool:
    row = connection.execute("SELECT 1 FROM ledger WHERE step = ? AND state = 'open'", (kind,)).fetchone()
    return row is not None


def reserve_question(
    connection: sqlite3.Connection, *, account: str, entry_id: str, worst_usd: float, kind: str = QUESTION
) -> None:
    """One at a time of each kind, and none that could take Claude past its limit."""
    with transaction(connection):
        if question_open(connection, kind):
            raise Refused(BUSY[kind])
        left = claude_left(connection, account)
        if worst_usd > left + 1e-9:
            if previewing():
                raise Refused(PREVIEW_OFF)
            raise Refused(
                f"This could cost ${worst_usd:.2f} and only ${left:.2f} is left. "
                f"That could pass the ${CLAUDE_LIMIT_USD:.2f} limit."
            )
        connection.execute(
            "INSERT INTO ledger VALUES (?, ?, '', 0, ?, 'open', ?, 0, ?, ?, NULL)",
            (entry_id, account, kind, worst_usd, NOTES[kind], now()),
        )


def close_lost_questions(connection: sqlite3.Connection) -> None:
    """A studio that stopped during a question never learned its cost, so it counts at its ceiling."""
    connection.execute(
        """UPDATE ledger SET state = 'settled', spent_usd = reserved_usd,
           note = note || ', real cost unknown', settled_at = ? WHERE step IN (?, ?, ?) AND state = 'open'""",
        (now(), QUESTION, DRAFT, CHANGE),
    )


def loop_spent(
    connection: sqlite3.Connection, pipeline_id: str, loop: int, accounts: tuple[str, ...]
) -> float:
    marks = ",".join("?" * len(accounts))
    row = connection.execute(
        f"""SELECT COALESCE(SUM(CASE WHEN state = 'unconfirmed' THEN reserved_usd ELSE spent_usd END), 0) AS s
            FROM ledger WHERE pipeline_id = ? AND loop = ? AND account IN ({marks})""",
        (pipeline_id, loop, *accounts),
    ).fetchone()
    return row["s"]


def step_costs(connection: sqlite3.Connection, pipeline_id: str) -> dict[tuple[int, str], dict]:
    """Dollars per step, with the GPU and Claude kept apart because different accounts pay for them."""
    rows = connection.execute(
        """SELECT loop, step, account, SUM(spent_usd) AS spent FROM ledger
           WHERE pipeline_id = ? GROUP BY loop, step, account""",
        (pipeline_id,),
    ).fetchall()
    costs: dict[tuple[int, str], dict] = {}
    for row in rows:
        entry = costs.setdefault((row["loop"], row["step"]), {"gpu_usd": 0.0, "claude_usd": 0.0})
        entry["gpu_usd" if row["account"] in GPU_ACCOUNTS else "claude_usd"] += row["spent"]
    return costs
