"""The swarms made before the agents shared one thread. They can still be read, and no new one is made."""

from __future__ import annotations

import json
import sqlite3

from studio import gpu_job
from studio.db import now
from studio.errors import Refused
from studio.limits import EARLIER_SWARMS_SHOWN
from studio.trainer import Trainer

REPLACED = "The studio was updated while it was running."


def listed(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute(
        "SELECT * FROM swarms ORDER BY created_at DESC LIMIT ?", (EARLIER_SWARMS_SHOWN,)
    ).fetchall()
    return [
        {
            "id": row["id"],
            "subject": row["subject"],
            "models": [seat["label"] for seat in json.loads(row["seats"])],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def read(connection: sqlite3.Connection, name: str) -> dict:
    row = connection.execute("SELECT * FROM swarms WHERE id = ?", (name,)).fetchone()
    if row is None:
        raise Refused("There is no such swarm")
    messages = connection.execute(
        "SELECT thread, seat, text, finished FROM swarm_messages WHERE swarm = ? ORDER BY thread, turn",
        (name,),
    ).fetchall()
    return {
        "id": row["id"],
        "subject": row["subject"],
        "models": [seat["label"] for seat in json.loads(row["seats"])],
        "created_at": row["created_at"],
        "messages": [{**dict(message), "finished": bool(message["finished"])} for message in messages],
    }


def _is_open(connection: sqlite3.Connection, job_id: str) -> bool:
    row = connection.execute("SELECT state FROM ledger WHERE id = ?", (job_id,)).fetchone()
    return row is not None and row["state"] != "settled"


def close_unfinished(connection: sqlite3.Connection, trainer: Trainer) -> None:
    """One that the previous studio left running: its messages stay, and the Mac is free again."""
    rows = connection.execute("SELECT id, job FROM swarms WHERE status IN ('waiting', 'running')").fetchall()
    for row in rows:
        held = json.loads(row["job"]) if row["job"] else None
        if held is not None and _is_open(connection, held["job"]["id"]):
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), held["call_id"])
        connection.execute(
            "UPDATE swarms SET status = 'stopped', reason = ?, phase = '', ended_at = ? WHERE id = ?",
            (REPLACED, now(), row["id"]),
        )
