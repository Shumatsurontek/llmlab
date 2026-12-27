"""Keeps one conversation between agents going on this Mac: starts it, pauses it, takes it back, and saves
each message. Only the person starts one, it is free, and nothing of it leaves this Mac."""

from __future__ import annotations

import json
import random
import sqlite3
import time
import uuid

from studio import catalogue, gpu_job, ledger, llama, local_job, memory
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import BATTERY_CHECK_SECONDS, MAX_CHAT_CHARS, REST_MAX_SECONDS
from studio.swarms import cast, models, old, thread
from studio.swarms.limits import (
    AGENT_CHARACTER_CHARS,
    AGENT_NAME_CHARS,
    TALK_AGENTS,
    TALK_ALL_MESSAGES,
    TALK_FEWEST,
    TALK_FINISH_SECONDS,
    TALK_MEMORY_MESSAGES,
    TALK_MESSAGES,
    TALK_SECONDS,
    TALK_SPARE_SECONDS,
    TALKS_SHOWN,
)
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer, local, swarm_job

KIND = "swarm"
MACHINE = "mac"
SUBJECT = "Let's plan a picnic for Sunday. What do we need?"
SUBJECTS = (
    SUBJECT,
    "We have 200 euros and one weekend to make our street nicer. What do we do?",
    "Should a small company let AI agents answer its customers alone?",
)
KEPT_FREE_GB = 4.0
MOST_SEED = 1_000_000
PAUSE, STOP = "pause", "stop"
PAUSED, STOPPED = "You paused it.", "You stopped it."
GAVE_WAY = "Your studio needed this Mac for something else, so they paused."
KILLED = "Something outside the studio ended it. What they said is kept."
CLOSED = "The studio closed while they were getting ready."
BUSY = "This Mac is busy with a run, a measure or another conversation. Try again when it is done."
ENDINGS = {
    "messages": f"They stop every {TALK_MESSAGES} messages.",
    "time": f"They reached the limit of {TALK_SECONDS // 60} minutes.",
    "silence": "Nobody had anything new to say.",
}
ELSEWHERE = ("prompt_checks", "activations", "insides", "benchmark_jobs")
LIMITS = {
    "fewest": TALK_FEWEST,
    "agents": TALK_AGENTS,
    "messages": TALK_MESSAGES,
    "all_messages": TALK_ALL_MESSAGES,
    "minutes": TALK_SECONDS // 60,
    "remembered": TALK_MEMORY_MESSAGES,
    "subject_chars": MAX_CHAT_CHARS,
    "name_chars": AGENT_NAME_CHARS,
    "character_chars": AGENT_CHARACTER_CHARS,
}
SHOWN = ("id", "name", "animal", "color", "character", "way", "made", "older", "changed")
KEPT = ("id", "name", "animal", "color", "character", "way", "made", "system", "file", "memory_gb")


def _free_gb(trainer: Trainer) -> float | None:
    """What this Mac can give without slowing the other apps down. The simulation loads nothing."""
    if trainer.name == "fake":
        return None
    return max(0.0, memory.available_gb(memory.read()) - KEPT_FREE_GB)


def _told(agent: dict) -> dict:
    return {**{key: agent[key] for key in SHOWN if key in agent}, "talks": agent["way"] == thread.WORDS}


def start_page(connection: sqlite3.Connection, paths: Paths, trainer: Trainer) -> dict:
    agents = cast.everyone(connection, paths, trainer)
    rows = connection.execute(
        """SELECT c.*, (SELECT COUNT(*) FROM conversation_messages m WHERE m.conversation = c.id) AS said
           FROM conversations c ORDER BY c.created_at DESC LIMIT ?""",
        (TALKS_SHOWN,),
    ).fetchall()
    return {
        "agents": [
            {
                **_told(agent),
                "heard": cast.heard(connection, agent),
                "memory_gb": round(agent["memory_gb"], 1),
            }
            for agent in agents
        ],
        "free_gb": _free_gb(trainer),
        "suggested": cast.suggested(agents),
        "subjects": SUBJECTS,
        "limits": LIMITS,
        "animals": cast.ANIMALS,
        "colors": cast.COLORS,
        "close_colors": cast.CLOSE_COLORS,
        "conversations": [
            {
                **{key: row[key] for key in ("id", "subject", "status", "said", "created_at")},
                "agents": [
                    {key: one[key] for key in ("name", "animal", "color")}
                    for one in json.loads(row["agents"])
                ],
            }
            for row in rows
        ],
        "swarms": old.listed(connection),
    }


def _refuse_if_busy(connection: sqlite3.Connection) -> None:
    held = connection.execute(
        """SELECT EXISTS (SELECT 1 FROM ledger WHERE account IN ('mac', 'fake') AND state != 'settled')
           OR EXISTS (SELECT 1 FROM conversations WHERE status IN ('waiting', 'running')) AS busy"""
    ).fetchone()["busy"]
    if held or _wanted_elsewhere(connection):
        raise Refused(BUSY)


def _wanted_elsewhere(connection: sqlite3.Connection) -> bool:
    """Whether something else of the person waits for this Mac. A conversation always gives way."""
    tables = " ".join(f"OR EXISTS (SELECT 1 FROM {name} WHERE status = 'waiting')" for name in ELSEWHERE)
    return bool(
        connection.execute(
            f"""SELECT EXISTS (SELECT 1 FROM pipelines WHERE status = 'running')
                OR EXISTS (SELECT 1 FROM judge_checks WHERE state = 'waiting') {tables} AS wanted"""
        ).fetchone()["wanted"]
    )


def _refuse_if_no_room(trainer: Trainer, agents: list[dict]) -> None:
    if trainer.name == "fake":
        return
    refusal = trainer.unavailable(MACHINE)
    if refusal:
        raise Refused(refusal)
    needed, free = sum(agent["memory_gb"] for agent in agents), _free_gb(trainer)
    if needed > free:
        raise Refused(
            f"Together they need {needed:.1f} GB of memory and this Mac has {free:.1f} GB free. "
            "Choose fewer or smaller agents, or close other apps."
        )


def ask(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, *, subject: str, agents: list[str]
) -> str:
    subject = " ".join(subject.split())
    if not subject or len(subject) > MAX_CHAT_CHARS:
        raise Refused(f"The subject has 1 to {MAX_CHAT_CHARS} characters")
    if not TALK_FEWEST <= len(agents) <= TALK_AGENTS or len(set(agents)) != len(agents):
        raise Refused(f"Choose {TALK_FEWEST} to {TALK_AGENTS} different agents")
    here = {agent["id"]: agent for agent in cast.everyone(connection, paths, trainer)}
    if any(name not in here for name in agents):
        raise Refused("One of these agents has no model on this Mac")
    chosen = [here[name] for name in agents]
    _refuse_if_no_room(trainer, chosen)
    name = uuid.uuid4().hex[:8]
    with transaction(connection):
        _refuse_if_busy(connection)
        connection.execute(
            """INSERT INTO conversations (id, subject, agents, seed, status, created_at)
               VALUES (?, ?, ?, ?, 'waiting', ?)""",
            (
                name,
                subject,
                dumps([{key: agent[key] for key in KEPT} for agent in chosen]),
                random.randrange(MOST_SEED),
                now(),
            ),
        )
    return name


def _row(connection: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM conversations WHERE id = ?", (name,)).fetchone()
    if row is None:
        raise Refused("There is no such conversation")
    return row


def _messages(connection: sqlite3.Connection, name: str, first: int = 0) -> list[dict]:
    rows = connection.execute(
        """SELECT place, seat, text, "to", answers, ending, piece, times, chosen, note, told, refused,
           seconds, at FROM conversation_messages WHERE conversation = ? AND place >= ? ORDER BY place""",
        (name, first),
    ).fetchall()
    return [{**dict(row), "refused": json.loads(row["refused"])} for row in rows]


def state(connection: sqlite3.Connection, name: str) -> dict:
    """What changes while they talk, without the messages."""
    row = _row(connection, name)
    said = connection.execute(
        "SELECT COUNT(*) AS n FROM conversation_messages WHERE conversation = ?", (name,)
    ).fetchone()["n"]
    return {
        **{key: row[key] for key in ("status", "reason", "phase", "wanted")},
        "writing": json.loads(row["writing"]),
        "said": said,
        "until": min(row["since"] + TALK_MESSAGES, TALK_ALL_MESSAGES),
        "can_go_on": row["status"] in ("paused", "stopped", "ended") and said < TALK_ALL_MESSAGES,
    }


def read(connection: sqlite3.Connection, name: str) -> dict:
    row = _row(connection, name)
    return {
        **{key: row[key] for key in ("id", "subject", "created_at")},
        "agents": [_told(agent) for agent in json.loads(row["agents"])],
        "state": state(connection, name),
        "messages": _messages(connection, name),
        "limits": LIMITS,
        "colors": cast.COLORS,
        "close_colors": cast.CLOSE_COLORS,
    }


def news(connection: sqlite3.Connection, name: str, last: int) -> dict:
    """The messages from the last one known, which a stop may have shortened, and the state."""
    messages = _messages(connection, name, last)
    return {"state": state(connection, name), "messages": messages}


def pause(connection: sqlite3.Connection, name: str) -> None:
    """The one who is writing finishes first. A stop that was asked for wins."""
    _leave(connection, name, "paused", PAUSED)
    connection.execute(
        "UPDATE conversations SET wanted = 'pause' WHERE id = ? AND status = 'running' AND wanted = ''",
        (name,),
    )


def stop(connection: sqlite3.Connection, name: str) -> None:
    _leave(connection, name, "stopped", STOPPED)
    connection.execute(
        "UPDATE conversations SET wanted = 'stop' WHERE id = ? AND status = 'running'", (name,)
    )
    connection.execute(
        "UPDATE conversations SET status = 'stopped', reason = ? WHERE id = ? AND status = 'paused'",
        (STOPPED, name),
    )


def _leave(connection: sqlite3.Connection, name: str, status: str, reason: str) -> None:
    _row(connection, name)
    connection.execute(
        "UPDATE conversations SET status = ?, reason = ?, ended_at = ? WHERE id = ? AND status = 'waiting'",
        (status, reason, now(), name),
    )


def go_on(connection: sqlite3.Connection, trainer: Trainer, name: str) -> None:
    """Takes the thread back where it stopped, with new limits. The whole of it still has one."""
    row = _row(connection, name)
    told = state(connection, name)
    if row["status"] in ("waiting", "running"):
        raise Refused("They are already talking")
    if not told["can_go_on"]:
        raise Refused(f"This conversation has {TALK_ALL_MESSAGES} messages, the most the studio keeps.")
    _refuse_if_no_room(trainer, [{"bytes": None, **agent} for agent in json.loads(row["agents"])])
    with transaction(connection):
        _refuse_if_busy(connection)
        connection.execute(
            """UPDATE conversations SET status = 'waiting', reason = '', phase = '', wanted = '', since = ?,
               writing = 'null', job = NULL, ended_at = NULL WHERE id = ?""",
            (told["said"], name),
        )


def next_asked(connection: sqlite3.Connection) -> str | None:
    """The one that a closed studio left running, then the one that waits."""
    row = connection.execute(
        """SELECT id FROM conversations WHERE status IN ('waiting', 'running')
           ORDER BY status = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else row["id"]


def left_running(connection: sqlite3.Connection) -> str | None:
    row = connection.execute("SELECT id FROM conversations WHERE status = 'running' LIMIT 1").fetchone()
    return None if row is None else row["id"]


def _end(connection: sqlite3.Connection, name: str, status: str, reason: str) -> None:
    connection.execute(
        """UPDATE conversations SET status = ?, reason = ?, phase = '', wanted = '', writing = 'null',
           ended_at = ? WHERE id = ?""",
        (status, reason, now(), name),
    )


def clear_unconfirmed(connection: sqlite3.Connection, trainer: Trainer) -> None:
    """Asks once more about a conversation that ended without a proof that this Mac is free again."""
    rows = connection.execute(
        """SELECT c.id, c.job FROM conversations c JOIN ledger l ON l.id = json_extract(c.job, '$.job.id')
           WHERE l.state = 'unconfirmed' AND c.status NOT IN ('waiting', 'running')"""
    ).fetchall()
    for row in rows:
        held = json.loads(row["job"])
        job = gpu_job.stored(held["job"])
        if gpu_job.stop(connection, trainer, job, held["call_id"], attempts=1):
            connection.execute(
                "UPDATE conversations SET reason = replace(reason, ?, ?) WHERE id = ?",
                (gpu_job.not_confirmed(job), gpu_job.CONFIRMED_LATER[MACHINE], row["id"]),
            )


def _make_job(connection: sqlite3.Connection, trainer: Trainer, row: sqlite3.Row) -> Job:
    agents = json.loads(row["agents"])
    simulated = trainer.name == "fake"
    gone = [agent["name"] for agent in agents if not simulated and not cast.is_here(agent)]
    if gone:
        raise StudioError(f"The model of {gone[0]} is no longer on this Mac.")
    said = _messages(connection, row["id"])
    job_id = f"{row['id']}-{KIND}-{uuid.uuid4().hex[:6]}"
    return Job(
        id=job_id,
        kind=KIND,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=TALK_SECONDS + REST_MAX_SECONDS + TALK_SPARE_SECONDS,
        download_gb=0.0,
        spec={
            "server": "" if simulated else llama.binary(),
            "mark": models.mark(job_id),
            "subject": row["subject"],
            "agents": agents,
            "said": [{key: one[key] for key in ("seat", "text", "ending")} for one in said],
            "seed": row["seed"],
            "most_messages": min(TALK_MESSAGES, TALK_ALL_MESSAGES - len(said)),
            "most_seconds": TALK_SECONDS,
        },
    )


def _begin(connection: sqlite3.Connection, trainer: Trainer, row: sqlite3.Row) -> dict | None:
    """Nothing when another job took the Mac first. The conversation then keeps its place."""

    def keep(held: dict) -> None:
        connection.execute(
            "UPDATE conversations SET status = 'running', job = ? WHERE id = ?", (dumps(held), row["id"])
        )

    with local_job.preparing():
        job = _make_job(connection, trainer, row)
    return local_job.start(connection, trainer, job, owner=row["id"], loop=0, step=KIND, keep=keep)


def work_one(connection: sqlite3.Connection, trainer: Trainer, name: str) -> None:
    """Follows a conversation until it rests, or takes back the one that a closed studio left running."""
    row = _row(connection, name)
    if row["status"] == "running":
        try:
            held = local_job.take_back(connection, trainer, row["job"])
        except local_job.Ended:
            return _end(connection, name, "paused", CLOSED)
    else:
        try:
            held = _begin(connection, trainer, row)
        except local_job.Ended as why:
            return _end(connection, name, "stopped", str(why))
        if held is None:
            return None
    return _end(connection, name, *_follow(connection, trainer, name, held))


class _Follower:
    """Saves each message as it comes. It reads the job from its start, so nothing is lost after a restart."""

    def __init__(self, connection: sqlite3.Connection, trainer: Trainer, name: str, held: dict) -> None:
        self.connection, self.trainer, self.name = connection, trainer, name
        self.job, self.call_id, self.cursor = gpu_job.stored(held["job"]), held["call_id"], 0

    def read(self):
        update = self.trainer.poll(self.job, self.call_id, self.cursor)
        self.cursor = update.cursor
        with transaction(self.connection):
            for event in update.events:
                self._keep(event)
        return update

    def _keep(self, event: dict) -> None:
        if event["type"] == "phase":
            self.connection.execute(
                "UPDATE conversations SET phase = ? WHERE id = ?", (event["name"], self.name)
            )
        elif event["type"] == "writing":
            self.connection.execute(
                "UPDATE conversations SET writing = ? WHERE id = ?",
                (dumps({key: event[key] for key in ("place", "seat", "to", "answers")}), self.name),
            )
        elif event["type"] == "message":
            kept = ("place", "seat", "text", "to", "answers", "ending", "piece", "times")
            kept += ("chosen", "note", "told", "refused", "seconds", "at")
            event = {**event, "refused": dumps(event["refused"])}
            self.connection.execute(
                """INSERT OR IGNORE INTO conversation_messages
                   (conversation, place, seat, text, "to", answers, ending, piece, times, chosen, note,
                    told, refused, seconds, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (self.name, *(event[key] for key in kept)),
            )
            self.connection.execute("UPDATE conversations SET writing = 'null' WHERE id = ?", (self.name,))

    def close(self) -> str:
        """Ends the job and saves what it said until then. The sentence says when its end isn't confirmed."""
        confirmed = gpu_job.stop(self.connection, self.trainer, self.job, self.call_id)
        try:
            while self.read().more:
                pass
        except ConnectionLost:
            pass
        return "" if confirmed else f" {gpu_job.not_confirmed(self.job)}"


def _follow(connection: sqlite3.Connection, trainer: Trainer, name: str, held: dict) -> tuple[str, str]:
    follower = _Follower(connection, trainer, name, held)
    checked, resting = time.monotonic(), None
    while True:
        try:
            update = follower.read()
        except ConnectionLost:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            continue
        if update.state in FINAL_STATES:
            ledger.settle(connection, follower.job.id, spent_usd=0.0, note=update.state)
            if update.state == "cancelled":
                return "paused", update.reason or CLOSED
            if update.state == "failed":
                why = KILLED if update.error == local.KILLED else f"It broke off: {update.error}"
                return "stopped", why
            return "ended", ENDINGS[update.result["ended"]]
        row = _row(connection, name)
        if row["wanted"] == STOP:
            asked_at, late = time.time(), follower.close()
            _keep_what_was_shown(connection, row, asked_at)
            return "stopped", STOPPED + late
        why = PAUSED if row["wanted"] == PAUSE else GAVE_WAY if _wanted_elsewhere(connection) else ""
        if why and resting is None:
            resting = _last_to_finish(connection, row), time.monotonic() + TALK_FINISH_SECONDS
        if resting is not None and _has_finished(connection, name, *resting):
            late = follower.close()
            _drop_after(connection, name, resting[0])
            return "paused", (why or PAUSED) + late
        if time.monotonic() - checked > BATTERY_CHECK_SECONDS:
            checked, trouble = time.monotonic(), trainer.interruption(follower.job)
            if trouble:
                return "paused", trouble + follower.close()
        time.sleep(gpu_job.POLL_SECONDS)


def _last_to_finish(connection: sqlite3.Connection, row: sqlite3.Row) -> int:
    """The place of the message that is being written or shown now. It is the last one before the pause."""
    writing = json.loads(row["writing"])
    if writing is not None:
        return writing["place"]
    last = connection.execute(
        "SELECT MAX(place) AS place FROM conversation_messages WHERE conversation = ?", (row["id"],)
    ).fetchone()["place"]
    return -1 if last is None else last


def _has_finished(connection: sqlite3.Connection, name: str, place: int, deadline: float) -> bool:
    """Whether the page has shown the whole of that message. Nobody is waited for without an end."""
    message = connection.execute(
        "SELECT at + seconds AS shown FROM conversation_messages WHERE conversation = ? AND place = ?",
        (name, place),
    ).fetchone()
    shown = place < 0 or (message is not None and time.time() >= message["shown"])
    return shown or time.monotonic() > deadline


def _drop_after(connection: sqlite3.Connection, name: str, place: int) -> None:
    """A message made while the last one was still on its way was never shown."""
    connection.execute(
        "DELETE FROM conversation_messages WHERE conversation = ? AND place > ?", (name, place)
    )


def _keep_what_was_shown(connection: sqlite3.Connection, row: sqlite3.Row, asked_at: float) -> None:
    """A stop cuts at once: the last message keeps the words that the page had shown, and one that had not
    started is dropped. The others never read it."""
    last = connection.execute(
        "SELECT * FROM conversation_messages WHERE conversation = ? ORDER BY place DESC LIMIT 1", (row["id"],)
    ).fetchone()
    if last is None or asked_at >= last["at"] + last["seconds"] or last["ending"] != swarm_job.DONE:
        return
    key = (row["id"], last["place"])
    if asked_at < last["at"]:
        connection.execute("DELETE FROM conversation_messages WHERE conversation = ? AND place = ?", key)
        return
    way = json.loads(row["agents"])[last["seat"]]["way"]
    shown = swarm_job.shown_after(way, last["text"], asked_at - last["at"])
    if shown != last["text"]:
        connection.execute(
            """UPDATE conversation_messages SET text = ?, ending = 'stopped'
               WHERE conversation = ? AND place = ?""",
            (shown, *key),
        )
