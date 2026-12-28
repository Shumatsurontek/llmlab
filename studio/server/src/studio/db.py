from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from studio.settings import BEFORE_METHODS

BUSY_TIMEOUT_SECONDS = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, pipeline_id TEXT, loop INTEGER,
    writer TEXT NOT NULL, model TEXT NOT NULL, prompt TEXT NOT NULL,
    calls INTEGER NOT NULL, received INTEGER NOT NULL, cost_usd REAL NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, batch_id TEXT NOT NULL,
    source TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
    language TEXT NOT NULL, topic TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected')),
    approved_by TEXT NOT NULL CHECK (approved_by IN ('', 'person', 'checks')),
    problems TEXT NOT NULL, copy_of TEXT NOT NULL, wrong TEXT NOT NULL, reviewed INTEGER NOT NULL,
    meaning TEXT NOT NULL, meaning_state TEXT NOT NULL
        CHECK (meaning_state IN ('unread', 'clear', 'unclear')),
    edited INTEGER NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS examples_by_project ON examples (project, status);

CREATE TABLE IF NOT EXISTS datasets (
    project TEXT NOT NULL, version INTEGER NOT NULL, sha TEXT NOT NULL,
    train INTEGER NOT NULL, validation INTEGER NOT NULL, approved_by_person INTEGER NOT NULL,
    summary TEXT NOT NULL, rows TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (project, version), UNIQUE (project, sha)
);

CREATE TABLE IF NOT EXISTS measurements (
    key TEXT PRIMARY KEY, project TEXT NOT NULL, model TEXT NOT NULL, variant TEXT NOT NULL,
    test TEXT NOT NULL, pipeline_id TEXT, loop INTEGER, judge TEXT NOT NULL,
    metrics TEXT NOT NULL, answers TEXT NOT NULL, seconds REAL NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipelines (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, trainer TEXT NOT NULL, writer TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'waiting', 'stopped', 'failed', 'done')),
    reason TEXT NOT NULL, config TEXT NOT NULL, loop INTEGER NOT NULL, max_loops INTEGER NOT NULL,
    stop_requested INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    pipeline_id TEXT NOT NULL REFERENCES pipelines (id), loop INTEGER NOT NULL, name TEXT NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('todo', 'running', 'waiting', 'done', 'skipped', 'failed', 'stopped')),
    attempts INTEGER NOT NULL, inputs TEXT NOT NULL, outputs TEXT NOT NULL, decision TEXT,
    error TEXT NOT NULL, job TEXT, started_at TEXT, ended_at TEXT, seconds REAL NOT NULL,
    PRIMARY KEY (pipeline_id, loop, name)
);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, pipeline_id TEXT NOT NULL, loop INTEGER NOT NULL,
    step TEXT NOT NULL, type TEXT NOT NULL, payload TEXT NOT NULL, at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_pipeline ON events (pipeline_id, seq);

CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, pipeline_id TEXT NOT NULL, loop INTEGER NOT NULL,
    question TEXT NOT NULL, answer TEXT NOT NULL, button TEXT NOT NULL, refused TEXT NOT NULL,
    read TEXT NOT NULL, model TEXT NOT NULL, cost_usd REAL NOT NULL, created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS talks (id TEXT PRIMARY KEY, project TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, talk_id TEXT NOT NULL REFERENCES talks (id), question TEXT NOT NULL,
    about TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'done', 'failed', 'stopped')),
    stop_requested INTEGER NOT NULL DEFAULT 0, looked TEXT NOT NULL DEFAULT '[]',
    answer TEXT NOT NULL DEFAULT 'null',
    button TEXT NOT NULL DEFAULT 'null', notes TEXT NOT NULL DEFAULT '[]', sent TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '', model TEXT NOT NULL, cost_usd REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, ended_at TEXT
);

CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY, files TEXT NOT NULL, words TEXT NOT NULL, project TEXT NOT NULL,
    created_at TEXT NOT NULL, origin TEXT NOT NULL DEFAULT '{}',
    shown TEXT NOT NULL DEFAULT '[]', name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS changes (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, said TEXT NOT NULL, model TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN
        ('reading', 'proposed', 'applied', 'undone', 'dropped', 'failed', 'stopped')),
    wanted TEXT NOT NULL DEFAULT 'null', before TEXT NOT NULL DEFAULT 'null',
    after TEXT NOT NULL DEFAULT 'null', error TEXT NOT NULL DEFAULT '', cost_usd REAL NOT NULL DEFAULT 0,
    seconds REAL NOT NULL DEFAULT 0, stop_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, applied_at TEXT
);

CREATE TABLE IF NOT EXISTS drafts (
    id TEXT PRIMARY KEY, sentence TEXT NOT NULL, model TEXT NOT NULL,
    state TEXT NOT NULL
        CHECK (state IN ('proposing', 'proposed', 'free', 'failed', 'stopped', 'open', 'made')),
    job TEXT NOT NULL DEFAULT '' CHECK (job IN ('', 'examples', 'test')), wanted INTEGER NOT NULL DEFAULT 0,
    stop_requested INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '',
    idea TEXT NOT NULL DEFAULT 'null', rules TEXT NOT NULL DEFAULT '[]',
    examples TEXT NOT NULL DEFAULT '[]', test TEXT NOT NULL DEFAULT '[]',
    left_out TEXT NOT NULL DEFAULT '{}', test_read INTEGER NOT NULL DEFAULT 0,
    project TEXT NOT NULL DEFAULT '', cost_usd REAL NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS versions (
    project TEXT NOT NULL, number INTEGER NOT NULL, pipeline_id TEXT NOT NULL REFERENCES pipelines (id),
    loop INTEGER NOT NULL, PRIMARY KEY (project, number), UNIQUE (pipeline_id, loop)
);

CREATE TABLE IF NOT EXISTS insides (
    pipeline_id TEXT NOT NULL REFERENCES pipelines (id), loop INTEGER NOT NULL, model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, cost TEXT,
    seconds_left REAL, created_at TEXT NOT NULL, ended_at TEXT, PRIMARY KEY (pipeline_id, loop)
);

CREATE TABLE IF NOT EXISTS activations (
    pipeline_id TEXT NOT NULL REFERENCES pipelines (id), loop INTEGER NOT NULL, model TEXT NOT NULL,
    typed INTEGER NOT NULL, messages TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, cost TEXT,
    created_at TEXT NOT NULL, ended_at TEXT, PRIMARY KEY (pipeline_id, loop)
);

CREATE TABLE IF NOT EXISTS benchmark_jobs (
    pipeline_id TEXT NOT NULL REFERENCES pipelines (id), loop INTEGER NOT NULL, model TEXT NOT NULL,
    wanted TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '', done INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0, stop_requested INTEGER NOT NULL DEFAULT 0,
    job TEXT, created_at TEXT NOT NULL, ended_at TEXT, PRIMARY KEY (pipeline_id, loop)
);

CREATE TABLE IF NOT EXISTS prompt_checks (
    project TEXT NOT NULL, model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '',
    stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, result TEXT NOT NULL DEFAULT 'null',
    seconds REAL NOT NULL DEFAULT 0, created_at TEXT NOT NULL, ended_at TEXT, PRIMARY KEY (project, model)
);

CREATE TABLE IF NOT EXISTS other_prompts (
    project TEXT NOT NULL, model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '', way TEXT NOT NULL DEFAULT '',
    stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, created_at TEXT NOT NULL,
    PRIMARY KEY (project, model)
);

CREATE TABLE IF NOT EXISTS longer_answers (
    project TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '',
    stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, aside TEXT NOT NULL DEFAULT '{}',
    result TEXT NOT NULL DEFAULT 'null', created_at TEXT NOT NULL, ended_at TEXT
);

CREATE TABLE IF NOT EXISTS prompt_choices (
    project TEXT NOT NULL, model TEXT NOT NULL, digest TEXT NOT NULL, prompts TEXT NOT NULL,
    messages TEXT NOT NULL, read TEXT NOT NULL, lines TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL, PRIMARY KEY (project, model)
);

CREATE TABLE IF NOT EXISTS swarms (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, subject TEXT NOT NULL, seats TEXT NOT NULL,
    settings TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'stopped', 'done')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '',
    stop_requested INTEGER NOT NULL DEFAULT 0, job TEXT, created_at TEXT NOT NULL, ended_at TEXT
);

CREATE TABLE IF NOT EXISTS swarm_messages (
    swarm TEXT NOT NULL REFERENCES swarms (id), thread INTEGER NOT NULL, turn INTEGER NOT NULL,
    seat INTEGER NOT NULL, text TEXT NOT NULL, finished INTEGER NOT NULL, seconds REAL NOT NULL,
    PRIMARY KEY (swarm, thread, turn)
);

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, animal TEXT NOT NULL, character TEXT NOT NULL,
    changed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_colors (id TEXT PRIMARY KEY, color TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, subject TEXT NOT NULL, agents TEXT NOT NULL, seed INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('waiting', 'running', 'paused', 'stopped', 'ended')),
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '',
    wanted TEXT NOT NULL DEFAULT '' CHECK (wanted IN ('', 'pause', 'stop')),
    writing TEXT NOT NULL DEFAULT 'null', since INTEGER NOT NULL DEFAULT 0, job TEXT,
    created_at TEXT NOT NULL, ended_at TEXT
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    conversation TEXT NOT NULL REFERENCES conversations (id), place INTEGER NOT NULL,
    seat INTEGER NOT NULL, text TEXT NOT NULL, "to" INTEGER, answers INTEGER,
    ending TEXT NOT NULL CHECK (ending IN ('done', 'looped', 'stopped')),
    piece TEXT NOT NULL, times INTEGER NOT NULL, chosen TEXT NOT NULL,
    note TEXT NOT NULL, told TEXT NOT NULL, refused TEXT NOT NULL, seconds REAL NOT NULL,
    at REAL NOT NULL, PRIMARY KEY (conversation, place)
);

CREATE TABLE IF NOT EXISTS conversation_changes (
    conversation TEXT NOT NULL REFERENCES conversations (id), number INTEGER NOT NULL,
    joins TEXT NOT NULL DEFAULT 'null', leaves TEXT, undoes INTEGER,
    status TEXT NOT NULL CHECK (status IN ('asked', 'done', 'refused', 'withdrawn')),
    before INTEGER, moved TEXT NOT NULL DEFAULT '[]', reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (conversation, number)
);

CREATE TABLE IF NOT EXISTS judge_checks (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, model TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('waiting', 'running', 'open', 'stopped', 'used', 'dropped')),
    work TEXT NOT NULL CHECK (work IN ('read', 'score')), wanted TEXT NOT NULL,
    rules TEXT NOT NULL DEFAULT '[]', pool TEXT NOT NULL DEFAULT '[]', rounds TEXT NOT NULL DEFAULT 'null',
    reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '', job TEXT,
    stop_requested INTEGER NOT NULL DEFAULT 0, seconds REAL, created_at TEXT NOT NULL, ended_at TEXT
);

CREATE TABLE IF NOT EXISTS ledger (
    id TEXT PRIMARY KEY,
    account TEXT NOT NULL CHECK (account IN ('modal', 'mac', 'fake', 'claude', 'stand-in')),
    pipeline_id TEXT NOT NULL, loop INTEGER NOT NULL, step TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('open', 'unconfirmed', 'settled')),
    reserved_usd REAL NOT NULL, spent_usd REAL NOT NULL, note TEXT NOT NULL,
    created_at TEXT NOT NULL, settled_at TEXT
);
DROP INDEX IF EXISTS one_gpu_job_at_a_time;
CREATE UNIQUE INDEX IF NOT EXISTS one_gpu_job_per_run
    ON ledger (account, pipeline_id) WHERE account IN ('modal', 'mac', 'fake') AND state != 'settled';

CREATE TABLE IF NOT EXISTS side_by_side (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, kept TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL DEFAULT 'null', created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS side_by_side_runs (
    group_id TEXT NOT NULL REFERENCES side_by_side (id), place INTEGER NOT NULL CHECK (place IN (0, 1, 2)),
    pipeline_id TEXT NOT NULL UNIQUE REFERENCES pipelines (id), PRIMARY KEY (group_id, place)
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(
        path, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None, check_same_thread=False
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _with_what_was_used(value: object) -> object:
    """Runs made before a choice existed all made the same one. This writes it where it was not said."""
    if isinstance(value, list):
        return [_with_what_was_used(item) for item in value]
    if not isinstance(value, dict):
        return value
    found = {key: _with_what_was_used(item) for key, item in value.items()}
    if "lora_rank" in found:
        found = {**BEFORE_METHODS, "keep": "last_step", **found}
    if "steps" in found and "validation_loss" in found and "kept_step" not in found:
        found |= {"kept_step": found["steps"], "last_validation_loss": found["validation_loss"]}
    return found


def _complete_old_memory(connection: sqlite3.Connection) -> None:
    """The first runs sent the memory they used and did not keep its highest value."""
    rows = connection.execute(
        """SELECT s.rowid, s.outputs, (SELECT MAX(json_extract(e.payload, '$.memory_gb')) FROM events e
                  WHERE e.pipeline_id = s.pipeline_id AND e.loop = s.loop AND e.type = 'metric') AS peak
           FROM steps s WHERE s.name = 'train' AND s.status = 'done'
           AND json_extract(s.outputs, '$.peak_memory_gb') IS NULL"""
    ).fetchall()
    for row in rows:
        if row["peak"] is not None:
            outputs = {**json.loads(row["outputs"]), "peak_memory_gb": row["peak"]}
            connection.execute("UPDATE steps SET outputs = ? WHERE rowid = ?", (dumps(outputs), row["rowid"]))


def _complete_old_runs(connection: sqlite3.Connection) -> None:
    columns = (("pipelines", "config"), ("steps", "inputs"), ("steps", "outputs"), ("steps", "decision"))
    with transaction(connection):
        connection.execute(
            """UPDATE pipelines SET config = json_set(config, '$.score_tests', json('true'))
               WHERE json_extract(config, '$.score_tests') IS NULL"""
        )
        connection.execute(
            """UPDATE pipelines SET config = json_set(config, '$.keep_weights', json('false'))
               WHERE json_extract(config, '$.keep_weights') IS NULL"""
        )
        connection.execute(
            """UPDATE pipelines SET config = json_set(config, '$.benchmarks', json('[]'))
               WHERE json_extract(config, '$.benchmarks') IS NULL"""
        )
        _complete_old_memory(connection)
        for table, column in columns:
            rows = connection.execute(
                f"""SELECT rowid, {column} AS value FROM {table}
                    WHERE {column} LIKE '%"lora_rank"%' OR {column} LIKE '%"validation_loss"%'"""
            ).fetchall()
            for row in rows:
                old = json.loads(row["value"])
                new = _with_what_was_used(old)
                if new != old:
                    connection.execute(
                        f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (dumps(new), row["rowid"])
                    )


def _complete_old_measurements(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(measurements)").fetchall()}
    if "rule" not in columns:
        connection.execute("ALTER TABLE measurements ADD COLUMN rule INTEGER NOT NULL DEFAULT 1")
    if "timed" not in columns:
        connection.execute("ALTER TABLE measurements ADD COLUMN timed TEXT NOT NULL DEFAULT ''")


def _complete_old_examples(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(examples)").fetchall()}
    added = (("history", "'[]'"), ("conversation", "''"), ("speaker", "'user'"), ("learned", "'[]'"))
    for name, usual in added:
        if name not in columns:
            connection.execute(f"ALTER TABLE examples ADD COLUMN {name} TEXT NOT NULL DEFAULT {usual}")


def _complete_old_imports(connection: sqlite3.Connection) -> None:
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(traces)").fetchall()}
    if "origin" not in columns:
        connection.execute("ALTER TABLE traces ADD COLUMN origin TEXT NOT NULL DEFAULT '{}'")
    if "shown" not in columns:
        connection.execute("ALTER TABLE traces ADD COLUMN shown TEXT NOT NULL DEFAULT '[]'")
        connection.execute("ALTER TABLE traces ADD COLUMN name TEXT NOT NULL DEFAULT ''")


def _keep_old_questions(connection: sqlite3.Connection) -> None:
    """The questions asked before Saphira become conversations of one turn. Their table stays as it was."""
    with transaction(connection):
        connection.execute(
            """INSERT INTO talks SELECT id, project, created_at FROM questions
               WHERE id NOT IN (SELECT id FROM talks)"""
        )
        connection.execute(
            """INSERT INTO turns (id, talk_id, question, about, status, answer, button, sent, model, cost_usd,
                                  created_at, ended_at)
               SELECT id, id, question, '{}', 'done',
                      json_object('lead', '', 'text', answer, 'rows', json('[]'), 'next', json('[]')),
                      button, read, model, cost_usd, created_at, created_at
               FROM questions WHERE id NOT IN (SELECT id FROM turns)"""
        )


def number_versions(connection: sqlite3.Connection) -> None:
    """Gives the next number to each trained version that has none, the oldest first. A number never changes,
    even when a run made earlier is brought in later."""
    connection.execute(
        """INSERT INTO versions (project, number, pipeline_id, loop)
           SELECT p.project,
                  (SELECT COALESCE(MAX(v.number), 0) FROM versions v WHERE v.project = p.project)
                  + ROW_NUMBER() OVER (PARTITION BY p.project ORDER BY s.ended_at, s.pipeline_id, s.loop),
                  s.pipeline_id, s.loop
           FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE s.name = 'train' AND s.status = 'done' AND NOT EXISTS (
               SELECT 1 FROM versions v WHERE v.pipeline_id = s.pipeline_id AND v.loop = s.loop)"""
    )


def initialise(path: Path) -> None:
    connection = connect(path)
    try:
        connection.executescript(SCHEMA)
        _complete_old_measurements(connection)
        _complete_old_examples(connection)
        _complete_old_imports(connection)
        _complete_old_runs(connection)
        _keep_old_questions(connection)
        with transaction(connection):
            number_versions(connection)
    finally:
        connection.close()
    path.chmod(0o600)


@contextmanager
def session(path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect(path)
    try:
        yield connection
    finally:
        connection.close()


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def get_setting(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else row["value"]


def set_setting(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO settings VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def add_event(
    connection: sqlite3.Connection, pipeline_id: str, loop: int, step: str, kind: str, payload: dict
) -> int:
    cursor = connection.execute(
        "INSERT INTO events (pipeline_id, loop, step, type, payload, at) VALUES (?, ?, ?, ?, ?, ?)",
        (pipeline_id, loop, step, kind, dumps(payload), now()),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid
