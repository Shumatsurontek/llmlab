"""Runs two queries on a copy of a database held in memory, and says whether they find the same rows.

It is a program of its own, started for one comparison: `python -I -S sql_reader.py < request`. One of the
queries was written by a model, so nothing here trusts it. The file of the database is never opened: its bytes
come with the request. Only this answer goes back: whether the rows are the same, and why not.
"""

from __future__ import annotations

import contextlib
import json
import re
import resource
import sqlite3
import sys
import time
from itertools import permutations

ROWS = 10_000
SECONDS = 2
MEMORY_BYTES = 128 * 2**20
VALUE_BYTES = 1_000_000
QUERY_CHARS = 5_000
CHECK_EVERY = 10_000
COLUMNS_IN_ANY_ORDER = 6
DECIMALS = 6
INSIDE = ("sqlite_", "pragma_")
READS = re.compile(r"\s*(SELECT|WITH)\b", re.IGNORECASE)
SAME, DIFFERENT, BROKEN = "same", "different", "broken"
NO_RIGHT_ROWS = "the right query fails"
TOO_LONG, TOO_BIG, TOO_MANY, NOT_READING = "too long", "too big", "too many rows", "not only reading"
LIMITS = {
    sqlite3.SQLITE_LIMIT_LENGTH: VALUE_BYTES,
    sqlite3.SQLITE_LIMIT_SQL_LENGTH: 4 * QUERY_CHARS,
    sqlite3.SQLITE_LIMIT_COLUMN: 200,
    sqlite3.SQLITE_LIMIT_EXPR_DEPTH: 100,
    sqlite3.SQLITE_LIMIT_COMPOUND_SELECT: 20,
    sqlite3.SQLITE_LIMIT_VDBE_OP: 100_000,
    sqlite3.SQLITE_LIMIT_FUNCTION_ARG: 20,
    sqlite3.SQLITE_LIMIT_ATTACHED: 0,
    sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH: 1_000,
    sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER: 0,
    sqlite3.SQLITE_LIMIT_TRIGGER_DEPTH: 0,
    sqlite3.SQLITE_LIMIT_WORKER_THREADS: 0,
}
ALLOWED = (
    "abs avg ceil ceiling coalesce count cume_dist date datetime dense_rank exp first_value floor glob"
    " group_concat ifnull iif instr julianday lag last_value lead length like ln log log10 log2 lower ltrim"
    " max min mod nth_value ntile nullif percent_rank pow power rank replace round row_number rtrim sign sqrt"
    " strftime string_agg substr substring sum time total trim typeof unicode unixepoch upper"
)
FUNCTIONS = frozenset(ALLOWED.split())


class Stopped(Exception):
    pass


def opened(database: bytes) -> tuple[sqlite3.Connection, frozenset[str], frozenset[str]]:
    """Every setting is made before the lock, and none can be changed after it. Also gives the tables of the
    database, and the tables that SQLite makes up by itself."""
    held = sqlite3.connect(":memory:", isolation_level=None, cached_statements=0)
    held.deserialize(database)
    held.enable_load_extension(False)
    held.text_factory = lambda raw: raw.decode("utf-8", "replace")
    for setting in ("temp_store = MEMORY", "trusted_schema = OFF", "query_only = ON", "mmap_size = 0"):
        held.execute(f"PRAGMA {setting}")
    got = held.execute(f"PRAGMA hard_heap_limit = {MEMORY_BYTES}").fetchone()[0]
    assert got == MEMORY_BYTES, f"the limit on memory is {got}"
    named = held.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    made_up = held.execute("PRAGMA module_list").fetchall()
    for kind, most in LIMITS.items():
        held.setlimit(kind, most)
    tables = frozenset(name.casefold() for (name,) in named if not name.casefold().startswith(INSIDE))
    return held, tables, frozenset(name.casefold() for (name,) in made_up)


def locked(held: sqlite3.Connection, tables: frozenset, made_up: frozenset, refused: list[str]) -> None:
    """Allows reading the tables of the database with known functions. Everything else is refused, and so is
    whatever a later version of SQLite adds."""

    def step_of_the_query(name: str, column: str | None) -> bool:
        """SQLite announces a count over a WITH step as reading no column of a table with that name."""
        return column == "" and name not in made_up and not name.startswith(INSIDE)

    def allowed(action: int, first: str | None, second: str | None, *_: object) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        name = (first or "").casefold()
        if action == sqlite3.SQLITE_READ and (name in tables or step_of_the_query(name, second)):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (second or "").casefold() in FUNCTIONS:
            return sqlite3.SQLITE_OK
        refused.append(second or first or "")
        return sqlite3.SQLITE_DENY

    held.set_authorizer(allowed)


def read(held: sqlite3.Connection, query: str, refused: list[str]) -> list[tuple]:
    until, late = time.process_time() + SECONDS, []

    def look() -> int:
        if time.process_time() > until:
            late.append(True)
        return len(late)

    refused.clear()
    if not READS.match(query):
        raise Stopped(NOT_READING)
    held.set_progress_handler(look, CHECK_EVERY)
    try:
        cursor = held.execute(query)
        if cursor.description is None:
            raise Stopped(NOT_READING)
        rows, size = [], 0
        for row in cursor:
            size += sum(len(value) if isinstance(value, (str, bytes)) else 8 for value in row)
            if len(rows) == ROWS:
                raise Stopped(TOO_MANY)
            if size > MEMORY_BYTES // 4:
                raise Stopped(TOO_BIG)
            rows.append(tuple(_plain(value) for value in row))
        return rows
    except MemoryError:
        raise Stopped(TOO_BIG) from None
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as error:
        why = TOO_LONG if late else NOT_READING if refused else BROKEN
        big = isinstance(error, sqlite3.DataError) or "out of memory" in str(error)
        raise Stopped(TOO_BIG if big and why == BROKEN else why) from None


def _plain(value: object) -> object:
    """2.0 and 2 are the same answer, and so are two averages that differ after the sixth decimal."""
    if not isinstance(value, float):
        return value
    short = round(value, DECIMALS)
    return int(short) if short.is_integer() else short


def _sorted(rows: list[tuple]) -> list[tuple]:
    return sorted(rows, key=repr)


def alike(right: list[tuple], given: list[tuple], *, in_order: bool) -> bool:
    """The same rows as many times. Their order counts only when the question asks for one. The columns can
    come in another order, because a question rarely gives one."""
    if len(right) != len(given):
        return False
    if not right:
        return True
    width = len(right[0])
    if len(given[0]) != width:
        return False
    put = (lambda rows: rows) if in_order else _sorted
    wanted = put(right)
    if wanted == put(given):
        return True
    if not 1 < width <= COLUMNS_IN_ANY_ORDER:
        return False
    held = [sorted(map(repr, column)) for column in zip(*right, strict=True)]
    came = [sorted(map(repr, column)) for column in zip(*given, strict=True)]
    if sorted(held) != sorted(came):
        return False
    return any(
        all(held[place] == came[source] for place, source in enumerate(order))
        and wanted == put([tuple(row[source] for source in order) for row in given])
        for order in permutations(range(width))
    )


def compare(request: dict, database: bytes) -> str:
    """Whatever the given query sets off is that query's fault: it must not stop the scoring of the others."""
    refused: list[str] = []
    held, tables, made_up = opened(database)
    locked(held, tables, made_up, refused)
    try:
        right = read(held, request["right"], refused)
    except Stopped:
        return NO_RIGHT_ROWS
    try:
        given = read(held, request["given"], refused)
        return SAME if alike(right, given, in_order=request["in_order"]) else DIFFERENT
    except Stopped as why:
        return str(why)
    except Exception:
        return BROKEN


def bounded() -> None:
    """The limits that the system keeps, whatever SQLite does."""
    cpu = 3 * SECONDS
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))


def main() -> None:
    bounded()
    request = json.loads(sys.stdin.buffer.readline())
    found = compare(request, sys.stdin.buffer.read())
    sys.stdout.write(json.dumps({"found": found}))


if __name__ == "__main__":
    main()
