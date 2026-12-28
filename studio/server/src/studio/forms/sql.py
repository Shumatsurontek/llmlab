"""Answers that are one SQL query. The code runs it on the database that the message names and compares the
rows it finds with those of the right query. No model judges. Another process does the reading, with limits:
see `sql_reader`."""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from studio.errors import StudioError
from studio.forms import sql_reader

METRICS = frozenset({"success", "right_form", "runs", "right_content"})
OPTIONS = {"databases"}
DATABASE = re.compile(r"^Database (?P<name>\w{1,80}):$", re.MULTILINE)
FENCED = re.compile(r"```(?:\w+)?\s*(?P<query>.*?)```", re.DOTALL)
BEGINS = re.compile(r"\bSELECT\b|\bWITH\s+(?:RECURSIVE\s+)?\w+\s*(?:\([^)]*\)\s*)?AS\s*\(", re.IGNORECASE)
QUOTED = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"")
OPEN_TEXT = re.compile(r"'(?:[^']|'')*(?:'|\Z)|\"[^\"]*(?:\"|\Z)")
WROTE_ON = re.compile(r"\?|</think>")
ORDERED = re.compile(r"\border\s+by\b", re.IGNORECASE)
MOST_DATABASES = 300
MOST_DATABASE_BYTES = 1_000_000
AT_ONCE = 4
FORCED_CHARS = 600
READER_SECONDS = 30
READER = Path(sql_reader.__file__)
NOT_ALONE = "Not one SQL query alone"
CUT = "Cut by the length limit"
NOT_AS_AGREED = "Right rows, not written as agreed"
NO_DATABASE = "The message names no database of this use case"
WHY = {
    sql_reader.DIFFERENT: "Wrong rows",
    sql_reader.BROKEN: "The query doesn't run",
    sql_reader.TOO_LONG: "The query takes too long",
    sql_reader.TOO_BIG: "The query needs too much memory",
    sql_reader.TOO_MANY: "The query gives too many rows",
    sql_reader.NOT_READING: "The query does more than read the tables",
    sql_reader.NO_RIGHT_ROWS: "The right answer itself doesn't run, so nothing can match it",
    NO_DATABASE: NO_DATABASE,
}
DOESNT_RUN = frozenset(WHY) - {sql_reader.DIFFERENT}


def _ended(query: str) -> str:
    return query.strip().removesuffix(";").strip()


def _hidden(query: str) -> str:
    """The same length, with every quoted text blanked, so that a sign inside one is never read as SQL."""
    return QUOTED.sub(lambda found: "_" * len(found.group()), query)


def until_its_end(query: str) -> str:
    """A query ends at the first `?` or `</think>` outside a quoted text: no query that the reader accepts
    holds one. What a model that thinks aloud writes after it isn't read. A text still open hides what
    follows, so that the same end is found while the answer is being written."""
    hidden = OPEN_TEXT.sub(lambda found: "_" * len(found.group()), query)
    end = WROTE_ON.search(hidden)
    return query[: end.start()] if end else query


def has_ended(answer: str) -> bool:
    """An answer that begins with words can still hold its query further on, so it is never stopped."""
    query = answer.lstrip()
    return bool(sql_reader.READS.match(query)) and until_its_end(query) != query


def written(answer: str) -> str | None:
    """The query of an answer that is one query and nothing else."""
    query = _ended(answer)
    alone = sql_reader.READS.match(query) and ";" not in _hidden(query) and "```" not in query
    return query if alone else None


def found_in(answer: str) -> str | None:
    """The first query of an answer, whatever stands around it."""
    fenced = FENCED.search(answer)
    text = fenced["query"] if fenced else answer
    begins = BEGINS.search(text)
    if begins is None:
        return None
    rest = until_its_end(text[begins.start() :])
    ends = re.search(r";|\n\s*\n", _hidden(rest))
    return _ended(rest[: ends.start()] if ends else rest)


def filled(answer: str) -> bool:
    """The forced format ends a query at this length, in the middle of whatever the model was writing. The
    server calls that a normal end. The first word, `SELECT` or `WITH`, comes on top, and leaves room for the
    spaces that were taken off the end. A query that ended before that is read whole: it misses nothing."""
    return len(answer) >= FORCED_CHARS and not has_ended(answer)


def database_of(row: dict) -> str | None:
    said = [row["question"], *(turn["content"] for turn in reversed(row.get("history") or []))]
    return next((found["name"] for text in said if (found := DATABASE.search(text))), None)


@lru_cache(maxsize=8)
def _names(archive: Path) -> frozenset[str]:
    if not archive.is_file():
        raise StudioError(f"The databases of this use case are missing: {archive}")
    with zipfile.ZipFile(archive) as held:
        files = held.infolist()
    assert len(files) <= MOST_DATABASES, f"{archive.name} holds {len(files)} databases"
    large = [file.filename for file in files if file.file_size > MOST_DATABASE_BYTES]
    assert not large, f"{archive.name}: {large[0]} is over {MOST_DATABASE_BYTES} bytes"
    return frozenset(file.filename.removesuffix(".sqlite") for file in files)


@lru_cache(maxsize=32)
def _bytes(archive: Path, name: str) -> bytes:
    with zipfile.ZipFile(archive) as held:
        return held.read(f"{name}.sqlite")


def compare(database: bytes, right: str, given: str) -> str:
    """One process for one comparison. It has no name of any file, no environment and no way to start another
    process. It is killed when it is late, and only a known word is accepted from it."""
    request = {"right": right, "given": given, "in_order": bool(ORDERED.search(right))}
    try:
        ended = subprocess.run(
            [sys.executable, "-I", "-S", str(READER)],
            input=json.dumps(request).encode() + b"\n" + database,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=READER_SECONDS,
            env={},
            cwd="/",
            check=False,
        )
    except subprocess.TimeoutExpired:
        return sql_reader.TOO_LONG
    if ended.returncode < 0:
        late = -ended.returncode in (signal.SIGXCPU, signal.SIGKILL)
        return sql_reader.TOO_LONG if late else sql_reader.BROKEN
    if ended.returncode:
        raise StudioError("The program that runs SQL queries failed, so nothing was scored. Try again.")
    found = json.loads(ended.stdout)["found"]
    assert found == sql_reader.SAME or found in WHY, f"unknown answer from the reader: {found!r}"
    return found


def build(options: dict) -> dict:
    if set(options) != OPTIONS:
        raise StudioError("The sql form has one option, `databases`, the archive of its databases")
    archive = Path(options["databases"])

    def outcomes(wanted: set[tuple[str | None, str, str]]) -> dict[tuple, str]:
        """What each query gives, a few at a time. The same query on the same database runs once."""
        known = _names(archive)

        def one(asked: tuple[str | None, str, str]) -> str:
            database, right, given = asked
            if database not in known:
                return NO_DATABASE
            return compare(_bytes(archive, database), right, given)

        in_turn = sorted(wanted, key=lambda asked: (asked[0] or "", *asked[1:]))
        with ThreadPoolExecutor(AT_ONCE) as pool:
            return dict(zip(in_turn, pool.map(one, in_turn), strict=True))

    def problems(question: str, answer: str) -> list[str]:
        found = [] if written(answer) and not has_ended(answer) else [NOT_ALONE]
        if question and database_of({"question": question}) not in _names(archive):
            found.append(NO_DATABASE)
        return found

    def settled(reference: str, answer: str) -> bool | None:
        """The same text needs no run. For any other, only `score` knows the database."""
        return True if _ended(reference) == _ended(answer) else None

    def score(rows: list[dict]) -> dict:
        assert rows, "a score needs at least one answer"
        read = []
        for row in rows:
            database, right = database_of(row), _ended(row["reference"])
            answer = row["answer"]
            alone = written(until_its_end(answer))
            queries = (alone, found_in(answer)) if row["finished"] else (None, None)
            read.append(tuple(query and (database, right, query) for query in queries))
        came = outcomes({asked for pair in read for asked in pair if asked})
        verdicts, formed, ran, content = [], 0, 0, 0
        for row, (alone, anywhere) in zip(rows, read, strict=True):
            passed = came.get(alone) == sql_reader.SAME
            right = passed or came.get(anywhere) == sql_reader.SAME
            formed += alone is not None
            ran += alone is not None and came[alone] not in DOESNT_RUN
            content += right
            why = CUT if not row["finished"] else NOT_AS_AGREED if right else NOT_ALONE
            why = WHY.get(came.get(alone), why)
            share = float(passed)
            reasons = [] if passed else [why]
            verdicts.append({"passed": passed, "why": reasons, "share": share, "meaning": share})
        return {
            "metrics": {
                "success": sum(verdict["share"] for verdict in verdicts) / len(rows),
                "right_form": formed / len(rows),
                "runs": ran / len(rows),
                "right_content": content / len(rows),
            },
            "verdicts": verdicts,
        }

    return {
        "looks": None,
        "problems": problems,
        "notices": lambda rows: [],
        "shown": str.strip,
        "score": score,
        "content": lambda row: row["passed"] or NOT_AS_AGREED in row["why"],
        "settled": settled,
        "same_request": lambda reference, answer: False,
        "filled": filled,
        "ended": has_ended,
    }
