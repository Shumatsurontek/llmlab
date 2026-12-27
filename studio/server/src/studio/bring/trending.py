"""The text datasets that are trending on Hugging Face, with what the studio could do with each one.

The order is that of Hugging Face, and says what is popular, never what is good. The last list stays on this
Mac with its date, so that the page opens at once and offline.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

from studio import hub
from studio.bring import line, summary, teach
from studio.bring.files import write_whole
from studio.config import Paths
from studio.errors import StudioError
from studio.limits import HUB_TRENDING, HUB_TRENDING_HOURS, HUB_TRENDING_SECONDS, LEAST_TEST
from studio.traces import columns

VERSION = 3
AT_ONCE = 5
TOO_LONG = "Its first texts are too long"
NO_ANSWER = "No clear answer column"
CHOOSE = (line.TO_CHOOSE, NO_ANSWER)
TOO_FEW = "Too few rows for a test"
A_LABEL = "One label for each message"
EMPTY = {"version": VERSION, "read_at": "", "datasets": [], "problem": ""}


def _refused(why: str, rows: int = 0) -> dict:
    return {"learns": "", "why": why, "rows": rows}


def _to_choose(found: list[columns.Column], chosen: dict) -> str:
    readable = sum(column.kind in columns.READABLE for column in found)
    if readable < 2:
        return line.NOTHING if readable else line.UNREADABLE
    return line.TO_CHOOSE if chosen[columns.ANSWER] else NO_ANSWER


def _learned(source: summary.Source, cut: int) -> dict:
    """What its first rows would teach. They are too few to count its labels, so no number is told. `cut` rows
    were too long for Hugging Face to send."""
    if source.size <= LEAST_TEST:
        return _refused(TOO_FEW, source.size)
    answer, kept, held, _ = summary.one(source, source.chosen)
    if not kept:
        long = cut + held.problems.count(teach.TOO_LONG) > (cut + len(held.problems)) / 2
        return _refused(TOO_LONG if long else line.NOTHING, source.size)
    learns = A_LABEL if answer["goal"] == "sort" else answer["says"]
    return {"learns": learns, "why": "", "rows": source.size}


def _use(entry: dict) -> dict:
    """What the studio could do with it, from its size, its columns and its first rows: two requests."""
    try:
        about = hub.about_entry(entry)
        if about["problem"]:
            return _refused(line.TERMS if about["gated"] else line.UNREADABLE)
        config, split = summary.place_in(about, line.part_for(about, ""), "")
        return of_part(about, config, split, *hub.first_rows(about["id"], config, split))
    except hub.Unreachable:
        return _refused(line.SILENT)
    except StudioError:
        return _refused(line.UNREADABLE)


def of_part(about: dict, config: str, split: str, found: list[columns.Column], rows: list[dict]) -> dict:
    """The same for one part of a dataset, from the first rows that Hugging Face sent."""
    try:
        splits = next(part["splits"] for part in about["parts"] if part["name"] == config)
        size, chosen = next(held["rows"] for held in splits if held["name"] == split), columns.guess(found)
        if columns.refusal(found, chosen):
            return _refused(_to_choose(found, chosen), size)
        used = set(columns.used(chosen))
        whole = [entry["row"] for entry in rows if not used & set(entry["truncated_cells"])]
        return _learned(
            summary.Source(
                config=config,
                split=split,
                columns=found,
                chosen=chosen,
                rows=tuple((str(place), row) for place, row in enumerate(whole)),
                size=size,
                whole={},
                first=rows[0]["row"],
            ),
            cut=len(rows) - len(whole),
        )
    except hub.Unreachable:
        return _refused(line.SILENT)
    except StudioError:
        return _refused(line.UNREADABLE)


def held(paths: Paths) -> dict:
    """The last list, whatever its age. Reads nothing outside this Mac."""
    if not paths.trending.is_file():
        return {**EMPTY, "old": True}
    told = json.loads(paths.trending.read_text(encoding="utf-8"))
    if told.get("version") != VERSION:
        return {**EMPTY, "old": True}
    age = datetime.now(UTC) - datetime.fromisoformat(told["read_at"])
    return {**told, "old": age > timedelta(hours=HUB_TRENDING_HOURS)}


def read(paths: Paths) -> dict:
    """One request for the list, then two at most for each dataset shown, within a time that is also limited.
    One that hasn't changed since the last list is not read again. Without a connection, the last list comes
    back with the reason."""
    last = held(paths)
    try:
        listed = hub.trending()[:HUB_TRENDING]
    except StudioError as error:
        return {**last, "problem": str(error)}
    known = {entry["id"]: entry for entry in last["datasets"] if entry["why"] != line.SILENT}
    until = time.monotonic() + HUB_TRENDING_SECONDS

    def shown(entry: dict) -> dict:
        revision, before = entry.get("sha") or "", known.get(entry["id"])
        if before and revision and before["revision"] == revision:
            return before
        use = _use(entry) if time.monotonic() < until else _refused(line.SILENT)
        return {"id": entry["id"], "revision": revision, **use}

    with ThreadPoolExecutor(AT_ONCE) as pool:
        datasets = list(pool.map(shown, listed))
    told = {**EMPTY, "read_at": datetime.now(UTC).isoformat(timespec="seconds"), "datasets": datasets}
    write_whole(paths.trending, json.dumps(told, ensure_ascii=False))
    return {**told, "old": False}
