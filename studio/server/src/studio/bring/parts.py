"""The parts of a dataset side by side, each with one sentence on what it is for, and the first rows of the
one that is open. It takes one short request for each part, so the page shows something while the rows
are read.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from studio import hub
from studio.bring import selection, summary, trending
from studio.errors import StudioError
from studio.traces import columns
from studio.traces.columns import Column

MOST_PARTS = 6
ROWS_SHOWN = 5
SHOWN_CHARS = 420
PAIRS = "A good and a bad answer. Only the good one is used."
TRIES = "Answers marked passed or failed."


Read = tuple[list[Column], list[dict]]


def _says(about: dict, config: str, split: str, read: Read) -> dict:
    """What a part would teach, or why it can't be used. A part whose columns only have to be chosen stays
    open: its page is where they are chosen."""
    found = trending.of_part(about, config, split, *read)
    if not found["learns"]:
        return {"says": "", "why": "" if found["why"] in trending.CHOOSE else found["why"]}
    names = {column.name.casefold(): column.kind for column in read[0]}
    if set(names) >= selection.PAIR:
        return {"says": PAIRS, "why": ""}
    if any(kind == columns.NUMBER and name in selection.PASSED for name, kind in names.items()):
        return {"says": TRIES, "why": ""}
    return {"says": f"{found['learns']}.", "why": ""}


def _first(read: Read) -> list[dict]:
    known, rows = read
    chosen = columns.guess(known)
    if columns.refusal(known, chosen):
        return []
    whole = [entry["row"] for entry in rows if not set(entry["truncated_cells"]) & set(columns.used(chosen))]
    held, _ = selection.prepared(known, chosen, [(str(n), row) for n, row in enumerate(whole[:ROWS_SHOWN])])
    return [
        {
            "message": next(m.text for m in reversed(row.plain.messages) if m.role == "user")[:SHOWN_CHARS],
            "answer": row.plain.messages[-1].text[:SHOWN_CHARS],
        }
        for row in held
        if row.plain and any(message.role == "user" for message in row.plain.messages)
    ]


def _part(about: dict, part: dict) -> dict:
    split = summary.place_in(about, part["name"], "")[1]
    told = {
        "name": part["name"],
        "label": part["label"],
        "rows": next(held["rows"] for held in part["splits"] if held["name"] == split),
    }
    try:
        return {**told, **_says(about, part["name"], split, hub.first_rows(about["id"], part["name"], split))}
    except hub.Unreachable:
        raise
    except StudioError as error:
        return {**told, "says": "", "why": str(error)}


def of(dataset: str, config: str, split: str) -> dict:
    """Parts are listed when there are a few. A dataset of many languages has its own list."""
    about = hub.about(hub._known(dataset))
    empty = {"about": about, "config": "", "split": "", "parts": [], "rows": []}
    if about["problem"]:
        return empty
    config, split = summary.place_in(about, config, split)
    if not config:
        return empty
    listed = about["parts"] if 2 <= len(about["parts"]) <= MOST_PARTS else []
    with ThreadPoolExecutor(MOST_PARTS + 1) as pool:
        first = pool.submit(lambda: _first(hub.first_rows(about["id"], config, split)))
        shown = list(pool.map(lambda part: _part(about, part), listed))
        return {**empty, "config": config, "split": split, "parts": shown, "rows": first.result()}
