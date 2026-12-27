"""The page of what is already on this Mac: a file, the person's conversations, or a dataset just taken. It
shows the masked words, never the real ones."""

from __future__ import annotations

import sqlite3

from studio.bring import teach, watch
from studio.bring.teach import Held, Read
from studio.config import Paths
from studio.traces import drops, share, usecase

TABLE = "Table"
WHY_NONE = (share.TOO_LONG, share.NO_ANSWER, share.UNREADABLE)
LEFT_OUT = {
    share.NO_ANSWER: "without an answer",
    share.REPEATED: "repeated",
    share.TOO_LONG: "too long",
}


def marked(message: dict) -> str:
    """The text with [NAME] where a name was hidden, so that nobody takes the invented one for a real one."""
    return "".join(
        f"[{piece['kind'].upper()}]" if "kind" in piece else piece["text"] for piece in message["pieces"]
    )


def _reads(record: dict) -> list[Read]:
    """Each answer that could be learned, with the last thing the person said before it."""
    messages, found = record["messages"], []
    for place in share.answers_in(messages):
        if not share.fits(record, place, drops.SYSTEM_TOKENS_GUESSED):
            continue
        before = [entry for entry in messages[:place] if entry["role"] != "system"]
        said = next((entry for entry in reversed(before) if entry["role"] == "user"), before[-1])
        asked = "\n".join(entry["text"] for entry in before)
        hidden = any("kind" in piece for entry in (said, messages[place]) for piece in entry["pieces"])
        shown = (marked(said), marked(messages[place]).strip()) if hidden else None
        answer = messages[place]["text"].strip()
        found.append(
            Read(
                message=said["text"],
                asked=asked,
                answer=answer,
                marked=shown,
                about=record.get("about", ""),
            )
        )
    return found


def _wanted(record: dict, rated: str) -> bool:
    return record["group"] == share.USABLE and (rated == "all" or record["rated"] != "bad")


def _why_none(records: list[dict]) -> list[str]:
    """The reason of each conversation, when none of them can be learned."""
    said = {share.TOO_LONG: teach.TOO_LONG, share.NO_ANSWER: "It holds no answer"}
    return [record["problem"] or said[record["group"]] for record in records if record["group"] in WHY_NONE]


def _over_length(origin: dict) -> list[tuple[int, str]]:
    """The rows of a dataset that the import left behind for their length. Those rows are not in the drop."""
    if not origin.get("too_long"):
        return []
    among = "" if origin["every"] else f", among the {origin['read']:,} rows read"
    return [(origin["too_long"], f"longer than {origin['tokens']:,} tokens{among}")]


def _because(why: str, count: int) -> str:
    said = f"because {why[0].lower()}{why[1:]}"
    return said if count == 1 else said.replace("because its ", "because their ")


def of(connection: sqlite3.Connection, paths: Paths, drop_id: str) -> dict:
    told, records = drops.report(connection, paths, drop_id), drops.records(paths, drop_id)
    test = max((size for size in told["test_sizes"] if size <= told["usual"]["test"]), default=0)
    test = test or told["test_sizes"][0]
    choices = {**told["usual"], "test": test}
    used = [record for record in records if _wanted(record, choices["rated"])]
    found = [_reads(record) for record in used]
    rows = [row for reads in found for row in reads]
    table = not told["origin"] and all(file["format"] == TABLE for file in told["files"])
    single = all(len(reads) <= 1 for reads in found)
    problems = [] if rows else _why_none(records)
    answer, kept = teach.answer_of(Held(rows=rows, problems=problems, read=len(rows), every=True))
    choices |= {"kind": answer["learned"]}
    refusal = answer["stop"]
    if not refusal:
        refusal = usecase.plan(paths, drop_id, **choices, system="")["refusal"]
    if told["project"]:
        refusal = ""
    left = _over_length(told["origin"] or {})
    left += [(told["groups"][name], why) for name, why in LEFT_OUT.items()]
    left += [(count, _because(why, count)) for why, count in told["unreadable"].items()]
    return {
        "import": drop_id,
        "name": ", ".join(file["name"] for file in told["files"]),
        "unit": "examples" if single and (table or told["origin"]) else "conversations",
        "origin": told["origin"],
        "project": told["project"],
        "size": len(used),
        "few": len(used) < watch.FEW,
        "left_out": [{"count": count, "why": why} for count, why in left if count],
        "hidden": [entry for entry in told["details"] if entry["found"]],
        "languages": watch.languages([row.message for row in kept]),
        "choices": choices,
        "refusal": refusal,
        "answer": {**answer, "column": "", "single": single},
    }
