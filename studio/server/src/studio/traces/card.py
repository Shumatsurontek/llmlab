"""What Saphira says about dropped files. Code writes all of it on this Mac, and Claude is not asked."""

from __future__ import annotations

import time
from datetime import date
from urllib.parse import urlencode

from studio.config import Paths
from studio.traces import share, usecase

KINDS_SHOWN = 6
LEFT_OUT = {
    share.NO_ANSWER: "without an answer",
    share.REPEATED: "repeated",
    share.TOO_LONG: "too long",
    share.UNREADABLE: "not understood",
}
NOT_USED = {
    "rating": "rated bad",
    "same_person": "from the same people as the test",
    "close_to_test": "too close to the test",
    "not_fitting": "with no answer of this kind that is short enough",
    "other_labels": "with a label that isn't among the most common",
    "evened": "left out to even the labels",
    "too_many": "over the number of examples that a use case holds",
}
DETAILS_SHOWN = 6


def plural(count: int, one: str, many: str = "") -> str:
    return f"{count:,} {one if count == 1 else many or one + 's'}"


def _day(value: str) -> str:
    at = date.fromisoformat(value[:10])
    return f"{at.day} {at:%B %Y}"


def _between(report: dict) -> str:
    first, last = report["dates"]
    if not first:
        return ""
    return f", on {_day(first)}" if first[:10] == last[:10] else f", from {_day(first)} to {_day(last)}"


def _some(names: list[str]) -> str:
    more = f" and {len(names) - KINDS_SHOWN} more" if len(names) > KINDS_SHOWN else ""
    return ", ".join(names[:KINDS_SHOWN]) + more


def _rows(report: dict) -> list[dict]:
    groups = report["groups"]
    out = [f"{groups[name]:,} {why}" for name, why in LEFT_OUT.items() if groups[name]]
    masked = [entry for entry in report["details"] if entry["found"]]
    details = [f"{entry['label'].lower()} ({entry['found']:,})" for entry in masked]
    private = (
        f"Masked on this Mac: {', '.join(details[:DETAILS_SHOWN])}. Masking can miss a name, so read a few."
        if masked
        else "No private detail was found. Masking can miss a name, so read a few."
    )
    written = [f"{model} ({count:,})" for model, count in report["written_by"].items()]
    terms = " ".join(entry["line"] for entry in report["terms"])
    return [
        {"title": "Left out", "value": "", "text": f"{', '.join(out)}." if out else "Nothing."},
        {"title": "Private", "value": "", "text": private},
        *(
            [{"title": "Written by", "value": "", "text": f"{_some(written)}. {terms}".strip()}]
            if written
            else []
        ),
    ]


def _proposed(paths: Paths, report: dict) -> tuple[dict, str | None]:
    """The usual choices. When the answers are of two kinds, tool calls come first: code can score them."""
    usual = {**report["usual"], "test": max(s for s in report["test_sizes"] if s <= report["usual"]["test"])}
    plan = usecase.plan(paths, report["id"], **usual, kind=None, system="")
    if not plan["mixed"]:
        return plan, None
    return usecase.plan(paths, report["id"], **usual, kind=usecase.CALLS, system=""), usecase.CALLS


def _offer(report: dict, plan: dict, kind: str | None) -> dict:
    answers, talks = plan["answers"], plan["conversations"]
    goal = plan["goal"]
    origin = f"The {talks['test']:,} newest" if plan["newest"] else f"{talks['test']:,}, drawn once"
    code = "Code compares, so it is instant and free."
    score = {
        usecase.CALLS: f"The right tool, with every value right. {code}",
        usecase.LABELS: f"Exactly the right label. {code}",
        usecase.NUMBERS: f"The right number, written as in your files. {code}",
        usecase.TEXT: "A judge on this Mac reads each answer with your rules. You check it on 20 answers.",
    }[plan["form"]]
    not_used = [f"{count:,} {NOT_USED[why]}" for why, count in plan["left_out"].items()]
    name = report["suggested_name"]["name"]
    filled = {"import": report["id"], "part": "create", "goal": goal, **({"name": name} if name else {})}
    return {
        "name": name,
        "href": f"/traces/?{urlencode({**filled, **({'kind': kind} if kind else {})})}",
        "rows": [
            {"title": "Goal", "value": "", "text": goal},
            {
                "title": "Examples",
                "value": "",
                "text": f"{plural(answers['learn'], 'answer')} to learn, from "
                f"{plural(talks['learn'], 'conversation')}, and {answers['aside']:,} kept aside to follow "
                "the training.",
            },
            {
                "title": "Test",
                "value": "",
                "text": f"{origin}. The model never sees them, and neither do I.",
            },
            *([{"title": "Not used", "value": "", "text": f"{', '.join(not_used)}."}] if not_used else []),
            {"title": "Score", "value": "", "text": score},
        ],
    }


def write(paths: Paths, report: dict) -> dict:
    """The answer in the conversation, its steps, and the counts that a later question may send to Claude.
    Those counts hold no name of a file, a tool or a label: these are words of the traces."""
    began = time.monotonic()
    total, usable = report["conversations"], report["groups"][share.USABLE]
    lead = f"{plural(total, 'conversation')}{_between(report)}. {usable:,} can teach something."
    if usable:
        plan, kind = _proposed(paths, report)
        refusal = plan["refusal"]
    else:
        plan, kind, refusal = None, None, "None of them holds an answer that a model could learn."
    offer = _offer(report, plan, kind) if plan and not refusal else None
    masked = sum(entry["found"] for entry in report["details"])
    seconds = {
        name: sum(entry.get(name, 0.0) for entry in report["files"])
        for name in ("read_seconds", "mask_seconds")
    }
    steps = [
        (f"Read {plural(total, 'conversation')}", seconds["read_seconds"]),
        (f"Masked {plural(masked, 'private detail')}", seconds["mask_seconds"]),
        ("Sorted them and looked for a use case", time.monotonic() - began),
    ]
    return {
        "answer": {"lead": lead, "text": refusal, "rows": _rows(report), "next": [], "offer": offer},
        "looked": [
            {"title": title, "place": "mac", "seconds": round(spent, 3), "cost_usd": 0.0}
            for title, spent in steps
        ],
        "about": {
            "import": report["id"],
            "files": [{"name": entry["name"], "bytes": entry["bytes"]} for entry in report["files"]],
            "counts": {
                "conversations": total,
                "groups": report["groups"],
                "private_details_masked": masked,
                "kind_of_answers": plan["form_name"] if plan else "",
                "answers": plan["answers"] if plan else {},
                "why_no_use_case_yet": refusal,
            },
        },
    }
