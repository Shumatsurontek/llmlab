"""The measurements of a version, as the page and Claude read them."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict

from studio import measure
from studio.projects import Project

CURVE_POINTS = 24
TOO_FEW = "No type is surely weaker than the others: {count} messages kept aside are too few to name one."


def metrics(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> list[dict]:
    """The curve of one version. A training that went on from a checkpoint keeps the steps before it, and one
    that started again from step 1 draws a new curve."""
    rows = connection.execute(
        """SELECT type, payload FROM events WHERE pipeline_id = ? AND loop = ? AND step = 'train'
           AND type IN ('metric', 'resumed') ORDER BY seq""",
        (pipeline_id, loop),
    ).fetchall()
    points: list[dict] = []
    for row in rows:
        found = json.loads(row["payload"])
        if row["type"] == "resumed":
            points = [point for point in points if point["step"] <= found["step"]]
            continue
        if points and found["step"] <= points[-1]["step"]:
            points = []
        points.append(found)
    return points


def curve(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> list[dict]:
    points = metrics(connection, pipeline_id, loop)
    every = max(1, len(points) // CURVE_POINTS)
    kept = [
        p for i, p in enumerate(points) if i % every == 0 or "validation_loss" in p or i == len(points) - 1
    ]
    return [{key: p[key] for key in ("step", "loss", "validation_loss") if key in p} for p in kept]


def percent(share: float) -> float:
    return round(share * 100, 1)


def _percents(metrics: dict[str, float]) -> dict[str, float]:
    return {name: percent(share) for name, share in metrics.items()}


def _gap(versus: dict) -> dict:
    """The verdict on a gap is the studio's, so that Claude and the pages never disagree."""
    return {
        "messages_won": versus["better"],
        "messages_lost": versus["worse"],
        "gain_in_points": percent(versus["gain"]),
        "range_in_points": [percent(versus["low"]), percent(versus["high"])],
        "gap_is_real": versus["certain"],
        "verdict": measure.verdict(versus["gain"], certain=versus["certain"]),
        "gap_this_test_usually_detects": percent(versus["detectable"]),
    }


def by_topic(answers: list[dict]) -> dict:
    """The types of messages kept aside, and those whose likely range ends below that of the others."""
    groups: dict[str, list[float]] = defaultdict(list)
    for answer in answers:
        groups[answer["topic"] or "not given"].append(answer["share"])
    types, weak = {}, [kind for kind in measure.surely_weak(groups) if kind != "not given"]
    for topic, shares in groups.items():
        low, high = measure.interval(sum(shares), len(shares))
        types[topic] = {
            "messages": len(shares),
            "score": percent(sum(shares) / len(shares)),
            "likely_between": [percent(low), percent(high)],
        }
    return {
        "score_by_type": types,
        "surely_weak_types": weak,
        **({} if weak else {"no_weak_type": TOO_FEW.format(count=len(answers))}),
    }


def by_kind(project: Project, answers: list[dict]) -> dict:
    """The same counts for a use case whose messages stay on this Mac. A tool or a label is named only when
    the goal already names it: the others are numbered, so nothing new leaves with the counts."""
    said, numbered = project.goal.casefold(), {}
    for kind in sorted({answer["topic"] for answer in answers if answer["topic"]}):
        known = re.search(rf"(?<!\w){re.escape(kind.casefold())}(?!\w)", said)
        numbered[kind] = kind if known else f"another kind, number {len(numbered) + 1}"
    return by_topic([{**answer, "topic": numbered.get(answer["topic"], "")} for answer in answers])
