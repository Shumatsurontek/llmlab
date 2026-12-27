"""What stopping early would have changed on the trainings that did all their steps."""

from __future__ import annotations

import json
import sqlite3

from studio.settings import TrainSettings

CHOICES = tuple(sorted(TrainSettings.model_fields["patience"].annotation.__args__))
LATEST_RUNS = 100

Checks = list[tuple[int, float]]


def _checks(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> Checks:
    """Each step where unseen examples were read, and their error. A training that went on from a saved step
    keeps the checks before it."""
    rows = connection.execute(
        """SELECT type, payload FROM events WHERE pipeline_id = ? AND loop = ? AND step = 'train'
           AND (type = 'resumed' OR (type = 'metric' AND payload LIKE '%validation_loss%')) ORDER BY seq""",
        (pipeline_id, loop),
    )
    found: Checks = []
    for row in rows:
        told = json.loads(row["payload"])
        limit = told["step"] + (row["type"] == "resumed")
        found = [check for check in found if check[0] < limit]
        if row["type"] == "metric":
            found.append((told["step"], told["validation_loss"]))
    return found


def _regular(checks: Checks) -> Checks:
    """Without the last check when it comes just after another one, because the steps don't divide evenly."""
    if len(checks) > 2 and checks[-1][0] - checks[-2][0] < (checks[1][0] - checks[0][0]) / 2:
        return checks[:-1]
    return checks


def _stops_at(checks: Checks, patience: int) -> int | None:
    lowest, without_progress = float("inf"), 0
    for step, loss in checks:
        without_progress = 0 if loss < lowest else without_progress + 1
        lowest = min(lowest, loss)
        if patience and without_progress >= patience:
            return step
    return None


def _best(checks: Checks) -> int:
    return min(checks, key=lambda check: check[1])[0]


def replay(connection: sqlite3.Connection) -> dict:
    """For each patience, how often the best step was already reached, and the share of the steps saved."""
    rows = connection.execute(
        """SELECT pipeline_id, loop, outputs FROM steps WHERE name = 'train' AND status = 'done'
           ORDER BY ended_at DESC LIMIT ?""",
        (LATEST_RUNS,),
    ).fetchall()
    curves = []
    for row in rows:
        trained = json.loads(row["outputs"])
        checks = _checks(connection, row["pipeline_id"], row["loop"])
        if trained.get("ended", "all") == "all" and len(checks) > 1:
            curves.append((trained["steps"], checks))
    found = []
    for patience in CHOICES:
        kept, saved = 0, 0.0
        for steps, checks in curves:
            end = _stops_at(_regular(checks), patience) or steps
            kept += _best([check for check in checks if check[0] <= end]) == _best(checks)
            saved += 1 - end / steps
        found.append({"patience": patience, "kept_best": kept, "saved": saved / max(1, len(curves))})
    return {"runs": len(curves), "rows": found}
