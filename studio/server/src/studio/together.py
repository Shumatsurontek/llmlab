"""Two or three versions that differ by their method only. Each is an ordinary run with its own machine, its
own guard and its own stop. What ties them is one approval, one comparison and one choice."""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
import uuid
from collections.abc import Sequence
from itertools import combinations

from studio import catalogue, ledger, library, measure
from studio.benchmarks import offered
from studio.config import Paths
from studio.db import add_event, dumps, now, transaction
from studio.errors import Refused, StudioError
from studio.limits import (
    CLAUDE_READ_USD,
    FLATTERY_DRAWS,
    MAX_ACTIVE_PIPELINES,
    MAX_CURVE_POINTS,
    MAX_SIDE_BY_SIDE,
)
from studio.pipeline.context import Context
from studio.pipeline.figures import metrics
from studio.pipeline.pricing import (
    ASKED_TOGETHER,
    NOT_TOGETHER_HERE,
    SAME_USD,
    STAYS_HERE,
    guesser,
    make_plan,
    next_number,
    plan_together,
)
from studio.projects import Project, load_project
from studio.settings import TrainSettings, Version, saved
from studio.steps import STEP_NAMES

BEFORE_THE_PRICE = STEP_NAMES[: STEP_NAMES.index("price")]
ALIVE = ("running", "waiting")
STILL_FREE = ("most_minutes",)
FLATTERY_SEED = 42
KEEP, CLOSE, LOST, ALONE, NONE = "keep", "close", "lost", "alone", "none"
CHEAPEST, HIGHER, EQUAL, SOUND = "cheapest", "higher", "equal", "sound"
CHOSEN = "You already kept version {version} of this comparison. Start a new run."
SAME_FOR_ALL = "This version is compared with others, so only its time limit can change."
NOT_YET = "Wait until every version is scored, or has failed. The choice is made once, on all of them."


def refusal(
    versions: Sequence[Version],
    *,
    settings: TrainSettings,
    project: Project,
    score_tests: bool,
    max_loops: int,
) -> str:
    """Why these versions can't train side by side, or nothing."""
    methods = [version.method for version in versions]
    if len(versions) > MAX_SIDE_BY_SIDE:
        return f"At most {MAX_SIDE_BY_SIDE} versions train at the same time."
    if len(versions) < 2:
        return "Choose one or two more methods. One version alone has nothing to be compared with."
    twice = next((method for method in methods if methods.count(method) > 1), None)
    if twice is not None:
        return f"{catalogue.method(twice).name} is there twice. Each version needs its own method."
    if project.stays_here:
        return STAYS_HERE
    if catalogue.gpu(settings.gpu).place == "mac":
        return NOT_TOGETHER_HERE
    if score_tests:
        return (
            "Versions side by side are compared on the messages kept aside. The one you keep meets the tests."
        )
    if max_loops > 1:
        return "Versions side by side are made once. You choose one of them first."
    return ""


def group_of(connection: sqlite3.Connection, pipeline_id: str) -> str | None:
    row = connection.execute(
        "SELECT group_id FROM side_by_side_runs WHERE pipeline_id = ?", (pipeline_id,)
    ).fetchone()
    return None if row is None else row["group_id"]


def is_kept(connection: sqlite3.Connection, pipeline_id: str) -> bool:
    return (
        connection.execute("SELECT 1 FROM side_by_side WHERE kept = ?", (pipeline_id,)).fetchone() is not None
    )


def runs_of(connection: sqlite3.Connection, group_id: str) -> list[str]:
    rows = connection.execute(
        "SELECT pipeline_id FROM side_by_side_runs WHERE group_id = ? ORDER BY place", (group_id,)
    ).fetchall()
    if not rows:
        raise StudioError(f"There is no comparison {group_id!r}")
    return [row["pipeline_id"] for row in rows]


def _group(connection: sqlite3.Connection, group_id: str) -> sqlite3.Row:
    row = connection.execute("SELECT * FROM side_by_side WHERE id = ?", (group_id,)).fetchone()
    if row is None:
        raise StudioError(f"There is no comparison {group_id!r}")
    return row


def ready_to_train(connection: sqlite3.Connection, pipeline_id: str) -> list[str]:
    """The runs of this comparison whose training is next or under way. They train at the same time, before
    this Mac works on any of their files."""
    rows = connection.execute(
        """SELECT r.pipeline_id FROM side_by_side_runs r
           JOIN pipelines p ON p.id = r.pipeline_id
           JOIN steps t ON t.pipeline_id = p.id AND t.loop = p.loop AND t.name = 'train'
           JOIN steps b ON b.pipeline_id = p.id AND b.loop = p.loop AND b.name = 'price'
           WHERE r.group_id = (SELECT group_id FROM side_by_side_runs WHERE pipeline_id = ?)
           AND p.status = 'running' AND b.status = 'done' AND t.status NOT IN ('done', 'skipped')
           ORDER BY r.place""",
        (pipeline_id,),
    ).fetchall()
    return [row["pipeline_id"] for row in rows]


def dearer(connection: sqlite3.Connection, contexts: list[Context]) -> dict[str, dict]:
    """What to ask again, for each run, when the sum of the highest prices rose after the approval. Nothing
    when it did not, or once an amount was set aside for this comparison: from there the price is settled.

    While no version was sent, stopped or lost, the whole comparison is asked again at one price. Otherwise
    each run that is left is asked for its own."""
    ids = [context.id for context in contexts]
    members = runs_of(connection, group_of(connection, ids[0]))
    begun = connection.execute(
        f"SELECT 1 FROM ledger WHERE step = 'train' AND pipeline_id IN ({','.join('?' * len(members))})",
        members,
    ).fetchone()
    if begun is not None:
        return {}
    agreed = [
        json.loads(
            connection.execute(
                "SELECT decision FROM steps WHERE pipeline_id = ? AND loop = 1 AND name = 'price'", (one,)
            ).fetchone()["decision"]
        )
        for one in ids
    ]
    frozen = [TrainSettings.model_validate(one["settings"]) for one in agreed]
    approved = [one["approved_usd"] for one in agreed]
    highest = [
        guesser(context)(settings)["worst_usd"] for context, settings in zip(contexts, frozen, strict=True)
    ]
    if sum(highest) <= sum(approved) + SAME_USD:
        return {}
    if ids != members or len(ids) < 2:
        plans = [
            make_plan(context, one, approved=True) for context, one in zip(contexts, frozen, strict=True)
        ]
        return {
            one: {**plan, "proposal": None}
            | ({"no_longer_usd": before} if plan["worst_usd"] > before + SAME_USD else {})
            for one, plan, before in zip(ids, plans, approved, strict=True)
        }
    first = contexts[0]
    settings = frozen[0].model_copy(update={"auto_card": agreed[0]["auto_card"]})
    versions = [Version(method=one.method, learning_rate=one.learning_rate) for one in frozen]
    again = {
        **plan_together(first, settings, versions),
        "first_version": _number(connection, ids[0]),
        "no_longer_usd": round(sum(approved), 4),
    }
    return {ids[0]: {**make_plan(first, settings), "proposal": None, "together": again}}


def untie(connection: sqlite3.Connection, first: str) -> list[str]:
    """The comparison is one run again, as it was before its approval. Returns the copies, which held nothing
    of their own: their folders can go too. The caller's transaction."""
    group_id = group_of(connection, first)
    ids = runs_of(connection, group_id)
    assert ids[0] == first, "a comparison is asked again through its first run"
    versions = [
        {name: value for name, value in _settings(connection, one).items() if name in Version.model_fields}
        for one in ids
    ]
    marks = ",".join("?" * len(ids))
    connection.execute("DELETE FROM side_by_side_runs WHERE group_id = ?", (group_id,))
    connection.execute("DELETE FROM side_by_side WHERE id = ?", (group_id,))
    connection.execute(f"DELETE FROM versions WHERE pipeline_id IN ({marks})", ids)
    for table, key in (("events", "pipeline_id"), ("steps", "pipeline_id"), ("pipelines", "id")):
        connection.executemany(f"DELETE FROM {table} WHERE {key} = ?", [(one,) for one in ids[1:]])
    config = json.loads(
        connection.execute("SELECT config FROM pipelines WHERE id = ?", (first,)).fetchone()["config"]
    )
    connection.execute(
        "UPDATE pipelines SET config = ? WHERE id = ?", (dumps({**config, ASKED_TOGETHER: versions}), first)
    )
    return ids[1:]


def _settings(connection: sqlite3.Connection, pipeline_id: str) -> dict:
    row = connection.execute("SELECT config FROM pipelines WHERE id = ?", (pipeline_id,)).fetchone()
    return json.loads(row["config"])["settings"]


def set_aside(connection: sqlite3.Connection, trainer, pipeline_ids: list[str]) -> tuple[list[str], str]:
    """The sum of the highest prices, before the first of them is sent. A run that already has its amount, or
    whose training is over and only misses its files, needs nothing. Returns the runs that can't start, with
    the reason."""
    wanted = []
    for pipeline_id in pipeline_ids:
        row = connection.execute(
            """SELECT p.loop, t.job, b.outputs FROM pipelines p
               JOIN steps t ON t.pipeline_id = p.id AND t.loop = p.loop AND t.name = 'train'
               JOIN steps b ON b.pipeline_id = p.id AND b.loop = p.loop AND b.name = 'price' WHERE p.id = ?
               AND p.stop_requested = 0 AND t.decision IS NULL AND NOT EXISTS (
                   SELECT 1 FROM ledger
                   WHERE pipeline_id = p.id AND step = 'train' AND state != 'settled')""",
            (pipeline_id,),
        ).fetchone()
        if row is None or (row["job"] is not None and json.loads(row["job"])["result"] is not None):
            continue
        job = next(one for one in saved(row["outputs"])["jobs"] if one["kind"] == "train")
        wanted.append((pipeline_id, row["loop"], "train", job["worst_usd"]))
    if len(wanted) > 1:
        account = "fake" if trainer.name == "fake" else "modal"
        try:
            ledger.hold(connection, account=account, runs=wanted)
        except Refused as refused:
            return [run[0] for run in wanted], str(refused)
    return [], ""


def approve(connection: sqlite3.Connection, context: Context, decision: dict) -> None:
    """One click for the whole comparison. The run that asked becomes its first version, and the others start
    where it is: same examples, same settings, same seed, same card."""
    pipeline = context.pipeline
    settings = TrainSettings.model_validate(decision["settings"])
    versions = [Version.model_validate(one) for one in decision["versions"]]
    plan = plan_together(context, settings, versions)
    if plan["settings"]["gpu"] != settings.gpu:
        names = [
            catalogue.gpu(gpu).name.removeprefix("Modal, ") for gpu in (plan["settings"]["gpu"], settings.gpu)
        ]
        raise Refused(f"Automatic now takes the {names[0]}, not the {names[1]}. Check the price again.")
    if not plan["allowed"]:
        raise Refused(plan["refusal"])
    if abs(plan["worst_usd"] - decision["approved_usd"]) > SAME_USD:
        raise Refused(f"The price changed to ${plan['worst_usd']:.2f} at most. Check it again.")
    ids = [pipeline["id"], *(uuid.uuid4().hex[:8] for _ in versions[1:])]
    try:
        for other in ids[1:]:
            shutil.copytree(context.folder, context.paths.run_dir(other, 1))
        with transaction(connection):
            _tie(connection, context, ids, plan, decision)
    except BaseException:
        for other in ids[1:]:
            shutil.rmtree(context.paths.run_dir(other, 1).parent, ignore_errors=True)
        raise


def _tie(
    connection: sqlite3.Connection, context: Context, ids: list[str], plan: dict, decision: dict
) -> None:
    pipeline, first = context.pipeline, ids[0]
    check_room(connection, adding=len(ids) - 1)
    waiting = connection.execute(
        "SELECT 1 FROM steps WHERE pipeline_id = ? AND loop = 1 AND name = 'price' AND status = 'waiting'",
        (first,),
    ).fetchone()
    if waiting is None:
        raise Refused("This step is not waiting for a decision")
    shared = {key: value for key, value in pipeline["config"].items() if key != ASKED_TOGETHER}
    number, group_id = next_number(connection, pipeline["project"]), uuid.uuid4().hex[:8]
    connection.execute(
        "INSERT INTO side_by_side (id, project, created_at) VALUES (?, ?, ?)",
        (group_id, pipeline["project"], now()),
    )
    for place, (one, version) in enumerate(zip(ids, plan["versions"], strict=True)):
        own = {**version["settings"], "auto_card": False}
        config = {**shared, "settings": own}
        if one != first:
            config |= {"claude_ceiling_usd": 0.0, "new_examples": 0, "focus": ""}
            _copy(connection, pipeline, one, config)
        approved = {**version, "settings": own, "proposal": None, "approved_usd": version["worst_usd"]}
        agreed = {
            "settings": own,
            "approved_usd": version["worst_usd"],
            "at": decision["at"],
            "together": group_id,
            "auto_card": plan["settings"]["auto_card"],
        }
        connection.execute(
            "UPDATE pipelines SET config = ?, status = 'running', reason = '', updated_at = ? WHERE id = ?",
            (dumps(config), now(), one),
        )
        connection.execute(
            """UPDATE steps SET status = 'done', decision = ?, outputs = ?, error = '', ended_at = ?
               WHERE pipeline_id = ? AND loop = 1 AND name = 'price'""",
            (dumps(agreed), dumps(approved), now(), one),
        )
        connection.execute(
            "INSERT INTO versions VALUES (?, ?, ?, 1)", (pipeline["project"], number + place, one)
        )
        connection.execute("INSERT INTO side_by_side_runs VALUES (?, ?, ?)", (group_id, place, one))
        add_event(connection, one, 1, "price", "step", {"status": "done"})


def _copy(connection: sqlite3.Connection, pipeline: dict, new_id: str, config: dict) -> None:
    connection.execute(
        "INSERT INTO pipelines VALUES (?, ?, ?, ?, 'waiting', '', ?, 1, 1, 0, ?, ?)",
        (new_id, pipeline["project"], pipeline["trainer"], pipeline["writer"], dumps(config), now(), now()),
    )
    connection.executemany(
        "INSERT INTO steps VALUES (?, 1, ?, 'todo', 0, '{}', '{}', NULL, '', NULL, NULL, NULL, 0)",
        [(new_id, name) for name in STEP_NAMES],
    )
    connection.executemany(
        """UPDATE steps SET (status, inputs, outputs, decision, error, started_at, ended_at) = (
               SELECT status, inputs, outputs, decision, error, started_at, ended_at FROM steps
               WHERE pipeline_id = ? AND loop = 1 AND name = ?)
           WHERE pipeline_id = ? AND loop = 1 AND name = ?""",
        [(pipeline["id"], name, new_id, name) for name in BEFORE_THE_PRICE],
    )


def check_room(connection: sqlite3.Connection, *, adding: int = 1) -> None:
    active = connection.execute(
        "SELECT COUNT(*) AS n FROM pipelines WHERE status IN ('running', 'waiting')"
    ).fetchone()["n"]
    if active + adding > MAX_ACTIVE_PIPELINES:
        raise Refused(
            f"{active} {'pipeline is' if active == 1 else 'pipelines are'} already open. "
            "Finish or stop one first."
        )


def refuse_other_settings(connection: sqlite3.Connection, pipeline: dict, settings: TrainSettings) -> None:
    """A version that is trained again must stay what it was, or the comparison would mix two changes."""
    if group_of(connection, pipeline["id"]) is None:
        return
    before, after = pipeline["config"]["settings"], settings.model_dump()
    if any(before[name] != after[name] for name in after if name not in STILL_FREE):
        raise Refused(SAME_FOR_ALL)


def go_on(connection: sqlite3.Connection, pipeline_id: str) -> None:
    """A version that failed is tried again, so the comparison is open again. The caller's transaction."""
    group_id = group_of(connection, pipeline_id)
    if group_id is None:
        return
    group = _group(connection, group_id)
    if group["kept"] and group["kept"] != pipeline_id:
        raise Refused(CHOSEN.format(version=_number(connection, group["kept"])))
    connection.execute("UPDATE side_by_side SET verdict = 'null' WHERE id = ?", (group_id,))


def _number(connection: sqlite3.Connection, pipeline_id: str) -> int:
    row = connection.execute("SELECT number FROM versions WHERE pipeline_id = ?", (pipeline_id,)).fetchone()
    return row["number"]


def keep(connection: sqlite3.Connection, pipeline_id: str) -> None:
    """Writes the choice, inside the transaction that opens the tests to this version. The proposal that comes
    after its scores is paid from the amount allowed to the whole comparison."""
    group_id = group_of(connection, pipeline_id)
    if group_id is None or _group(connection, group_id)["kept"]:
        return
    if pipeline_id in library.undecided(connection):
        raise Refused(NOT_YET)
    connection.execute("UPDATE side_by_side SET kept = ? WHERE id = ?", (pipeline_id, group_id))
    first = runs_of(connection, group_id)[0]
    if first == pipeline_id:
        return
    configs = {
        one: json.loads(
            connection.execute("SELECT config FROM pipelines WHERE id = ?", (one,)).fetchone()["config"]
        )
        for one in (first, pipeline_id)
    }
    allowed = configs[first]["claude_ceiling_usd"]
    moved = min(allowed, CLAUDE_READ_USD[configs[first]["pilot_model"]])
    configs[first]["claude_ceiling_usd"], configs[pipeline_id]["claude_ceiling_usd"] = allowed - moved, moved
    connection.executemany(
        "UPDATE pipelines SET config = ? WHERE id = ?",
        [(dumps(config), one) for one, config in configs.items()],
    )


def make_ordinary(connection: sqlite3.Connection, group_id: str) -> str:
    """Only one version is left, so there is nothing to compare. It goes on as a run of its own."""
    with transaction(connection):
        states = _states(connection, group_id)
        left = [one for one, status in states.items() if status in (*ALIVE, "done")]
        if len(left) != 1:
            raise Refused("There is still something to compare")
        connection.execute("DELETE FROM side_by_side_runs WHERE group_id = ?", (group_id,))
        connection.execute("DELETE FROM side_by_side WHERE id = ?", (group_id,))
    return left[0]


def _states(connection: sqlite3.Connection, group_id: str) -> dict[str, str]:
    _group(connection, group_id)
    rows = connection.execute(
        """SELECT p.id, p.status FROM side_by_side_runs r JOIN pipelines p ON p.id = r.pipeline_id
           WHERE r.group_id = ? ORDER BY r.place""",
        (group_id,),
    ).fetchall()
    return {row["id"]: row["status"] for row in rows}


def flattery(answers: list[list[dict]]) -> float:
    """How much the best of several versions gains by luck alone. All get the same average, the messages are
    drawn again, and the highest average is compared with the true one."""
    count = len(answers[0])
    means = [sum(row["share"] for row in rows) / count for rows in answers]
    centred = [
        [rows[index]["share"] - mean for rows, mean in zip(answers, means, strict=True)]
        for index in range(count)
    ]
    draw, total = random.Random(FLATTERY_SEED), 0.0
    for _ in range(FLATTERY_DRAWS):
        total += max(map(sum, zip(*draw.choices(centred, k=count), strict=True))) / count
    return max(0.0, total / FLATTERY_DRAWS)


def _reason(pick: dict, level: list[dict], cents: dict[str, float], score: dict[str, float]) -> str:
    """Why this one of the level versions: nothing is said that another one of them makes false."""
    mine = (cents[pick["id"]], -score[pick["id"]])
    others = [((cents[one["id"]], -score[one["id"]]), one["lost"]) for one in level if one is not pick]
    if any(other < mine or (other == mine and lost and not pick["lost"]) for other, lost in others):
        return SOUND
    if any(other == mine for other, _ in others):
        return EQUAL
    return HIGHER if any(other[0] == mine[0] for other, _ in others) else CHEAPEST


def decide(versions: list[dict]) -> dict:
    """Which version to keep. Each one has its `id`, its `answers` to the messages kept aside, what it `cost`
    and whether it `lost` another ability.

    The highest score is compared with each other one, message by message. Every range is widened for the
    number of gaps, because one of several would look real by luck. Those that the highest does not surely
    beat are level with it, and then the cheapest is kept, without a loss if one of them has none. Costs are
    compared as the page shows them, to the cent: at the same price, the best score is kept."""
    if len(versions) < 2:
        return {
            "kind": ALONE if versions else NONE,
            "pick": versions[0]["id"] if versions else None,
            "gaps": {},
        }
    checks = len(list(combinations(versions, 2)))
    score = {one["id"]: sum(row["share"] for row in one["answers"]) / len(one["answers"]) for one in versions}
    gaps = {
        one["id"]: {
            other["id"]: measure.versus(one["answers"], other["answers"], checks=checks)
            for other in versions
            if other is not one
        }
        for one in versions
    }
    best = max(versions, key=lambda one: (score[one["id"]], -one["cost"]))
    level = [one for one in versions if one is best or not gaps[best["id"]][one["id"]]["certain"]]
    sound = [one for one in level if not one["lost"]]
    cents = {one["id"]: round(one["cost"], 2) for one in versions}
    pick = min(sound or level, key=lambda one: (cents[one["id"]], -score[one["id"]], one is not best))
    reason = _reason(pick, level, cents, score)
    others = [one for one in versions if one is not best]
    second = max(others, key=lambda one: score[one["id"]])
    close = len(level) > 1
    rival = second if pick is best else pick
    return {
        "kind": LOST if pick["lost"] else CLOSE if close else KEEP,
        "close": close,
        "cheapest": reason == CHEAPEST,
        "reason": reason,
        "pick": pick["id"],
        "best": best["id"],
        "rival": (rival if close else second)["id"],
        "checks": checks,
        "gaps": gaps,
        "flattery": round(flattery([one["answers"] for one in versions]), 4),
    }


def verdict(connection: sqlite3.Connection, paths: Paths, group_id: str) -> dict | None:
    """Nothing until every version is scored, or has failed. It is then decided once and written down with the
    scores it was made from: the version that is kept is scored again later, with the tests."""
    group = _group(connection, group_id)
    if json.loads(group["verdict"]) is not None:
        return json.loads(group["verdict"])
    if any(status in ALIVE for status in _states(connection, group_id).values()):
        return None
    project = load_project(paths.holding(group["project"]), group["project"])
    made = {entry["pipeline_id"]: entry for entry in library.models(connection, paths, project)}
    scored = [
        {
            "id": one,
            "answers": library.outputs(connection, one, 1)["score"]["validation"]["answers"],
            "cost": made[one]["gpu_usd"],
            "lost": made[one]["lost"] is not None,
        }
        for one in runs_of(connection, group_id)
        if one in made and made[one]["aside"] is not None
    ]
    seen = {one["id"]: {name: made[one["id"]][name] for name in ("aside", "lost")} for one in scored}
    found = {**decide(scored), "seen": seen}
    if offered.game_of(project.suggested_benchmarks) and len(scored) > 1:
        found = {**found, "pick": None, "games_decide": True}
    connection.execute(
        "UPDATE side_by_side SET verdict = ? WHERE id = ? AND verdict = 'null'", (dumps(found), group_id)
    )
    return json.loads(_group(connection, group_id)["verdict"])


LOG_LINES = 40


def _last(connection: sqlite3.Connection, pipeline_id: str, step: str, kind: str) -> dict:
    row = connection.execute(
        """SELECT payload FROM events WHERE pipeline_id = ? AND step = ? AND type = ?
           ORDER BY seq DESC LIMIT 1""",
        (pipeline_id, step, kind),
    ).fetchone()
    return {} if row is None else json.loads(row["payload"])


def _told(connection: sqlite3.Connection, pipeline_id: str, kind: str) -> list[dict]:
    rows = connection.execute(
        "SELECT payload FROM events WHERE pipeline_id = ? AND step = 'train' AND type = ? ORDER BY seq",
        (pipeline_id, kind),
    ).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def _drawn(points: list[dict]) -> list[dict]:
    """Enough points for a curve on a screen that is read again every second. Every check stays."""
    every = -(-len(points) // MAX_CURVE_POINTS) or 1
    return [
        point
        for index, point in enumerate(points)
        if index % every == 0 or index == len(points) - 1 or "validation_loss" in point
    ]


def _run(connection: sqlite3.Connection, pipeline_id: str) -> dict:
    """What the page shows of one version. Its scores come with the verdict, never before."""
    row = connection.execute(
        """SELECT p.status, p.reason, p.config, v.number, t.status AS training, t.error, t.outputs, t.seconds,
                  b.outputs AS price,
                  (SELECT name FROM steps s WHERE s.pipeline_id = p.id AND s.loop = 1
                   AND s.status NOT IN ('done', 'skipped') AND s.name IN ('price', 'train', 'export', 'score')
                   ORDER BY s.rowid LIMIT 1) AS at,
                  (SELECT COUNT(*) FROM ledger WHERE pipeline_id = p.id AND state = 'unconfirmed') AS unsure
           FROM pipelines p JOIN versions v ON v.pipeline_id = p.id
           JOIN steps t ON t.pipeline_id = p.id AND t.loop = 1 AND t.name = 'train'
           JOIN steps b ON b.pipeline_id = p.id AND b.loop = 1 AND b.name = 'price' WHERE p.id = ?""",
        (pipeline_id,),
    ).fetchone()
    settings, points = json.loads(row["config"])["settings"], metrics(connection, pipeline_id, 1)
    price, trained = saved(row["price"]), saved(row["outputs"]) if row["training"] == "done" else {}
    spent = ledger.loop_spent(connection, pipeline_id, 1, ("modal", "fake"))
    at = row["at"] or ""
    training = row["status"] in ALIVE and row["training"] != "done" and at != "price"
    approved = price.get("approved_usd", 0.0)
    last, pace = points[-1] if points else None, price["seconds_per_step"]
    if len(points) > 1:
        pace = (points[-1]["elapsed"] - points[0]["elapsed"]) / (points[-1]["step"] - points[0]["step"])
    return {
        "id": pipeline_id,
        "version": row["number"],
        "method": settings["method"],
        "status": row["status"],
        "at": at,
        "training": training,
        "error": row["error"] or row["reason"] if row["status"] in ("failed", "stopped") else "",
        "step": last["step"] if last else 0,
        "total": price["total_steps"],
        "kept_step": trained.get("kept_step"),
        "checks": [
            [point["step"], point["validation_loss"]] for point in points if "validation_loss" in point
        ],
        "curve": _drawn(points),
        "samples": _told(connection, pipeline_id, "sample"),
        "phase": _last(connection, pipeline_id, at, "phase").get("name", "") if at else "",
        "progress": _last(connection, pipeline_id, at, "progress") if at in ("export", "score") else {},
        "seconds_left": max(0.0, (price["total_steps"] - last["step"]) * pace) if training and last else None,
        "seconds": row["seconds"],
        "usd": spent,
        "approved_usd": approved,
        "expected_usd": price["expected_usd"],
        "expected_seconds": price["train_seconds"],
        "most_usd": max(spent, approved) if training else spent,
        "gpu_unconfirmed": row["unsure"] > 0,
        "log": [told["line"] for told in _told(connection, pipeline_id, "log")][-LOG_LINES:],
    }


def page(connection: sqlite3.Connection, paths: Paths, group_id: str) -> dict:
    """The whole comparison, for one screen."""
    group, ids = _group(connection, group_id), runs_of(connection, group_id)
    found = verdict(connection, paths, group_id)
    runs = [_run(connection, one) for one in ids]
    usable = [run for run in runs if run["status"] in (*ALIVE, "done")]
    config = json.loads(
        connection.execute("SELECT config FROM pipelines WHERE id = ?", (ids[0],)).fetchone()["config"]
    )
    if found is not None:
        for run in runs:
            seen = found["seen"].get(run["id"], {"aside": None, "lost": None})
            run["scores"], run["lost"] = seen["aside"], seen["lost"]
    return {
        "id": group_id,
        "project": group["project"],
        "model": config["model"],
        "gpu": config["settings"]["gpu"],
        "runs": runs,
        "left_alone": usable[0]["id"] if found is None and len(usable) == 1 else None,
        "verdict": found and {key: value for key, value in found.items() if key != "seen"},
        "kept": group["kept"] or None,
    }
