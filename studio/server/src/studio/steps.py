"""The one definition of the pipeline. The page and the command both read `STEPS`."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from studio_gpu import checkpoints, methods
from studio_gpu.checkpoints import FREE_TO_CHANGE

from studio import (
    catalogue,
    claude_cli,
    copies,
    estimate,
    examples,
    gpu_job,
    ledger,
    llama,
    measure,
    model_file,
)
from studio.asked import before
from studio.benchmarks import results
from studio.config import PREVIEW_OFF, Paths, previewing, training_off
from studio.db import add_event, dumps, get_setting, now, transaction
from studio.errors import Refused, Skipped, StepFailed, Stopped, StudioError, Waiting
from studio.judging import rules as judging
from studio.limits import (
    CLAUDE_EXAMPLES_PER_CALL,
    CLAUDE_ITEMS_PER_READING,
    CLAUDE_MAX_CALLS_PER_BATCH,
    CLAUDE_READ_USD,
    CLAUDE_WRITE_USD,
    MAX_PROPOSALS_PER_PROJECT,
    MIN_TRAIN_EXAMPLES,
    gpu_budget_usd,
)
from studio.measure import TRAINED
from studio.pilot import MAX_NEW_EXAMPLES, PILOTS
from studio.projects import Project, Test
from studio.reader import READERS, riddles
from studio.settings import (
    TrainSettings,
    TunableSettings,
    Version,
    ending,
    minutes_on,
    saved,
    too_long_here,
)
from studio.trainer import Job, Trainer
from studio.trainer.modal_gpu import own_app
from studio.writer import WRITERS, calls_needed

PROBES = 4
FAILED_SHOWN = 15
CURVE_POINTS = 24
VALIDATION = "validation"
VALIDATION_NAME = "Validation"
CONVERSION_GB = 8
WHOLE_MODEL_GB = 4
MODEL_FILE_GB = 2
ASKED_TOGETHER = "side_by_side"
KEPT_ASIDE = "kept_aside"
MAKE_A_VERSION = "make_a_version"
TOO_FEW = "No type is surely weaker than the others: {count} messages kept aside are too few to name one."
NOT_TOGETHER_HERE = "This Mac trains one version at a time. Choose Modal to train several together."
ON_VALIDATION = "This version is only scored on the messages kept aside"
STAYS_HERE = (
    "These examples come from your traces, and masking can miss a name. They are only used on this Mac."
)
CONFIG_DIR_SETTING = "claude_config_dir"


@dataclass(frozen=True, kw_only=True)
class Context:
    connection: sqlite3.Connection
    paths: Paths
    project: Project
    trainer: Trainer
    pipeline: dict
    loop: int
    step: str
    decision: dict | None

    @property
    def id(self) -> str:
        return self.pipeline["id"]

    @property
    def config(self) -> dict:
        return self.pipeline["config"]

    @property
    def writer(self) -> str:
        return self.pipeline["writer"]

    @property
    def folder(self) -> Path:
        return self.paths.run_dir(self.id, self.loop)

    def should_stop(self) -> bool:
        row = self.connection.execute(
            "SELECT stop_requested FROM pipelines WHERE id = ?", (self.id,)
        ).fetchone()
        return bool(row["stop_requested"])

    def emit(self, kind: str, **payload) -> None:
        add_event(self.connection, self.id, self.loop, self.step, kind, payload)

    def outputs(self, step: str, loop: int | None = None) -> dict:
        row = self.connection.execute(
            "SELECT outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
            (self.id, loop or self.loop, step),
        ).fetchone()
        return {} if row is None else saved(row["outputs"])

    def save_inputs(self, inputs: dict) -> None:
        self.connection.execute(
            "UPDATE steps SET inputs = ? WHERE pipeline_id = ? AND loop = ? AND name = ?",
            (dumps(inputs), self.id, self.loop, self.step),
        )

    def claude_dir(self) -> str:
        return get_setting(self.connection, CONFIG_DIR_SETTING) or ""


def requested(context: Context) -> dict:
    """What this loop should do: the person's choices in loop 1, then the proposal of the loop before."""
    if context.loop == 1:
        return {
            "settings": context.config["settings"],
            "new_examples": context.config["new_examples"],
            "focus": context.config.get("focus", ""),
            "proposal": None,
        }
    proposal = context.outputs("propose", context.loop - 1)
    return {
        "settings": proposal["settings"],
        "new_examples": context.config.get("accepted_examples", {}).get(
            str(context.loop), proposal["new_examples"]
        ),
        "focus": proposal["focus"],
        "proposal": proposal,
    }


def _claude_calls(*, new_examples: int, waiting: int) -> tuple[int, int]:
    """Calls that write, then calls that read: false answers, meanings, and one proposal."""
    readings = -(-(new_examples + waiting) // CLAUDE_ITEMS_PER_READING)
    return calls_needed(new_examples), 2 * (readings + 1) + 1


def claude_uses(
    *,
    new_examples: int,
    max_loops: int,
    writer: str,
    writer_model: str,
    pilot_model: str,
    waiting: int,
) -> dict[str, float]:
    """The most that Claude can cost over the whole pipeline, by what it is for. `waiting` examples were
    imported and never read. Checks keep an amount for examples that a person adds during the run."""
    uses = {"writing": 0.0, "checking": 0.0, "proposing": 0.0}
    if writer == examples.STAND_IN or (previewing() and new_examples == waiting == 0 and max_loops == 1):
        return uses
    for loop in range(1, max_loops + 1):
        written, read = _claude_calls(
            new_examples=new_examples if loop == 1 else MAX_NEW_EXAMPLES, waiting=waiting if loop == 1 else 0
        )
        uses["writing"] += written * CLAUDE_WRITE_USD[writer_model]
        uses["checking"] += (read - 1) * CLAUDE_READ_USD[pilot_model]
        uses["proposing"] += CLAUDE_READ_USD[pilot_model]
    return uses


def claude_ceiling(**asked) -> float:
    return round(sum(claude_uses(**asked).values()), 2)


def affordable(
    connection: sqlite3.Connection,
    *,
    wanted: int,
    left: float,
    project: str,
    writer: str,
    writer_model: str,
    pilot_model: str,
) -> tuple[int, float]:
    """The most new examples, up to `wanted`, whose worst cost fits in what is left, and that cost."""
    waiting = examples.unchecked(connection, project, writer=writer)
    groups = range(wanted - wanted % -CLAUDE_EXAMPLES_PER_CALL, -1, -CLAUDE_EXAMPLES_PER_CALL)
    assert len(groups) <= CLAUDE_MAX_CALLS_PER_BATCH + 2, f"{wanted} examples need too many calls"
    count, worst = 0, 0.0
    for group in groups:
        count = min(group, wanted)
        worst = claude_ceiling(
            new_examples=count,
            max_loops=1,
            writer=writer,
            writer_model=writer_model,
            pilot_model=pilot_model,
            waiting=waiting,
        )
        if worst <= left + 1e-9:
            break
    return count, worst


def _account(context: Context) -> str:
    return "stand-in" if context.writer == examples.STAND_IN else "claude"


def _claude(
    context: Context, model: str, note: str, prices: dict[str, float], call: Callable[[float], Any]
) -> Any:
    """Refuses a call that could pass the pipeline's ceiling, and records what every call cost."""
    account = _account(context)
    limit = 0.0 if account == "stand-in" else prices[model]
    loops = range(1, context.loop + 1)
    spent = sum(ledger.loop_spent(context.connection, context.id, loop, (account,)) for loop in loops)
    allowed = context.config["claude_ceiling_usd"]
    if spent + limit > allowed + 1e-9:
        raise StepFailed(f"Claude has used ${spent:.2f} of the ${allowed:.2f} you allowed for this run")

    def charge(spent_usd: float, why: str) -> None:
        ledger.record_claude(
            context.connection,
            account=account,
            entry_id=uuid.uuid4().hex,
            pipeline_id=context.id,
            loop=context.loop,
            step=context.step,
            ceiling_usd=limit,
            spent_usd=spent_usd,
            note=why,
        )

    try:
        reply = call(limit)
    except claude_cli.ClaudeFailed as error:
        charge(error.cost_usd, f"{note}, failed")
        raise
    except Stopped:
        charge(limit, f"{note}, stopped, real cost unknown")
        raise
    charge(reply.cost_usd, note)
    return reply


def write(context: Context) -> dict:
    wanted = requested(context)
    count = wanted["new_examples"]
    if count == 0:
        raise Skipped("No new examples asked for", {})
    calls = calls_needed(count)
    assert calls <= CLAUDE_MAX_CALLS_PER_BATCH, f"{count} examples need {calls} calls"
    writer, model = WRITERS[context.writer], context.config["writer_model"]
    batch_id = f"{context.id}-{context.loop}"
    context.save_inputs({"examples": count, "calls": calls, "model": model, "focus": wanted["focus"]})
    context.connection.execute(
        "INSERT OR IGNORE INTO batches VALUES (?, ?, ?, ?, ?, ?, '', 0, 0, 0, ?)",
        (batch_id, context.project.id, context.id, context.loop, writer.name, model, now()),
    )
    batch = dict(context.connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())
    for call in range(batch["calls"], calls):
        if context.should_stop():
            raise Stopped("You stopped the run")
        full = no_room(context.paths, trainer=context.trainer.name, method=wanted["settings"]["method"])
        if full:
            raise StepFailed(f"{full} Claude has written nothing more.")
        earlier = [
            row["question"]
            for row in examples.pool(
                context.connection, context.project.id, writer=context.writer, status=None
            )
            if row["status"] != "rejected"
        ]
        share = min(CLAUDE_EXAMPLES_PER_CALL, count - call * CLAUDE_EXAMPLES_PER_CALL)
        written = _claude(
            context,
            model,
            "examples",
            CLAUDE_WRITE_USD,
            lambda limit, call=call, share=share, earlier=earlier: writer.write(
                context.project,
                call=(context.loop - 1) * CLAUDE_MAX_CALLS_PER_BATCH + call,
                count=share,
                focus=wanted["focus"],
                earlier=earlier,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        with transaction(context.connection):
            examples.add(
                context.connection,
                context.project.id,
                batch_id=batch_id,
                source=writer.name,
                rows=written.examples,
            )
            context.connection.execute(
                """UPDATE batches SET calls = calls + 1, received = received + ?, cost_usd = cost_usd + ?,
                   model = ?, prompt = prompt || ? WHERE id = ?""",
                (
                    len(written.examples),
                    written.cost_usd,
                    written.model,
                    f"Call {call + 1}\n{written.prompt}\n\n",
                    batch_id,
                ),
            )
            context.emit(
                "progress", done=call + 1, total=calls, latest=written.examples[:3], model=written.model
            )
    batch = dict(context.connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())
    return {
        "received": batch["received"],
        "calls": batch["calls"],
        "model": batch["model"],
        "batch": batch_id,
    }


def _review(context: Context) -> None:
    """Compares each new message with the tests on this Mac, then asks Claude which answers are false."""
    rows = examples.unreviewed(context.connection, context.project.id, writer=context.writer)
    if not rows:
        return
    repeated = [""] * len(rows)
    if not context.project.judged:
        context.emit("log", line="Code compares each answer with the right answers of the tests.")
    elif context.trainer.name == "fake":
        context.emit("log", line="Simulation: messages are compared with the tests by their letters only.")
    else:
        problem = context.trainer.unavailable("mac")
        if problem:
            raise StepFailed(problem)
        context.emit("phase", name="Comparing with the tests, on this Mac")
        context.folder.mkdir(parents=True, exist_ok=True)
        repeated = copies.find(
            context.project,
            [row["question"] for row in rows],
            folder=context.folder,
            mark=llama.mark_of(context.paths.home),
            send=context.emit,
            progress=lambda done: context.emit("progress", done=done, total=len(rows)),
            should_stop=context.should_stop,
        )
    model, reader = context.config["pilot_model"], READERS[context.writer]
    context.emit("phase", name="Looking for false answers")
    trusted = context.project.stays_here
    known = [index for index, row in enumerate(rows) if trusted or examples.from_code(row)]
    with transaction(context.connection):
        examples.save_review(
            context.connection,
            [rows[index] for index in known],
            [repeated[index] for index in known],
            [""] * len(known),
        )
    kept = [index for index in range(len(rows)) if index not in set(known)]
    rows, repeated = [rows[index] for index in kept], [repeated[index] for index in kept]
    for start in range(0, len(rows), CLAUDE_ITEMS_PER_READING):
        part = rows[start : start + CLAUDE_ITEMS_PER_READING]
        review = _claude(
            context,
            model,
            "false answers",
            CLAUDE_READ_USD,
            lambda limit, part=part: reader.review(
                part,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        wrong = [review.wrong.get(index, "") for index in range(len(part))]
        with transaction(context.connection):
            examples.save_review(context.connection, part, repeated[start : start + len(part)], wrong)


def _guess(context: Context) -> None:
    """Drops an example when a reader of its answer alone can't find its meaning among four."""
    unread, others = examples.unread(context.connection, context.project.id, writer=context.writer)
    items = riddles(unread, others) if context.project.judged else []
    model, reader = context.config["pilot_model"], READERS[context.writer]
    if items:
        context.emit("phase", name="Guessing each meaning from the answer alone")
    for start in range(0, len(items), CLAUDE_ITEMS_PER_READING):
        part = items[start : start + CLAUDE_ITEMS_PER_READING]
        guesses = _claude(
            context,
            model,
            "meanings",
            CLAUDE_READ_USD,
            lambda limit, part=part: reader.guess(
                part,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        clear = {
            item["id"]: chosen == item["right"] for item, chosen in zip(part, guesses.chosen, strict=True)
        }
        with transaction(context.connection):
            examples.save_guesses(context.connection, clear)


def check(context: Context) -> dict:
    context.save_inputs({"test_questions": len(context.project.test_prompts())})
    _review(context)
    _guess(context)
    with transaction(context.connection):
        counts = examples.recheck(context.connection, context.project, writer=context.writer)
    kept = examples.pool(context.connection, context.project.id, writer=context.writer, status=None)
    rows = [row for row in kept if row["status"] != "rejected" and not row["problems"]]
    return {
        **counts,
        "notices": context.project.notices(rows) if rows else [],
        "balance": examples.balance(rows),
    }


def approve(context: Context) -> dict:
    connection, project, writer = context.connection, context.project, context.writer
    pending = examples.pool(connection, project.id, writer=writer, status="pending")
    approved = examples.pool(connection, project.id, writer=writer, status="approved")
    if context.decision is None and (pending or len(approved) < MIN_TRAIN_EXAMPLES):
        raise Waiting({"pending": len(pending), "approved": len(approved)})
    counts = {"approved_now": 0, "left_out": 0}
    if context.decision is not None:
        _review(context)
        _guess(context)
        with transaction(connection):
            counts = examples.approve_clean(connection, project, writer=writer, by=context.decision["by"])
    data = examples.freeze(connection, project, writer=writer, folder=context.folder)
    outputs = {**counts, **data}
    if data["train"] < MIN_TRAIN_EXAMPLES or data["validation"] < 1:
        raise Waiting(
            {
                "pending": 0,
                "approved": data["train"] + data["validation"],
                "blocked": f"Training needs {MIN_TRAIN_EXAMPLES} approved examples "
                f"and one kept for validation. There are {data['train']} and {data['validation']}.",
            }
        )
    if context.decision is None:
        raise Skipped("No new examples to read", outputs)
    return outputs


def _train_job(context: Context, loop: int | None = None) -> str:
    """The training that made the model of a loop. It names the model wherever it is measured."""
    row = context.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'train'",
        (context.id, loop or context.loop),
    ).fetchone()
    assert row is not None and row["job"] is not None, "this loop has not trained a model"
    return json.loads(row["job"])["job"]["id"]


def _baseline_keys(context: Context, rule: int, *, answers_only: bool = False) -> dict[tuple[str, str], str]:
    project, model = context.project, context.config["model"]
    same = {"model": model, "train_job": "", "rule": rule, "answers_only": answers_only}
    return {
        (test.id, name): measure.key(project, test=test, name=name, **same)
        for test in _tests(context)
        for name in measure.baselines(project, model)
    }


def _missing(context: Context) -> set[tuple[str, str]]:
    keys = _baseline_keys(context, context.project.rule_version)
    return {pair for pair, key in keys.items() if measure.find(context.connection, key) is None}


def _tests(context: Context) -> tuple[Test, ...]:
    """No test at all while versions are still being chosen between: only the messages kept aside decide."""
    return context.project.tests if context.config["score_tests"] else ()


def _scoring_seconds(context: Context) -> float:
    sizes = {test.id: len(test.rows) for test in _tests(context)}
    asked: Counter[str] = Counter({TRAINED: sum(sizes.values()) + context.outputs("approve")["validation"]})
    for test, name in _missing(context):
        asked[name] += sizes[test]
    references = sum(len(task["rows"]) for task in _reference_tasks(context))
    if context.project.ruled:
        return estimate.score_seconds(
            asked, judged=asked.total(), each=estimate.ruled_seconds(context.project)
        )
    judged = asked.total() + references if context.project.judged else 0
    return estimate.score_seconds(asked, judged=judged, each=estimate.JUDGE_SECONDS)


def no_room(paths: Paths, *, trainer: str, method: str, others: tuple[str, ...] = ()) -> str:
    """Why this Mac can't hold the new model files. Asked before Claude writes and before a training.
    `others` are the methods trained side by side with this one."""
    if trainer == "fake":
        return ""
    methods = (method, *others)
    whole = any(catalogue.method(method).whole_model for method in methods)
    needed = CONVERSION_GB + WHOLE_MODEL_GB * whole + MODEL_FILE_GB * (len(methods) - 1)
    free = shutil.disk_usage(paths.home).free / 1e9
    files = "file" if len(methods) == 1 else "files"
    return (
        f"This Mac has {free:.0f} GB free. Making the model {files} needs {needed} GB."
        if free < needed
        else ""
    )


def _not_ready(context: Context, settings: TrainSettings, *, others: tuple[str, ...] = ()) -> str:
    """What this Mac lacks for the steps after training. Better said before the training is paid."""
    off = training_off(context.trainer.name)
    problem = off or context.project.judge_refusal or context.trainer.unavailable(settings.gpu)
    if problem or context.trainer.name == "fake":
        return problem
    try:
        llama.binary()
        if context.project.judge is not None:
            measure.require_judge(context.project.judge)
    except StudioError as error:
        return str(error)
    return no_room(context.paths, trainer=context.trainer.name, method=settings.method, others=others)


def _goes_on_from(context: Context, settings: TrainSettings) -> int:
    """The step of the last checkpoint, when a stopped training would go on with these settings."""
    begun = context.connection.execute(
        "SELECT inputs, job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'train'",
        (context.id, context.loop),
    ).fetchone()
    if begun is None or begun["job"] is None or "settings" not in saved(begun["inputs"]):
        return 0
    before, after = saved(begun["inputs"])["settings"], settings.model_dump()
    if catalogue.gpu(before["gpu"]).place != catalogue.gpu(after["gpu"]).place:
        return 0
    if any(before[name] != after[name] for name in after if name not in FREE_TO_CHANGE):
        return 0
    last = last_checkpoint(context.connection, context.id, context.loop)
    return 0 if last is None else last["step"]


def last_checkpoint(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> dict | None:
    """The furthest saved step of the training on the page. One that started again from step 1 forgets those
    before it."""
    rows = connection.execute(
        """SELECT type, payload FROM events WHERE pipeline_id = ? AND loop = ? AND step = 'train'
           AND type IN ('metric', 'resumed', 'checkpoint') ORDER BY seq""",
        (pipeline_id, loop),
    )
    reached, last = 0, None
    for row in rows:
        told = json.loads(row["payload"])
        if row["type"] == "checkpoint":
            last = told
        elif row["type"] == "metric" and told["step"] <= reached:
            last = None
        reached = told["step"]
    return last


SAME_USD = 0.00005


@dataclass(frozen=True, kw_only=True)
class Budget:
    limit: float
    spent: float
    left: float

    @property
    def said(self) -> str:
        return f"{self.limit:.0f}" if self.limit == int(self.limit) else f"{self.limit:.2f}"


def _budget(context: Context) -> Budget:
    limit = gpu_budget_usd()
    spent, held = ledger.committed(context.connection, "fake" if context.trainer.name == "fake" else "modal")
    return Budget(limit=limit, spent=spent, left=max(0.0, limit - spent - held))


def guesser(context: Context) -> Callable[[TrainSettings], dict]:
    """The time and price of this run with any settings. What they share is read once."""
    rows = examples.frozen(context.folder, "train")
    scoring = _scoring_seconds(context)
    model = context.config["model"]
    checks = results.run_seconds(context.connection, context.paths, model, context.config["benchmarks"])
    earlier = estimate.past(context.connection)

    def guess(chosen: TrainSettings) -> dict:
        return estimate.plan(
            earlier,
            model=model,
            settings=chosen,
            rows=rows,
            scoring_seconds=scoring,
            checks_seconds=checks,
            done=_goes_on_from(context, chosen),
        )

    return guess


def make_plan(context: Context, settings: TrainSettings, *, approved: bool = False) -> dict:
    """With the automatic card, the plan names the one it takes. Once approved, a plan never changes it."""
    guess, budget = guesser(context), _budget(context)

    def on(chosen: TrainSettings) -> dict:
        plan = guess(chosen)
        refusal = _not_ready(context, chosen)
        if not refusal and context.project.stays_here and catalogue.gpu(chosen.gpu).place != "mac":
            refusal = STAYS_HERE
        refusal = refusal or too_long_here(chosen)
        if not refusal and not plan["fits"]:
            refusal = "This would not fit in its time limit. Use fewer passes or fewer examples."
        if not refusal and plan["lacks_memory"]:
            refusal = plan["lacks_memory"]
        if not refusal and plan["worst_usd"] > budget.left:
            refusal = (
                f"This version could cost ${plan['worst_usd']:.2f} and only ${budget.left:.2f} is left of "
                f"your ${budget.said} limit. Train on this Mac instead, which is free."
            )
        return {**plan, "settings": chosen.model_dump(), "refusal": refusal, "allowed": not refusal}

    if settings.auto_card and not approved and catalogue.gpu(settings.gpu).place == "modal":
        cards = {card.id: guess(settings.model_copy(update={"gpu": card.id})) for card in catalogue.CARDS}
        settings = settings.model_copy(update={"gpu": estimate.automatic(cards)})
    places = []
    for machine in catalogue.GPUS:
        if context.project.stays_here and machine.place != "mac":
            continue
        same = machine.id == settings.gpu
        picked = {
            "gpu": machine.id,
            "auto_card": False,
            "batch_size": machine.batch_size,
            "most_minutes": minutes_on(machine.id, settings.most_minutes),
        }
        changes = {} if same else picked
        there = on(settings.model_copy(update=changes))
        shown = (
            "settings",
            "train_seconds",
            "expected_seconds",
            "expected_usd",
            "worst_usd",
            "measured",
            "memory_gb",
            "memory_measured",
            "refusal",
            "lacks_memory",
        )
        places.append({"gpu": machine.id, "name": machine.name, **{key: there[key] for key in shown}})
    return {
        **on(settings),
        "places": places,
        "budget_usd": budget.limit,
        "spent_usd": round(budget.spent, 4),
    }


def _hardest(plans: list[dict]) -> dict:
    """What a card must do for every version. One that is too small or too slow for a single method is out."""
    return {
        "expected_usd": sum(plan["expected_usd"] for plan in plans),
        "reaches_step": min(plan["reaches_step"] for plan in plans),
        "total_steps": plans[0]["total_steps"],
        "measured": all(plan["measured"] for plan in plans),
        "fits": all(plan["fits"] for plan in plans),
        "lacks_memory": next((plan["lacks_memory"] for plan in plans if plan["lacks_memory"]), ""),
    }


def next_number(connection: sqlite3.Connection, project: str) -> int:
    row = connection.execute(
        "SELECT COALESCE(MAX(number), 0) + 1 AS n FROM versions WHERE project = ?", (project,)
    ).fetchone()
    return row["n"]


def plan_together(context: Context, settings: TrainSettings, versions: list[Version]) -> dict:
    """Several versions that train at the same time, on one card that can take them all. The amount is the sum
    of their highest prices."""
    assert len(versions) > 1, "one version alone has its own plan"
    guess, budget = guesser(context), _budget(context)
    refusal = NOT_TOGETHER_HERE if catalogue.gpu(settings.gpu).place == "mac" else ""

    def all_on(gpu: str) -> list[tuple[TrainSettings, dict]]:
        chosen = [settings.model_copy(update={**version.model_dump(), "gpu": gpu}) for version in versions]
        return [(one, guess(one)) for one in chosen]

    if settings.auto_card and not refusal:
        cards = {card.id: _hardest([plan for _, plan in all_on(card.id)]) for card in catalogue.CARDS}
        settings = settings.model_copy(update={"gpu": estimate.automatic(cards)})
    plans = all_on(settings.gpu)
    worst = round(sum(plan["worst_usd"] for _, plan in plans), 4)
    refusal = refusal or _not_ready(
        context, plans[0][0], others=tuple(version.method for version in versions[1:])
    )
    if not refusal and context.project.stays_here:
        refusal = STAYS_HERE
    for chosen, plan in plans:
        lack = plan["lacks_memory"] or ("" if plan["fits"] else "it would not fit in its time limit.")
        if lack and not refusal:
            refusal = f"{catalogue.method(chosen.method).name} can't train here: {lower_first(lack)}"
    if not refusal and worst > budget.left:
        refusal = (
            f"Together these could cost ${worst:.2f} and only ${budget.left:.2f} is left of your "
            f"${budget.said} limit. Take one out, or choose a shorter time limit."
        )
    longest = max(plan["train_seconds"] for _, plan in plans)
    after = sum(job["expected_seconds"] for _, plan in plans for job in plan["jobs"][1:])
    return {
        "settings": settings.model_dump(),
        "first_version": next_number(context.connection, context.project.id),
        "versions": [{**plan, "settings": one.model_dump()} for one, plan in plans],
        "train_seconds": longest,
        "after_seconds": after,
        "expected_seconds": longest + after,
        "expected_usd": round(sum(plan["expected_usd"] for _, plan in plans), 4),
        "worst_usd": worst,
        "refusal": refusal,
        "allowed": not refusal,
        "budget_usd": budget.limit,
        "spent_usd": round(budget.spent, 4),
    }


def lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def price(context: Context) -> dict:
    wanted = requested(context)
    if context.decision is None:
        settings = TrainSettings.model_validate(wanted["settings"])
        plan = {**make_plan(context, settings), "proposal": wanted["proposal"]}
        asked = [Version.model_validate(one) for one in context.config.get(ASKED_TOGETHER, [])]
        if asked:
            plan["together"] = plan_together(context, settings, asked)
        raise Waiting(plan)
    settings, approved = (
        TrainSettings.model_validate(context.decision["settings"]),
        context.decision["approved_usd"],
    )
    plan = make_plan(context, settings, approved=True)
    if plan["worst_usd"] > approved + SAME_USD:
        again = make_plan(context, settings)
        raise Waiting({**again, "proposal": wanted["proposal"], "no_longer_usd": approved})
    if not plan["allowed"]:
        raise StepFailed(plan["refusal"])
    return {**plan, "proposal": wanted["proposal"], "approved_usd": approved}


def _job(context: Context, kind: str, gpu: str, spec: dict) -> Job:
    chosen = context.outputs("price")["settings"] if kind == "train" else catalogue.USUAL_MACHINE
    agreed = next(job for job in context.outputs("price")["jobs"] if job["kind"] == kind)
    assert agreed["gpu"] == gpu, "the job must use the machine whose price was approved"
    job_id = f"{context.id}-{context.loop}-{kind}-{uuid.uuid4().hex[:6]}"
    return Job(
        id=job_id,
        app=own_app(job_id) if catalogue.gpu(gpu).place == "modal" else "",
        kind=kind,
        gpu=gpu,
        **{name: chosen[name] for name in catalogue.USUAL_MACHINE},
        max_seconds=agreed["max_seconds"],
        download_gb=agreed.get("download_gb", 0.0),
        spec=spec,
    )


def _model_spec(context: Context) -> dict:
    model = catalogue.model(context.config["model"])
    return {
        "model": model.id,
        "revision": model.revision,
        "download_gb": model.download_gb,
        "thinking_switch": model.thinking_switch,
        "lora_modules": list(model.lora_modules),
    }


def _adapter(context: Context) -> Path:
    return context.folder / "adapter"


def _base_gguf(context: Context) -> Path:
    model = catalogue.model(context.config["model"])
    return context.paths.base_gguf(model.id, model.revision)


def train(context: Context) -> dict:
    agreed, data = context.outputs("price"), context.outputs("approve")
    settings = agreed["settings"]
    rows, validation = (examples.frozen(context.folder, part) for part in ("train", "validation"))
    context.save_inputs(
        {
            "model": context.config["model"],
            "settings": settings,
            "examples": len(rows),
            "data": data["sha"],
            "data_version": data["version"],
        }
    )

    if context.decision is not None and context.decision.get(MAKE_A_VERSION):
        return _version_of_checkpoint(context, agreed)

    def make() -> Job:
        return _job(
            context,
            "train",
            settings["gpu"],
            {
                **_model_spec(context),
                "settings": settings,
                "system": context.project.training_prompt,
                "train": rows,
                "validation": validation,
                "probes": [
                    {"question": row["question"], **before(row)} if row.get("history") else row["question"]
                    for row in validation[:PROBES]
                ],
                "form": context.project.form.name,
                "most_tokens": context.project.most_tokens,
                "resume": gpu_job.earlier(context, gpu=settings["gpu"]),
                "most_seconds": next(job["max_seconds"] for job in agreed["jobs"] if job["kind"] == "train"),
                "total_steps": agreed["total_steps"],
                "seconds_per_step": agreed["seconds_per_step"],
                "tokens_per_step": agreed["tokens_per_step"],
            },
        )

    result = gpu_job.run(
        context,
        make,
        download=lambda result: [(name, _adapter(context) / name) for name in result["files"]],
    )
    return {**result, "job": _train_job(context)}


def _version_of_checkpoint(context: Context, agreed: dict) -> dict:
    """The best step of a stopped training becomes its version. Nothing is trained, so nothing is spent."""
    last = last_checkpoint(context.connection, context.id, context.loop)
    if last is None:
        raise StepFailed("This training left no saved step to make a version from")
    where, target = f"{checkpoints.FOLDER}/{checkpoints.PREFIX}{last['step']}", _adapter(context)
    config, weights = methods.ADAPTER_FILES
    state_file, kept = context.folder / checkpoints.STATE_NAME, context.folder / checkpoints.KEPT_NAME
    gpu_job.bring(context, last["job"], [(f"{where}/{checkpoints.STATE_NAME}", state_file)])
    state = json.loads(state_file.read_text())
    assert state["step"] == last["step"], f"step {state['step']} was saved as step {last['step']}"
    best = state["kept_loss"] is not None
    gpu_job.bring(
        context,
        last["job"],
        [
            (f"{where}/{config}", target / config),
            (f"{where}/{checkpoints.KEPT_NAME}", kept) if best else (f"{where}/{weights}", target / weights),
        ],
    )
    if best:
        checkpoints.as_adapter(kept, target / weights)
    for used in (state_file, kept):
        used.unlink(missing_ok=True)
    gpu_job.release_all(context)
    context.emit("log", line=f"Made a version from step {state['kept_step'] if best else state['step']}")
    return {
        "loss": round(state["loss"], 4),
        "validation_loss": round(state["kept_loss"] if best else state["validation"], 4),
        "last_validation_loss": round(state["validation"], 4),
        "kept_step": state["kept_step"] if best else state["step"],
        "steps": state["step"],
        "planned_steps": agreed["total_steps"],
        "ended": "asked",
        "files": list(methods.ADAPTER_FILES),
        "job": _train_job(context),
        **({"skill": state["skill"]} if "skill" in state else {}),
    }


def export(context: Context) -> dict:
    target = context.folder / "model.gguf"
    method = context.outputs("price")["settings"]["method"]
    context.save_inputs({"model": context.config["model"], "format": "GGUF, 8 bits"})
    result = gpu_job.run(
        context,
        lambda: _job(
            context,
            "export",
            "mac",
            {
                **_model_spec(context),
                "method": method,
                "adapter": str(_adapter(context)),
                "tools": str(context.paths.tools),
                "base_gguf": str(_base_gguf(context)),
            },
        ),
        download=lambda result: [(result["file"], target)],
    )
    size = target.stat().st_size
    if size != result["bytes"]:
        raise StepFailed(f"The model file has {size} bytes instead of {result['bytes']}")
    if catalogue.method(method).whole_model and not context.config["keep_weights"]:
        shutil.rmtree(_adapter(context), ignore_errors=True)
    return {
        "path": str(target),
        "bytes": model_file.add_prompt(target, context.project.training_prompt),
        "job_seconds": result["job_seconds"],
        "simulated": context.trainer.name == "fake",
    }


def _validation_rows(context: Context, validation: list[dict]) -> list[dict]:
    everyone = [row for part in ("train", "validation") for row in examples.frozen(context.folder, part)]
    return judged_rows(context.project, validation, everyone)


def judged_rows(project: Project, validation: list[dict], everyone: list[dict]) -> list[dict]:
    """Four possible meanings per validation message, or nothing when the examples carry no meaning."""
    if project.ruled:
        return [{"id": index, "reference": row["answer"]} for index, row in enumerate(validation)]
    numbered = [{**row, "id": index} for index, row in enumerate(validation)]
    if not project.judged or not all(row["meaning"] for row in numbered):
        return []
    found = riddles(numbered, everyone, project.exact_topics)
    if len(found) != len(numbered):
        return []
    return [
        {
            "id": item["id"],
            "meaning": item["options"][item["right"]],
            "reference": validation[item["id"]]["answer"],
            "wrong": _without(item["options"], item["right"]),
        }
        for item in found
    ]


def _without(options: list[str], index: int) -> list[str]:
    return options[:index] + options[index + 1 :]


def score(context: Context) -> dict:
    project, model, train_job = context.project, context.config["model"], _train_job(context)
    if project.judge_refusal:
        raise StepFailed(project.judge_refusal)
    missing = _missing(context)
    scores, saved = (
        _baseline_keys(context, rule, answers_only=answers)
        | {
            (test.id, TRAINED): measure.key(
                project,
                model=model,
                test=test,
                name=TRAINED,
                train_job=train_job,
                rule=rule,
                answers_only=answers,
            )
            for test in _tests(context)
        }
        for rule, answers in ((project.rule_version, False), (measure.FIRST_RULE, True))
    )
    general = {
        "original": measure.general_key(context.paths.projects, model=model, train_job=""),
        TRAINED: measure.general_key(context.paths.projects, model=model, train_job=train_job),
    }
    general_rows = measure.general_rows(context.paths.projects)
    validation = [
        {**row, "prompt": row["question"], **before(row)}
        for row in examples.frozen(context.folder, "validation")
    ]
    tasks = [
        {
            "key": scores[test.id, name],
            "part": saved[test.id, name],
            "label": test.name,
            "variant": measure.set_up(project, name, model),
            "questions": measure.questions(test),
            "rows": _test_rows(project, test),
            "rules": project.rules,
            "read_as": scores[test.id, name] if project.ruled else saved[test.id, name],
            "right": [row.get("reference", "") for row in test.rows],
        }
        for test in sorted(_tests(context), key=lambda test: test.id != project.main_test)
        for name in measure.WANTED_FIRST
        if name == TRAINED or (test.id, name) in missing
    ]
    tasks += _reference_tasks(context)
    tasks.append(
        {
            "key": VALIDATION,
            "part": f"{_train_job(context)}-{VALIDATION}-{measure.ASIDE_RULE}",
            "rules": project.rules,
            "read_as": f"{_train_job(context)}-{VALIDATION}-{measure.ASIDE_RULE}"
            + (f"-{judging.named(project.rules)}" if project.ruled else ""),
            "label": VALIDATION_NAME,
            "variant": measure.set_up(project, TRAINED, model),
            "questions": [{"prompt": row["prompt"], **before(row)} for row in validation],
            "rows": _validation_rows(context, validation),
            "right": [row["answer"] for row in validation],
        }
    )
    context.save_inputs(
        {
            "tests": {test.id: len(test.rows) for test in _tests(context)},
            "measured": sorted({task["variant"]["name"] for task in tasks}),
            "reused": sorted(
                {name for test, name in scores if name != TRAINED and (test, name) not in missing}
            ),
            "judge": measure.reader_name(project),
        }
    )
    reads = project.judge is not None and context.trainer.name != "fake"
    judge = str(measure.require_judge(project.judge)) if reads else ""
    result = gpu_job.run(
        context,
        lambda: _job(
            context,
            "score",
            "mac",
            {
                "server": "" if context.trainer.name == "fake" else llama.binary(),
                "base_gguf": str(_base_gguf(context)),
                "trained_gguf": context.outputs("export")["path"],
                "judge": judge,
                "judge_question": project.judge.question if project.judge else "",
                "form": project.form.name,
                "parts": str(context.paths.parts),
                "projects": str(context.paths.holding(project.id)),
                "project": project.id,
                "sampling": project.answer,
                "tasks": tasks,
                "general": {
                    "rows": list(general_rows),
                    "shown": list(measure.general_shown(context.paths.projects)),
                    "keys": general,
                    "subjects": [
                        name for name, key in general.items() if measure.find(context.connection, key) is None
                    ],
                },
                "skill": context.outputs("train").get("skill", 0.0),
            },
        ),
        download=lambda _: [],
    )
    measured = {entry["key"]: entry for entry in result["measured"]}
    with transaction(context.connection):
        for task in tasks[:-1]:
            entry, name = measured[task["key"]], task["variant"]["name"]
            test = next(test for test in project.tests if test.name == task["label"])
            metrics, answers = measure.grade_test(project, test, entry)
            _save_measurement(context, task["key"], name, test.id, metrics, answers, entry["seconds"])
        for name, right in result["general"].items():
            share = right / len(general_rows)
            _save_measurement(context, general[name], name, measure.GENERAL_TEST, {"general": share}, [], 0.0)
    metrics, answers = measure.grade_aside(project, validation, measured[VALIDATION])
    return {
        "main_metric": project.main_metric,
        "main_test": project.main_test,
        "tests": {
            test.id: {name: scores[test.id, name] for name in (*measure.baselines(project, model), TRAINED)}
            for test in _tests(context)
        },
        "test_rule": project.rule_version,
        "general": general,
        "validation": {
            "rule": measure.ASIDE_RULE,
            "metrics": metrics,
            "answers": answers,
        },
    }


def _test_rows(project: Project, test: Test) -> list[dict]:
    """What a judge needs to read each answer. Nothing when code compares."""
    if project.ruled:
        return [{"id": row["id"], "reference": row["reference"]} for row in test.rows]
    if not project.judged:
        return []
    return [
        {**{key: row[key] for key in ("id", "meaning", "wrong")}, "reference": row.get("reference", "")}
        for row in test.rows
    ]


def _reference_tasks(context: Context) -> list[dict]:
    """The judge also reads the answers that come with each test: nobody scores above what it recognises."""
    project, rule = context.project, context.project.rule_version
    if not project.judged:
        return []
    return [
        {
            "key": measure.reference_key(project, test, rule),
            "part": measure.reference_key(project, test, measure.FIRST_RULE),
            "label": test.name,
            "variant": {"name": measure.REFERENCE, "label": measure.REFERENCE_LABEL, "trained": False},
            "questions": measure.questions(test),
            "rows": _test_rows(project, test),
            "read_as": measure.reference_key(project, test, measure.FIRST_RULE),
            "rules": (),
            "given": [{"answer": row["reference"], "finished": True} for row in test.rows],
        }
        for test in _tests(context)
        if all(row.get("reference") for row in test.rows)
        and measure.find(context.connection, measure.reference_key(project, test, project.rule_version))
        is None
    ]


def _save_measurement(
    context: Context, key: str, name: str, test: str, metrics: dict, answers: list[dict], seconds: float
) -> None:
    own = name == TRAINED
    measure.save(
        context.connection,
        key,
        project=context.project.id,
        model=context.config["model"],
        name=name,
        test=test,
        pipeline_id=context.id if own else None,
        loop=context.loop if own else None,
        judge="a simulated judge" if context.trainer.name == "fake" else measure.reader_name(context.project),
        metrics=metrics,
        answers=answers,
        seconds=seconds,
        rule=context.project.rule_version,
        at=now(),
    )


def compare(context: Context) -> dict:
    """The trained model against the best that the original can do, question by question."""
    if not context.config["score_tests"]:
        raise Skipped(ON_VALIDATION, {})
    project = context.project
    context.save_inputs({"tests": {test.id: len(test.rows) for test in project.tests}})
    scored = [context.outputs("score", loop) for loop in range(1, context.loop + 1)]
    return measure.comparison(context.connection, context.paths.projects, project, scored)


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


def _tunable(settings: dict) -> dict:
    """What Claude may change. The person chooses which step is kept."""
    return {name: value for name, value in settings.items() if name in TunableSettings.model_fields}


def propose(context: Context) -> dict:
    if not context.config["score_tests"]:
        raise Skipped(ON_VALIDATION, {})
    if previewing():
        raise Skipped(PREVIEW_OFF, {})
    used = context.connection.execute(
        """SELECT COUNT(*) AS n FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE s.name = 'propose' AND s.status = 'done' AND p.project = ? AND p.writer = ?""",
        (context.project.id, context.writer),
    ).fetchone()["n"]
    if used >= MAX_PROPOSALS_PER_PROJECT:
        raise Refused(f"This project has used its {MAX_PROPOSALS_PER_PROJECT} proposals")
    scored, compared = context.outputs("score"), context.outputs("compare")
    answers = scored["validation"]["answers"]
    private = context.project.stays_here
    fixed = private or not context.project.writable
    failed = [] if private else [row for row in answers if not row["passed"]][:FAILED_SHOWN]
    history = [
        {
            "version": loop,
            "settings": _tunable(context.outputs("price", loop)["settings"]),
            "training_method": catalogue.method(context.outputs("price", loop)["settings"]["method"]).name,
            "examples": context.outputs("approve", loop)["train"],
            "score": percent(next(e["score"] for e in compared["loops"] if e["loop"] == loop)),
        }
        for loop in range(1, context.loop)
    ]
    data, gap = context.outputs("approve"), measure.general_gap(compared["general"])
    place = {"pipeline_id": context.id, "loop": context.loop, "train_job": _train_job(context)}
    others = results.for_claude(
        context.connection, context.paths, context.project, {**place, "model": context.config["model"]}
    )
    evidence = {
        "goal": context.project.goal,
        "how_an_answer_scores": context.project.rule_for_claude,
        "model": context.config["model"],
        "settings": _tunable(context.outputs("price")["settings"]),
        "training_method": catalogue.method(context.outputs("price")["settings"]["method"]).name,
        "kept_step": context.outputs("train")["kept_step"],
        "steps": context.outputs("train")["steps"],
        "how_it_ended": ending(context.outputs("train"), context.outputs("price")["settings"]),
        "train_examples": data["train"],
        "validation_examples": data["validation"],
        "curve": curve(context.connection, context.id, context.loop),
        "main_metric": scored["main_metric"],
        "tests": [
            {
                "name": test["name"],
                "is_main": test["id"] == compared["main_test"],
                "questions": test["questions"],
                "variants": {
                    row["label"]: {
                        **_percents(row["metrics"]),
                        "seconds_for_all_questions": row["seconds"],
                    }
                    for row in test["rows"]
                },
                "best_baseline": measure.label(context.project, test["best"]),
                "trained_against_best_baseline": _gap(test["versus"]),
                "best_baseline_without_thinking": measure.label(context.project, test["fast"]),
                "trained_against_best_baseline_without_thinking": _gap(test["versus_fast"]),
            }
            for test in compared["tests"]
        ],
        "general_questions": {
            "questions": compared["general"]["questions"],
            **{name: percent(compared["general"][name]) for name in ("original", "trained")},
            "verdict": measure.verdict(gap["gain"], certain=gap["certain"]),
        },
        **({} if others is None else {"other_benchmarks": others}),
        "new_examples_at_most": affordable(
            context.connection,
            wanted=0 if fixed else MAX_NEW_EXAMPLES,
            left=ledger.claude_left(context.connection, _account(context)),
            project=context.project.id,
            writer=context.writer,
            writer_model=context.config["writer_model"],
            pilot_model=context.config["pilot_model"],
        )[0],
        "validation_scores": _percents(scored["validation"]["metrics"]),
        "validation_by_type": by_kind(context.project, answers) if private else by_topic(answers),
        "failed_validation_answers": [{k: row[k] for k in ("question", "answer", "why")} for row in failed],
        "earlier_versions_of_this_run": history,
    }
    context.save_inputs(
        {"model": context.config["pilot_model"], "proposals_used": used, "chosen_on": KEPT_ASIDE}
    )
    pilot = PILOTS[context.writer]
    model = context.config["pilot_model"]
    reply = _claude(
        context,
        model,
        "proposal",
        CLAUDE_READ_USD,
        lambda limit: pilot.propose(
            evidence,
            model=model,
            config_dir=context.claude_dir(),
            max_usd=limit,
            should_stop=context.should_stop,
        ),
    )
    current = context.outputs("price")["settings"]
    settings = TrainSettings(**{**current, **reply.proposal.settings.model_dump()})
    plan = make_plan(context, settings)
    return {
        **reply.proposal.model_dump(),
        **({"new_examples": 0, "focus": ""} if fixed else {}),
        "settings": plan["settings"],
        "model": reply.model,
        "previous": current,
        "expected_usd": plan["expected_usd"],
        "worst_usd": plan["worst_usd"],
        "at": now(),
    }


@dataclass(frozen=True, kw_only=True)
class Step:
    name: str
    title: str
    place: str
    waits_for_you: bool
    run: Callable[[Context], dict]


STEPS = (
    Step(name="write", title="Write examples", place="claude", waits_for_you=False, run=write),
    Step(name="check", title="Check them", place="mac", waits_for_you=False, run=check),
    Step(name="approve", title="Approve examples", place="you", waits_for_you=True, run=approve),
    Step(name="price", title="Approve the price", place="you", waits_for_you=True, run=price),
    Step(name="train", title="Train", place="gpu", waits_for_you=False, run=train),
    Step(name="export", title="Make the model file", place="mac", waits_for_you=False, run=export),
    Step(name="score", title="Score", place="mac", waits_for_you=False, run=score),
    Step(name="compare", title="Compare", place="mac", waits_for_you=False, run=compare),
    Step(name="propose", title="Propose the next version", place="claude", waits_for_you=False, run=propose),
)
STEP_NAMES = tuple(step.name for step in STEPS)
GPU_STEPS = ("train", "export", "score")
