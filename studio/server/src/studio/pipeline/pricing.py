"""The price of a training, before anyone approves it."""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from studio_gpu.checkpoints import FREE_TO_CHANGE

from studio import best_prompt, catalogue, estimate, examples, ledger, llama, measure, mistakes
from studio.benchmarks import results
from studio.config import training_off
from studio.errors import StepFailed, StudioError, Waiting
from studio.limits import gpu_budget_usd
from studio.measure import TRAINED
from studio.pipeline.context import Context, requested
from studio.pipeline.jobs import last_checkpoint, no_room
from studio.pipeline.mistakes import games_seconds
from studio.pipeline.scoring import _missing, _reference_tasks, _tests
from studio.settings import TrainSettings, Version, minutes_on, saved, too_long_here

ASKED_TOGETHER = "side_by_side"
NOT_TOGETHER_HERE = "This Mac trains one version at a time. Choose Modal to train several together."
STAYS_HERE = (
    "These examples come from your own files, and masking can miss a name. They are only used on this Mac."
)


def _scoring(context: Context) -> estimate.Span:
    sizes = {test.id: len(test.rows) for test in _tests(context)}
    asked: Counter[str] = Counter({TRAINED: sum(sizes.values()) + context.outputs("approve")["validation"]})
    for test, name in _missing(context):
        if name in measure.SCORED_IN_A_RUN:
            asked[name] += sizes[test]
    references = sum(len(task["rows"]) for task in _reference_tasks(context))
    judged = asked.total() + (0 if context.project.ruled else references)
    project, model = context.project, context.config["model"]
    paces = best_prompt.paces(context.connection, project, model)
    return estimate.score_span(project, model, asked, judged=judged, paces=paces)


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
    scoring = _scoring(context)
    model = context.config["model"]
    checks = results.run_seconds(context.connection, context.paths, model, context.config["benchmarks"])
    earlier = estimate.past(context.connection)
    games = games_seconds(context) if mistakes.ASKED in context.config else 0

    def guess(chosen: TrainSettings) -> dict:
        return estimate.plan(
            earlier,
            model=model,
            settings=chosen,
            rows=rows,
            system=context.project.training_prompt,
            scoring=scoring,
            checks_seconds=checks,
            games_seconds=games,
            done=_goes_on_from(context, chosen),
            most_tokens=context.most_tokens,
        )

    return guess


def _passes_that_fit(chosen: TrainSettings, guess: Callable[[TrainSettings], dict]) -> int:
    """The most passes, fewer than asked, that end before the time limit. 0 when even one is too long."""
    return next(
        (
            fewer
            for fewer in range(chosen.epochs - 1, 0, -1)
            if guess(chosen.model_copy(update={"epochs": fewer}))["fits"]
        ),
        0,
    )


def _passes(number: int) -> str:
    return "1 pass" if number == 1 else f"{number} passes"


def _minutes_over(job: dict) -> str:
    """Rounded like on the page, and never shown as equal to the limit it passes."""
    most = job["max_seconds"] // 60
    return f"{max(most + 1, round(job['expected_seconds'] / 60))} minutes"


def _too_slow(plan: dict, chosen: TrainSettings, passes: int) -> str:
    """Why these jobs can't end in time, with the figures, and what to change."""
    train = plan["jobs"][0]
    slow = next((job for job in plan["jobs"] if job["expected_seconds"] > job["max_seconds"]), None)
    if slow is not None and slow["kind"] != "train":
        what, change = (
            ("The benchmarks", " Choose fewer.")
            if slow["kind"] == "benchmark"
            else ("The games of the comparison", "")
            if slow["kind"] == "games"
            else ("Scoring this version", "")
        )
        return (
            f"{what} would take about {_minutes_over(slow)}, with "
            f"{slow['max_seconds'] // 60} at most.{change}"
        )
    most = train["max_seconds"] // 60
    why = (
        f"{_passes(chosen.epochs)} would take about {_minutes_over(train)}, and "
        f"a training has {most} at most here."
        if slow
        else f"The first check would come after the limit of {most} minutes."
    )
    return f"{why} Use {_passes(passes) if passes else 'fewer examples'}."


def make_plan(context: Context, settings: TrainSettings, *, approved: bool = False) -> dict:
    """With the automatic card, the plan names the one it takes. Once approved, a plan never changes it."""
    guess, budget = guesser(context), _budget(context)

    def on(chosen: TrainSettings) -> dict:
        plan = guess(chosen)
        refusal = _not_ready(context, chosen)
        if not refusal and context.project.stays_here and catalogue.gpu(chosen.gpu).place != "mac":
            refusal = STAYS_HERE
        refusal = refusal or mistakes.refuse_other_settings(context.config, chosen)
        refusal = refusal or too_long_here(chosen) or plan["lacks_memory"]
        passes = 0
        if not refusal and not plan["fits"]:
            passes = _passes_that_fit(chosen, guess)
            refusal = _too_slow(plan, chosen, passes)
        if not refusal and plan["worst_usd"] > budget.left:
            refusal = (
                f"This version could cost ${plan['worst_usd']:.2f} and only ${budget.left:.2f} is left of "
                f"your ${budget.said} limit. Train on this Mac instead, which is free."
            )
        return {
            **plan,
            "settings": chosen.model_dump(),
            "refusal": refusal,
            "allowed": not refusal,
            "passes_that_fit": passes,
        }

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
            "batch_size": settings.batch_size if mistakes.ASKED in context.config else machine.batch_size,
            "most_minutes": minutes_on(machine.id, settings.most_minutes),
        }
        changes = {} if same else picked
        there = on(settings.model_copy(update=changes))
        shown = (
            "settings",
            "train_seconds",
            "expected_seconds",
            "slowest_seconds",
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
        if refusal or (plan["fits"] and not plan["lacks_memory"]):
            continue
        lack = plan["lacks_memory"] or _too_slow(plan, chosen, _passes_that_fit(chosen, guess))
        if lack:
            refusal = f"{catalogue.method(chosen.method).name} can't train here: {measure.lower(lack)}"
    if not refusal and worst > budget.left:
        refusal = (
            f"Together these could cost ${worst:.2f} and only ${budget.left:.2f} is left of your "
            f"${budget.said} limit. Take one out, or choose a shorter time limit."
        )
    longest = max(plan["train_seconds"] for _, plan in plans)
    after, slowest = (
        sum(plan[name] - plan["train_seconds"] for _, plan in plans)
        for name in ("expected_seconds", "slowest_seconds")
    )
    return {
        "settings": settings.model_dump(),
        "first_version": next_number(context.connection, context.project.id),
        "versions": [{**plan, "settings": one.model_dump()} for one, plan in plans],
        "train_seconds": longest,
        "after_seconds": after,
        "slowest_after_seconds": slowest,
        "expected_seconds": longest + after,
        "expected_usd": round(sum(plan["expected_usd"] for _, plan in plans), 4),
        "worst_usd": worst,
        "refusal": refusal,
        "allowed": not refusal,
        "budget_usd": budget.limit,
        "spent_usd": round(budget.spent, 4),
    }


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
