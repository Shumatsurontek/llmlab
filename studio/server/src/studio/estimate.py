"""Time and price before a job. `expected` is a guess that real runs correct; `worst` cannot be passed."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from statistics import median

from studio_gpu.train import ENDING_SECONDS

from studio import catalogue
from studio import memory as mac_memory
from studio.checks import everything_asked
from studio.limits import (
    BENCHMARK_MAX_SECONDS,
    DOWNLOAD_ATTEMPTS,
    EXPORT_MAX_SECONDS,
    SCORE_MAX_SECONDS,
    SHORT_TOKENS,
    TRAIN_LONGEST_SECONDS,
    TRAIN_MAX_SECONDS,
    TRAIN_MIN_SECONDS,
    most_paid_seconds,
)
from studio.projects import Project
from studio.settings import STARTING_SETTINGS, TrainSettings, minutes_on

CHARS_PER_TOKEN = 2.5
TEMPLATE_TOKENS = 45
MIN_STEP_SECONDS = 0.05
ANSWER_SECONDS = {
    "original": 0.17,
    "prompt": 0.1,
    "grammar": 0.17,
    "examples": 0.34,
    "thinking": 2.4,
    "trained": 0.04,
}
JUDGE_SECONDS = 0.5
RULE_SECONDS = 0.4
GENERAL_SECONDS = 20
SCORE_OVERHEAD_SECONDS = 45
EXPORT_EXPECTED_SECONDS = 60
SAFETY_FACTOR = 3
MEASURED_RUNS = 5
SAME_SIZE = 1.5
USABLE_MEMORY = 0.92
MINUTE = 60
HERE = STARTING_SETTINGS.model_copy(update={"gpu": "mac"})
LONG_TEXT_MEMORY = 2.2
TYPICAL_QUESTION_CHARS = 45
TYPICAL_ANSWER_CHARS = 6


def example_tokens(rows: list[dict]) -> float:
    if not rows:
        return float(TEMPLATE_TOKENS)
    characters = sum(
        len(everything_asked(row["question"], row.get("history", ()))) + len(row["answer"]) for row in rows
    )
    return characters / len(rows) / CHARS_PER_TOKEN + TEMPLATE_TOKENS


Past = dict[str, list[tuple[dict, dict]]]


def past(connection: sqlite3.Connection) -> Past:
    """Inputs and outputs of the latest jobs, read once for all the prices of a page."""
    return {step: _finished(connection, step) for step in ("train", "export")}


def _finished(connection: sqlite3.Connection, step: str) -> list[tuple[dict, dict]]:
    rows = connection.execute(
        """SELECT inputs, outputs FROM steps WHERE name = ? AND status = 'done'
           AND json_extract(outputs, '$.ended') IS NOT 'asked' ORDER BY ended_at DESC LIMIT 50""",
        (step,),
    ).fetchall()
    return [(json.loads(row["inputs"]), json.loads(row["outputs"])) for row in rows]


def _same_kind(earlier: Past, *, model: str, settings: TrainSettings) -> list[dict]:
    """Trainings of the same model with the same method, machine and batch. Their texts may be longer."""
    return [
        outputs
        for inputs, outputs in earlier["train"]
        if inputs["model"] == model
        and all(
            inputs["settings"][name] == getattr(settings, name) for name in ("method", "gpu", "batch_size")
        )
    ]


def _same_size(found: list[dict], tokens_per_step: float) -> list[dict]:
    """Those whose steps held about as much text."""
    return [
        outputs
        for outputs in found
        if 1 / SAME_SIZE <= tokens_per_step / outputs["tokens_per_step"] <= SAME_SIZE
    ][:MEASURED_RUNS]


def _measured_training(
    earlier: Past, *, model: str, settings: TrainSettings, tokens_per_step: float
) -> tuple[float, float, bool] | None:
    """Seconds per step and around the training, and whether steps of this size were measured. If not, the
    time follows the amount of text."""
    known = _same_kind(earlier, model=model, settings=settings)
    alike = _same_size(known, tokens_per_step)
    found = alike or known[:MEASURED_RUNS]
    if not found:
        return None
    step = median(
        outputs["seconds_per_step"] * (1 if alike else tokens_per_step / outputs["tokens_per_step"])
        for outputs in found
    )
    around = median(outputs["job_seconds"] - outputs["training_seconds"] for outputs in found)
    return step, around, bool(alike)


def memory(
    earlier: Past, *, model: str, settings: TrainSettings, tokens_per_step: float
) -> tuple[float, bool]:
    """The most memory used, in GB, and whether a real run of this kind measured it."""
    known = [
        outputs["peak_memory_gb"]
        for outputs in _same_size(_same_kind(earlier, model=model, settings=settings), tokens_per_step)
        if "peak_memory_gb" in outputs
    ]
    if known:
        return max(known), True
    size = catalogue.model(model).download_gb / catalogue.model(catalogue.MEMORY_MEASURED_ON).download_gb
    place = catalogue.gpu(settings.gpu).place
    longer = LONG_TEXT_MEMORY if tokens_per_step > settings.batch_size * SHORT_TOKENS else 1.0
    return round(catalogue.method(settings.method).memory_gb[place] * size * longer, 1), False


def _measured_export(earlier: Past, *, model: str) -> float | None:
    found = [outputs["job_seconds"] for inputs, outputs in earlier["export"] if inputs["model"] == model]
    return median(found[:MEASURED_RUNS]) if found else None


def _training_time(
    earlier: Past, *, model: str, settings: TrainSettings, tokens_per_step: float
) -> tuple[float, float, bool]:
    """Seconds per step and around the training. An unknown method is guessed from LoRA's time here."""
    measured = _measured_training(earlier, model=model, settings=settings, tokens_per_step=tokens_per_step)
    if measured is not None:
        return measured
    machine, method = catalogue.gpu(settings.gpu), catalogue.method(settings.method)
    usual = STARTING_SETTINGS.method
    lora = _measured_training(
        earlier,
        model=model,
        settings=settings.model_copy(update={"method": usual}),
        tokens_per_step=tokens_per_step,
    )
    speed = machine.seconds_per_1k_tokens * catalogue.model(model).relative_speed
    step, around, _ = lora or (tokens_per_step / 1000 * speed, machine.overhead_seconds, False)
    return max(MIN_STEP_SECONDS, step * method.time[machine.place]), around, False


def ruled_seconds(project: Project) -> float:
    """What the judge takes for one answer: as measured during the person's check, or from its rules."""
    return (project.check or {}).get("seconds") or RULE_SECONDS * len(project.rules)


def score_seconds(answers: dict[str, int], judged: int, each: float) -> float:
    """`answers` counts the questions put to each variant that is not measured yet. `each` is the time the
    judge takes for one answer."""
    asked = sum(ANSWER_SECONDS[name] * count for name, count in answers.items())
    return SCORE_OVERHEAD_SECONDS + GENERAL_SECONDS + asked + judged * each


def plan(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    rows: list[dict],
    scoring_seconds: float,
    checks_seconds: float = 0,
    done: int = 0,
) -> dict:
    """`checks_seconds` is the time of the general checks that a person added to the run.
    `done` counts the steps that an earlier job of this training left in a checkpoint."""
    train_rows = max(1, len(rows))
    tokens_per_step = example_tokens(rows) * settings.batch_size
    total_steps = -(-train_rows // settings.batch_size) * settings.epochs
    step_seconds, around, measured = _training_time(
        earlier, model=model, settings=settings, tokens_per_step=tokens_per_step
    )
    memory_gb, memory_measured = memory(
        earlier, model=model, settings=settings, tokens_per_step=tokens_per_step
    )
    assert 0 <= done < total_steps, f"{done} steps done out of {total_steps}"
    train_seconds = around + (total_steps - done) * step_seconds
    longest = settings.most_minutes * MINUTE or TRAIN_MAX_SECONDS
    assert longest <= TRAIN_LONGEST_SECONDS, f"a training of {longest} s is longer than the studio allows"
    train_limit = round(min(longest, max(TRAIN_MIN_SECONDS, train_seconds * SAFETY_FACTOR)))
    left = train_limit - around - ENDING_SECONDS
    ahead = _ahead(settings, total_steps, total_steps - done, left / step_seconds)
    train_seconds = around + ahead * step_seconds
    export_seconds = _measured_export(earlier, model=model) or EXPORT_EXPECTED_SECONDS
    jobs = [
        _job("train", settings, train_seconds, train_limit, catalogue.download_gb(model, settings.method)),
        _job("export", HERE, export_seconds, EXPORT_MAX_SECONDS, 0.0),
        _job("score", HERE, scoring_seconds, SCORE_MAX_SECONDS, 0.0),
    ]
    if checks_seconds:
        jobs.append(_job("benchmark", HERE, checks_seconds, BENCHMARK_MAX_SECONDS, 0.0))
    return {
        "jobs": jobs,
        "expected_usd": round(sum(job["expected_usd"] for job in jobs), 4),
        "worst_usd": round(sum(job["worst_usd"] for job in jobs), 4),
        "expected_seconds": round(sum(job["expected_seconds"] for job in jobs)),
        "train_seconds": round(train_seconds),
        "total_steps": total_steps,
        "reaches_step": done + ahead,
        "goes_on_from": done,
        "tokens_per_step": round(tokens_per_step),
        "seconds_per_step": round(step_seconds, 4),
        "measured": measured,
        "memory_gb": memory_gb,
        "memory_measured": memory_measured,
        "lacks_memory": _lacks_memory(catalogue.gpu(settings.gpu), memory_gb),
        "fits": ahead > 0
        and train_seconds <= train_limit
        and scoring_seconds <= SCORE_MAX_SECONDS
        and checks_seconds <= BENCHMARK_MAX_SECONDS,
    }


def _ahead(settings: TrainSettings, total_steps: int, wanted: int, affordable: float) -> int:
    """The steps that a training limited in time should do, or 0 when there is no time for a check."""
    if not settings.most_minutes or affordable >= wanted:
        return wanted
    steps = int(max(0.0, affordable))
    return steps if steps >= total_steps // settings.checks else 0


def _lacks_memory(machine: catalogue.Gpu, needed: float) -> str:
    """What this Mac has free changes all the time, so it is only compared with all the memory it has."""
    has = mac_memory.total_gb() if machine.place == "mac" else machine.memory_gb
    if needed <= has * USABLE_MEMORY:
        return ""
    return (
        f"This needs about {needed:.0f} GB of memory and {machine.name.removeprefix('Modal, ')} has "
        f"{has:.0f}. Choose a machine with more, or a method that needs less."
    )


def highest(machine: catalogue.Rented, limit: int, download_gb: float) -> float:
    """What a job can cost at most, at the price of today."""
    files = DOWNLOAD_ATTEMPTS * catalogue.download_usd(machine.gpu, download_gb)
    return round(most_paid_seconds(limit) * catalogue.most_usd_per_second(machine) + files, 4)


def _job(kind: str, machine: catalogue.Rented, seconds: float, limit: int, download_gb: float) -> dict:
    files = catalogue.download_usd(machine.gpu, download_gb)
    return {
        "kind": kind,
        "gpu": machine.gpu,
        "expected_seconds": round(seconds),
        "expected_usd": round(seconds * catalogue.usd_per_second(machine) + files, 4),
        "max_seconds": limit,
        "download_gb": download_gb,
        "worst_usd": highest(machine, limit, download_gb),
    }


def automatic(plans: dict[str, dict]) -> str:
    """The cheapest card that has the memory and the time, among those whose speed real trainings gave. One
    that does every step comes first. When none can, the usual card's own plan says why."""
    able = [
        (plan["reaches_step"] < plan["total_steps"], plan["expected_usd"], card.id)
        for card, plan in ((card, plans[card.id]) for card in catalogue.CARDS)
        if (card.tried or plan["measured"]) and plan["fits"] and not plan["lacks_memory"]
    ]
    return min(able)[2] if able else catalogue.USUAL_CARD


def typical(
    earlier: Past, *, model: str, examples: int, settings: TrainSettings, like: Sequence[dict] = ()
) -> list[dict]:
    """A first idea of one training with each method on each machine, and these other settings. `automatic`
    marks the card that the studio would take.
    `like` holds the examples that the use case has, so that this price and the one to approve agree."""
    usual = {"question": "x" * TYPICAL_QUESTION_CHARS, "answer": "x" * TYPICAL_ANSWER_CHARS}
    rows = [like[index % len(like)] if like else usual for index in range(examples)]
    ideas = []
    for method in catalogue.METHODS:
        asked = {machine.id: _with(settings, machine, method) for machine in catalogue.GPUS}
        plans = {
            gpu: plan(earlier, model=model, settings=chosen, rows=rows, scoring_seconds=0)
            for gpu, chosen in asked.items()
        }
        taken = automatic(plans)
        ideas += [
            {
                "gpu": gpu,
                "method": method.id,
                "automatic": gpu == taken,
                **_first_idea(asked[gpu], guess),
            }
            for gpu, guess in plans.items()
        ]
    return ideas


def _with(asked: TrainSettings, machine: catalogue.Gpu, method: catalogue.Method) -> TrainSettings:
    return asked.model_copy(
        update={
            "gpu": machine.id,
            "batch_size": asked.batch_size if asked.gpu == machine.id else machine.batch_size,
            "most_minutes": minutes_on(machine.id, asked.most_minutes),
            "method": method.id,
            "learning_rate": method.learning_rate,
        }
    )


def _first_idea(settings: TrainSettings, guess: dict) -> dict:
    train = guess["jobs"][0]
    names = ("expected_usd", "worst_usd", "measured", "memory_gb", "memory_measured", "lacks_memory", "fits")
    return {
        "expected_seconds": guess["train_seconds"],
        "most_seconds": train["max_seconds"],
        "usd_per_minute": round(catalogue.usd_per_second(settings) * MINUTE, 4),
        **{name: guess[name] for name in names},
    }
