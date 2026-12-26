"""Time and price before a job. `expected` is a guess that real runs correct; `worst` cannot be passed."""

from __future__ import annotations

import json
import sqlite3
from statistics import median

from studio import catalogue
from studio.limits import (
    DOWNLOAD_ATTEMPTS,
    EXPORT_MAX_SECONDS,
    SCALEDOWN_SECONDS,
    SCORE_MAX_SECONDS,
    STARTUP_MAX_SECONDS,
    TRAIN_MAX_SECONDS,
    TRAIN_MIN_SECONDS,
)
from studio.settings import STARTING_SETTINGS, TrainSettings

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
GENERAL_SECONDS = 20
SCORE_OVERHEAD_SECONDS = 45
EXPORT_EXPECTED_SECONDS = 60
SAFETY_FACTOR = 3
MEASURED_RUNS = 5
TYPICAL_QUESTION_CHARS = 45
TYPICAL_ANSWER_CHARS = 6


def example_tokens(rows: list[dict]) -> float:
    if not rows:
        return float(TEMPLATE_TOKENS)
    characters = sum(len(row["question"]) + len(row["answer"]) for row in rows)
    return characters / len(rows) / CHARS_PER_TOKEN + TEMPLATE_TOKENS


Past = dict[str, list[tuple[dict, dict]]]


def past(connection: sqlite3.Connection) -> Past:
    """Inputs and outputs of the latest jobs, read once for all the prices of a page."""
    return {step: _finished(connection, step) for step in ("train", "export")}


def _finished(connection: sqlite3.Connection, step: str) -> list[tuple[dict, dict]]:
    rows = connection.execute(
        """SELECT inputs, outputs FROM steps WHERE name = ? AND status = 'done'
           ORDER BY ended_at DESC LIMIT 50""",
        (step,),
    ).fetchall()
    return [(json.loads(row["inputs"]), json.loads(row["outputs"])) for row in rows]


def _same_kind(earlier: Past, *, model: str, settings: TrainSettings) -> list[dict]:
    """Trainings of the same model with the same method, machine and batch."""
    return [
        outputs
        for inputs, outputs in earlier["train"]
        if inputs["model"] == model
        and all(
            inputs["settings"][name] == getattr(settings, name) for name in ("method", "gpu", "batch_size")
        )
    ][:MEASURED_RUNS]


def _measured_training(earlier: Past, *, model: str, settings: TrainSettings) -> tuple[float, float] | None:
    """Seconds per step, then seconds around the training, from earlier runs on the same machine."""
    found = [
        (outputs["seconds_per_step"], outputs["job_seconds"] - outputs["training_seconds"])
        for outputs in _same_kind(earlier, model=model, settings=settings)
    ]
    if not found:
        return None
    return median(step for step, _ in found), median(around for _, around in found)


def memory(earlier: Past, *, model: str, settings: TrainSettings) -> tuple[float, bool]:
    """The most memory used, in GB, and whether a real run of this kind measured it."""
    known = [
        outputs["peak_memory_gb"]
        for outputs in _same_kind(earlier, model=model, settings=settings)
        if "peak_memory_gb" in outputs
    ]
    if known:
        return max(known), True
    size = catalogue.model(model).download_gb / catalogue.model(catalogue.MEMORY_MEASURED_ON).download_gb
    place = catalogue.gpu(settings.gpu).place
    return round(catalogue.method(settings.method).memory_gb[place] * size, 1), False


def _measured_export(earlier: Past, *, model: str) -> float | None:
    found = [outputs["job_seconds"] for inputs, outputs in earlier["export"] if inputs["model"] == model]
    return median(found[:MEASURED_RUNS]) if found else None


def _training_time(
    earlier: Past, *, model: str, settings: TrainSettings, tokens_per_step: float
) -> tuple[float, float, bool]:
    """Seconds per step and around the training. An unknown method is guessed from LoRA's time here."""
    measured = _measured_training(earlier, model=model, settings=settings)
    if measured is not None:
        return *measured, True
    machine, method = catalogue.gpu(settings.gpu), catalogue.method(settings.method)
    usual = STARTING_SETTINGS.method
    lora = _measured_training(earlier, model=model, settings=settings.model_copy(update={"method": usual}))
    speed = machine.seconds_per_1k_tokens * catalogue.model(model).relative_speed
    step, around = lora or (tokens_per_step / 1000 * speed, machine.overhead_seconds)
    return max(MIN_STEP_SECONDS, step * method.time[machine.place]), around, False


def score_seconds(answers: dict[str, int], judged: int) -> float:
    """`answers` counts the questions put to each variant that is not measured yet."""
    asked = sum(ANSWER_SECONDS[name] * count for name, count in answers.items())
    return SCORE_OVERHEAD_SECONDS + GENERAL_SECONDS + asked + judged * JUDGE_SECONDS


def plan(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    rows: list[dict],
    scoring_seconds: float,
) -> dict:
    train_rows = max(1, len(rows))
    tokens_per_step = example_tokens(rows) * settings.batch_size
    total_steps = -(-train_rows // settings.batch_size) * settings.epochs
    step_seconds, around, measured = _training_time(
        earlier, model=model, settings=settings, tokens_per_step=tokens_per_step
    )
    memory_gb, memory_measured = memory(earlier, model=model, settings=settings)
    train_seconds = around + total_steps * step_seconds
    train_limit = round(min(TRAIN_MAX_SECONDS, max(TRAIN_MIN_SECONDS, train_seconds * SAFETY_FACTOR)))
    export_seconds = _measured_export(earlier, model=model) or EXPORT_EXPECTED_SECONDS
    jobs = [
        _job(
            "train", settings.gpu, train_seconds, train_limit, catalogue.download_gb(model, settings.method)
        ),
        _job("export", "mac", export_seconds, EXPORT_MAX_SECONDS, 0.0),
        _job("score", "mac", scoring_seconds, SCORE_MAX_SECONDS, 0.0),
    ]
    return {
        "jobs": jobs,
        "expected_usd": round(sum(job["expected_usd"] for job in jobs), 4),
        "worst_usd": round(sum(job["worst_usd"] for job in jobs), 4),
        "expected_seconds": round(sum(job["expected_seconds"] for job in jobs)),
        "train_seconds": round(train_seconds),
        "total_steps": total_steps,
        "tokens_per_step": round(tokens_per_step),
        "seconds_per_step": round(step_seconds, 4),
        "measured": measured,
        "memory_gb": memory_gb,
        "memory_measured": memory_measured,
        "fits": train_seconds <= train_limit and scoring_seconds <= SCORE_MAX_SECONDS,
    }


def _job(kind: str, gpu: str, seconds: float, limit: int, download_gb: float) -> dict:
    rate, files = catalogue.usd_per_second(gpu), catalogue.download_usd(gpu, download_gb)
    return {
        "kind": kind,
        "gpu": gpu,
        "expected_seconds": round(seconds),
        "expected_usd": round(seconds * rate + files, 4),
        "max_seconds": limit,
        "download_gb": download_gb,
        "worst_usd": round(
            (STARTUP_MAX_SECONDS + limit + SCALEDOWN_SECONDS) * rate + DOWNLOAD_ATTEMPTS * files, 4
        ),
    }


def typical(earlier: Past, *, model: str, examples: int) -> list[dict]:
    """A first idea of one training with each method on each machine, before any example exists."""
    rows = [{"question": "x" * TYPICAL_QUESTION_CHARS, "answer": "x" * TYPICAL_ANSWER_CHARS}] * examples
    return [
        {
            "gpu": machine.id,
            "method": method.id,
            **_first_idea(earlier, model, rows, machine, method),
        }
        for machine in catalogue.GPUS
        for method in catalogue.METHODS
    ]


def _first_idea(
    earlier: Past, model: str, rows: list[dict], machine: catalogue.Gpu, method: catalogue.Method
) -> dict:
    settings = STARTING_SETTINGS.model_copy(
        update={
            "gpu": machine.id,
            "batch_size": machine.batch_size,
            "method": method.id,
            "learning_rate": method.learning_rate,
        }
    )
    guess = plan(earlier, model=model, settings=settings, rows=rows, scoring_seconds=0)
    names = ("expected_usd", "worst_usd", "measured", "memory_gb", "memory_measured")
    return {"expected_seconds": guess["train_seconds"], **{name: guess[name] for name in names}}
