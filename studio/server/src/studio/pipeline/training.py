"""The training, and the file of its model."""

from __future__ import annotations

import json
import shutil

from studio_gpu import checkpoints, methods

from studio import catalogue, examples, gpu_job, mistakes, model_file
from studio.asked import before, halfway
from studio.errors import StepFailed
from studio.pipeline.context import Context
from studio.pipeline.jobs import _adapter, _base_gguf, _job, _model_spec, _train_job, last_checkpoint
from studio.trainer import Job

PROBES = 4
MAKE_A_VERSION = "make_a_version"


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

    asked = context.config.get(mistakes.ASKED)
    start = {} if asked is None else {"start": mistakes.start_of(context.paths, asked)}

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
                    for row in map(halfway, validation[:PROBES])
                ],
                "form": context.project.form.name,
                "most_tokens": context.most_tokens,
                "resume": gpu_job.earlier(context, gpu=settings["gpu"]),
                "most_seconds": next(job["max_seconds"] for job in agreed["jobs"] if job["kind"] == "train"),
                "total_steps": agreed["total_steps"],
                "seconds_per_step": agreed["seconds_per_step"],
                "tokens_per_step": agreed["tokens_per_step"],
                "readings_per_step": agreed.get("readings_per_step", 1),
                **start,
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
