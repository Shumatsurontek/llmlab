"""What a job on a machine needs: its place on the disk, its model, its files."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from pathlib import Path

from studio import catalogue
from studio.config import Paths
from studio.pipeline.context import Context
from studio.trainer import Job
from studio.trainer.modal_gpu import own_app

CONVERSION_GB = 8
WHOLE_MODEL_GB = 4
MODEL_FILE_GB = 2


def _train_job(context: Context, loop: int | None = None) -> str:
    """The training that made the model of a loop. It names the model wherever it is measured."""
    row = context.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'train'",
        (context.id, loop or context.loop),
    ).fetchone()
    assert row is not None and row["job"] is not None, "this loop has not trained a model"
    return json.loads(row["job"])["job"]["id"]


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


def checked_before(connection: sqlite3.Connection, pipeline_id: str, loop: int, step: int) -> bool:
    """Whether unseen examples were checked by this step. This Mac also saves steps between two checks."""
    found = connection.execute(
        """SELECT 1 FROM events WHERE pipeline_id = ? AND loop = ? AND step = 'train' AND type = 'metric'
           AND json_extract(payload, '$.validation_loss') IS NOT NULL
           AND json_extract(payload, '$.step') <= ? LIMIT 1""",
        (pipeline_id, loop, step),
    ).fetchone()
    return found is not None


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
