"""The few training settings a person or the pilot can change, with their bounds."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from studio.catalogue import USUAL_MACHINE

MAX_SEED = 9999


class TunableSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    epochs: Annotated[int, Field(ge=1, le=10)]
    learning_rate: Annotated[float, Field(ge=1e-5, le=1e-3)]
    lora_rank: Literal[4, 8, 16, 32, 64]
    batch_size: Literal[1, 2, 4, 8, 16]
    gpu: Literal["mac", "L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200"]


class TrainSettings(TunableSettings):
    """What only a person changes: the method, the noise, the seed, the step that is kept and when to stop.

    `patience` counts the checks without progress before the training stops. 0 trains to the end.
    `most_minutes` ends the training in time and keeps its best step. 0 leaves the limit to the studio.
    `region`, `cores` and `memory_gb` describe the machine rented at Modal. This Mac ignores them.
    """

    method: Literal["lora", "loraplus", "dora", "qlora", "full"]
    noise: Literal[0, 5, 10, 15]
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    keep: Literal["lowest_validation_loss", "last_step"]
    patience: Literal[0, 1, 2, 3, 4, 5]
    checks: Literal[4, 8, 16, 32]
    most_minutes: Literal[0, 10, 20, 30, 60, 90]
    region: Literal["any", "us", "eu"]
    cores: Literal[2, 4, 8, 16]
    memory_gb: Literal[16, 32, 64]


BEFORE_METHODS = {"method": "lora", "noise": 0, "seed": 42}
BEFORE_STOPPING_EARLY = {"patience": 0, "checks": 8, "most_minutes": 0}
MACHINE_ONLY = ("gpu", "region", "cores", "memory_gb")
STARTING_SETTINGS = TrainSettings(
    epochs=3,
    learning_rate=2e-4,
    lora_rank=16,
    batch_size=8,
    gpu="mac",
    keep="lowest_validation_loss",
    patience=3,
    checks=8,
    most_minutes=0,
    **BEFORE_METHODS,
    **USUAL_MACHINE,
)


def _completed(found: dict) -> dict:
    return (
        {**USUAL_MACHINE, **BEFORE_STOPPING_EARLY, **found}
        if "lora_rank" in found and "keep" in found
        else found
    )


def saved(text: str) -> dict:
    """Reads what a run saved. Runs made before a training could stop early all went to their last step."""
    return json.loads(text, object_hook=_completed)


def recipe(settings: dict) -> dict:
    """What makes two trainings alike, apart from the luck of the seed and the machine."""
    return {
        name: value for name, value in settings.items() if name not in ("seed", "most_minutes", *MACHINE_ONLY)
    }


def ending(trained: dict, settings: dict) -> str:
    """Why a training ended, in words. Those made before a training could stop early did every step."""
    planned = trained.get("planned_steps", trained["steps"])
    return {
        "all": f"It did its {planned} steps",
        "patience": f"It stopped early, at step {trained['steps']} of {planned}: no progress in the last "
        f"{settings['patience']} checks during training",
        "asked": f"You ended it. It was saved at step {trained['steps']} of {planned}",
        "time": f"It reached its time limit, at step {trained['steps']} of {planned}",
    }[trained.get("ended", "all")]
