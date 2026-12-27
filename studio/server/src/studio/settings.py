"""The few training settings a person or the pilot can change, with their bounds."""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from studio.catalogue import USUAL_MACHINE
from studio.limits import TRAIN_MAX_SECONDS

MAX_SEED = 9999
HERE_MOST_MINUTES = TRAIN_MAX_SECONDS // 60
TOO_LONG_HERE = (
    f"This Mac trains for {HERE_MOST_MINUTES} minutes at most. Choose a shorter time limit, or Modal."
)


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
    More than `HERE_MOST_MINUTES` is for Modal only.
    `region`, `cores` and `memory_gb` describe the machine rented at Modal. With `auto_card` the studio takes
    the card, and `gpu` names the one it took. This Mac ignores them all.
    """

    method: Literal["lora", "loraplus", "dora", "qlora", "full"]
    noise: Literal[0, 5, 10, 15]
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    keep: Literal["lowest_validation_loss", "last_step"]
    patience: Literal[0, 1, 2, 3, 4, 5]
    checks: Literal[4, 8, 16, 32]
    most_minutes: Literal[0, 10, 20, 30, 60, 90, 120, 180]
    auto_card: bool
    region: Literal["any", "us", "eu"]
    cores: Literal[2, 4, 8, 16]
    memory_gb: Literal[16, 32, 64]


class Version(BaseModel):
    """One of the versions that train side by side. Every other setting is the same for all of them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["lora", "loraplus", "dora", "qlora", "full"]
    learning_rate: Annotated[float, Field(ge=1e-5, le=1e-3)]


BEFORE_METHODS = {"method": "lora", "noise": 0, "seed": 42}
BEFORE_THE_AUTOMATIC_CARD = {"auto_card": False}
BEFORE_STOPPING_EARLY = {"patience": 0, "checks": 8, "most_minutes": 0}
MACHINE_ONLY = ("gpu", "auto_card", "region", "cores", "memory_gb")


def _from_an_older_page(found: object) -> object:
    return {**BEFORE_THE_AUTOMATIC_CARD, **found} if isinstance(found, dict) else found


SentSettings = Annotated[TrainSettings, BeforeValidator(_from_an_older_page)]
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
    auto_card=True,
    **BEFORE_METHODS,
    **USUAL_MACHINE,
)


def too_long_here(settings: TrainSettings) -> str:
    """Why this Mac refuses the time limit, or nothing."""
    return TOO_LONG_HERE if settings.gpu == "mac" and settings.most_minutes > HERE_MOST_MINUTES else ""


def minutes_on(gpu: str, most_minutes: int) -> int:
    """The time limit once a run moves to this machine."""
    return min(most_minutes, HERE_MOST_MINUTES) if gpu == "mac" else most_minutes


def _completed(found: dict) -> dict:
    return (
        {**USUAL_MACHINE, **BEFORE_STOPPING_EARLY, **BEFORE_THE_AUTOMATIC_CARD, **found}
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
