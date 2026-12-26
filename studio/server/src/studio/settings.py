"""The few training settings a person or the pilot can change, with their bounds."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_SEED = 9999


class TunableSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    epochs: Annotated[int, Field(ge=1, le=10)]
    learning_rate: Annotated[float, Field(ge=1e-5, le=1e-3)]
    lora_rank: Literal[4, 8, 16, 32, 64]
    batch_size: Literal[1, 2, 4, 8, 16]
    gpu: Literal["mac", "L4"]


class TrainSettings(TunableSettings):
    """What only a person changes: the method, the noise, the seed and the step that is kept."""

    method: Literal["lora", "loraplus", "dora", "qlora", "full"]
    noise: Literal[0, 5, 10, 15]
    seed: Annotated[int, Field(ge=0, le=MAX_SEED)]
    keep: Literal["lowest_validation_loss", "last_step"]


BEFORE_METHODS = {"method": "lora", "noise": 0, "seed": 42}
STARTING_SETTINGS = TrainSettings(
    epochs=3,
    learning_rate=2e-4,
    lora_rank=16,
    batch_size=8,
    gpu="mac",
    keep="lowest_validation_loss",
    **BEFORE_METHODS,
)
