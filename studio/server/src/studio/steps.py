"""The one definition of the pipeline. The page and the command both read `STEPS`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from studio.pipeline.context import Context
from studio.pipeline.pricing import price
from studio.pipeline.proposing import propose
from studio.pipeline.scoring import compare, score
from studio.pipeline.training import export, train
from studio.pipeline.writing import approve, check, write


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
