"""The one definition of the pipeline. The page and the command both read `STEPS`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from studio.mistakes import ASKED
from studio.pipeline import mistakes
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


def _unless_asked(usual: Callable[[Context], dict], instead: Callable[[Context], dict]):
    """A run that learns from mistakes has its own way to make its examples and to compare its version."""
    return lambda context: (instead if ASKED in context.config else usual)(context)


STEPS = (
    Step(
        name="write",
        title="Write examples",
        place="claude",
        waits_for_you=False,
        run=_unless_asked(write, mistakes.play),
    ),
    Step(
        name="check",
        title="Check them",
        place="mac",
        waits_for_you=False,
        run=_unless_asked(check, mistakes.correct),
    ),
    Step(
        name="approve",
        title="Approve examples",
        place="you",
        waits_for_you=True,
        run=_unless_asked(approve, mistakes.gather),
    ),
    Step(name="price", title="Approve the price", place="you", waits_for_you=True, run=price),
    Step(name="train", title="Train", place="gpu", waits_for_you=False, run=train),
    Step(name="export", title="Make the model file", place="mac", waits_for_you=False, run=export),
    Step(name="score", title="Score", place="mac", waits_for_you=False, run=score),
    Step(
        name="compare",
        title="Compare",
        place="mac",
        waits_for_you=False,
        run=_unless_asked(compare, mistakes.compare),
    ),
    Step(
        name="propose",
        title="Propose the next version",
        place="claude",
        waits_for_you=False,
        run=_unless_asked(propose, mistakes.end),
    ),
)
STEP_NAMES = tuple(step.name for step in STEPS)
GPU_STEPS = ("train", "export", "score")
