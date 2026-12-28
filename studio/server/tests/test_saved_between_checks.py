from __future__ import annotations

from itertools import pairwise

import pytest
from conftest import wait_until
from studio.errors import Refused
from studio.pipeline.figures import metrics
from studio.pipeline.jobs import checked_before, last_checkpoint
from studio_gpu.train import MAC_SAVES_EVERY_SECONDS
from test_stop_and_resume import events, in_background
from test_stopping_early import checks_of, only_what_was_told

from studio import engine

FEW_CHECKS = {"examples": 1000, "patience": 0, "checks": 4, "epochs": 10}


def stopped_between_checks(studio, monkeypatch) -> tuple[str, int]:
    """A training on this Mac, stopped after a save that no check had asked for."""
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "100")
    pipeline_id = studio.to_training(gpu="mac", **FEW_CHECKS)
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: events(studio, pipeline_id, "checkpoint"))
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    thread.join(timeout=10)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    saved = max(event["step"] for event in events(studio, pipeline_id, "checkpoint"))
    only_what_was_told(studio, pipeline_id, saved)
    return pipeline_id, saved


def test_a_training_on_this_mac_is_also_saved_between_its_checks(studio):
    for gpu in ("mac", "L4"):
        pipeline_id = studio.to_training(gpu=gpu, **FEW_CHECKS)
        assert studio.advance(pipeline_id) == "done"
        checked = {step for step, _ in checks_of(studio, pipeline_id)}
        saves = events(studio, pipeline_id, "checkpoint")
        between = {save["step"] for save in saves} - checked
        assert bool(between) is (gpu == "mac"), "a rented machine is only saved at its checks"
        if between:
            steps = events(studio, pipeline_id, "metric")
            told = [steps[0]["elapsed"], *(save["elapsed"] for save in saves), steps[-1]["elapsed"]]
            longest = max(after - before for before, after in pairwise(told))
            step = studio.step(pipeline_id, "train")["outputs"]["seconds_per_step"]
            assert longest <= MAC_SAVES_EVERY_SECONDS + 2 * step + 1, "the most that a stop can lose"


def test_a_training_goes_on_from_a_step_saved_between_two_checks(studio, monkeypatch):
    pipeline_id, saved = stopped_between_checks(studio, monkeypatch)
    assert checks_of(studio, pipeline_id) == [], "no check had come yet"
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert (outputs["resumed_from"], outputs["steps"]) == (saved, outputs["planned_steps"])
    steps = [point["step"] for point in metrics(studio.connection, pipeline_id, 1)]
    assert steps == list(range(1, outputs["planned_steps"] + 1)), "one curve, with no gap and no double"


def test_a_step_that_no_check_has_read_is_no_version_yet(studio, monkeypatch):
    pipeline_id, saved = stopped_between_checks(studio, monkeypatch)
    assert last_checkpoint(studio.connection, pipeline_id, 1)["step"] == saved
    assert not checked_before(studio.connection, pipeline_id, 1, saved)
    with pytest.raises(Refused, match="No step was checked"):
        engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)
