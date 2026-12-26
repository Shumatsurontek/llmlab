from __future__ import annotations

import json

import pytest
from studio.db import dumps, initialise

from studio import engine
from studio.projects import load_project


def trained_with(studio, keep: str) -> tuple[dict, list[dict], str]:
    """The result of a training, its validations, and all that the training machine was given."""
    pipeline_id = studio.create()
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    plan = studio.step(pipeline_id, "price")["outputs"]
    decision = {
        "settings": {**plan["settings"], "keep": keep},
        "approved_usd": plan["worst_usd"],
        "at": "test",
    }
    engine.decide(studio.connection, studio.paths, studio.trainer, pipeline_id, "price", decision)
    studio.advance(pipeline_id)
    outputs = studio.step(pipeline_id, "train", loop=1)["outputs"]
    rows = studio.connection.execute(
        "SELECT payload FROM events WHERE pipeline_id = ? AND type = 'metric' ORDER BY seq", (pipeline_id,)
    )
    metrics = [json.loads(row["payload"]) for row in rows]
    given = (studio.paths.home / "fake-gpu" / outputs["job"] / "job.json").read_text()
    return outputs, [metric for metric in metrics if "validation_loss" in metric], given


@pytest.fixture(params=["lowest_validation_loss", "last_step"])
def kept(request, studio):
    return request.param, *trained_with(studio, request.param)


def test_the_version_kept_is_the_one_asked_for_and_its_loss_is_the_one_shown(kept):
    keep, outputs, validations, _ = kept
    lowest = min(validations, key=lambda metric: metric["validation_loss"])
    assert lowest["step"] < outputs["steps"], "the simulation memorises at the end, so the two choices differ"
    wanted = lowest if keep == "lowest_validation_loss" else validations[-1]
    assert outputs["kept_step"] == wanted["step"]
    assert outputs["validation_loss"] == wanted["validation_loss"]
    assert outputs["last_validation_loss"] == validations[-1]["validation_loss"]


def test_the_machine_that_chooses_the_version_never_receives_a_test_question(kept, studio):
    given = json.dumps(json.loads(kept[3]), ensure_ascii=False)
    for test in load_project(studio.paths.projects, "emoji").tests:
        for row in test.rows:
            assert json.dumps(row["prompt"], ensure_ascii=False) not in given


def test_a_run_from_before_the_choice_says_that_it_kept_its_last_step(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    old = studio.step(pipeline_id, "train", loop=1)["outputs"]
    for key in ("kept_step", "last_validation_loss"):
        old.pop(key)
    price = studio.step(pipeline_id, "price", loop=1)["outputs"]
    price["settings"].pop("keep")
    for name, outputs in (("train", old), ("price", price)):
        studio.connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = ?",
            (dumps(outputs), pipeline_id, name),
        )
    for _ in range(2):
        initialise(studio.paths.database)
        assert studio.step(pipeline_id, "train", loop=1)["outputs"]["kept_step"] == old["steps"]
        assert studio.step(pipeline_id, "price", loop=1)["outputs"]["settings"]["keep"] == "last_step"
