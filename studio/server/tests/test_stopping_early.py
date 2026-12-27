from __future__ import annotations

import json
import shutil

import pytest
from conftest import PROJECTS, wait_until
from pydantic import ValidationError
from studio.db import add_event
from studio.errors import Refused
from studio.patience import replay
from studio.pipeline.figures import metrics
from studio.pipeline.jobs import last_checkpoint
from studio.settings import STARTING_SETTINGS, TrainSettings, saved
from studio.trainer import ConnectionLost
from studio_gpu import checkpoints, methods
from test_stop_and_resume import events, in_background

from studio import catalogue, engine, estimate
from studio.projects import load_project

ROWS = [{"question": "Hello there", "answer": "👋"}] * 400
EMOJI_RULE = load_project(PROJECTS, "emoji").training_prompt
LONG = {"question": "x" * 2000, "answer": "y" * 400}


def priced(connection, rows=ROWS, done=0, model=catalogue.DEFAULT_MODEL, **settings) -> dict:
    return estimate.plan(
        estimate.past(connection),
        model=model,
        settings=STARTING_SETTINGS.model_copy(update=settings),
        rows=rows,
        system=EMOJI_RULE,
        scoring=estimate.Span.exactly(300),
        done=done,
    )


def checks_of(studio, pipeline_id: str) -> list[tuple[int, float]]:
    points = metrics(studio.connection, pipeline_id, 1)
    return [(point["step"], point["validation_loss"]) for point in points if "validation_loss" in point]


def test_a_training_without_progress_stops_and_keeps_its_best_step(studio):
    pipeline_id = studio.to_training(examples=300, epochs=6, patience=1, checks=32)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    checks = checks_of(studio, pipeline_id)
    assert outputs["ended"] == "patience"
    assert outputs["steps"] == checks[-1][0] < outputs["planned_steps"]
    assert checks[-1][1] >= min(loss for _, loss in checks[:-1]), "the last check was no better"
    assert outputs["kept_step"] == min(checks, key=lambda check: check[1])[0]


def test_without_patience_every_step_is_done(studio):
    pipeline_id = studio.to_training(examples=300, epochs=6, patience=0, checks=32)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert (outputs["ended"], outputs["steps"]) == ("all", outputs["planned_steps"])


def test_a_training_near_its_time_limit_ends_by_itself_and_its_version_is_kept(studio):
    pipeline_id = studio.to_training(examples=1000, epochs=10, patience=0, most_minutes=10, method="dora")
    plan = studio.step(pipeline_id, "price")["outputs"]
    assert plan["reaches_step"] < plan["total_steps"], "the page says before that it will not do every step"
    assert studio.advance(pipeline_id) == "done", "a limit that a person chose is not a failure"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert outputs["ended"] == "time"
    assert outputs["job_seconds"] < 600
    assert 0 < outputs["kept_step"] <= outputs["steps"] < outputs["planned_steps"]


def only_what_was_told(studio, pipeline_id: str, told: int) -> None:
    """A machine can save one more step just before it is ended, too late for the studio to hear of it."""
    for folder in (studio.paths.home / "fake-gpu").glob(f"{pipeline_id}*/{checkpoints.FOLDER}/checkpoint-*"):
        if int(folder.name.removeprefix(checkpoints.PREFIX)) > told:
            shutil.rmtree(folder)


def stopped_after_a_checkpoint(studio, monkeypatch, **settings) -> tuple[str, int]:
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training(examples=300, patience=0, checks=16, **settings)
    thread = in_background(studio, pipeline_id)
    kind = "metric" if settings.get("method") == "full" else "checkpoint"
    wait_until(lambda: len(events(studio, pipeline_id, kind)) >= 2)
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    thread.join(timeout=10)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    reached = max((event["step"] for event in events(studio, pipeline_id, "checkpoint")), default=0)
    only_what_was_told(studio, pipeline_id, reached)
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "waiting", "the rest of the training asks for its price"
    return pipeline_id, reached


def test_a_stopped_training_goes_on_from_its_last_checkpoint(studio, monkeypatch):
    pipeline_id, reached = stopped_after_a_checkpoint(studio, monkeypatch)
    plan = studio.step(pipeline_id, "price")["outputs"]
    assert plan["goes_on_from"] == reached > 0
    whole = priced(studio.connection, done=0, gpu="L4", batch_size=16)
    assert plan["train_seconds"] < whole["train_seconds"], "only the steps left are priced"
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert (outputs["resumed_from"], outputs["steps"]) == (reached, outputs["planned_steps"])
    steps = [point["step"] for point in metrics(studio.connection, pipeline_id, 1)]
    assert steps == list(range(1, outputs["planned_steps"] + 1)), "one curve, with no gap and no double"


def test_a_finished_training_leaves_no_checkpoint_of_any_of_its_jobs(studio, monkeypatch):
    pipeline_id, _ = stopped_after_a_checkpoint(studio, monkeypatch)
    root = studio.paths.home / "fake-gpu"
    assert list(root.glob(f"{pipeline_id}*/{checkpoints.FOLDER}"))
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    assert not list(root.glob(f"{pipeline_id}*/{checkpoints.FOLDER}"))


def test_other_settings_start_again_from_step_1(studio, monkeypatch):
    pipeline_id, _ = stopped_after_a_checkpoint(studio, monkeypatch)
    settings = {**studio.step(pipeline_id, "price")["outputs"]["settings"], "learning_rate": 1e-4}
    asked = engine.preview(
        studio.connection, studio.paths, studio.trainer, pipeline_id, TrainSettings.model_validate(settings)
    )
    assert asked["goes_on_from"] == 0
    decision = {"settings": settings, "approved_usd": asked["worst_usd"], "at": "test"}
    engine.decide(studio.connection, studio.paths, studio.trainer, pipeline_id, "price", decision)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert outputs["resumed_from"] == 0
    steps = [point["step"] for point in metrics(studio.connection, pipeline_id, 1)]
    assert steps == list(range(1, outputs["steps"] + 1)), "the first curve is gone"


def test_a_full_fine_tuning_writes_no_checkpoint_and_starts_again(studio, monkeypatch):
    pipeline_id, reached = stopped_after_a_checkpoint(studio, monkeypatch, method="full")
    assert reached == 0
    assert studio.step(pipeline_id, "price")["outputs"]["goes_on_from"] == 0


SPEC = {
    "settings": STARTING_SETTINGS.model_dump(),
    "model": "m",
    "revision": "r",
    "system": "s",
    "train": [{"question": "q", "answer": "a"}],
    "validation": [],
    "most_tokens": 256,
}


def left(jobs, job: str, step: int, spec: dict) -> None:
    folder = jobs / job / checkpoints.FOLDER / f"{checkpoints.PREFIX}{step}"
    folder.mkdir(parents=True)
    checkpoints.write(folder, {"step": step}, spec=spec)


def test_the_furthest_complete_checkpoint_of_the_same_training_is_used(tmp_path):
    left(tmp_path, "one", 40, SPEC)
    left(tmp_path, "two", 80, SPEC)
    left(tmp_path, "two", 90, {**SPEC, "train": [{"question": "other", "answer": "a"}]})
    left(tmp_path, "stranger", 95, SPEC)
    (tmp_path / "two" / checkpoints.FOLDER / f"{checkpoints.PREFIX}120").mkdir()
    folder, state = checkpoints.latest({**SPEC, "resume": ["one", "two", "gone"]}, tmp_path)
    assert (state["step"], folder.name) == (80, f"{checkpoints.PREFIX}80")


@pytest.mark.parametrize(
    ("changed", "goes_on"), [({"patience": 0}, True), ({"gpu": "H100"}, True), ({"seed": 7}, False)]
)
def test_only_the_machine_and_the_moment_to_stop_may_change(tmp_path, changed, goes_on):
    left(tmp_path, "one", 40, SPEC)
    spec = {**SPEC, "resume": ["one"], "settings": {**SPEC["settings"], **changed}}
    assert (checkpoints.latest(spec, tmp_path) is not None) == goes_on


def test_a_run_saved_before_reads_as_one_that_never_stopped_early():
    old = {
        name: value
        for name, value in STARTING_SETTINGS.model_dump().items()
        if name not in ("patience", "checks", "most_minutes", *catalogue.USUAL_MACHINE)
    }
    found = saved(json.dumps({"settings": old, "examples": 3}))
    assert found["settings"] == {
        **old,
        "patience": 0,
        "checks": 8,
        "most_minutes": 0,
        **catalogue.USUAL_MACHINE,
    }
    assert found["examples"] == 3


def test_a_time_limit_lowers_the_most_it_can_cost(connection):
    rows = ROWS * 5
    usual = priced(connection, rows, gpu="L4", epochs=10)
    limited = priced(connection, rows, gpu="L4", epochs=10, most_minutes=10)
    assert limited["worst_usd"] < usual["worst_usd"]
    assert limited["reaches_step"] < limited["total_steps"] == usual["reaches_step"]
    assert limited["fits"]


def test_a_limit_too_short_for_one_check_is_refused(connection):
    assert not priced(connection, [LONG] * 5000, gpu="mac", most_minutes=10, checks=4)["fits"]


def test_a_machine_without_enough_memory_is_refused_before_it_is_paid(connection, monkeypatch):
    whole = {"method": "full", "batch_size": 16}
    rows = [LONG] * 50
    assert "24" in priced(connection, rows, gpu="L4", **whole)["lacks_memory"]
    assert priced(connection, rows, gpu="L40S", **whole)["lacks_memory"] == ""
    assert priced(connection, gpu="L4", batch_size=16)["lacks_memory"] == ""
    monkeypatch.setattr(estimate.mac_memory, "total_gb", lambda: 16.0)
    assert "16" in priced(connection, rows, gpu="mac", **whole)["lacks_memory"], "a Mac is a machine too"


def test_the_price_step_says_which_machine_is_too_small(studio):
    pipeline_id = studio.create(method="full")
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    plan = studio.step(pipeline_id, "price")["outputs"]
    assert [place["gpu"] for place in plan["places"]] == [machine.id for machine in catalogue.GPUS]


@pytest.mark.parametrize("changed", [{"patience": 6}, {"checks": 7}, {"most_minutes": 600}, {"gpu": "B200"}])
def test_a_setting_outside_its_list_is_refused(changed):
    with pytest.raises(ValidationError):
        TrainSettings.model_validate({**STARTING_SETTINGS.model_dump(), **changed})


def curve(connection, studio, losses: dict[int, float], *, steps: int) -> str:
    """A finished training with these errors on unseen examples."""
    pipeline_id = studio.create()
    connection.execute(
        """UPDATE steps SET status = 'done', outputs = ?, ended_at = '2026-01-01'
           WHERE pipeline_id = ? AND name = 'train'""",
        (json.dumps({"steps": steps, "ended": "all"}), pipeline_id),
    )
    for step, loss in losses.items():
        add_event(connection, pipeline_id, 1, "train", "metric", {"step": step, "validation_loss": loss})
    return pipeline_id


def test_the_replay_says_what_each_patience_would_have_kept_and_saved(studio):
    curve(studio.connection, studio, {10: 0.9, 20: 0.7, 30: 0.8, 40: 0.75, 50: 0.6, 52: 0.61}, steps=52)
    told = replay(studio.connection)
    found = {row["patience"]: (row["kept_best"], round(row["saved"], 2)) for row in told["rows"]}
    assert told["runs"] == 1
    assert found[1] == (0, round(1 - 30 / 52, 2)), "it stops at step 30 and misses step 50"
    assert found[2] == (0, round(1 - 40 / 52, 2))
    assert found[3] == found[0] == (1, 0.0)


def test_the_replay_keeps_one_curve_when_a_training_went_on_from_a_saved_step(studio):
    pipeline_id = curve(studio.connection, studio, {10: 0.9, 20: 0.7, 30: 0.8}, steps=40)
    add_event(studio.connection, pipeline_id, 1, "train", "resumed", {"step": 20})
    for step, loss in ((30, 0.6), (40, 0.5)):
        add_event(
            studio.connection, pipeline_id, 1, "train", "metric", {"step": step, "validation_loss": loss}
        )
    found = {row["patience"]: row["saved"] for row in replay(studio.connection)["rows"]}
    assert found[1] == 0, "the check at step 30 that was done twice counts once"


def stopped_with_a_saved_step(studio, monkeypatch, **settings) -> tuple[str, dict]:
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training(examples=300, patience=0, checks=16, **settings)
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: len(events(studio, pipeline_id, "checkpoint")) >= 2)
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    thread.join(timeout=10)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    last = last_checkpoint(studio.connection, pipeline_id, 1)
    only_what_was_told(studio, pipeline_id, last["step"])
    return pipeline_id, last


def test_a_step_saved_too_late_to_be_told_is_used_all_the_same(studio, monkeypatch):
    pipeline_id, last = stopped_with_a_saved_step(studio, monkeypatch)
    jobs = studio.paths.home / "fake-gpu"
    file = next(jobs.glob(f"{pipeline_id}*/{checkpoints.FOLDER}/checkpoint-{last['step']}"))
    later = file.with_name(f"{checkpoints.PREFIX}{last['step'] + 1}")
    shutil.copytree(file, later)
    state = json.loads((later / checkpoints.STATE_NAME).read_text())
    (later / checkpoints.STATE_NAME).write_text(json.dumps({**state, "step": last["step"] + 1}))
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "waiting"
    assert studio.step(pipeline_id, "price")["outputs"]["goes_on_from"] == last["step"]
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    assert studio.step(pipeline_id, "train")["outputs"]["resumed_from"] == last["step"] + 1


def test_a_stopped_training_becomes_a_version_for_free(studio, monkeypatch):
    pipeline_id, last = stopped_with_a_saved_step(studio, monkeypatch)
    paid = studio.ledger()
    checks = [check for check in checks_of(studio, pipeline_id) if check[0] <= last["step"]]
    engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert (outputs["ended"], outputs["steps"]) == ("asked", last["step"])
    assert outputs["steps"] < outputs["planned_steps"]
    assert outputs["kept_step"] == min(checks, key=lambda check: check[1])[0]
    before, after = (
        [entry for entry in rows if entry["step"] == "train"] for rows in (paid, studio.ledger())
    )
    assert [entry["id"] for entry in after] == [entry["id"] for entry in before], "no second training is paid"
    assert after[0]["spent_usd"] - before[0]["spent_usd"] < 0.001, "only small files travel"
    adapter = studio.paths.run_dir(pipeline_id, 1) / "adapter"
    assert {file.name for file in adapter.iterdir()} == set(methods.ADAPTER_FILES)
    assert not list((studio.paths.home / "fake-gpu").glob(f"{pipeline_id}*/{checkpoints.FOLDER}"))
    assert studio.step(pipeline_id, "score")["status"] == "done", "the version is scored like any other"


def test_the_last_step_becomes_the_version_when_that_was_the_choice(studio, monkeypatch):
    pipeline_id, last = stopped_with_a_saved_step(studio, monkeypatch, keep="last_step")
    engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    assert studio.step(pipeline_id, "train")["outputs"]["kept_step"] == last["step"]


def test_a_shortened_training_never_counts_in_the_time_of_the_next_ones(studio, monkeypatch):
    pipeline_id, _ = stopped_with_a_saved_step(studio, monkeypatch)
    engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    assert estimate.past(studio.connection)["train"] == []


def test_only_a_stopped_training_with_a_saved_step_can_become_a_version(studio, monkeypatch):
    waiting = studio.to_training(examples=300)
    with pytest.raises(Refused, match="stopped before its end"):
        engine.make_a_version(studio.connection, studio.paths, studio.trainer, waiting)
    assert studio.advance(waiting) == "done"
    pipeline_id, _ = stopped_after_a_checkpoint(studio, monkeypatch, method="full")
    engine.stop(studio.connection, studio.trainer, pipeline_id)
    with pytest.raises(Refused):
        engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)


def test_going_on_after_all_trains_the_rest(studio, monkeypatch):
    """A version that could not be made must not turn the next training into one."""
    pipeline_id, last = stopped_with_a_saved_step(studio, monkeypatch)
    engine.make_a_version(studio.connection, studio.paths, studio.trainer, pipeline_id)
    monkeypatch.setattr(studio.trainer, "_check_online", lost)
    monkeypatch.setattr("studio.gpu_job.DOWNLOAD_ATTEMPTS", 1)
    assert studio.advance(pipeline_id) == "failed"
    monkeypatch.undo()
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "waiting"
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "train")["outputs"]
    assert (outputs["ended"], outputs["resumed_from"]) == ("all", last["step"])


def lost():
    raise ConnectionLost("the network is down")


def test_saved_steps_from_before_a_new_start_are_forgotten(studio):
    pipeline_id = studio.create(examples=300)

    def told(kind: str, step: int) -> None:
        add_event(studio.connection, pipeline_id, 1, "train", kind, {"step": step})

    for kind, step in (("metric", 10), ("checkpoint", 10), ("metric", 20), ("checkpoint", 20)):
        told(kind, step)
    told("resumed", 20)
    told("metric", 21)
    assert last_checkpoint(studio.connection, pipeline_id, 1)["step"] == 20
    told("metric", 1)
    assert last_checkpoint(studio.connection, pipeline_id, 1) is None
    told("checkpoint", 5)
    assert last_checkpoint(studio.connection, pipeline_id, 1)["step"] == 5


def weights_file(path, names: list[str]) -> bytes:
    places = {
        name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
        for i, name in enumerate(names)
    }
    header = json.dumps(places).encode()
    content = bytes(range(4 * len(names)))
    path.write_bytes(len(header).to_bytes(checkpoints.HEADER_LENGTH_BYTES, "little") + header + content)
    return content


def test_the_best_step_becomes_an_adapter_with_the_same_weights(tmp_path):
    kept, adapter = tmp_path / "kept", tmp_path / "adapter"
    content = weights_file(kept, ["a.lora_A.default.weight", "a.lora_magnitude_vector.default.weight"])
    checkpoints.as_adapter(kept, adapter)
    written = adapter.read_bytes()
    size = int.from_bytes(written[:8], "little")
    header = json.loads(written[8 : 8 + size])
    assert written[8 + size :] == content
    assert header.pop("__metadata__") == {"format": "pt"}
    assert set(header) == {"a.lora_A.weight", "a.lora_magnitude_vector.weight"}


def test_weights_that_are_not_an_adapter_are_refused(tmp_path):
    weights_file(tmp_path / "kept", ["model.layers.0.weight"])
    with pytest.raises(AssertionError, match="not an adapter"):
        checkpoints.as_adapter(tmp_path / "kept", tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()
