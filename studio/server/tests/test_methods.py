from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from conftest import PROJECTS
from studio.db import dumps, initialise
from studio.errors import Refused, StepFailed
from studio.limits import DOWNLOAD_ATTEMPTS
from studio.pipeline import writing
from studio.pipeline.jobs import no_room
from studio.pipeline.pricing import _not_ready
from studio.pipeline.writing import write
from studio.settings import STARTING_SETTINGS, TrainSettings
from studio.trainer import Job
from studio_gpu import methods

from studio import catalogue, engine, estimate, gpu_job, library, llama, measure
from studio.projects import load_project

ROWS = [{"question": "Hello there", "answer": "👋"}] * 200

EMOJI_RULE = load_project(PROJECTS, "emoji").training_prompt


def price(connection, **settings) -> dict:
    chosen = STARTING_SETTINGS.model_copy(update=settings)
    return estimate.plan(
        estimate.past(connection),
        model=catalogue.DEFAULT_MODEL,
        settings=chosen,
        rows=ROWS,
        system=EMOJI_RULE,
        scoring=estimate.NO_TIME,
    )


def test_the_page_offers_exactly_the_methods_the_trainer_knows():
    offered = tuple(method.id for method in catalogue.METHODS)
    assert offered == methods.NAMES == TrainSettings.model_fields["method"].annotation.__args__
    assert offered[0] == STARTING_SETTINGS.method, "the usual method comes first"


def test_the_price_follows_the_method_and_counts_a_whole_model_brought_home(connection):
    usual, whole = price(connection, gpu="L4"), price(connection, gpu="L4", method="full")
    assert whole["expected_usd"] > usual["expected_usd"]
    files = catalogue.download_usd("L4", catalogue.model(catalogue.DEFAULT_MODEL).download_gb)
    train = whole["jobs"][0]
    assert files == pytest.approx(0.13, abs=0.01)
    job = Job(
        id="x",
        kind="train",
        gpu="L4",
        **catalogue.USUAL_MACHINE,
        max_seconds=train["max_seconds"],
        download_gb=train["download_gb"],
        spec={},
    )
    assert train["worst_usd"] == pytest.approx(gpu_job.worst_usd(job), abs=1e-4)
    assert train["worst_usd"] > DOWNLOAD_ATTEMPTS * files
    assert price(connection, method="full")["worst_usd"] == 0, "this Mac stays free"


def test_a_guess_becomes_a_measure_after_one_run_of_the_same_kind(studio):
    pipeline_id = studio.to_training(method="dora")
    assert not price(studio.connection, gpu="L4", batch_size=16, method="dora")["measured"]
    assert studio.advance(pipeline_id) == "done"
    after = price(studio.connection, gpu="L4", batch_size=16, method="dora")
    assert after["measured"] and after["memory_measured"]
    assert after["memory_gb"] == studio.step(pipeline_id, "train", loop=1)["outputs"]["peak_memory_gb"]
    assert not price(studio.connection, gpu="L4", batch_size=16, method="qlora")["memory_measured"]


def test_the_method_reaches_the_machine_the_file_and_the_version(studio):
    pipeline_id = studio.to_training(method="full", noise=5, seed=7)
    assert studio.advance(pipeline_id) == "done"
    trained = studio.step(pipeline_id, "train", loop=1)["outputs"]
    given = json.loads((studio.paths.home / "fake-gpu" / trained["job"] / "job.json").read_text())["spec"]
    assert [given["settings"][name] for name in ("method", "noise", "seed")] == ["full", 5, 7]
    assert trained["files"] == list(methods.FULL_FILES)
    assert not (studio.paths.run_dir(pipeline_id, 1) / "adapter").exists(), "the model file replaces 3.5 GB"
    [version] = library.models(studio.connection, studio.paths, load_project(studio.paths.projects, "emoji"))
    assert version["settings"]["method"] == "full" and version["peak_memory_gb"] > 0


def test_a_proposal_never_changes_the_method_the_person_chose(studio):
    pipeline_id = studio.to_training(method="dora", seed=3, loops=2)
    studio.advance(pipeline_id)
    proposed = studio.step(pipeline_id, "propose", loop=1)["outputs"]["settings"]
    assert (proposed["method"], proposed["seed"]) == ("dora", 3)


def test_a_version_can_be_chosen_without_showing_it_the_tests(studio):
    first = studio.to_training(score_tests=False)
    assert studio.advance(first) == "done"
    second = studio.create(examples=0, score_tests=False, method="dora")
    assert studio.advance(second) == "waiting"
    studio.approve_price(second)
    assert studio.advance(second) == "done"
    measured = studio.connection.execute("SELECT DISTINCT test FROM measurements").fetchall()
    assert [row["test"] for row in measured] == [measure.GENERAL_TEST]
    project = load_project(studio.paths.projects, "emoji")
    versions = library.models(studio.connection, studio.paths, project)
    assert [entry["state"] for entry in versions] == ["scored aside"] * 2
    aside = library.versions(studio.connection, studio.paths, project, on=library.ASIDE, data_version=None)
    newest, oldest = aside["versions"]
    gap = newest["gaps"][oldest["train_job"]]
    assert gap["better"] + gap["worse"] + gap["same"] == aside["questions"] == newest["aside"]["questions"]
    assert gap["gain"] == -oldest["gaps"][newest["train_job"]]["gain"]
    on_test = library.versions(
        studio.connection, studio.paths, project, on=project.main_test, data_version=None
    )
    assert (on_test["versions"], on_test["waiting"]) == ([], [2, 1])
    for line in library.benchmark(studio.connection, studio.paths, project)["lines"]:
        assert line["tests"] == {}

    folder = studio.paths.run_dir(second, 1)
    (folder / "model.gguf").unlink()
    engine.score_on_tests(studio.connection, studio.paths, second)
    trained = studio.step(second, "train")
    assert studio.advance(second) == "done"
    assert studio.step(second, "train", loop=1) == trained, "scoring later never trains again"
    assert studio.step(second, "compare", loop=1)["status"] == "done"
    with pytest.raises(Refused, match="has not seen the tests"):
        engine.score_on_tests(studio.connection, studio.paths, second)
    assert (folder / "model.gguf").is_file(), "a deleted model file is made again from the trained weights"

    (studio.paths.run_dir(first, 1) / "model.gguf").unlink()
    for weights in (studio.paths.run_dir(first, 1) / "adapter").iterdir():
        weights.unlink()
    with pytest.raises(Refused, match="trained weights are not on this Mac"):
        engine.score_on_tests(studio.connection, studio.paths, first)


def test_a_method_is_judged_on_several_seeds_and_never_on_one(studio):
    project = load_project(studio.paths.projects, "emoji")

    def train(**options):
        pipeline_id = studio.create(examples=0, score_tests=False, **options)
        studio.advance(pipeline_id)
        studio.approve_price(pipeline_id)
        assert studio.advance(pipeline_id) == "done"
        return library.versions(
            studio.connection, studio.paths, project, on=library.ASIDE, data_version=None
        )["methods"]

    studio.advance(studio.to_training(score_tests=False, seed=1))
    assert train(method="dora", seed=1) == []
    assert train(method="qlora", seed=1) == []
    assert train(seed=2) == [], "one method alone is compared with nothing"
    found = {entry["settings"]["method"]: entry for entry in train(method="dora", seed=2)}
    assert found.keys() == {"lora", "dora"}, "a method trained once says little and is left out"
    assert (found["lora"]["versions"], found["dora"]["versions"]) == ([1, 4], [2, 5])
    assert found["lora"]["usual"] and found["lora"]["against"] is None
    gap = found["dora"]["against"]["gain"]
    assert gap == pytest.approx(found["dora"]["score"] - found["lora"]["score"], abs=1e-3)


def test_versions_that_kept_other_messages_aside_are_not_compared(studio):
    first = studio.to_training(score_tests=False)
    studio.advance(first)
    second = studio.to_training(examples=50, score_tests=False)
    studio.advance(second)
    project = load_project(studio.paths.projects, "emoji")
    found = {
        data: library.versions(studio.connection, studio.paths, project, on=library.ASIDE, data_version=data)
        for data in (None, 1)
    }
    assert found[None]["data_versions"] == [2, 1]
    assert [[entry["version"] for entry in found[data]["versions"]] for data in (None, 1)] == [[2], [1]]


def test_runs_from_before_the_methods_are_read_as_what_they_were(studio):
    pipeline_id = studio.create()
    old = {
        name: value
        for name, value in STARTING_SETTINGS.model_dump().items()
        if name not in ("method", "noise", "seed")
    }
    config = {**studio.pipeline(pipeline_id)["config"], "settings": old}
    config.pop("score_tests")
    config.pop("keep_weights")
    studio.connection.execute("UPDATE pipelines SET config = ? WHERE id = ?", (dumps(config), pipeline_id))
    for _ in range(2):
        initialise(studio.paths.database)
        found = studio.pipeline(pipeline_id)["config"]
        assert TrainSettings.model_validate(found["settings"]) == STARTING_SETTINGS
        assert found["score_tests"] is True
        assert found["keep_weights"] is False, "nothing was kept before the choice existed"


@pytest.mark.parametrize(
    ("free_gb", "method", "blocked"), [(9, "lora", False), (9, "full", True), (7, "lora", True)]
)
def test_a_full_disk_is_said_before_the_training_and_not_after(studio, monkeypatch, free_gb, method, blocked):
    monkeypatch.setattr(studio.trainer, "name", "real")
    monkeypatch.setattr(llama, "binary", lambda: "llama-server")
    monkeypatch.setattr(measure, "require_judge", lambda judge: Path("judge.gguf"))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=free_gb * 1e9))
    project = load_project(studio.paths.projects, "emoji")
    context = SimpleNamespace(trainer=studio.trainer, project=project, paths=studio.paths)
    said = _not_ready(context, STARTING_SETTINGS.model_copy(update={"method": method}))
    assert ("GB free" in said) == blocked


def test_a_full_disk_stops_a_run_before_claude_writes(studio, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=7e9))
    assert no_room(studio.paths, trainer="fake", method="lora") == ""
    pipeline_id = studio.create(examples=100)
    monkeypatch.setattr(studio.trainer, "name", "real")
    asked = []
    monkeypatch.setattr(writing, "_claude", lambda *args: asked.append(args))
    context = engine.context_for(
        studio.connection, studio.paths, studio.trainer, engine.get(studio.connection, pipeline_id), "write"
    )
    with pytest.raises(StepFailed, match="7 GB free"):
        write(context)
    assert asked == []


def test_a_full_disk_refuses_a_new_run(studio, monkeypatch):
    monkeypatch.setattr(engine, "no_room", lambda *_, **__: "This Mac has 7 GB free.")
    with pytest.raises(Refused, match="7 GB free"):
        studio.create(examples=0)
    assert studio.connection.execute("SELECT COUNT(*) FROM pipelines").fetchone()[0] == 0


def test_a_version_keeps_its_number_when_an_older_run_is_brought_in(studio):
    first = studio.to_training(seed=1)
    assert studio.advance(first) == "done"
    second = studio.create(examples=0, seed=2)
    assert studio.advance(second) == "waiting"
    studio.approve_price(second)
    assert studio.advance(second) == "done"
    studio.connection.execute("DELETE FROM versions WHERE pipeline_id = ?", (first,))
    studio.connection.execute("UPDATE versions SET number = 1 WHERE pipeline_id = ?", (second,))
    initialise(studio.paths.database)
    found = {
        v["pipeline_id"]: v["version"]
        for v in library.models(studio.connection, studio.paths, studio.project)
    }
    assert found == {second: 1, first: 2}, "the older run takes the next number"


def test_the_weights_of_a_full_fine_tuning_stay_when_asked_and_leave_with_the_file(studio):
    pipeline_id = studio.to_training(method="full", keep_weights=True)
    assert studio.advance(pipeline_id) == "done"
    folder = studio.paths.run_dir(pipeline_id, 1)
    [version] = library.models(studio.connection, studio.paths, studio.project)
    assert version["weights_bytes"] == sum(path.stat().st_size for path in (folder / "adapter").iterdir()) > 0
    freed = library.delete_model(studio.connection, studio.paths, pipeline_id, 1)["freed_bytes"]
    assert freed == version["bytes"] + version["weights_bytes"]
    assert not (folder / "adapter").exists()


def test_deleting_a_file_leaves_the_small_add_on(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    library.delete_model(studio.connection, studio.paths, pipeline_id, 1)
    [version] = library.models(studio.connection, studio.paths, studio.project)
    assert version["weights_bytes"] == 0 and (studio.paths.run_dir(pipeline_id, 1) / "adapter").exists()


class Numbers:
    """Stands for the values of a weight: only their precision matters here."""

    def __init__(self, dtype: str) -> None:
        self.dtype = dtype

    def to(self, dtype: str) -> Numbers:
        return Numbers(dtype)


class Weight:
    def __init__(self, dtype: str, *, trained: bool) -> None:
        self.data, self.requires_grad = Numbers(dtype), trained

    @property
    def dtype(self) -> str:
        return self.data.dtype


class PublishedLabels:
    """What transformers reads in the files of the two kinds of models, with no weight."""

    FILES: ClassVar = {
        "lfm3": {
            "full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        },
        "qwen3": {"rope_type": "default", "rope_theta": 1e6},
    }

    @classmethod
    def from_pretrained(cls, folder: str) -> SimpleNamespace:
        return SimpleNamespace(rope_parameters=json.loads(json.dumps(cls.FILES[folder])))


@pytest.fixture
def labels(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoConfig=PublishedLabels))


def test_a_model_that_turns_half_of_each_head_learns_with_the_positions_it_is_used_with(labels):
    found = methods.positions("lfm3").rope_parameters
    assert found["full_attention"]["rope_type"] == "proportional"
    assert found["sliding_attention"] == PublishedLabels.FILES["lfm3"]["sliding_attention"]


def test_a_model_that_turns_whole_heads_keeps_its_own_label(labels):
    assert methods.positions("qwen3").rope_parameters == PublishedLabels.FILES["qwen3"]


def test_the_converter_gets_the_label_of_the_original_file(labels, tmp_path):
    wrote = []
    model = SimpleNamespace(
        config=methods.positions("lfm3"), save_pretrained=lambda out, **named: wrote.append(out)
    )
    methods.write_as_published(model, tmp_path, original="lfm3")
    assert wrote == [tmp_path]
    assert model.config.rope_parameters == PublishedLabels.FILES["lfm3"]


@pytest.mark.parametrize("began", ["16 bits", "32 bits"])
def test_a_resumed_training_keeps_the_precision_it_began_with(began):
    weights = {"add-on": Weight(began, trained=True), "model": Weight("4 bits", trained=False)}
    same, asked = weights["add-on"], []

    class Library:
        model = SimpleNamespace(named_parameters=weights.items)

        def _load_from_checkpoint(self, folder, model=None):
            asked.append((folder, model))
            weights["add-on"].data = Numbers("32 bits")

    methods.in_the_same_precision(Library)()._load_from_checkpoint("checkpoint-12")
    assert asked == [("checkpoint-12", None)]
    assert weights["add-on"].dtype == began, "or the weights drift, and each save doubles in size"
    assert weights["add-on"] is same, "the optimizer holds this very weight"
    assert weights["model"].dtype == "4 bits"
