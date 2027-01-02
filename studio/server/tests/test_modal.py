from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from studio.errors import StepFailed
from studio.gpu_job import worst_usd
from studio.limits import SCALEDOWN_SECONDS, STARTUP_ONCE_SECONDS, most_paid_seconds
from studio.trainer import Job
from studio.trainer.modal_gpu import ModalTrainer
from studio_gpu import modal_job
from studio_gpu.guard import claim_key
from studio_gpu.modal_job import DictReport, events_key, first_start_key, late_key

from studio import catalogue

JOB = Job(
    id="job",
    kind="train",
    gpu="L4",
    **catalogue.USUAL_MACHINE,
    max_seconds=700,
    download_gb=0.0,
    spec={"resume": [], "most_seconds": 700},
)


def test_a_test_can_never_reach_the_real_account():
    trainer = ModalTrainer(Path("studio.db"))
    assert "not connected" in trainer.unavailable()
    with pytest.raises(StepFailed, match="not connected"):
        trainer.submit(JOB)


def test_a_process_started_by_a_test_can_never_reach_the_real_account():
    code = "from studio.config import trainer_name; from studio.trainer.modal_gpu import signed_in; "
    code += "print(trainer_name(), signed_in())"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=20, check=True
    )
    assert done.stdout.split() == ["fake", "False"]


@pytest.fixture
def asked_of_modal(monkeypatch):
    seen = {}

    def function(self, **options):
        seen[options["name"]] = options
        return lambda run: run

    monkeypatch.setattr("modal.App.function", function)
    return seen


def test_modal_never_swaps_the_machine_for_a_dearer_one(asked_of_modal):
    ModalTrainer(Path("studio.db")).definition(replace(JOB, gpu="H100"))
    assert asked_of_modal["train"]["gpu"] == "H100!"


def test_modal_itself_enforces_every_limit(asked_of_modal):
    ModalTrainer(Path("studio.db")).definition(JOB)
    seen = asked_of_modal["train"]
    assert seen["gpu"] == "L4"
    assert seen["cpu"] == (4, 4), "Modal bills the cores used above the request, unless there is a limit"
    assert seen["memory"] == (16 * 1024, 32 * 1024)
    assert seen["region"] is None, "a region costs more"
    assert (seen["timeout"], seen["startup_timeout"]) == (JOB.max_seconds, STARTUP_ONCE_SECONDS)
    assert (seen["retries"], seen["max_containers"], seen["min_containers"]) == (0, 1, 0)
    assert (seen["single_use_containers"], seen["scaledown_window"]) == (True, SCALEDOWN_SECONDS)


def test_the_guard_is_small_and_lives_longer_than_the_job_it_ends(asked_of_modal):
    ModalTrainer(Path("studio.db")).definition(JOB)
    guard = asked_of_modal["guard"]
    assert "gpu" not in guard
    assert (guard["cpu"], guard["memory"]) == ((0.125, 0.125), (128, 512)), "this is what its price counts"
    assert guard["timeout"] > most_paid_seconds(JOB.max_seconds)
    assert guard["image"] is not asked_of_modal["train"]["image"], "the training libraries can fail to load"


def test_the_rented_machine_is_the_one_that_was_priced(asked_of_modal):
    chosen = replace(JOB, gpu="A100-80GB", region="eu", cores=8, memory_gb=64)
    ModalTrainer(Path("studio.db")).definition(chosen)
    seen = asked_of_modal["train"]
    assert (seen["gpu"], seen["region"]) == ("A100-80GB", "eu")
    assert (seen["cpu"], seen["memory"]) == ((8, 8), (64 * 1024, 128 * 1024))
    here = replace(chosen, region="any")
    assert catalogue.usd_per_second(chosen) == pytest.approx(1.15 * catalogue.usd_per_second(here))
    assert worst_usd(chosen) > worst_usd(here) > worst_usd(replace(here, memory_gb=16)) > worst_usd(JOB)


class Store(dict):
    def put(self, key, value, *, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True

    def contains(self, key):
        return key in self


@pytest.fixture
def rented(monkeypatch, tmp_path):
    """A machine at Modal, where `train` is what the test says."""
    store, calls = Store(), SimpleNamespace(specs=[], cancelled=[], train=lambda spec: {"steps": 1})

    def train(spec, out, report):
        calls.specs.append(spec)
        report.send("log", line=f"machine {len(calls.specs)}")
        return calls.train(spec)

    def cancel(**options):
        calls.cancelled.append(options)

    monkeypatch.setattr("modal.Dict.from_name", lambda name: store)
    monkeypatch.setattr("modal.Volume.from_name", lambda name: SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr("modal.current_function_call_id", lambda: "call")
    monkeypatch.setattr("modal.FunctionCall.from_id", lambda name: SimpleNamespace(cancel=cancel))
    monkeypatch.setattr("studio_gpu.train.train", train)
    monkeypatch.setattr(modal_job, "VOLUME_FOLDER", str(tmp_path))
    calls.store = store
    calls.run = lambda **more: modal_job.run(
        {"id": "job", "spec": JOB.spec, "store": "s", "volume": "v", "max_seconds": 700, **more}
    )
    return calls


def test_a_job_that_modal_moves_goes_on_in_the_time_that_remains(rented):
    def taken_back(spec):
        raise KeyboardInterrupt

    rented.train = taken_back
    with pytest.raises(KeyboardInterrupt):
        rented.run()
    rented.store[first_start_key("job")] -= 500
    rented.train = lambda spec: {"steps": 2}
    assert rented.run()["result"] == {"steps": 2}
    first, second = rented.specs
    assert (first["resume"], first["most_seconds"]) == ([], pytest.approx(700, abs=5))
    assert second["resume"] == ["job"], "it goes on from the checks that the first machine saved"
    assert second["most_seconds"] == pytest.approx(200, abs=5), "Modal's own limit would allow 700 again"
    batches = [rented.store[events_key("job", number)] for number in range(2)]
    assert [event["type"] for batch in batches for event in batch] == ["log", "moved", "log", "log"]
    assert batches[1][0]["elapsed"] >= 500, "the time and the price go on from the first machine"


def test_a_training_that_goes_on_from_a_version_reads_it_at_modal(rented, tmp_path):
    spec = {**JOB.spec, "start": {"folder": "/a/folder/of/this/mac", "sha": "1"}}
    assert rented.run(spec=spec)["result"] == {"steps": 1}
    assert rented.specs[0]["start"] == {"folder": str(tmp_path / "job-start"), "sha": "1"}


def test_a_job_moved_when_no_time_is_left_ends_at_once(rented):
    rented.store.update({claim_key("job"): "call", first_start_key("job"): time.time() - 701})
    assert "no time was left" in rented.run()["error"]
    assert rented.specs == []


def test_a_job_cancelled_before_it_started_never_trains(rented):
    rented.store[claim_key("job")] = "cancelled"
    assert "cancelled" in rented.run()["error"]
    assert rented.specs == []


def test_a_machine_past_its_time_turns_itself_off(rented):
    rented.train = lambda spec: time.sleep(0.4) or {"steps": 1}
    rented.run(max_seconds=0.1)
    assert rented.cancelled == [{"terminate_containers": True}]
    assert rented.store[late_key("job")] == pytest.approx(time.time(), abs=5)


def test_libraries_that_do_not_load_end_the_job_with_its_reason(rented, monkeypatch):
    """Their loading comes after the first start is written down, so its time is counted and has an end."""
    monkeypatch.setitem(sys.modules, "studio_gpu.train", None)
    reply = rented.run()
    assert "studio_gpu.train" in reply["error"]
    assert reply["ended_at"] == pytest.approx(time.time(), abs=5)
    assert first_start_key("job") in rented.store


def test_a_machine_that_ends_in_time_is_never_turned_off(rented):
    rented.run(max_seconds=0.3)
    time.sleep(0.4)
    assert rented.cancelled == []


def test_every_event_is_stored_in_order_when_the_job_ends():
    store = Store()
    report = DictReport(store, "job", volume=None, before=0)
    for step in range(450):
        report.send("metric", step=step)
    report.close()
    batches = [store[events_key("job", number)] for number in range(len(store))]
    assert [event["step"] for batch in batches for event in batch] == list(range(450))
