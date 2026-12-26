from __future__ import annotations

import subprocess
import sys

import pytest
from studio.errors import StepFailed
from studio.limits import SCALEDOWN_SECONDS, STARTUP_MAX_SECONDS
from studio.trainer import Job
from studio.trainer.modal_gpu import ModalTrainer
from studio_gpu.modal_job import DictReport, events_key

from studio import catalogue

JOB = Job(id="job", kind="train", gpu="L4", max_seconds=700, download_gb=0.0, spec={})


def test_a_test_can_never_reach_the_real_account():
    trainer = ModalTrainer()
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


def test_modal_itself_enforces_every_limit(monkeypatch):
    seen = {}

    def function(self, **options):
        seen.update(options)
        return lambda run: run

    monkeypatch.setattr("modal.App.function", function)
    ModalTrainer().definition(JOB)
    assert seen["gpu"] == "L4"
    assert (seen["cpu"], seen["memory"]) == (catalogue.JOB_CORES, catalogue.JOB_MEMORY_GIB * 1024)
    assert (seen["timeout"], seen["startup_timeout"]) == (JOB.max_seconds, STARTUP_MAX_SECONDS)
    assert (seen["retries"], seen["max_containers"], seen["min_containers"]) == (0, 1, 0)
    assert (seen["single_use_containers"], seen["scaledown_window"]) == (True, SCALEDOWN_SECONDS)


def test_every_event_is_stored_in_order_when_the_job_ends():
    class Store(dict):
        def put(self, key, value):
            self[key] = value

    store = Store()
    report = DictReport(store, "job")
    for step in range(450):
        report.send("metric", step=step)
    report.close()
    batches = [store[events_key("job", number)] for number in range(len(store))]
    assert [event["step"] for batch in batches for event in batch] == list(range(450))
