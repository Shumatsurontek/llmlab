from __future__ import annotations

import io
import json
import math
from pathlib import Path

import pytest

from llmlab.data.text import DatasetError
from llmlab.run import (
    MANIFEST_NAME,
    RESULTS_NAME,
    ExperimentMismatch,
    HumanLaunchRequired,
    ResultsExist,
    ScriptFailed,
    run_experiment,
)
from llmlab.runtime import fingerprint
from llmlab.train import EnvelopeExceeded
from tests.conftest import REPO_ROOT, toml_dump


@pytest.fixture
def experiment(tmp_path: Path, tiny_table, corpus, isolated_cache):
    path, digest = corpus
    tiny_table["data"] |= {"url": path.as_uri(), "sha256": digest}

    def make(**overrides) -> Path:
        table = tiny_table | overrides
        directory = tmp_path / "experiments" / "core-unit-test"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.toml").write_text(toml_dump(table))
        return directory

    return make


def execute(directory: Path, root: Path = REPO_ROOT) -> dict:
    return run_experiment(directory, root, 0.0, 0.01, io.StringIO())


def test_run_writes_results_with_metrics_environment_and_fingerprints(experiment):
    directory = experiment()
    payload = execute(directory)
    stored = json.loads((directory / RESULTS_NAME).read_text())
    assert stored == payload
    assert stored["status"] == "completed" and stored["experiment"] == "core-unit-test"
    assert stored["schema_version"] == 2 and stored["kind"] == "train"
    [run] = stored["runs"]
    assert run["name"] == "base" and run["overrides"] == {}
    metrics = run["metrics"]
    assert metrics["tokens_seen"] == 20 * 8 * 16
    assert metrics["bytes_per_token"] == 1.0
    assert metrics["val_bits_per_byte"] == pytest.approx(metrics["val_loss_nats"] / math.log(2))
    assert metrics["steady_tokens_per_second"] is None and metrics["train_tokens_per_second"] > 0
    assert metrics["parameters"] > 0 and metrics["wall_seconds"] > 0
    assert metrics["beats_unigram_baseline"] == (metrics["val_loss_nats"] < metrics["unigram_baseline_nats"])
    assert set(stored["fingerprints"]) == {"core", "experiment_code", "config", "lockfile"}
    assert stored["environment"]["device"] == "cpu"
    assert not list(directory.glob("*.partial"))


def test_second_run_refuses_to_overwrite_existing_results(experiment):
    directory = experiment()
    execute(directory)
    before = (directory / RESULTS_NAME).read_bytes()
    with pytest.raises(ResultsExist, match="immutable"):
        execute(directory)
    assert (directory / RESULTS_NAME).read_bytes() == before


@pytest.mark.parametrize("tier", [1, 2, 3])
def test_paid_tier_is_never_executed_and_leaves_a_manifest_for_a_human(experiment, tmp_path, tier):
    directory = experiment(tier=tier)
    root = tmp_path / "root"
    (root / "src" / "llmlab").mkdir(parents=True)
    (root / "uv.lock").write_text("")
    with pytest.raises(HumanLaunchRequired, match=f"tier {tier} run not executed"):
        execute(directory, root)
    assert not (directory / RESULTS_NAME).exists()
    manifest = json.loads((root / ".runs" / "core-unit-test" / MANIFEST_NAME).read_text())
    assert manifest["tier"] == tier and manifest["config"]["train"]["max_steps"] == 20


def test_config_naming_another_experiment_is_refused(experiment):
    directory = experiment(experiment="core-something-else")
    with pytest.raises(ExperimentMismatch):
        execute(directory)
    assert not (directory / RESULTS_NAME).exists()


def test_sweep_runs_every_variant_and_records_its_overrides(experiment):
    variants = [
        {"name": "seed-1", "set": {"train.seed": 1}},
        {"name": "seed-1-again", "set": {"train.seed": 1}},
        {"name": "wider", "set": {"model.d_model": 64}},
    ]
    payload = execute(experiment(variant=variants))
    runs = {run["name"]: run for run in payload["runs"]}
    assert list(runs) == ["seed-1", "seed-1-again", "wider"]
    assert runs["wider"]["overrides"] == {"model.d_model": 64}
    assert runs["wider"]["metrics"]["parameters"] > runs["seed-1"]["metrics"]["parameters"]
    assert runs["seed-1"]["history"] == runs["seed-1-again"]["history"], "same seed on CPU must reproduce"


def test_bpe_variant_trains_on_tokens_and_reports_loss_per_byte(experiment):
    variants = [{"name": "bpe-264", "set": {"tokenizer": "bpe", "model.vocab_size": 264}}]
    [run] = execute(experiment(variant=variants))["runs"]
    metrics = run["metrics"]
    assert metrics["bytes_per_token"] > 1.2
    assert metrics["val_bits_per_byte"] == pytest.approx(
        metrics["val_loss_nats"] / math.log(2) / metrics["bytes_per_token"]
    )


SCRIPT_CONFIG = """experiment = "core-unit-test"
kind = "script"
tier = 0
uses_accelerator = false
seed = 3
max_wall_seconds = {wall}

[params]
factor = 7
"""

SCRIPT_OK = """import json, sys
spec = json.load(open(sys.argv[1]))
json.dump({"product": spec["params"]["factor"] * spec["seed"]}, open(sys.argv[2], "w"))
"""


def script_experiment(tmp_path: Path, body: str, wall: float) -> Path:
    directory = tmp_path / "experiments" / "core-unit-test"
    directory.mkdir(parents=True)
    (directory / "config.toml").write_text(SCRIPT_CONFIG.format(wall=wall))
    (directory / "run.py").write_text(body)
    return directory


def test_script_experiment_receives_params_and_seed_and_its_output_becomes_the_metrics(tmp_path):
    directory = script_experiment(tmp_path, SCRIPT_OK, 30.0)
    payload = execute(directory)
    [run] = payload["runs"]
    assert payload["kind"] == "script" and run["metrics"]["product"] == 21
    assert run["metrics"]["wall_seconds"] > 0
    assert json.loads((directory / RESULTS_NAME).read_text()) == payload


def test_script_that_fails_or_writes_nothing_leaves_no_results(tmp_path):
    directory = script_experiment(tmp_path, "raise SystemExit('boom')", 30.0)
    with pytest.raises(ScriptFailed, match="boom"):
        execute(directory)
    assert not (directory / RESULTS_NAME).exists()


def test_script_exceeding_its_wall_bound_is_killed_and_leaves_no_results(tmp_path):
    directory = script_experiment(tmp_path, "import time\ntime.sleep(30)", 0.5)
    with pytest.raises(EnvelopeExceeded, match="script exceeded its wall-clock envelope"):
        execute(directory)
    assert not (directory / RESULTS_NAME).exists()


def test_vocabulary_that_compresses_a_split_below_one_window_is_a_blocked_run(experiment):
    variants = [{"name": "bpe-300", "set": {"tokenizer": "bpe", "model.vocab_size": 300}}]
    directory = experiment(variant=variants)
    with pytest.raises(DatasetError, match=r"validation split holds .* not enough for one span"):
        execute(directory)
    assert not (directory / RESULTS_NAME).exists()


SCRIPT_REWRITES_ITS_CONFIG = """import json, sys
from pathlib import Path
config = Path("config.toml")
config.write_text(config.read_text() + "\\n# edited during the run\\n")
json.dump({"done": True}, open(sys.argv[2], "w"))
"""


def test_fingerprints_describe_the_tree_at_the_start_of_the_run_not_at_the_end(tmp_path):
    directory = script_experiment(tmp_path, SCRIPT_REWRITES_ITS_CONFIG, 30.0)
    before = fingerprint([directory / "config.toml"], directory)
    payload = execute(directory)
    assert fingerprint([directory / "config.toml"], directory) != before, "the script must have edited it"
    assert payload["fingerprints"]["config"] == before


def test_script_that_writes_the_runner_measured_wall_clock_is_refused(tmp_path):
    body = "import json, sys\njson.dump({'wall_seconds': 0.001}, open(sys.argv[2], 'w'))\n"
    directory = script_experiment(tmp_path, body, 30.0)
    with pytest.raises(ScriptFailed, match="must not write 'wall_seconds'"):
        execute(directory)
    assert not (directory / RESULTS_NAME).exists()
