"""Command line: `llmlab run <experiment-dir>`, `llmlab queue status`, `llmlab index`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llmlab import gpu_queue
from llmlab.config import ConfigError
from llmlab.data.text import DatasetError
from llmlab.run import (
    RESULTS_NAME,
    ExperimentMismatch,
    HumanLaunchRequired,
    ResultsExist,
    ScriptFailed,
    run_experiment,
)
from llmlab.runtime import DeviceUnavailable, repo_root
from llmlab.train import EnvelopeExceeded, TrainingDiverged

EXIT_OK = 0
EXIT_BLOCKED = 2
OPERATING_ERRORS = (
    ConfigError,
    DatasetError,
    DeviceUnavailable,
    EnvelopeExceeded,
    ExperimentMismatch,
    FileNotFoundError,
    HumanLaunchRequired,
    ResultsExist,
    ScriptFailed,
    TrainingDiverged,
    gpu_queue.QueueTimeout,
)


def _run(args: argparse.Namespace) -> int:
    experiment_dir = Path(args.experiment).resolve()
    payload = run_experiment(
        experiment_dir,
        repo_root(experiment_dir),
        gpu_queue.QUEUE_WAIT_MAX_SECONDS,
        gpu_queue.QUEUE_POLL_SECONDS,
        sys.stderr,
    )
    runs = payload["runs"]
    if len(runs) == 1:
        print(json.dumps(runs[0]["metrics"], indent=2))
    else:
        print(f"{len(runs)} runs written to {experiment_dir / RESULTS_NAME}")
    return EXIT_OK


def _queue_status(_: argparse.Namespace) -> int:
    print(gpu_queue.status())
    return EXIT_OK


def _index(_: argparse.Namespace) -> int:
    root = repo_root(Path.cwd())
    print("| experiment | kind | runs | best run | val bits/byte | wall (s) |")
    print("|---|---|---|---|---|---|")
    for directory in sorted(path for path in (root / "experiments").iterdir() if path.is_dir()):
        results = directory / RESULTS_NAME
        if not results.is_file():
            print(f"| {directory.name} | | not run | | | |")
            continue
        payload = json.loads(results.read_text())
        runs = payload["runs"]
        wall = sum(run["metrics"]["wall_seconds"] for run in runs)
        scored = [run for run in runs if "val_bits_per_byte" in run["metrics"]]
        if not scored:
            print(f"| {directory.name} | {payload['kind']} | {len(runs)} | | | {wall:.1f} |")
            continue
        best = min(scored, key=lambda run: run["metrics"]["val_bits_per_byte"])
        print(
            f"| {directory.name} | {payload['kind']} | {len(runs)} | {best['name']} | "
            f"{best['metrics']['val_bits_per_byte']:.4f} | {wall:.1f} |"
        )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmlab")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one experiment directory and write its results.json once")
    run.add_argument("experiment")
    run.set_defaults(handler=_run)
    queue = commands.add_parser("queue", help="machine-wide accelerator slot")
    queue_commands = queue.add_subparsers(dest="queue_command", required=True)
    queue_commands.add_parser("status").set_defaults(handler=_queue_status)
    commands.add_parser("index", help="print the experiment table").set_defaults(handler=_index)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except OPERATING_ERRORS as error:
        print(f"blocked: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())
