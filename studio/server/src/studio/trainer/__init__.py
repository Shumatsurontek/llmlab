"""The studio talks to a trainer through this contract only. Every trainer sends the same events."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

State = Literal["starting", "running", "succeeded", "failed", "cancelled"]
FINAL_STATES = ("succeeded", "failed", "cancelled")
Kind = Literal["train", "export", "score", "inside"]


@dataclass(frozen=True, kw_only=True)
class Job:
    """`download_gb` is what its files weigh when bringing them here is paid.
    `spec` is plain JSON. train: the model, settings, train, validation, probes, total_steps.
    export: the model, method, adapter, base_gguf, tools.
    score: base_gguf, trained_gguf, server, variants, sampling.
    inside: the model, method, adapter, system, rows, shown, done.
    """

    id: str
    kind: Kind
    gpu: str
    max_seconds: int
    download_gb: float
    spec: dict


@dataclass(frozen=True, kw_only=True)
class Update:
    """`billed_seconds` counts from the moment the machine is ours. Events: metric, sample, log, phase."""

    state: State
    cursor: int
    events: tuple[dict, ...]
    billed_seconds: float
    result: dict | None
    error: str


class ConnectionLost(Exception):
    """The trainer cannot be reached right now. The job itself may be fine."""


class Trainer(Protocol):
    name: Literal["real", "fake"]

    def account(self, job: Job) -> str:
        """The ledger account that pays for this job."""
        ...

    def unavailable(self, gpu: str) -> str:
        """Why this machine can't take a job now, or an empty text."""
        ...

    def interruption(self, job: Job) -> str:
        """Why a running job must stop now, or an empty text."""
        ...

    def submit(self, job: Job) -> str: ...

    def poll(self, job: Job, call_id: str, cursor: int) -> Update: ...

    def cancel(self, job: Job, call_id: str | None) -> bool:
        """True only when the machine is confirmed to be gone."""
        ...

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None: ...

    def release(self, job: Job) -> None:
        """Frees what a finished job left on the machine, once its files are here."""
        ...
