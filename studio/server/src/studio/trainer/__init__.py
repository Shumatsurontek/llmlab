"""The studio talks to a trainer through this contract only. Every trainer sends the same events."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

State = Literal["starting", "running", "succeeded", "failed", "cancelled"]
FINAL_STATES = ("succeeded", "failed", "cancelled")
Kind = Literal["train", "export", "score", "inside", "activations", "benchmark", "swarm", "original"]


@dataclass(frozen=True, kw_only=True)
class Job:
    """`region`, `cores` and `memory_gb` only matter to a rented machine.
    `download_gb` is what its files weigh when bringing them here is paid.
    `app` is the name of its own app at Modal. Jobs sent before runs could train side by side shared one.
    `spec` is plain JSON. train: the model, settings, train, validation, probes, total_steps, and start when
    it goes on from a trained version.
    export: the model, method, adapter, base_gguf, tools.
    original: the model, base_gguf, tools.
    score: base_gguf, trained_gguf, server, variants, sampling.
    inside: the model, method, adapter, system, rows, shown, done.
    activations: the model, method, adapter, system, messages.
    benchmark: server, parts, tasks, subjects, and read_on_disk when its answers are too many to send.
    swarm: server, subject, agents, said, changes, seed, most_messages, most_seconds.
    """

    id: str
    kind: Kind
    gpu: str
    region: str
    cores: int
    memory_gb: int
    max_seconds: int
    download_gb: float
    spec: dict
    app: str = ""


@dataclass(frozen=True, kw_only=True)
class Update:
    """`billed_seconds` counts from the moment the machine is ours, up to its end when that is known.
    `more` says that other events are waiting, and `warning` what the person must know about the machine.
    `estimated` says that the machine's owner can't tell whether that time is paid.
    `reason` says what ended a cancelled job when no person did.
    Events: metric, sample, log, phase."""

    state: State
    cursor: int
    events: tuple[dict, ...]
    billed_seconds: float
    result: dict | None
    error: str
    more: bool = False
    warning: str = ""
    estimated: bool = False
    reason: str = ""


@dataclass(frozen=True, kw_only=True)
class Ended:
    """A machine that is confirmed to be gone, and the seconds it was ours when that is known."""

    seconds: float | None


class AnswerLost(Exception):
    """The job was sent, and whether it arrived is unknown."""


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

    def submit(self, job: Job) -> str:
        """Sends the job once. It ends in time even if this Mac is off."""
        ...

    def find(self, job: Job) -> str | None:
        """The name of a job that was sent and whose answer was lost, or nothing when it never arrived."""
        ...

    def poll(self, job: Job, call_id: str, cursor: int) -> Update: ...

    def tell(self, job: Job, asked: list[dict]) -> None:
        """What the person asks of a conversation that runs on this Mac: who joins and who leaves. It may be
        sent again, so each has a number."""
        ...

    def cancel(self, job: Job, call_id: str | None) -> Ended | None:
        """Nothing when the machine isn't confirmed to be gone."""
        ...

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None: ...

    def close(self, job: Job) -> None:
        """Takes down what only this job used to run, once it is over. Its files stay."""
        ...

    def release(self, job: Job) -> None:
        """Frees what a finished job left on the machine, once its files are here."""
        ...
