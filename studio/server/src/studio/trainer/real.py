"""Sends each job to the machine the person chose: this Mac or Modal."""

from __future__ import annotations

from pathlib import Path

from studio import catalogue
from studio.trainer import Ended, Job, Update
from studio.trainer.mac import MacTrainer
from studio.trainer.modal_gpu import ModalTrainer


class RealTrainer:
    name = "real"

    def __init__(self, home: Path) -> None:
        self._machines = {"mac": MacTrainer(home), "modal": ModalTrainer(home / "studio.db")}

    def _machine(self, gpu: str) -> MacTrainer | ModalTrainer:
        return self._machines[catalogue.gpu(gpu).place]

    def account(self, job: Job) -> str:
        return catalogue.gpu(job.gpu).place

    def unavailable(self, gpu: str) -> str:
        return self._machine(gpu).unavailable()

    def interruption(self, job: Job) -> str:
        return self._machine(job.gpu).interruption(job)

    def submit(self, job: Job) -> str:
        return self._machine(job.gpu).submit(job)

    def find(self, job: Job) -> str | None:
        return self._machine(job.gpu).find(job)

    def poll(self, job: Job, call_id: str, cursor: int) -> Update:
        return self._machine(job.gpu).poll(job, call_id, cursor)

    def tell(self, job: Job, asked: list[dict]) -> None:
        self._machines["mac"].tell(job, asked)

    def cancel(self, job: Job, call_id: str | None) -> Ended | None:
        return self._machine(job.gpu).cancel(job, call_id)

    def download(self, job: Job, call_id: str, name: str, target: Path) -> None:
        self._machine(job.gpu).download(job, call_id, name, target)

    def close(self, job: Job) -> None:
        self._machine(job.gpu).close(job)

    def release(self, job: Job) -> None:
        self._machine(job.gpu).release(job)
