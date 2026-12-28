"""One model opens at a time, and a newcomer that can't open never ends the conversation."""

from __future__ import annotations

import subprocess
import time

from studio.swarms import group
from studio.trainer import swarm_job


class Model:
    def close(self) -> None:
        """Nothing was opened."""


def agent(name: str) -> dict:
    looks = {"id": name, "name": name, "animal": "hare", "color": "blue", "character": "Calm."}
    return {**looks, "way": "words", "system": "", "file": name, "memory_gb": 1.0}


def talking(tmp_path) -> tuple[swarm_job.OpenModels, swarm_job.Group, list[dict]]:
    agents, told = group.started([agent("Otto"), agent("Mira")]), []
    models = swarm_job.OpenModels({"server": "", "mark": ""}, tmp_path, life_seconds=5)
    models._open = {one["file"]: Model() for one in agents}
    models.settle(agents)
    talk = swarm_job.Talk(swarm_job._agents(agents), "Tea?", [], seed=1, write=None, changes=[])
    return models, swarm_job.Group(talk, agents, models, lambda _, **event: told.append(event)), told


def joins(number: int, name: str) -> dict:
    return {"number": number, "joins": agent(name), "leaves": None, "undoes": None}


def test_newcomers_taken_back_quickly_never_open_together(tmp_path, monkeypatch):
    models, those, _ = talking(tmp_path)
    opening, most = [], []

    def open_one(*_) -> Model:
        opening.append(1)
        most.append(len(opening))
        time.sleep(0.2)
        opening.pop()
        return Model()

    monkeypatch.setattr(group, "free_gb", lambda: 9.0)
    monkeypatch.setattr(models, "_server", open_one)
    asked = []
    for place in range(4):
        asked.append(joins(len(asked), f"New{place}"))
        those.look_ahead(asked)
        asked.append({"number": len(asked), "joins": None, "leaves": None, "undoes": len(asked) - 1})
        those.look_ahead(asked)
    models.close()
    assert max(most) == 1
    assert not opening


def test_a_newcomer_whose_memory_cant_be_read_stays_out_and_the_others_go_on(tmp_path, monkeypatch):
    models, those, told = talking(tmp_path)

    def broken() -> float:
        raise subprocess.TimeoutExpired("vm_stat", 5)

    monkeypatch.setattr(group, "free_gb", broken)
    asked = [joins(0, "Juno")]
    those.look_ahead(asked)
    models._opening["Juno"].wait()
    those.change(asked)
    assert told[0]["status"] == "refused" and "Juno could not join" in told[0]["reason"]
    assert set(models._open) == {"Otto", "Mira"}


def test_a_newcomer_that_does_not_fit_keeps_its_own_words(tmp_path, monkeypatch):
    models, those, told = talking(tmp_path)
    monkeypatch.setattr(group, "free_gb", lambda: 0.5)
    asked = [joins(0, "Juno")]
    those.look_ahead(asked)
    models._opening["Juno"].wait()
    those.change(asked)
    assert told[0]["reason"].startswith("Juno needs 1.0 GB")
