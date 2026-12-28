import json
import os
import signal
import subprocess
import sys
import uuid

import pytest
from conftest import wait_until
from studio.config import Paths
from studio.db import initialise
from studio.swarms import group, models
from studio.trainer.local import ASKED_NAME
from test_models_left import opened

from studio import llama

OF_THIS_RUN = uuid.uuid4().hex[:6]
SHORT, ALIVE, KILLED = (f"{name}-{OF_THIS_RUN}" for name in ("short", "alive", "killed"))
STAND_IN = """#!{python}
import http.server, json, random, sys, time
if "slow.gguf" in " ".join(sys.argv): time.sleep(30)
if "late.gguf" in " ".join(sys.argv): time.sleep(4)
class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200); self.end_headers()
        words = " ".join("".join(random.choices("bdfglmnprstvaeiou", k=6)) for _ in range(6))
        told = {{"prompt": "x", "content": words, "stop": True, "stop_type": "eos"}}
        streamed = self.path == "/completion"
        self.wfile.write(("data: " * streamed + json.dumps(told) + "\\n").encode())
    def log_message(self, *_): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Answer).serve_forever()
"""
JOB = """
from studio import model_file
from studio.llama import LlamaServer
from studio.power import Gate
from studio.trainer import swarm_job
from studio.trainer.answering import run
model_file.own_template = lambda _: None
LlamaServer.warm_up = Gate.wait = lambda _: None
run(swarm_job.talk)
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr("studio.model_file.own_template", lambda _: None)
    server = tmp_path / "llama-server"
    server.write_text(STAND_IN.format(python=sys.executable))
    server.chmod(0o755)
    monkeypatch.setenv(llama.SERVER_VARIABLE, str(server))
    paths = Paths(home=tmp_path / "simulated", projects=tmp_path)
    (paths.home / "jobs").mkdir(parents=True)
    initialise(paths.database)
    return paths


def agent(home, name: str, file: str = "", animal: str = "hare") -> dict:
    looks = {"id": name.lower(), "name": name, "animal": animal, "color": "blue", "character": "Calm."}
    model = {"file": str(home.home / f"{file or name}.gguf"), "memory_gb": 0.0}
    return {**looks, "way": "words", "system": "", **model}


@pytest.fixture
def talking(home):
    """A conversation between two agents as the real job runs it, in a process of its own."""
    started = []

    def begin(job_id: str, most_messages: int = 200) -> subprocess.Popen:
        folder = home.home / "jobs" / job_id
        folder.mkdir()
        agents = [agent(home, name) for name in ("Otto", "Mira")]
        spec = {
            **{
                "server": llama.binary(),
                "mark": models.mark(job_id),
                "subject": "Tea?",
                "said": [],
                "changes": [],
                "seed": 1,
            },
            **{"agents": group.started(agents)},
            **{"most_messages": most_messages, "most_seconds": 60},
        }
        (folder / "job.json").write_text(json.dumps({"max_seconds": 60, "spec": spec}))
        script = home.home / "studio.trainer.swarm_job.py"
        script.write_text(JOB)
        with (folder / "output.txt").open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, str(script), str(folder)],
                start_new_session=True,
                stdout=output,
                stderr=output,
            )
        started.append((process, job_id))
        return process

    yield begin
    for process, job_id in started:
        process.kill()
        process.wait(timeout=5)
        for pid in in_memory(job_id):
            os.kill(pid, signal.SIGKILL)


def in_memory(job_id: str) -> list[int]:
    return llama._marked(models.mark(job_id))


def spoke(home, job_id: str) -> int:
    events = home.home / "jobs" / job_id / "events.jsonl"
    return events.read_text().count('"message"') if events.is_file() else 0


def test_a_conversation_closes_its_own_models_at_its_end(home, talking):
    process = talking(SHORT, most_messages=1)
    wait_until(lambda: len(in_memory(SHORT)) == 2, 20)
    assert process.wait(timeout=20) == 0, (home.home / "jobs" / SHORT / "output.txt").read_text()
    assert in_memory(SHORT) == []


def test_a_studio_that_starts_again_leaves_a_living_conversation_its_models(home, talking):
    talking(ALIVE)
    wait_until(lambda: spoke(home, ALIVE) >= 1, 20)
    assert all(llama.mark_in(command) != llama.mark_of(home.home) for command in llama.commands().values())
    studio = opened(home, with_models=False)
    try:
        assert len(in_memory(ALIVE)) == 2
        before = spoke(home, ALIVE)
        wait_until(lambda: spoke(home, ALIVE) > before, 20)
    finally:
        studio.terminate()
        studio.wait(timeout=15)
    assert len(in_memory(ALIVE)) == 2, "closing the studio doesn't end them either"


def test_the_next_start_ends_the_models_of_a_killed_conversation_and_no_others(home, talking, tmp_path):
    killed, _ = talking(KILLED), talking(ALIVE)
    wait_until(lambda: spoke(home, KILLED) >= 1 and spoke(home, ALIVE) >= 1, 20)
    others = [
        llama.LlamaServer(
            llama.binary(), tmp_path / "a.gguf", life_seconds=60, log=tmp_path / f"{place}", mark=mark
        )
        for place, mark in enumerate(("", models.mark("of-another-studio"), "studio-other"))
    ]
    try:
        killed.kill()
        killed.wait(timeout=5)
        assert len(in_memory(KILLED)) == 2, "a killed job can't clean anything"
        studio = opened(home, with_models=False)
        assert in_memory(KILLED) == []
        assert len(in_memory(ALIVE)) == 2
        assert all(one.running() for one in others)
        studio.terminate()
        studio.wait(timeout=15)
    finally:
        for one in others:
            one.close()


# Agents that join and leave


def tell(home, job_id: str, *asked: dict) -> None:
    nothing = {"joins": None, "leaves": None, "undoes": None}
    listed = [{"number": number, **nothing, **what} for number, what in enumerate(asked)]
    partial = home.home / "jobs" / job_id / "partial"
    partial.write_text(json.dumps(listed))
    partial.replace(home.home / "jobs" / job_id / ASKED_NAME)


def made(home, job_id: str) -> list[dict]:
    events = (home.home / "jobs" / job_id / "events.jsonl").read_text().splitlines()
    return [one for one in map(json.loads, events) if one["type"] == "change"]


def files_open(job_id: str) -> list[str]:
    """The model file of each server of this job, by name."""
    found = llama.commands()
    return sorted(
        found[pid].split(" -m ")[1].split(" --host")[0].rsplit("/", 1)[-1] for pid in in_memory(job_id)
    )


def test_a_newcomer_opens_its_model_and_one_that_leaves_frees_its_own_unless_it_is_shared(home, talking):
    job_id = f"moves-{OF_THIS_RUN}"
    process = talking(job_id)
    wait_until(lambda: spoke(home, job_id) >= 1, 20)
    both = ["Mira.gguf", "Otto.gguf"]
    assert files_open(job_id) == both
    asked = [{"joins": agent(home, "Juno")}, {"joins": agent(home, "Pip", file="Otto")}]
    tell(home, job_id, *asked)
    wait_until(lambda: len(made(home, job_id)) == 2, 20)
    assert files_open(job_id) == ["Juno.gguf", *both], "the same file opens once"
    asked += [{"leaves": "otto"}, {"leaves": "juno"}]
    tell(home, job_id, *asked)
    wait_until(lambda: len(made(home, job_id)) == 4, 20)
    assert all(one["status"] == "done" for one in made(home, job_id))
    assert files_open(job_id) == both, "Pip still talks with the file of Otto"
    process.terminate()
    process.wait(timeout=10)


def test_a_job_killed_while_a_newcomer_wakes_up_leaves_no_model_behind(home, talking):
    job_id = f"waking-{OF_THIS_RUN}"
    process = talking(job_id)
    wait_until(lambda: spoke(home, job_id) >= 1, 20)
    tell(home, job_id, {"joins": agent(home, "slow")})
    wait_until(lambda: len(in_memory(job_id)) == 3, 20)
    before = spoke(home, job_id)
    wait_until(lambda: spoke(home, job_id) > before, 20)
    assert made(home, job_id) == [], "the others talk while its model opens"
    process.kill()
    process.wait(timeout=5)
    assert len(in_memory(job_id)) == 3
    assert models.end_dead(home.home) == 3
    assert in_memory(job_id) == []


def test_a_newcomer_taken_back_while_its_model_opens_leaves_none(home, talking):
    job_id = f"undone-{OF_THIS_RUN}"
    process = talking(job_id, most_messages=4)
    wait_until(lambda: spoke(home, job_id) >= 1, 20)
    asked = [{"joins": agent(home, "late")}]
    tell(home, job_id, *asked)
    wait_until(lambda: len(in_memory(job_id)) == 3, 20)
    tell(home, job_id, *asked, {"undoes": 0})
    wait_until(lambda: len(made(home, job_id)) == 2, 20)
    assert [one["status"] for one in made(home, job_id)] == ["withdrawn", "done"]
    assert process.wait(timeout=60) == 0, (home.home / "jobs" / job_id / "output.txt").read_text()
    assert in_memory(job_id) == []
