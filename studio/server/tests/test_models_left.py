"""The models of the chat never stay in memory once the studio is closed, whatever closed it."""

from __future__ import annotations

import json
import os
import signal
import struct
import subprocess
import sys
import threading

import pytest
from conftest import wait_until
from studio.config import Paths
from studio.db import initialise
from test_background import free_port

from studio import background, llama

STAND_IN = """#!{python}
import http.server, sys
class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *_): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Answer).serve_forever()
"""
STUDIO_WITH_A_MODEL = """
import sys
from pathlib import Path
from studio import api, chat, cli, llama, model_file
model_file.own_template = lambda _: None
made = api.create_app
def create_app(paths, *rest, **options):
    app = made(paths, *rest, **options)
    for name in ("one.gguf", "two.gguf"):
        chat.POOL.get(paths.home / name, paths.home / "chat.txt", llama.mark_of(paths.home))
    return app
if {opens}:
    api.create_app = create_app
sys.exit(cli.main())
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_HOME", str(tmp_path))
    server = tmp_path / "llama-server"
    server.write_text(STAND_IN.format(python=sys.executable))
    server.chmod(0o755)
    monkeypatch.setenv(llama.SERVER_VARIABLE, str(server))
    monkeypatch.setattr("studio.model_file.own_template", lambda _: None)
    paths = Paths(home=tmp_path / "simulated", projects=tmp_path)
    paths.home.mkdir()
    for name in ("one.gguf", "two.gguf"):
        (paths.home / name).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    initialise(paths.database)
    yield paths
    background.stop(paths)
    for other in (paths.home, tmp_path):
        llama.end_left(other)


def opened(paths: Paths, *, with_models: bool = True) -> subprocess.Popen:
    """The studio as `background.start` runs it, in which someone has talked to two models."""
    port = free_port()
    script = paths.home / "studio.cli.py"
    script.write_text(STUDIO_WITH_A_MODEL.format(opens=with_models))
    process = subprocess.Popen(
        [sys.executable, str(script), "--simulate", "serve", "--port", str(port)], start_new_session=True
    )
    (paths.home / "server.json").write_text(json.dumps({"pid": process.pid, "port": port}))
    wait_until(lambda: background._answers(port), 20)
    return process


def in_memory(paths: Paths) -> int:
    return len(llama._marked(llama.mark_of(paths.home)))


def test_studio_stop_ends_the_models_of_the_chat(home):
    process = opened(home)
    assert in_memory(home) == 2
    threading.Thread(target=process.wait, daemon=True).start()
    assert background.stop(home) == "Stopped."
    assert in_memory(home) == 0


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_the_studio_alone_ends_them_too(home, number):
    """Nothing calls `studio/stop` when the Mac shuts down or the terminal sends the signal."""
    process = opened(home)
    os.kill(process.pid, number)
    process.wait(timeout=background.STOP_MAX_SECONDS)
    assert in_memory(home) == 0


def test_a_killed_studio_leaves_models_that_the_next_start_ends(home, tmp_path):
    another_studio = llama.LlamaServer(
        llama.binary(), home.home / "one.gguf", life_seconds=60, log=tmp_path / "a.txt", mark="studio-other"
    )
    a_job = llama.LlamaServer(llama.binary(), home.home / "one.gguf", life_seconds=60, log=tmp_path / "b.txt")
    try:
        process = opened(home)
        process.kill()
        process.wait(timeout=5)
        assert in_memory(home) == 2, "a killed process can't clean anything"
        opened_again = opened(home, with_models=False)
        assert in_memory(home) == 0
        assert another_studio.running() and a_job.running(), "only its own"
        opened_again.terminate()
        opened_again.wait(timeout=background.STOP_MAX_SECONDS)
    finally:
        another_studio.close()
        a_job.close()


def test_stopping_after_a_crash_ends_them_without_a_new_start(home):
    process = opened(home)
    process.kill()
    process.wait(timeout=5)
    assert background.stop(home) == "The studio is not running."
    assert in_memory(home) == 0


def test_two_folders_never_share_a_mark(tmp_path):
    marks = {llama.mark_of(tmp_path), llama.mark_of(tmp_path / "simulated"), llama.mark_of(tmp_path / "x")}
    assert len(marks) == 3
