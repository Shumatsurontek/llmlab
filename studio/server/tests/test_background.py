from __future__ import annotations

import json
import os
import socket

import pytest
from studio.config import Paths
from studio.db import initialise
from studio.errors import StudioError

from studio import background


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_HOME", str(tmp_path))
    home = tmp_path / "simulated"
    home.mkdir()
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("page")
    found = Paths(home=home, projects=tmp_path)
    initialise(found.database)
    return found


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_the_server_has_its_own_session_and_stops_when_asked(paths):
    port = free_port()
    web = str(paths.home.parent / "web")
    try:
        assert f":{port}" in background.start(paths, port=port, web=web, simulate=True)
        pid = background.running(paths)["pid"]
        assert os.getsid(pid) == pid != os.getsid(0), "closing the terminal can't reach it"
        assert "Already running" in background.start(paths, port=port, web=web, simulate=True)
        assert background.running(paths)["pid"] == pid
    finally:
        assert background.stop(paths) == "Stopped."
    assert background.running(paths) is None
    assert background.stop(paths) == "The studio is not running."


def test_a_reused_process_number_is_never_stopped(paths):
    (paths.home / "server.json").write_text(json.dumps({"pid": os.getpid(), "port": 4600}))
    assert background.stop(paths) == "The studio is not running."


def test_a_port_used_by_another_program_is_refused(paths):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(StudioError, match="another program"):
            background.start(paths, port=other.getsockname()[1], web=".", simulate=True)
