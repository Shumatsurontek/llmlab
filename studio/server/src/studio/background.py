"""The page's server as a process of its own: it outlives the terminal or the app that started it."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from studio import llama
from studio.config import Paths
from studio.db import session
from studio.errors import StudioError

START_MAX_SECONDS = 30
STOP_MAX_SECONDS = 15
POLL_SECONDS = 0.2
ANSWER_SECONDS = 2
LOG_MAX_BYTES = 5_000_000
LOG_SHOWN_LINES = 15
HOST = "127.0.0.1"


def log_file(paths: Paths) -> Path:
    return paths.home / "server.log"


def _state_file(paths: Paths) -> Path:
    return paths.home / "server.json"


def _is_ours(pid: int, port: int) -> bool:
    """The system reuses process numbers, so a number alone never proves that it is the studio."""
    found = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False, timeout=5
    )
    return "studio" in found.stdout and f"serve --port {port}" in found.stdout


def running(paths: Paths) -> dict | None:
    """The server started here that is still alive."""
    try:
        state = json.loads(_state_file(paths).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return state if _is_ours(state["pid"], state["port"]) else None


def _answers(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/studio", timeout=ANSWER_SECONDS) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _taken(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex((HOST, port)) == 0


def _tail(path: Path) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_SHOWN_LINES:])


def start(paths: Paths, *, port: int, web: str, simulate: bool) -> str:
    known = running(paths)
    if known is not None:
        return f"Already running: http://{HOST}:{known['port']}"
    if _taken(port):
        another = 'make start ARGS="--port 4610"'
        raise StudioError(f"Port {port} is used by another program. Choose another one: {another}")
    log = log_file(paths)
    if log.is_file() and log.stat().st_size > LOG_MAX_BYTES:
        log.replace(log.with_suffix(".old.log"))
    command = [sys.executable, "-m", "studio.cli", *(["--simulate"] if simulate else [])]
    command += ["serve", "--port", str(port), "--web", str(Path(web).resolve())]
    with log.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=paths.home,
            start_new_session=True,
        )
    _state_file(paths).write_text(json.dumps({"pid": process.pid, "port": port}), encoding="utf-8")
    limit = time.monotonic() + START_MAX_SECONDS
    while time.monotonic() < limit:
        if process.poll() is not None:
            raise StudioError(f"The studio did not start. The end of {log}:\n{_tail(log)}")
        if _answers(port):
            stopping = "make stop ARGS=--simulate" if simulate else "make stop"
            return f"Studio: http://{HOST}:{port}\nIt keeps running. Stop it with: {stopping}\nLog: {log}"
        time.sleep(POLL_SECONDS)
    os.kill(process.pid, signal.SIGTERM)
    raise StudioError(
        f"The studio did not answer after {START_MAX_SECONDS} s. The end of {log}:\n{_tail(log)}"
    )


def stop(paths: Paths) -> str:
    """Closes the page's server only. A job in progress is a process of its own and goes on."""
    known = running(paths)
    if known is None:
        _state_file(paths).unlink(missing_ok=True)
        llama.end_left(paths.home)
        return "The studio is not running."
    os.kill(known["pid"], signal.SIGTERM)
    limit = time.monotonic() + STOP_MAX_SECONDS
    while _is_ours(known["pid"], known["port"]):
        if time.monotonic() > limit:
            raise StudioError(
                f"The studio (process {known['pid']}) is still running after {STOP_MAX_SECONDS} s"
            )
        time.sleep(POLL_SECONDS)
    _state_file(paths).unlink(missing_ok=True)
    llama.end_left(paths.home)
    with session(paths.database) as connection:
        busy = connection.execute("SELECT 1 FROM pipelines WHERE status = 'running'").fetchone()
        talking = connection.execute("SELECT 1 FROM conversations WHERE status = 'running'").fetchone()
    left = " A run is in progress: its job goes on, up to its time limit. make start takes it back."
    models = " A conversation goes on, with its models in memory, up to its limit. make start shows it again."
    return "Stopped." + (left if busy else "") + (models if talking else "")
