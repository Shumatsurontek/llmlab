"""Runs `claude -p` as a pure function: a prompt in, an object that matches a schema out."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from studio.config import PREVIEW_OFF, previewing
from studio.db import dumps
from studio.errors import Refused, StepFailed, Stopped
from studio.limits import CLAUDE_MAX_TURNS, CLAUDE_STATUS_SECONDS
from studio.process import signal_group

BINARY_VARIABLE = "STUDIO_CLAUDE"
CONFIG_VARIABLE = "CLAUDE_CONFIG_DIR"
KEPT_VARIABLES = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "SHELL")
WAIT_SLICE_SECONDS = 0.5
KILL_GRACE_SECONDS = 5
STDERR_CHARS = 400
MODELS = ("claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-5-6")


@dataclass(frozen=True, kw_only=True)
class Reply:
    data: dict
    model: str
    cost_usd: float
    turns: int
    seconds: float


class ClaudeFailed(StepFailed):
    def __init__(self, message: str, cost_usd: float) -> None:
        super().__init__(message)
        self.cost_usd = cost_usd


def is_replaced() -> bool:
    return bool(os.environ.get(BINARY_VARIABLE))


def binary() -> str:
    path = os.environ.get(BINARY_VARIABLE) or shutil.which("claude")
    if path is None:
        raise StepFailed("Claude Code is not installed: the `claude` command was not found")
    return path


def environment(config_dir: str) -> dict[str, str]:
    kept = {name: os.environ[name] for name in KEPT_VARIABLES if name in os.environ}
    if config_dir:
        kept[CONFIG_VARIABLE] = str(Path(config_dir).expanduser())
    return kept


def command(*, model: str, system: str, schema: dict, max_usd: float) -> list[str]:
    return [
        binary(),
        "--print",
        "--model",
        model,
        "--system-prompt",
        system,
        "--json-schema",
        dumps(schema),
        "--max-budget-usd",
        f"{max_usd:.2f}",
        "--output-format",
        "stream-json",
        "--verbose",
        "--effort",
        "low",
        "--tools",
        "",
        "--safe-mode",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-chrome",
        "--no-session-persistence",
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
    ]


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    signal_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        signal_group(process.pid, signal.SIGKILL)
        process.wait(timeout=KILL_GRACE_SECONDS)


def ask(
    *,
    prompt: str,
    system: str,
    schema: dict,
    model: str,
    config_dir: str,
    max_usd: float,
    max_seconds: int,
    should_stop: Callable[[], bool],
) -> Reply:
    """One bounded call. An interrupted call is charged at its ceiling, because its real cost is unknown."""
    if previewing():
        raise Refused(PREVIEW_OFF)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="studio-claude-") as empty:
        process = subprocess.Popen(
            command(model=model, system=system, schema=schema, max_usd=max_usd),
            cwd=empty,
            env=environment(config_dir),
            start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        try:
            process.stdin.write(prompt.encode())
            process.stdin.close()
            result, turns, used_model = _read(process, started, max_seconds, max_usd, should_stop, model)
            process.wait(timeout=KILL_GRACE_SECONDS)
        finally:
            _terminate(process)
        if result is None:
            detail = process.stderr.read().decode(errors="replace").strip()[-STDERR_CHARS:]
            raise ClaudeFailed(f"Claude ended without an answer. {detail}".strip(), max_usd)
    cost = float(result.get("total_cost_usd") or 0.0)
    data = result.get("structured_output")
    if result.get("is_error") or not isinstance(data, dict):
        detail = str(result.get("result") or result.get("subtype") or "no structured answer")[:STDERR_CHARS]
        raise ClaudeFailed(f"Claude could not answer: {detail}", cost)
    return Reply(data=data, model=used_model, cost_usd=cost, turns=turns, seconds=time.monotonic() - started)


def _read(process, started, max_seconds, max_usd, should_stop, model) -> tuple[dict | None, int, str]:
    messages: set[str] = set()
    pending = b""
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            if should_stop():
                raise Stopped("You stopped the run while Claude was working")
            if time.monotonic() - started > max_seconds:
                raise ClaudeFailed(f"Claude took more than {max_seconds} seconds", max_usd)
            if not selector.select(timeout=WAIT_SLICE_SECONDS):
                continue
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                return None, len(messages), model
            *lines, pending = (pending + chunk).split(b"\n")
            for line in filter(None, lines):
                event = json.loads(line)
                if event.get("type") == "assistant":
                    messages.add(event["message"]["id"])
                    model = event["message"].get("model") or model
                    if len(messages) > CLAUDE_MAX_TURNS:
                        raise ClaudeFailed(f"Claude passed {CLAUDE_MAX_TURNS} turns", max_usd)
                if event.get("type") == "result":
                    return event, len(messages), model


def account(config_dir: str) -> dict:
    """Read live for display. The caller must not store it."""
    if previewing():
        return {"signed_in": False, "email": "", "plan": "", "error": PREVIEW_OFF}
    try:
        done = subprocess.run(
            [binary(), "auth", "status", "--json"],
            env=environment(config_dir),
            capture_output=True,
            timeout=CLAUDE_STATUS_SECONDS,
            check=False,
            cwd=tempfile.gettempdir(),
        )
        status = json.loads(done.stdout)
    except (StepFailed, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        return {"signed_in": False, "email": "", "plan": "", "error": str(error)[:STDERR_CHARS]}
    return {
        "signed_in": bool(status.get("loggedIn")),
        "email": status.get("email") or "",
        "plan": status.get("subscriptionType") or "",
        "error": "",
    }
