"""What the battery allows. A small charger can't feed a Mac at full load, so long jobs rest and charge."""

from __future__ import annotations

import math
import re
import subprocess
import threading
import time
from collections.abc import Callable

from studio.errors import StepFailed
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    PAUSE_BATTERY_PERCENT,
    REST_MAX_SECONDS,
    RESUME_BATTERY_PERCENT,
    START_BATTERY_PERCENT,
    STOP_BATTERY_PERCENT,
)

READ_SECONDS = 5
REST_POLL_SECONDS = 20
PERCENT = re.compile(r"(\d+)%")


def read() -> str:
    command = ["/usr/bin/pmset", "-g", "batt"]
    return subprocess.run(command, capture_output=True, text=True, timeout=READ_SECONDS, check=True).stdout


def percent(text: str) -> int | None:
    """`text` is the output of `pmset -g batt`. A Mac without a battery reports no percentage."""
    found = PERCENT.search(text)
    return None if found is None else int(found[1])


def cannot_start(text: str) -> str:
    charge = percent(text)
    if charge is None:
        return ""
    if "AC Power" not in text:
        return "The Mac runs on its battery. Plug it in first."
    if charge < START_BATTERY_PERCENT:
        return f"The battery is at {charge}%. This starts from {START_BATTERY_PERCENT}%, on mains."
    return ""


def cannot_go_on(text: str) -> str:
    charge = percent(text)
    if charge is None or charge > STOP_BATTERY_PERCENT:
        return ""
    return f"The battery fell to {charge}%, so the studio stopped the job. Charge the Mac, then resume."


def must_pause(text: str) -> bool:
    charge = percent(text)
    return charge is not None and ("AC Power" not in text or charge <= PAUSE_BATTERY_PERCENT)


def can_resume(text: str) -> bool:
    charge = percent(text)
    return charge is None or ("AC Power" in text and charge >= RESUME_BATTERY_PERCENT)


class Gate:
    """Long jobs pass here before each answer. It holds them while the Mac charges, and counts that time."""

    def __init__(self, send: Callable[..., None], look: Callable[[], str] = read) -> None:
        self._send, self._look, self._lock = send, look, threading.Lock()
        self._read_at, self._phase, self._gave_up = -math.inf, "", False
        self.paused_seconds = 0.0

    def phase(self, name: str) -> None:
        self._phase = name
        self._send("phase", name=name)

    def wait(self) -> None:
        with self._lock:
            if self._gave_up:
                raise StepFailed("The battery stayed too low. Plug the Mac in, then resume.")
            if time.monotonic() - self._read_at < BATTERY_CHECK_SECONDS:
                return
            text, self._read_at = self._look(), time.monotonic()
            if must_pause(text):
                self._hold(text)

    def _hold(self, text: str) -> None:
        started = time.monotonic()
        self._send(
            "phase",
            name=f"Paused to charge: {percent(text)}%. "
            f"It continues by itself on mains, at {RESUME_BATTERY_PERCENT}%.",
        )
        while not can_resume(text):
            if time.monotonic() - started > REST_MAX_SECONDS:
                self._gave_up = True
                raise StepFailed("The battery stayed too low. Plug the Mac in, then resume.")
            time.sleep(REST_POLL_SECONDS)
            text = self._look()
        self._read_at = time.monotonic()
        self.paused_seconds += self._read_at - started
        if self._phase:
            self._send("phase", name=self._phase)
