from __future__ import annotations

import pytest
from studio.errors import StepFailed
from studio.power import Gate, cannot_go_on, cannot_start


def power(source: str, percent: int) -> str:
    return f"Now drawing from '{source}'\n -InternalBattery-0 (id=1)\t{percent}%; charging; present: true\n"


@pytest.mark.parametrize(
    ("text", "refused"),
    [
        (power("AC Power", 25), ""),
        (power("AC Power", 24), "24%"),
        (power("Battery Power", 90), "Plug it in"),
        ("Now drawing from 'AC Power'\n", ""),
    ],
)
def test_a_job_starts_only_on_mains_and_from_25_percent(text, refused):
    assert (refused in cannot_start(text)) if refused else cannot_start(text) == ""


@pytest.mark.parametrize(("percent", "stopped"), [(16, False), (15, True), (3, True)])
def test_a_running_job_stops_at_15_percent(percent, stopped):
    assert bool(cannot_go_on(power("AC Power", percent))) is stopped


class Mac:
    """Replays battery readings and keeps what the job said."""

    def __init__(self, *readings: str) -> None:
        self.readings, self.said = iter(readings), []

    def look(self) -> str:
        return next(self.readings)

    def send(self, kind: str, **payload) -> None:
        self.said.append(payload["name"])


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("studio.power.REST_POLL_SECONDS", 0)
    monkeypatch.setattr("studio.power.BATTERY_CHECK_SECONDS", 0)


def test_scoring_pauses_at_12_percent_and_continues_at_20():
    mac = Mac(*(power("AC Power", level) for level in (13, 12, 13, 19, 20)))
    gate = Gate(mac.send, mac.look)
    gate.phase("Judging")
    gate.wait()
    assert mac.said == ["Judging"]
    gate.wait()
    assert mac.said[1:] == ["Paused to charge: 12%. It continues by itself on mains, at 20%.", "Judging"]
    assert next(mac.readings, None) is None


def test_scoring_never_runs_on_battery_whatever_its_charge():
    mac = Mac(power("Battery Power", 90), power("Battery Power", 89), power("AC Power", 88))
    Gate(mac.send, mac.look).wait()
    assert next(mac.readings, None) is None


def test_scoring_gives_up_after_its_longest_pause(monkeypatch):
    monkeypatch.setattr("studio.power.REST_MAX_SECONDS", 0)
    gate = Gate(lambda *_, **__: None, lambda: power("AC Power", 5))
    for _ in range(2):
        with pytest.raises(StepFailed, match="Plug the Mac in"):
            gate.wait()
