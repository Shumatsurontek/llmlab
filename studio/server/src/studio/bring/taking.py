"""How far the studio is with the dataset it takes, and the way to stop. Nothing is kept before the end."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager

from studio import hub
from studio.errors import Refused

MOST_REMEMBERED = 20
UNFOLLOWED_SECONDS = 150
MOST_SECONDS = 900
_lock = threading.Lock()
_held: OrderedDict[str, dict] = OrderedDict()


class Stopped(Refused):
    """The person stopped it, or nobody follows it any more."""


def _new() -> dict:
    return {"done": 0, "of": 0, "stopped": False, "began": time.monotonic(), "looked": time.monotonic()}


def look(ticket: str) -> dict:
    """The page asks this again and again while it is open. A hidden page only does so once a minute."""
    with _lock:
        held = _held.get(ticket)
        if held:
            held["looked"] = time.monotonic()
        return {"done": held["done"], "of": held["of"]} if held else {"done": 0, "of": 0}


def stop(ticket: str) -> None:
    with _lock:
        _held.setdefault(ticket, _new())["stopped"] = True


def _why_stop(held: dict) -> str:
    if held["stopped"]:
        return "Stopped."
    if time.monotonic() - held["looked"] > UNFOLLOWED_SECONDS:
        return "Its page was closed."
    if time.monotonic() - held["began"] > MOST_SECONDS:
        return f"It took over {MOST_SECONDS // 60} minutes. Take fewer examples."
    return ""


@contextmanager
def followed(ticket: str) -> Iterator[None]:
    """Counts the parts of the files as they are read. The reading ends at the next part after a stop."""
    with _lock:
        _held.setdefault(ticket, _new())
        while len(_held) > MOST_REMEMBERED:
            _held.popitem(last=False)

    def told(done: int, of: int) -> None:
        with _lock:
            held = _held.get(ticket)
            why = _why_stop(held) if held else "Its page was closed."
            if why:
                raise Stopped(why)
            held.update(done=done, of=of)

    before = hub.progress.set(told)
    try:
        yield
    finally:
        hub.progress.reset(before)


def check() -> None:
    """Called once more just before anything is written."""
    told = hub.progress.get()
    if told is not None:
        told(1, 1)
