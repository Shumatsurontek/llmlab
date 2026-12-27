"""Finds new examples that repeat a test message in other words or languages, without leaving the Mac."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from studio import llama, measure, power
from studio.db import dumps
from studio.errors import Stopped
from studio.limits import COPY_CHECK_MAX_SECONDS
from studio.projects import Project

FIND = """Numbered messages:
{messages}

New message: {new}

Which numbered message asks or says the same thing as the new message, even in other words or another \
language? A shared topic is not enough. Answer with its number, or 0 when there is none."""
CONFIRM = """Message A: {new}
Message B: {old}

Do both messages ask or say the same thing, so that one right answer fits both? \
Different numbers, places, people or objects mean no. Answer yes or no."""
YES_NO = 'root ::= "yes" | "no"'


def find(
    project: Project,
    new: list[str],
    *,
    folder: Path,
    mark: str,
    send: Callable[..., None],
    progress: Callable[[int], None],
    should_stop: Callable[[], bool],
) -> list[str]:
    """For each new message, the test message it repeats, or an empty text. A stop keeps what is found."""
    tests = list(dict.fromkeys(project.test_prompts()))
    kept = (
        folder / f"copy-check-{hashlib.sha256(dumps([FIND, CONFIRM, tests]).encode()).hexdigest()[:12]}.json"
    )
    found: dict[str, str] = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else {}
    left = [message for message in dict.fromkeys(new) if message not in found]
    if not left:
        return [found[message] for message in new]
    gate = power.Gate(send)
    gate.wait()
    messages = "\n".join(f"{number}. {text}" for number, text in enumerate(tests, 1))
    numbers = "root ::= " + " | ".join(f'"{number}"' for number in range(len(tests), -1, -1))
    server = llama.LlamaServer(
        llama.binary(),
        measure.require_judge(project.judge),
        life_seconds=COPY_CHECK_MAX_SECONDS,
        log=folder / "copy-check.txt",
        mark=mark,
    )

    def read(message: str) -> str:
        number = int(server.pick(FIND.format(messages=messages, new=message), numbers))
        if number == 0:
            return ""
        old = tests[number - 1]
        return old if server.pick(CONFIRM.format(new=message, old=old), YES_NO) == "yes" else ""

    try:
        with ThreadPoolExecutor(llama.PARALLEL) as pool:
            for start in range(0, len(left), llama.PARALLEL):
                if should_stop():
                    raise Stopped("You stopped the run")
                gate.wait()
                part = left[start : start + llama.PARALLEL]
                found.update(zip(part, pool.map(read, part), strict=True))
                kept.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
                progress(len(new) - len(left) + start + len(part))
    finally:
        server.close()
    return [found[message] for message in new]
