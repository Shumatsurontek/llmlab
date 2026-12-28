"""The rows read from public datasets, kept on this Mac by revision: a studio that starts again opens them
without another download. The least used go first, so that the folder stays under its limit."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path

from studio.limits import HUB_KEPT_BYTES

VERSION = 1
FAST = 1


def once(folder: Path | None, asked: list, read: Callable[[], dict]) -> dict:
    """What `read` gives, from this Mac when it was already read. `asked` names it, with its revision."""
    if folder is None:
        return read()
    key = hashlib.sha256(json.dumps([VERSION, *asked]).encode()).hexdigest()[:32]
    file = folder / f"{key}.json.gz"
    held = _load(file)
    if held is None:
        held = read()
        _keep(file, held)
    return held


def _load(file: Path) -> dict | None:
    """Nothing when it isn't there, or when the file is damaged: it is then read again."""
    try:
        held = json.loads(gzip.decompress(file.read_bytes()))
        os.utime(file)
    except FileNotFoundError:
        return None
    except (EOFError, gzip.BadGzipFile, zlib.error, ValueError):
        file.unlink(missing_ok=True)
        return None
    return held


def _keep(file: Path, held: dict) -> None:
    """Not kept when a value, such as a date or an image, would come back as something else."""
    try:
        said = json.dumps(held, ensure_ascii=False)
    except TypeError:
        return
    if json.loads(said) != held:
        return
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = file.with_suffix(f".{uuid.uuid4().hex}.part")
    try:
        partial.write_bytes(gzip.compress(said.encode(), FAST))
        partial.replace(file)
    finally:
        partial.unlink(missing_ok=True)
    _make_room(file.parent)


def _make_room(folder: Path) -> None:
    held = [(one, one.stat()) for one in folder.glob("*.json.gz")]
    total = 0
    for one, told in sorted(held, key=lambda entry: entry[1].st_mtime, reverse=True):
        total += told.st_size
        if total > HUB_KEPT_BYTES:
            one.unlink(missing_ok=True)
