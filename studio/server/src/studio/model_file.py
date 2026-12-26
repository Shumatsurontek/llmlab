"""Reads the chat template of a GGUF, and writes the same model with a default system prompt in it."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

from studio.errors import StudioError

MAGIC = b"GGUF"
VERSION = 3
TEMPLATE = "tokenizer.chat_template"
ALIGNMENT = "general.alignment"
DEFAULT_ALIGNMENT = 32
STRING, ARRAY, UINT32 = 8, 9, 4
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
MOST_ENTRIES = 4096
MOST_ITEMS = 4_000_000
MOST_STRING_BYTES = 8_000_000
COPY_BYTES = 16 * 1024 * 1024
SPARE_BYTES = 1_000_000_000

OPENING = "{#- Default system prompt, added by the studio -#}"
CLOSING = "{#- End of the default system prompt -#}"
CARRIED = re.compile(
    re.escape(OPENING) + r'.*?"content": ("(?:[^"\\]|\\.)*")\}\] \+ messages.*?' + re.escape(CLOSING), re.S
)


def _default(prompt: str) -> str:
    """The apps that read this template send the prompt only when the conversation brings none. The model was
    trained to answer at once, so an app cannot open a thought that it never learnt to close."""
    system = '{"role": "system", "content": ' + json.dumps(prompt, ensure_ascii=False) + "}"
    return (
        OPENING
        + '{%- if not messages or messages[0]["role"] not in ["system", "developer"] -%}'
        + "{%- set messages = ["
        + system
        + "] + messages -%}{%- endif -%}{%- set enable_thinking = false -%}"
        + CLOSING
    )


@dataclass(frozen=True, kw_only=True)
class _Header:
    template: str
    entry: tuple[int, int]
    tensors_end: int
    data: int
    alignment: int


class _Reader:
    def __init__(self, file: BinaryIO, name: str) -> None:
        self._file, self._name = file, name

    def at(self) -> int:
        return self._file.tell()

    def take(self, count: int) -> bytes:
        found = self._file.read(count)
        if len(found) != count:
            raise StudioError(f"{self._name} is cut: it is not a whole GGUF file")
        return found

    def number(self, form: str) -> int:
        return struct.unpack(f"<{form}", self.take(struct.calcsize(form)))[0]

    def bounded(self, form: str, most: int, what: str) -> int:
        found = self.number(form)
        if found > most:
            raise StudioError(f"{self._name} announces {found} {what}. The studio reads {most} at most.")
        return found

    def text(self) -> bytes:
        return self.take(self.bounded("Q", MOST_STRING_BYTES, "bytes of text"))

    def skip(self, kind: int) -> None:
        if kind == STRING:
            self.text()
        elif kind in SIZES:
            self.take(SIZES[kind])
        elif kind == ARRAY:
            inner, items = self.number("I"), self.bounded("Q", MOST_ITEMS, "items in a list")
            if inner in SIZES:
                self.take(SIZES[inner] * items)
            elif inner == STRING:
                for _ in range(items):
                    self.text()
            else:
                raise StudioError(f"{self._name} holds a list of an unknown kind ({inner})")
        else:
            raise StudioError(f"{self._name} holds a value of an unknown kind ({kind})")


def _header(path: Path) -> _Header:
    with path.open("rb") as file:
        reader = _Reader(file, path.name)
        if reader.take(4) != MAGIC or reader.number("I") != VERSION:
            raise StudioError(f"{path.name} is not a GGUF file of version {VERSION}")
        tensors = reader.bounded("Q", MOST_ENTRIES, "tensors")
        entries = reader.bounded("Q", MOST_ENTRIES, "settings")
        template, entry, alignment = None, (0, 0), DEFAULT_ALIGNMENT
        for _ in range(entries):
            start = reader.at()
            key, kind = reader.text().decode(), reader.number("I")
            if key == TEMPLATE and kind == STRING:
                template = reader.text().decode()
                entry = (start, reader.at())
            elif key == ALIGNMENT and kind == UINT32:
                alignment = reader.number("I")
            else:
                reader.skip(kind)
        if template is None:
            raise StudioError(f"{path.name} has no chat template")
        for _ in range(tensors):
            reader.text()
            reader.take(8 * reader.bounded("I", 8, "dimensions"))
            reader.take(4 + 8)
        end = reader.at()
    return _Header(
        template=template,
        entry=entry,
        tensors_end=end,
        data=end + -end % alignment,
        alignment=alignment,
    )


@lru_cache(maxsize=64)
def _template(path: Path, changed: int, size: int) -> str:
    del changed, size
    return _header(path).template


def template(path: Path) -> str:
    """The chat template in the file."""
    seen = path.stat()
    return _template(path, seen.st_mtime_ns, seen.st_size)


def carried_prompt(path: Path) -> str | None:
    found = CARRIED.search(template(path))
    return json.loads(found[1]) if found else None


def own_template(path: Path) -> str | None:
    """The template that the model came with, when the studio has added a prompt to it. The studio scores and
    chats with this one, so that a default prompt never enters a measurement."""
    found = template(path)
    return CARRIED.sub("", found, count=1) if found and CARRIED.search(found) else None


def add_prompt(path: Path, prompt: str) -> int:
    """Replaces the file by the same weights with `prompt` in the template. The file changes only at the end,
    in one move, so a failure leaves the previous one whole."""
    if not prompt.strip():
        raise StudioError("There is no system prompt to put in the file")
    header, size = _header(path), path.stat().st_size
    free = shutil.disk_usage(path.parent).free
    if free < size + SPARE_BYTES:
        raise StudioError(f"The Mac has {free / 1e9:.0f} GB free. A second copy of this file needs more.")
    text = (_default(prompt) + CARRIED.sub("", header.template, count=1)).encode()
    key = TEMPLATE.encode()
    entry = struct.pack("<Q", len(key)) + key + struct.pack("<IQ", STRING, len(text)) + text
    draft = path.with_suffix(".rewrite")
    try:
        with path.open("rb") as source, draft.open("wb") as target:
            before = source.read(header.entry[0])
            source.seek(header.entry[1])
            head = before + entry + source.read(header.tensors_end - header.entry[1])
            target.write(head + b"\0" * (-len(head) % header.alignment))
            start = target.tell()
            source.seek(header.data)
            shutil.copyfileobj(source, target, COPY_BYTES)
            target.flush()
            os.fsync(target.fileno())
            if target.tell() - start != size - header.data:
                raise StudioError("The copy of the weights is not whole")
        if carried_prompt(draft) != prompt:
            raise StudioError("The prompt could not be read back from the new file")
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    return path.stat().st_size


def simulated(template: str = "{{ messages }}") -> bytes:
    """A GGUF with a template and no weights, for the simulated studio and the tests."""

    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value.encode())) + value.encode()

    head = MAGIC + struct.pack("<IQQ", VERSION, 0, 1) + text(TEMPLATE) + struct.pack("<I", STRING)
    head += text(template)
    return head + b"\0" * (-len(head) % DEFAULT_ALIGNMENT)
