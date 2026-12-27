from __future__ import annotations

import uuid
from pathlib import Path


def write_whole(file: Path, text: str) -> None:
    """A reader sees the old file or the new one, never a half. Two pages can write the same file at once, so
    each write has its own draft."""
    draft = file.with_name(f"{file.name}.{uuid.uuid4().hex}.part")
    try:
        draft.write_text(text, encoding="utf-8")
        draft.replace(file)
    finally:
        draft.unlink(missing_ok=True)
