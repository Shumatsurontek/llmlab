"""How much memory this Mac can still give to a job without pushing other programs to the disk."""

from __future__ import annotations

import os
import re
import subprocess

READ_SECONDS = 5
PAGE = re.compile(r"page size of (\d+) bytes")
COUNTED = ("Pages free", "Pages inactive", "Pages speculative")


def total_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def read() -> str:
    return subprocess.run(
        ["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=READ_SECONDS, check=True
    ).stdout


def available_gb(text: str) -> float:
    """`text` is the output of `vm_stat`."""
    size = int(PAGE.search(text)[1])
    pages = 0
    for name in COUNTED:
        found = re.search(rf"^{name}:\s+(\d+)\.", text, re.MULTILINE)
        assert found is not None, f"vm_stat no longer says {name!r}"
        pages += int(found[1])
    return pages * size / 1e9
