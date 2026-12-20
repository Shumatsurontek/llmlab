"""Scoped test selection: changed files -> the narrowest pytest targets that cover them."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tools.repo_checks import git_environment

FULL_SUITE_TRIGGERS = ("pyproject.toml", "uv.lock", "tests/conftest.py")
PACKAGE_PREFIX = "src/llmlab/"
TOOLS_PREFIX = "tools/"
TESTS_PREFIX = "tests/test_"
GIT_TIMEOUT_SECONDS = 30
PYTEST_TIMEOUT_SECONDS = 900


@dataclass(frozen=True, kw_only=True)
class Selection:
    full_suite: bool
    targets: tuple[str, ...]
    unmapped: tuple[str, ...]


def mapped_test(path: str) -> str | None:
    pure = PurePosixPath(path)
    if pure.suffix != ".py" or pure.name == "__init__.py":
        return None
    if path.startswith(PACKAGE_PREFIX):
        parts = pure.relative_to(PACKAGE_PREFIX).with_suffix("").parts
        return f"tests/test_{'_'.join(parts)}.py"
    if path.startswith(TOOLS_PREFIX):
        return f"tests/test_{pure.stem}.py"
    if path.startswith(TESTS_PREFIX):
        return path
    return None


def select_tests(changed: list[str], existing: set[str]) -> Selection:
    full_suite = any(
        path in FULL_SUITE_TRIGGERS or (path.startswith(PACKAGE_PREFIX) and path.endswith("__init__.py"))
        for path in changed
    )
    targets, unmapped = set(), set()
    for path in changed:
        if path not in existing:
            continue
        test = mapped_test(path)
        if test is None:
            continue
        (targets if test in existing else unmapped).add(test if test in existing else path)
    return Selection(full_suite=full_suite, targets=tuple(sorted(targets)), unmapped=tuple(sorted(unmapped)))


def _git_lines(root: Path, *args: str) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=True,
        env=git_environment(),
    )
    return [line for line in result.stdout.splitlines() if line]


def changed_files(root: Path) -> list[str]:
    merge_base = subprocess.run(
        ["git", "-C", str(root), "merge-base", "master", "HEAD"],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
        check=False,
        env=git_environment(),
    )
    base = merge_base.stdout.strip() if merge_base.returncode == 0 else "HEAD"
    tracked = _git_lines(root, "diff", "--name-only", base)
    untracked = _git_lines(root, "ls-files", "--others", "--exclude-standard")
    return sorted(set(tracked) | set(untracked))


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    if argv not in ([], ["--all"]):
        print("usage: scripts/test-changed [--all]")
        return 2
    changed = changed_files(root)
    existing = {path for path in changed if (root / path).is_file()} | {
        str(path.relative_to(root)) for path in (root / "tests").glob("test_*.py")
    }
    selection = select_tests(changed, existing)
    if selection.unmapped:
        print("changed modules without a test file:")
        for path in selection.unmapped:
            print(f"  - {path} (expected {mapped_test(path)})")
        return 1
    run_all = argv == ["--all"] or selection.full_suite
    if not run_all and not selection.targets:
        print("test-changed: no test maps to the changed files")
        return 0
    targets = [] if run_all else list(selection.targets)
    print(f"test-changed: {'full suite' if run_all else ' '.join(targets)}")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *targets],
        cwd=root,
        timeout=PYTEST_TIMEOUT_SECONDS,
        check=False,
        env=git_environment(),
    ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
