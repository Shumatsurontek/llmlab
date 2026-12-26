"""A project is a folder: its writing rules, checks, tests, baselines and score. Nothing else is specific."""

from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from studio.errors import StudioError

PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{0,40}$")
OPTIONS = 4


@dataclass(frozen=True, kw_only=True)
class Test:
    """A frozen set of questions. It is used to score and never to train."""

    id: str
    name: str
    note: str
    rows: tuple[dict, ...]


@dataclass(frozen=True, kw_only=True)
class Judge:
    name: str
    repository: str
    revision: str
    file: str


@dataclass(frozen=True, kw_only=True)
class Project:
    id: str
    name: str
    goal: str
    instructions: str
    topics: tuple[tuple[str, int], ...]
    topic_labels: dict[str, str]
    exact_topics: frozenset[str]
    themes: tuple[str, ...]
    languages: tuple[str, ...]
    default_examples: int
    question_chars: int
    answer_chars: int
    answer: dict
    training_prompt: str
    baseline_prompt: str
    baseline_examples: tuple[tuple[str, str], ...]
    baseline_thinking_tokens: int
    grammar: str
    main_metric: str
    main_test: str
    metric_labels: dict[str, str]
    metric_columns: tuple[str, ...]
    score_rule: str
    rule_version: int
    correction: str
    categories: dict[str, str]
    judge: Judge
    tests: tuple[Test, ...]
    problems: Callable[[str, str], list[str]]
    notices: Callable[[list[dict]], list[str]]
    shown: Callable[[str], str]
    score: Callable[[list[dict]], dict]
    settled: Callable[[str, str], bool | None]

    def test_prompts(self) -> list[str]:
        return [row["prompt"] for test in self.tests for row in test.rows]


def _load_task(path: Path, project_id: str):
    spec = importlib.util.spec_from_file_location(f"studio_project_{project_id.replace('-', '_')}", path)
    assert spec is not None and spec.loader is not None, f"{path} cannot be imported"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_lines(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _load_test(folder: Path, entry: dict) -> Test:
    rows = read_lines(folder / entry["file"])
    assert rows, f"{entry['file']} is empty"
    for row in rows:
        assert row.get("prompt") and isinstance(row.get("id"), int), (
            f"{entry['file']}: a row lacks id or prompt"
        )
        options = {row["meaning"], *row["wrong"]}
        assert len(options) == OPTIONS, (
            f"{entry['file']}: row {row['id']} needs one right and three wrong meanings"
        )
    assert len({row["id"] for row in rows}) == len(rows), f"{entry['file']}: two rows share an id"
    return Test(id=entry["id"], name=entry["name"], note=entry["note"], rows=rows)


@lru_cache(maxsize=32)
def load_project(root: Path, project_id: str) -> Project:
    if not PROJECT_ID.match(project_id) or not (root / project_id / "project.toml").is_file():
        raise StudioError(f"There is no project named {project_id!r}")
    folder = root / project_id
    with (folder / "project.toml").open("rb") as handle:
        table = tomllib.load(handle)
    task = _load_task(folder / "task.py", project_id)
    tests = tuple(_load_test(folder, entry) for entry in table["tests"])
    shares = sum(topic["share"] for topic in table["writing"]["topics"])
    assert shares == 100, f"{project_id}: the topic shares add up to {shares}"
    assert table["score"]["main"] in table["score"]["labels"], f"{project_id}: the main metric has no label"
    assert table["score"]["main_test"] in {test.id for test in tests}, f"{project_id}: unknown main test"
    unknown = set(table["score"]["columns"]) - set(table["score"]["labels"])
    assert not unknown, f"{project_id}: these columns have no label: {sorted(unknown)}"
    unnamed = {row["cat"] for test in tests for row in test.rows} - set(table["score"]["categories"])
    assert not unnamed, f"{project_id}: these kinds of test questions have no name: {sorted(unnamed)}"
    baselines = table["baselines"]
    return Project(
        id=project_id,
        name=table["name"],
        goal=table["goal"],
        instructions=table["writing"]["instructions"].strip(),
        topics=tuple((topic["name"], topic["share"]) for topic in table["writing"]["topics"]),
        topic_labels={topic["name"]: topic["label"] for topic in table["writing"]["topics"]},
        exact_topics=frozenset(topic["name"] for topic in table["writing"]["topics"] if topic["exact"]),
        themes=tuple(table["writing"]["themes"]),
        languages=tuple(table["writing"]["languages"]),
        default_examples=table["writing"]["examples"],
        question_chars=table["limits"]["question_chars"],
        answer_chars=table["limits"]["answer_chars"],
        answer=table["answer"],
        training_prompt=table["training"]["system_prompt"],
        baseline_prompt=baselines["system_prompt"],
        baseline_examples=tuple((question, answer) for question, answer in baselines["examples"]),
        baseline_thinking_tokens=baselines["thinking_tokens"],
        grammar=(folder / baselines["grammar"]).read_text(encoding="utf-8"),
        main_metric=table["score"]["main"],
        main_test=table["score"]["main_test"],
        metric_labels=table["score"]["labels"],
        metric_columns=tuple(table["score"]["columns"]),
        score_rule=table["score"]["rule"],
        rule_version=table["score"]["rule_version"],
        correction=table["score"]["correction"],
        categories=table["score"]["categories"],
        judge=Judge(**table["judge"]),
        tests=tests,
        problems=task.problems,
        notices=task.notices,
        shown=task.shown,
        score=task.score,
        settled=task.settled,
    )


def list_projects(root: Path) -> list[Project]:
    folders = sorted(path for path in root.iterdir() if (path / "project.toml").is_file())
    return [load_project(root, path.name) for path in folders]
