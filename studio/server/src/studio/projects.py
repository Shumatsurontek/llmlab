"""A project is one use case, as data: goal, examples to write, form of answer, tests, baselines, score."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from studio import forms
from studio.errors import StudioError
from studio.forms import Form

PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{0,40}$")
OPTIONS = 4
JUDGED = "judge"
EXACT = "exact"
SET_UPS = ("original", "prompt", "grammar", "examples", "thinking")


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
    question: str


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
    labels: dict[str, str]
    grammar: str
    main_metric: str
    main_test: str
    metric_labels: dict[str, str]
    metric_columns: tuple[str, ...]
    score_rule: str
    rule_version: int
    correction: str
    categories: dict[str, str]
    judge: Judge | None
    tests: tuple[Test, ...]
    form: Form
    meaning: str
    starters: tuple[dict, ...]
    stays_here: bool

    def named_to_claude(self, kinds: dict[str, dict]) -> dict[str, dict]:
        """Kinds of question are named after words of the traces when a use case comes from them."""
        if not self.stays_here:
            return kinds
        names = {name: f"type {number}" for number, name in enumerate(self.categories.values(), 1)}
        return {names[name]: found for name, found in kinds.items()}

    @property
    def judged(self) -> bool:
        """Whether a second model reads the answers. Otherwise code compares each one with the right one."""
        return self.meaning == JUDGED

    @property
    def problems(self) -> Callable[[str, str], list[str]]:
        return self.form.problems

    @property
    def notices(self) -> Callable[[list[dict]], list[str]]:
        return self.form.notices

    @property
    def shown(self) -> Callable[[str], str]:
        return self.form.shown

    @property
    def score(self) -> Callable[[list[dict]], dict]:
        return self.form.score

    @property
    def settled(self) -> Callable[[str, str], bool | None]:
        return self.form.settled

    def asked_in_tests(self, answer: str) -> str:
        """The test message whose right answer shows that it is the same request, or an empty text."""
        if self.judged:
            return ""
        return next(
            (
                row["prompt"]
                for test in self.tests
                for row in test.rows
                if self.form.same_request(row["reference"], answer)
            ),
            "",
        )

    def test_prompts(self) -> list[str]:
        return [row["prompt"] for test in self.tests for row in test.rows]


def read_lines(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _starters(path: Path, form: Form) -> tuple[dict, ...]:
    """Examples that come with a use case. They pass its own checks, or the use case doesn't load."""
    rows = read_lines(path) if path.is_file() else ()
    for number, row in enumerate(rows, 1):
        found = form.problems(row["question"], row["answer"])
        assert not found, f"{path.name}, line {number}: {found[0]}"
    return rows


def _load_test(folder: Path, entry: dict, *, form: Form, judged: bool) -> Test:
    rows = read_lines(folder / entry["file"])
    assert rows, f"{entry['file']} is empty"
    for row in rows:
        assert row.get("prompt") and isinstance(row.get("id"), int), (
            f"{entry['file']}: a row lacks id or prompt"
        )
        if not judged:
            assert form.settled(row["reference"], row["reference"]), f"{entry['file']}: row {row['id']}"
            continue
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
    meaning = table["score"]["meaning"]
    if meaning not in (JUDGED, EXACT):
        raise StudioError(f"{project_id}: meaning is scored by {JUDGED!r} or {EXACT!r}, not {meaning!r}")
    form = forms.load(table["form"]["name"], {k: v for k, v in table["form"].items() if k != "name"})
    tests = tuple(_load_test(folder, entry, form=form, judged=meaning == JUDGED) for entry in table["tests"])
    unmeasured = set(table["score"]["labels"]) - form.metrics
    assert not unmeasured, f"{project_id}: the {form.name} form does not measure {sorted(unmeasured)}"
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
        labels={name: baselines["labels"][name] for name in SET_UPS},
        grammar=(folder / baselines["grammar"]).read_text(encoding="utf-8"),
        main_metric=table["score"]["main"],
        main_test=table["score"]["main_test"],
        metric_labels=table["score"]["labels"],
        metric_columns=tuple(table["score"]["columns"]),
        score_rule=table["score"]["rule"],
        rule_version=table["score"]["rule_version"],
        correction=table["score"]["correction"],
        categories=table["score"]["categories"],
        judge=Judge(**table["judge"]) if meaning == JUDGED else None,
        tests=tests,
        form=form,
        meaning=meaning,
        starters=_starters(folder / "examples.jsonl", form),
        stays_here=table.get("privacy", {}).get("stays_here", False),
    )


def list_projects(*roots: Path) -> list[Project]:
    found = []
    for root in roots:
        folders = sorted(root.iterdir()) if root.is_dir() else []
        found += [load_project(root, path.name) for path in folders if (path / "project.toml").is_file()]
    return found
