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
from studio.config import GAME_FILE
from studio.errors import Refused, StudioError
from studio.forms import Form, emoji
from studio.judging import rules as judging
from studio.limits import SHORT_TOKENS

PROJECT_ID = re.compile(r"^[a-z][a-z0-9-]{0,40}$")
OPTIONS = 4
JUDGED = "judge"
EXACT = "exact"
EMOJI_STYLE = "\ufe0f"
RULED = "rules"
ONLY_A_GAME = "This game has no examples of its own. Make a use case from its games, on its Data page."
UNCHECKED = "Your judge isn't checked yet, so read this score with care."
REFUSED = "Your judge isn't ready, so read this score with care."
CHANGED = "Its rules changed after a first score: see how this is scored."
SET_UPS = ("original", "prompt", "grammar", "examples", "thinking")
FIRST_PLAIN_LABEL, PLAIN_LABEL = "Prompt only", "Plain prompt"


@dataclass(frozen=True, kw_only=True)
class Test:
    """A frozen set of questions. It is used to score and never to train."""

    id: str
    name: str
    note: str
    caution: str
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
    aim: dict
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
    rules: tuple[str, ...]
    verdicts: tuple[dict, ...]
    earlier: tuple[dict, ...]
    tests: tuple[Test, ...]
    form: Form
    meaning: str
    starters: tuple[dict, ...]
    stays_here: bool
    most_tokens: int
    source: dict
    suggested_benchmarks: tuple[str, ...]

    @property
    def writable(self) -> bool:
        """Whether Claude has what it needs to write examples: themes to draw situations from."""
        return bool(self.themes)

    @property
    def rule_for_claude(self) -> str:
        """The person's own rules can quote their conversations, so they stay here when those do."""
        if not (self.ruled and self.stays_here):
            return self.score_rule
        return f"An answer counts when it follows the person's {len(self.rules)} rules, read by a judge."

    @property
    def check(self) -> dict | None:
        """The latest finished check of the rules in use."""
        return judging.latest(self.verdicts, self.rules)

    @property
    def judge_refusal(self) -> str:
        """Why nothing can be scored now, or nothing."""
        if not self.ruled or not judging.barred(self.verdicts, self.rules):
            return ""
        if self.check is None:
            return (
                "The judge isn't ready: a check refused other rules, and those in use were never checked. "
                "Check them on the Judge page first."
            )
        return (
            f"The judge isn't ready: it agreed with you on {self.check['agreed']} answers of "
            f"{self.check['of']}. Change its rules on the Judge page first."
        )

    @property
    def judged(self) -> bool:
        """Whether a second model reads the answers. Otherwise code compares each one with the right one."""
        return self.meaning == JUDGED

    @property
    def ruled(self) -> bool:
        """Whether a second model checks the person's own rules on each answer, one by one."""
        return self.meaning == RULED

    @property
    def problems(self) -> Callable[[str, str], list[str]]:
        return self.form.problems

    def has_the_form(self, text: str) -> bool:
        """Whether this is how the use case answers: only emoji, one of its labels, a call. Never empty."""
        if self.form.name == "emoji":
            found, rest, _ = emoji.split(text)
            return bool(found) and not rest.strip(EMOJI_STYLE)
        return bool(text.strip()) and not self.problems("", text)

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
        if self.judged or self.ruled:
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
    """One JSON value per line. Only a real end of line counts: a text can hold other signs that
    `str.splitlines` would cut at."""
    try:
        text = path.read_text(encoding="utf-8")
        return tuple(json.loads(line) for line in text.split("\n") if line.strip())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise StudioError(f"The file {path.name} is damaged: {path}") from error


def _starters(path: Path, form: Form) -> tuple[dict, ...]:
    """Examples that come with a use case. They pass its own checks, or the use case doesn't load."""
    rows = read_lines(path) if path.is_file() else ()
    for number, row in enumerate(rows, 1):
        found = form.problems(row["question"], row["answer"])
        assert not found, f"{path.name}, line {number}: {found[0]}"
    return rows


def _said_today(label: str) -> str:
    """A use case made before the plain prompt had its name keeps its file, and shows the new name."""
    return PLAIN_LABEL if label == FIRST_PLAIN_LABEL else label


def _form(folder: Path, told: dict) -> Form:
    """A file that a form needs is named from the folder of its use case, and can't be outside it."""
    options = {name: value for name, value in told.items() if name != "name"}
    if "databases" in options:
        assert Path(options["databases"]).name == options["databases"], "the databases are in the same folder"
        options["databases"] = str(folder / options["databases"])
    return forms.load(told["name"], options)


def _load_test(folder: Path, entry: dict, *, form: Form, meaning: str, warning: str) -> Test:
    rows = read_lines(folder / entry["file"])
    assert rows, f"{entry['file']} is empty"
    for row in rows:
        assert row.get("prompt") and isinstance(row.get("id"), int), (
            f"{entry['file']}: a row lacks id or prompt"
        )
        if meaning == RULED:
            assert row["reference"], f"{entry['file']}: row {row['id']} has no right answer"
            continue
        if meaning == EXACT:
            assert form.settled(row["reference"], row["reference"]), f"{entry['file']}: row {row['id']}"
            continue
        options = {row["meaning"], *row["wrong"]}
        assert len(options) == OPTIONS, (
            f"{entry['file']}: row {row['id']} needs one right and three wrong meanings"
        )
    assert len({row["id"] for row in rows}) == len(rows), f"{entry['file']}: two rows share an id"
    caution = " ".join(part for part in (warning, entry.get("caution", "")) if part)
    return Test(id=entry["id"], name=entry["name"], note=entry["note"], caution=caution, rows=rows)


def _warning(held: judging.Held) -> str:
    state = REFUSED if judging.barred(held.verdicts, held.rules) else UNCHECKED if held.check is None else ""
    return " ".join(part for part in (state, CHANGED if held.earlier else "") if part)


@lru_cache(maxsize=32)
def load_project(root: Path, project_id: str) -> Project:
    return read_project(root, project_id, None)


def read_project(root: Path, project_id: str, judge: judging.Held | None) -> Project:
    """`judge` stands for the rules in use, to prepare the scores that other rules would give."""
    if PROJECT_ID.match(project_id) and (root / project_id / GAME_FILE).is_file():
        raise Refused(ONLY_A_GAME)
    if not PROJECT_ID.match(project_id) or not (root / project_id / "project.toml").is_file():
        raise StudioError(f"There is no project named {project_id!r}")
    folder = root / project_id
    with (folder / "project.toml").open("rb") as handle:
        table = tomllib.load(handle)
    meaning = table["score"]["meaning"]
    if meaning not in (JUDGED, EXACT, RULED):
        raise StudioError(f"{project_id}: meaning is scored by {JUDGED}, {EXACT} or {RULED}, not {meaning!r}")
    held = judge or (judging.load(folder) if meaning == RULED else judging.Held(rules=()))
    form = _form(folder, table["form"])
    warning = _warning(held) if meaning == RULED else ""
    tests = tuple(
        _load_test(folder, entry, form=form, meaning=meaning, warning=warning) for entry in table["tests"]
    )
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
        aim=table.get("aim", {}),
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
        labels={name: _said_today(baselines["labels"][name]) for name in SET_UPS},
        grammar=(folder / baselines["grammar"]).read_text(encoding="utf-8"),
        main_metric=table["score"]["main"],
        main_test=table["score"]["main_test"],
        metric_labels=table["score"]["labels"],
        metric_columns=tuple(table["score"]["columns"]),
        score_rule=judging.told(held.rules) if meaning == RULED else table["score"]["rule"],
        rule_version=table["score"]["rule_version"],
        correction=judging.changed(held.earlier) or table["score"]["correction"],
        categories=table["score"]["categories"],
        judge=Judge(**table["judge"]) if meaning in (JUDGED, RULED) else None,
        rules=held.rules,
        verdicts=held.verdicts,
        earlier=held.earlier,
        tests=tests,
        form=form,
        meaning=meaning,
        starters=_starters(folder / "examples.jsonl", form),
        stays_here=table.get("privacy", {}).get("stays_here", False),
        most_tokens=table["limits"].get("tokens", SHORT_TOKENS),
        source=table.get("source", {}),
        suggested_benchmarks=tuple(table.get("benchmarks", {}).get("suggested", ())),
    )


def list_projects(*roots: Path) -> list[Project]:
    found = []
    for root in roots:
        folders = sorted(root.iterdir()) if root.is_dir() else []
        found += [load_project(root, path.name) for path in folders if (path / "project.toml").is_file()]
    return found
