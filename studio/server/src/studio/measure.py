"""What is measured: the original in several set-ups, the trained model, on every frozen test of a project."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path
from statistics import NormalDist

from studio import catalogue
from studio.asked import before
from studio.benchmarks import offered
from studio.db import dumps
from studio.errors import StepFailed
from studio.judging import rules as judging
from studio.limits import LEAST_THOUGHT_TOKENS
from studio.projects import Judge, Project, Test

BASELINES = ("original", "prompt", "grammar", "examples", "thinking")
WITHOUT_THINKING = ("original", "prompt", "grammar", "examples")
TRAINED = "trained"
PLAIN = "prompt"
SCORED_IN_A_RUN = (TRAINED, PLAIN)
SCORED_AFTER = ("examples", "grammar", "original", "thinking")
AGAINST_PLAIN = {
    "ahead": "Better than the plain prompt",
    "behind": "Behind the plain prompt",
    "unsure": "Too close to the plain prompt to tell",
}
NOT_YET = "not yet compared with the best prompt"
ASIDE, ON_TEST = "aside", "test"
CHOSEN_ON_TEST = "Best prompt chosen on the test"
REFERENCE = "reference"
REFERENCE_LABEL = "Reference answers"
TRAINED_LABEL = "Trained"
COMPARED = "Compared by code, without a judge"
VARIANTS = (*BASELINES, TRAINED)
GENERAL_TEST = offered.GENERAL.id
GENERAL_NAME = offered.GENERAL.name
GENERAL_GUESSING = offered.GENERAL.guessing
BENCHMARK_PREFIX = "benchmark:"
GENERAL_NOTE = (
    "200 school science questions from ARC-Easy, each asked four times, so that every answer stands once at "
    "A, B, C and D. Both models first see the same 8 solved questions, so that neither loses points on the "
    "form of its answer. A fall means that the version scores lower on such questions. It says nothing about "
    "conversation, long texts, code or French."
)
Z_95 = 1.96
FEW_CUT = 0.05
FORCED = ("grammar", "examples", "thinking")
Z_80 = 0.84
CHANCE = 0.05
IMAGINED = 2
IMAGINED_GAP = IMAGINED / 2
ASIDE_RULE = 2
FIRST_RULE = 1
LIMIT_DECIMALS = (0, 1, 2)
NO_ROOM_TO_THINK = "The set-up that thinks first isn't tried: the longest messages leave it too little room."
PROPER = re.compile(r"Spider\b")
WHOLE, TO_THE_END, BOTH = "", "to the end", "both"
TIMED_APART = "timed in another way, so it can't be compared"
HUB = Path.home() / ".cache" / "huggingface" / "hub"


def label(project: Project, name: str) -> str:
    fixed = {TRAINED: TRAINED_LABEL, REFERENCE: REFERENCE_LABEL}
    return fixed[name] if name in fixed else project.labels[name]


def baselines(project: Project, model: str) -> tuple[str, ...]:
    """The ways to use an original model. One that never reasons has no line with thinking, nor has a use case
    whose messages leave a thought too little room. Free answers have no format to force."""
    thinks = catalogue.model(model).thinking_switch and not left_out(project, model)
    used = BASELINES if thinks else WITHOUT_THINKING
    return tuple(name for name in used if name != "grammar" or project.grammar)


def left_out(project: Project, model: str) -> str:
    """Why a model that can think isn't tried that way here, or nothing."""
    short = project.baseline_thinking_tokens < LEAST_THOUGHT_TOKENS
    return NO_ROOM_TO_THINK if short and catalogue.model(model).thinking_switch else ""


def after_thinking(name: str, model: str) -> str:
    """What this model writes between its thoughts and its answer. A forced format must start after it."""
    return catalogue.model(model).after_thinking if name == "thinking" else ""


def set_up(project: Project, name: str, model: str) -> dict:
    return {**variant(project, name), "after_thinking": after_thinking(name, model)}


def variant(project: Project, name: str) -> dict:
    """How the model is used. The trained model gets no help: no example, no grammar and no thinking."""
    assert name in VARIANTS, f"{name!r} is not a variant"
    trained = name == TRAINED
    systems = {"original": "", TRAINED: project.training_prompt}
    return {
        "name": name,
        "label": label(project, name),
        "trained": trained,
        "system": systems.get(name, project.baseline_prompt),
        "examples": [list(pair) for pair in project.baseline_examples]
        if name in ("examples", "thinking")
        else [],
        "grammar": project.grammar if name in FORCED else "",
        "thinking_tokens": project.baseline_thinking_tokens if name == "thinking" else 0,
    }


def judge_file(judge: Judge) -> Path:
    folder = f"models--{judge.repository.replace('/', '--')}"
    return HUB / folder / "snapshots" / judge.revision / judge.file


def require_judge(judge: Judge) -> Path:
    path = judge_file(judge)
    if not path.is_file():
        raise StepFailed(
            f"The judge, {judge.name}, is not on this Mac. Get it with: "
            f"uvx hf download {judge.repository} {judge.file} --revision {judge.revision}"
        )
    return path


def questions(test: Test) -> list[dict]:
    return [{"prompt": row["prompt"], **before(row)} for row in test.rows]


def test_task(project: Project, test: Test, name: str, model: str, *, part: str, scored: str) -> dict:
    """One way to use a model, on one whole test. `part` names its answers on this disk, and `scored` its
    score."""
    return {
        "part": part,
        "label": test.name,
        "variant": set_up(project, name, model),
        "questions": questions(test),
        "rows": test_rows(project, test),
        "rules": project.rules,
        "read_as": scored if project.ruled else part,
        "right": [row.get("reference", "") for row in test.rows],
    }


def test_rows(project: Project, test: Test) -> list[dict]:
    """What a judge needs to read each answer. Nothing when code compares."""
    if project.ruled:
        return [{"id": row["id"], "reference": row["reference"]} for row in test.rows]
    if not project.judged:
        return []
    return [
        {**{key: row[key] for key in ("id", "meaning", "wrong")}, "reference": row.get("reference", "")}
        for row in test.rows
    ]


def _named(parts: list, rule: int) -> str:
    """A score made with another rule has another name, so two rules never meet in one table."""
    ruled = parts if rule == FIRST_RULE else [*parts, {"rule": rule}]
    return hashlib.sha256(dumps(ruled).encode()).hexdigest()[:20]


def reader_name(project: Project) -> str:
    if project.ruled:
        return f"{project.judge.name}. {judging.checked(project.check)}"
    return project.judge.name if project.judged else COMPARED


def _reader(project: Project) -> list[str]:
    if project.ruled:
        return [
            project.judge.repository,
            project.judge.revision,
            project.judge.file,
            judging.named(project.rules),
        ]
    if not project.judged:
        return [project.meaning]
    return [project.judge.repository, project.judge.revision, project.judge.file]


def _owner(project: Project) -> list[str]:
    """Two use cases can be made from the same traces. Each keeps its own measurements."""
    return [project.id] if project.stays_here else []


def key(
    project: Project,
    *,
    model: str,
    test: Test,
    name: str,
    train_job: str,
    rule: int,
    cut_after_thinking: bool = False,
    answers_only: bool = False,
) -> str:
    """The same key means the same measurement, so nothing is measured twice and nothing stale is reused.

    With the first rule it also names the saved answers, which no rule changes. `cut_after_thinking` names
    the scores made before 27 December 2026, when a forced format started right after the thoughts.
    `answers_only` names the answers alone, which stay the same when the rules of a judge change.
    """
    assert (name == TRAINED) == bool(train_job), "only a trained model comes from a training job"
    used = {k: v for k, v in variant(project, name).items() if k != "label"}
    if (after := after_thinking(name, model)) and not cut_after_thinking:
        used["after_thinking"] = after
    parts = [
        model,
        catalogue.model(model).revision,
        train_job,
        used,
        project.answer,
        list(test.rows),
        ["answers"] if answers_only and project.ruled else _reader(project),
        *_owner(project),
    ]
    return _named(parts, rule)


def reference_key(project: Project, test: Test, rule: int) -> str:
    return _named([REFERENCE, list(test.rows), _reader(project), *_owner(project)], rule)


def general_key(projects: Path, *, model: str, train_job: str, asked_by: int | None = None) -> str:
    return offered.key(projects, offered.GENERAL, model=model, train_job=train_job, asked_by=asked_by)


def general_share(entry: dict) -> float:
    """What was measured when each question was asked once kept only this share, under another name."""
    metrics = entry["metrics"]
    return metrics["share"] if "share" in metrics else metrics["general"]


def general_rows(projects: Path) -> tuple[dict, ...]:
    return offered.rows(projects, offered.GENERAL)


def general_shown(projects: Path) -> tuple[dict, ...]:
    """Solved questions put before each question. Without them the original wants to reason first, and a
    single letter then measures its form and not its knowledge."""
    return offered.shown(projects, offered.GENERAL)


def find(connection: sqlite3.Connection, measurement: str) -> dict | None:
    row = connection.execute("SELECT * FROM measurements WHERE key = ?", (measurement,)).fetchone()
    if row is None:
        return None
    return {**dict(row), "metrics": json.loads(row["metrics"]), "answers": json.loads(row["answers"])}


def save(
    connection: sqlite3.Connection,
    measurement: str,
    *,
    project: str,
    model: str,
    name: str,
    test: str,
    pipeline_id: str | None,
    loop: int | None,
    judge: str,
    metrics: dict,
    answers: list[dict],
    seconds: float,
    timed: str,
    rule: int,
    at: str,
) -> None:
    connection.execute(
        """INSERT OR IGNORE INTO measurements (key, project, model, variant, test, pipeline_id, loop, judge,
           metrics, answers, seconds, created_at, rule, timed)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            measurement,
            project,
            model,
            name,
            test,
            pipeline_id,
            loop,
            judge,
            dumps(metrics),
            dumps(answers),
            seconds,
            at,
            rule,
            timed,
        ),
    )


def way_timed(measured: dict) -> str:
    """The whole answer, or `TO_THE_END` when the server stopped each one at the end of what is read, or
    `BOTH` when a job was resumed the other way. Answers saved before that existed were timed whole."""
    return measured.get("timed", WHOLE)


def same_clock(*timed: dict) -> bool:
    ways = {way_timed(one) for one in timed}
    return len(ways) == 1 and BOTH not in ways


def grade(
    project: Project,
    asked: list[dict],
    given: list[dict],
    meaning: list[float] | None,
    read: list[list[str]] | None = None,
    references: list[str] | None = None,
) -> tuple[dict, list]:
    """The project's own score of each answer, with what a person needs to read it. `read` holds the
    meanings that the judge chose, and `references` the right answers when code compares."""
    assert len(asked) == len(given), f"{len(given)} answers for {len(asked)} questions"
    found = meaning or [None] * len(asked)
    rows = [
        {
            "question": question["prompt"],
            **before(question),
            "answer": answer["answer"],
            "finished": answer["finished"],
            **{name: answer[name] for name in ("thought_cut",) if name in answer},
            "meaning": share,
        }
        for question, answer, share in zip(asked, given, found, strict=True)
    ]
    right = references or [""] * len(rows)
    chosen = read or [[]] * len(rows)
    graded = project.score(
        [
            {**row, "reference": reference, "broken": [] if not project.ruled else broken}
            for row, reference, broken in zip(rows, right, chosen, strict=True)
        ]
    )
    joined = [
        {**row, **verdict, "read": meanings}
        for row, verdict, meanings in zip(rows, graded["verdicts"], chosen, strict=True)
    ]
    return graded["metrics"], joined


def settle(project: Project, references: list[str], measured: dict) -> dict:
    """Where the right answer and the answer are both numbers, they are compared and the judge has no say."""
    given, meaning, read = (measured[name] for name in ("answers", "meaning", "read"))
    if meaning is None:
        return measured
    settled = [
        project.settled(reference, reply["answer"]) if reference else None
        for reference, reply in zip(references, given, strict=True)
    ]
    return {
        **measured,
        "meaning": [
            share if same is None else float(same) for share, same in zip(meaning, settled, strict=True)
        ],
        "read": [found if same is None else [] for found, same in zip(read, settled, strict=True)],
    }


def _graded(project: Project, asked: list[dict], references: list[str], measured: dict) -> tuple[dict, list]:
    if project.ruled:
        return grade(project, asked, measured["answers"], measured["meaning"], measured["read"], references)
    if project.judged:
        judged = settle(project, references, measured)
        return grade(project, asked, judged["answers"], judged["meaning"], judged["read"])
    given = measured["answers"]
    same = [
        float(bool(project.settled(reference, reply["answer"])))
        for reference, reply in zip(references, given, strict=True)
    ]
    return grade(project, asked, given, same, None, references)


def grade_test(project: Project, test: Test, measured: dict) -> tuple[dict, list]:
    return _graded(project, questions(test), [row.get("reference", "") for row in test.rows], measured)


def grade_aside(project: Project, rows: list[dict], measured: dict) -> tuple[dict, list]:
    asked = [{"prompt": row["question"], **before(row)} for row in rows]
    metrics, answers = _graded(project, asked, [row["answer"] for row in rows], measured)
    return metrics, [{**answer, "topic": row["topic"]} for answer, row in zip(answers, rows, strict=True)]


def by_category(project: Project, test: Test, answers: list[dict]) -> dict[str, dict]:
    """For the pages only. Claude never gets it: a frozen test must not choose settings or examples."""
    groups: dict[str, list[float]] = {}
    for row, answer in zip(test.rows, answers, strict=True):
        groups.setdefault(project.categories[row["cat"]], []).append(answer["share"])
    return {
        name: {"questions": len(shares), "score": round(sum(shares) / len(shares), 3)}
        for name, shares in groups.items()
    }


def thoughts_cut(answers: list[dict]) -> int | None:
    """The thoughts stopped by their own limit, after which the model had to answer at once. None for an
    answer without thoughts, and for those made before 27 December 2026, when it wasn't written down."""
    told = [answer["thought_cut"] for answer in answers if "thought_cut" in answer]
    return sum(told) if len(told) == len(answers) else None


def stopped(answers: list[dict]) -> int:
    return sum(not answer["finished"] for answer in answers)


def cut(answers: list[dict], limit: int) -> dict | None:
    """The answers stopped by the length limit, once there are more than a few. Each counts as wrong, whatever
    it was about to say, so the score alone would blame the model for the studio's limit."""
    count = stopped(answers)
    if count <= FEW_CUT * len(answers):
        return None
    said = f"{count} answers were cut at {limit:,} pieces of text and count as wrong"
    return {"count": count, "said": said}


def filled(project: Project, name: str, answers: list[dict]) -> int | None:
    """The answers of a forced format that ran on to its last character, once there are more than a few. The
    model hadn't chosen to stop, so the score can say more about the format than about the model."""
    if project.form.filled is None or name not in FORCED:
        return None
    count = sum(answer["finished"] and project.form.filled(answer["answer"]) for answer in answers)
    return count if count > FEW_CUT * len(answers) else None


def limited(line: dict) -> list[str]:
    """What the studio's own limits did to one score, in the words of the pages."""
    ran_on = f"{line['filled']} answers ran on to the end of the forced format, so its score may be too low"
    return [*([line["cut"]["said"]] if line["cut"] else []), *([ran_on] if line["filled"] else [])]


def for_claude(line: dict) -> dict:
    """Beside each score that Claude reads. Without it, a low score reads as a fault of the model."""
    said = limited(line)
    return {"limit_of_the_studio": f"{'. '.join(said)}."} if said else {}


def answers_for_claude(project: Project, name: str, answers: list[dict]) -> dict:
    return for_claude(
        {"cut": cut(answers, project.answer["max_tokens"]), "filled": filled(project, name, answers)}
    )


def outcome(answer: dict, right: str) -> tuple[str, str]:
    """right, half or wrong, then the reason in a few words."""
    others = list(dict.fromkeys(meaning for meaning in answer.get("read", []) if meaning != right))
    if answer["share"] == 1:
        return "right", "Right"
    if answer["share"] > 0:
        return "half", f"Unsure, also read as {others[0]}" if others else "The meaning is unclear"
    form = [why for why in answer["why"] if not why.startswith("The meaning")]
    if form:
        return "wrong", form[0].split(":")[0]
    if answer.get("read") == []:
        return "wrong", "Wrong number"
    return "wrong", f"Read as {' or '.join(others)}" if others else "The meaning is wrong"


def with_reference(project: Project, test: Test, answers: list[dict]) -> list[dict]:
    """Adds what the right answer was, for a person to read. It never reaches Claude."""
    extra = ("meaning", "lang", "reference")
    return [
        {
            **answer,
            **dict(zip(("result", "reason"), outcome(answer, row.get("meaning", "")), strict=True)),
            "test_cat": project.categories[row["cat"]],
            **{f"test_{name}": row.get(name, "") for name in extra},
        }
        for row, answer in zip(test.rows, answers, strict=True)
    ]


def interval(passed: float, total: int) -> tuple[float, float]:
    """95% Wilson range of a share. `passed` can hold half points."""
    assert 0 <= passed <= total and total > 0
    rate = passed / total
    centre = rate + Z_95**2 / (2 * total)
    spread = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95**2 / (4 * total * total))
    scale = 1 + Z_95**2 / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def spread_for(checks: int) -> float:
    """How far a gap must reach to count when this many checks are read together. With one it is the usual
    95%. With more, each needs a clearer gap, or one of them would look real by luck."""
    assert checks >= 1, "at least one check is read"
    return Z_95 if checks == 1 else NormalDist().inv_cdf(1 - CHANCE / 2 / checks)


def versus(trained: list[dict], other: list[dict], *, checks: int = 1) -> dict:
    """Question by question on the same test. `checks` counts those that are read together.

    `low` and `high` hold the true gain 95% of the time. A gain is `certain` when this range excludes zero.
    One imagined win and one imagined loss of half a point each widen the range, so that a handful of
    disagreements is not enough. `detectable` only describes the test: the gap it would reveal 8 times in 10.
    A smaller one can go unseen. A question asked several times is one question here, with one share.
    """
    total = len(trained)
    assert total > 0, "a test has at least one question"
    better = sum(a["share"] > b["share"] for a, b in zip(trained, other, strict=True))
    worse = sum(a["share"] < b["share"] for a, b in zip(trained, other, strict=True))
    gaps = [a["share"] - b["share"] for a, b in zip(trained, other, strict=True)]
    gain = sum(gaps) / total
    count = total + IMAGINED
    centre = sum(gaps) / count
    squares = sum(gap * gap for gap in gaps)
    variance = (squares + IMAGINED_GAP) / count - centre**2
    spread = spread_for(checks) * math.sqrt(variance / count)
    low, high = max(-1.0, centre - spread), min(1.0, centre + spread)
    detectable = (spread_for(checks) + Z_80) * math.sqrt(max(squares, IMAGINED_GAP)) / total
    return {
        "better": better,
        "worse": worse,
        "same": total - better - worse,
        "gain": round(gain, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "detectable": round(detectable, 4),
        "certain": low > 0 or high < 0,
    }


def apart(share: float, other: float, total: int, *, checks: int = 1) -> dict:
    """The gap between two shares when only totals are kept. Wider than a comparison question by question."""
    assert total > 0, "a test has at least one question"
    gain = share - other
    error = math.sqrt((share * (1 - share) + other * (1 - other)) / total)
    spread = spread_for(checks) * error
    low, high = max(-1.0, gain - spread), min(1.0, gain + spread)
    return {
        "gain": round(gain, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "detectable": round((spread_for(checks) + Z_80) * error, 4),
        "certain": abs(gain) > spread,
    }


def verdict(gain: float, *, certain: bool) -> str:
    """The one way to word a gap, for Claude and for the pages."""
    if not certain and whole(gain) == 0:
        return "The two are level, and any gap could be chance"
    if not certain:
        return f"The gap of {points(gain)} could be chance"
    return f"The trained model is {'ahead' if gain > 0 else 'behind'} by {points(gain)}, and the gap is real"


def unseen(detectable: float) -> str:
    """What "could be chance" leaves open. Rounded up, so that no page promises more than was measured."""
    size = max(1, math.ceil(round(detectable * 100, 2)))
    return f"A gap under {size} point{'' if size == 1 else 's'} can go unseen"


def surely_weak(groups: dict[str, list[float]]) -> list[str]:
    """The types whose likely range ends below that of all the other messages."""
    count, right = sum(map(len, groups.values())), sum(map(sum, groups.values()))
    return [
        kind
        for kind, shares in groups.items()
        if count > len(shares)
        and interval(sum(shares), len(shares))[1] < interval(right - sum(shares), count - len(shares))[0]
    ]


def whole(share: float) -> int:
    return math.floor(abs(share) * 100 + 0.5)


def in_points(share: float) -> str:
    """A gap in points, without its sign. One that would read as zero keeps the decimals to show it isn't."""
    tries = (math.floor(abs(share) * 100 * 10**digits + 0.5) / 10**digits for digits in LIMIT_DECIMALS)
    return next((f"{size:g}" for size in tries if size), "0")


def points(share: float) -> str:
    said = in_points(share)
    return f"{said} point{'' if said == '1' else 's'}"


def lower(text: str) -> str:
    """A name or a sentence put inside another one. The pages follow the same rule, in `web/lib/format.ts`."""
    acronym = len(text) > 1 and text[0].isupper() and text[1].isupper()
    return text if acronym or PROPER.match(text) else text[:1].lower() + text[1:]


def general_gap(general: dict) -> dict:
    """Question by question. Runs scored when each question was asked once kept only totals, and the first
    ones had only this check."""
    if "gap" in general:
        return general["gap"]
    return apart(
        general["trained"], general["original"], general["questions"], checks=general.get("checks", 1)
    )


def general_checks(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> int:
    """The general checks that a version took: the questions every version gets, and the benchmarks."""
    row = connection.execute(
        """SELECT COUNT(DISTINCT test) AS n FROM measurements
           WHERE pipeline_id = ? AND loop = ? AND test LIKE ?""",
        (pipeline_id, loop, f"{BENCHMARK_PREFIX}%"),
    ).fetchone()
    return 1 + row["n"]


def comparison(
    connection: sqlite3.Connection,
    projects: Path,
    project: Project,
    scored: list[dict],
    *,
    chosen: dict | None,
) -> dict:
    """The last of these trained versions against the original, question by question. `scored` holds what the
    score step of each loop saved, and `chosen` how the best prompt was chosen, once it is."""
    main, last = project.main_metric, scored[-1]
    tests = []
    for test in project.tests:
        named = {name: find(connection, key) for name, key in last["tests"][test.id].items()}
        found = {name: entry for name, entry in named.items() if entry is not None}
        total, rows = len(test.rows), []
        for name, entry in found.items():
            low, high = interval(entry["metrics"][main] * total, total)
            rows.append(
                {
                    "name": name,
                    "label": label(project, name),
                    "key": entry["key"],
                    "metrics": entry["metrics"],
                    "low": low,
                    "high": high,
                    "seconds": entry["seconds"],
                }
            )
        verdict = against_prompts(project, found, tuple(named), chosen)
        tests.append(
            {
                "id": test.id,
                "name": test.name,
                "note": test.note,
                "caution": test.caution,
                "questions": total,
                "rows": rows,
                **verdict,
                "categories": {
                    name: by_category(project, test, found[name]["answers"])
                    for name in dict.fromkeys(
                        (TRAINED, verdict.get("best", PLAIN), verdict.get("fast", PLAIN))
                    )
                },
            }
        )
    loops = [
        {
            "loop": loop,
            "score": find(connection, entry["tests"][project.main_test][TRAINED])["metrics"][main],
        }
        for loop, entry in enumerate(scored, start=1)
    ]
    checked = {name: find(connection, key) for name, key in last["general"].items()}
    shares = {name: general_share(entry) for name, entry in checked.items()}
    made, whole_test = checked[TRAINED], all(entry["answers"] for entry in checked.values())
    total = len(general_rows(projects))
    checks = general_checks(connection, made["pipeline_id"], made["loop"])
    by_question = (
        {"gap": versus(made["answers"], checked["original"]["answers"], checks=checks)} if whole_test else {}
    )
    return {
        "main_metric": main,
        "main_test": project.main_test,
        "rule": project.rule_version,
        "tests": tests,
        "general": {
            "name": GENERAL_NAME,
            "note": GENERAL_NOTE,
            "questions": total,
            "checks": checks,
            "asked_by": offered.FOUR_WAYS if whole_test else offered.ONCE,
            **by_question,
            "original": shares["original"],
            "trained": shares[TRAINED],
            "ranges": {name: interval(share * total, total) for name, share in shares.items()},
        },
        "loops": loops,
        "best_loop": max(loops, key=lambda entry: entry["score"])["loop"],
    }


def against_plain(found: dict[str, dict]) -> dict:
    """What can be said before every prompt is scored. It never holds a gap in points: a version that beats
    the plain prompt often loses to the best one."""
    gap = versus(found[TRAINED]["answers"], found[PLAIN]["answers"])
    side = "unsure" if not gap["certain"] else "ahead" if gap["gain"] > 0 else "behind"
    return {"so_far": {"side": side, "said": f"{AGAINST_PLAIN[side]}, {NOT_YET}"}}


def compared_with_best(test: dict) -> bool:
    return "best" in test


def how_chosen(test: dict) -> dict | None:
    """How the best prompt of a saved comparison was chosen. The first ones chose it on the test itself."""
    if not compared_with_best(test):
        return None
    if test.get("chosen_on", ON_TEST) == ON_TEST:
        return {"on": ON_TEST}
    return {"on": ASIDE, **{name: test[name] for name in ("best", "fast", "messages")}}


def _strongest(project: Project, found: dict[str, dict], names: tuple[str, ...]) -> str:
    timed = same_clock(*(found[name] for name in names))
    return max(
        names,
        key=lambda name: (
            found[name]["metrics"][project.main_metric],
            -found[name]["seconds"] if timed else 0,
        ),
    )


def against_prompts(
    project: Project, found: dict[str, dict], names: tuple[str, ...], chosen: dict | None
) -> dict:
    """A trained model against the best prompt of its original, and the best one as fast. Before both are
    known and scored on this test, only the plain prompt is compared, in words."""
    if chosen is None:
        return against_plain(found)
    if chosen["on"] == ASIDE:
        best, fast, told = chosen["best"], chosen["fast"], {"messages": chosen["messages"]}
        missing = {best, fast} - found.keys()
    else:
        missing = set(names) - found.keys()
        if not missing:
            tried, alike = (
                tuple(name for name in some if name in found) for some in (BASELINES, WITHOUT_THINKING)
            )
            best, fast, told = *(_strongest(project, found, some) for some in (tried, alike)), {}
    if missing:
        return against_plain(found)
    trained = found[TRAINED]["answers"]
    return {
        "best": best,
        "versus": versus(trained, found[best]["answers"]),
        "fast": fast,
        "versus_fast": versus(trained, found[fast]["answers"]),
        "chosen_on": chosen["on"],
        **told,
    }
