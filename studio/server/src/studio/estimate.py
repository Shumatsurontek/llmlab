"""Time and price before a job. `expected` is a guess that real runs correct; `worst` cannot be passed."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean, median

from studio_gpu import turns
from studio_gpu.train import ENDING_SECONDS, LONG_PIECES, LONG_TOKENS, read_alone, readings

from studio import catalogue
from studio import memory as mac_memory
from studio.asked import PERSON
from studio.checks import everything_asked
from studio.limits import (
    BENCHMARK_MAX_SECONDS,
    DOWNLOAD_ATTEMPTS,
    EXPORT_MAX_SECONDS,
    PLAY_MAX_SECONDS,
    SCORE_MAX_SECONDS,
    SHORT_TOKENS,
    TRAIN_LONGEST_SECONDS,
    TRAIN_MAX_SECONDS,
    TRAIN_MIN_SECONDS,
    most_paid_seconds,
)
from studio.projects import Project
from studio.settings import STARTING_SETTINGS, TrainSettings, minutes_on
from studio.traces import lengths

INSTRUCTION_CHARS_PER_TOKEN = 4
THOUGHT_TOKENS = 4
READ_AGAIN_TOKENS = 7
SAMPLED_ROWS = 200
LONGEST_ROWS = 5
ONE_READING_TOKENS = 4096
MIN_STEP_SECONDS = 0.05
SHORTEST_READING_SECONDS = {"mac": 0.0, "modal": 0.7}
EMOJI, NUMBER, THINKING, TRAINED = "emoji", "number", "thinking", "trained"
EMOJI_SECONDS = {
    "original": 0.17,
    "prompt": 0.1,
    "grammar": 0.17,
    "examples": 0.34,
    "thinking": 2.4,
    "trained": 0.04,
}
READING_SECONDS = 0.04
CHARACTER_SECONDS = 0.0005
THOUGHT_SECONDS = 0.00032
PROMPTS_WRITE = 1.2
PROMPTS_WORK_OUT = 2.4
NUMBER_ALONE_CHARS = 30
NEAR = 1.5
SHORTEST_THOUGHT = 0.2
TOKEN_SECONDS = 0.0017
FORCED_CHARS_PER_TOKEN = 2.5
FORCED = ("grammar", "examples", "thinking")
JUDGE_SECONDS = 0.5
RULE_SECONDS = 0.4
GENERAL_SECONDS = 60
SCORE_OVERHEAD_SECONDS = 45
EXPORT_EXPECTED_SECONDS = 60
SAFETY_FACTOR = 3
MEASURED_RUNS = 5
SAME_SIZE = 1.5
USABLE_MEMORY = 0.92
MINUTE = 60
HERE = STARTING_SETTINGS.model_copy(update={"gpu": "mac"})
LONG_TEXT_MEMORY = 2.2
FIXED_MAC_MEMORY = 0.27
TESTED_TOKENS = {"mac": 680, "modal": 1360}
GB_PER_TOKEN = {"mac": 0.0028, "modal": 0.0009}
MAC_MEMORY_SPARE = 1.1
TYPICAL_QUESTION_CHARS = 45
TYPICAL_ANSWER_CHARS = 6


Shape = tuple[tuple[str, ...], tuple[int, ...]]


@dataclass(frozen=True, kw_only=True)
class Span:
    """The least and the most seconds that some work should take. They are the same once it was measured."""

    least: float
    most: float

    @classmethod
    def exactly(cls, seconds: float) -> Span:
        return cls(least=seconds, most=seconds)

    def __add__(self, other: Span) -> Span:
        return Span(least=self.least + other.least, most=self.most + other.most)

    def times(self, count: float) -> Span:
        return Span(least=self.least * count, most=self.most * count)

    def rounded(self) -> dict[str, int]:
        return {"least": round(self.least), "most": round(self.most)}


NO_TIME = Span.exactly(0.0)


@dataclass(frozen=True, kw_only=True)
class Sizes:
    """Tokens of the examples as the model reads them, with the instructions and what its template adds."""

    mean: float
    longest: int
    sampled: tuple[int, ...] = ()


def _characters(row: dict) -> int:
    return len(everything_asked(row["question"], row.get("history", ()))) + len(row["answer"])


def _texts(row: dict) -> tuple[str, ...]:
    return (*(turn["content"] for turn in row.get("history", ())), row["question"], row["answer"])


def _shape(row: dict) -> Shape:
    """Who says each message, then which earlier ones are answers to learn too."""
    said = (turn["role"] for turn in row.get("history", ()))
    return (*said, row.get("speaker", PERSON), "assistant"), tuple(row.get("learned", ()))


def sizes(rows: Sequence[dict], *, system: str, model: str) -> Sizes:
    """Counted on examples taken at regular places, then on the longest ones, so that a page stays fast."""
    empty = {"question": "", "answer": ""}
    around = _counted(model, system, _texts(empty), (_shape(empty),))[0]
    if not rows:
        return Sizes(mean=float(around), longest=0)
    lengths_of = [_characters(row) for row in rows]
    every = max(1, len(rows) // SAMPLED_ROWS)
    sampled = list(range(0, len(rows), every))[:SAMPLED_ROWS]
    longest = sorted(range(len(rows)), key=lengths_of.__getitem__)[-LONGEST_ROWS:]
    read = [rows[place] for place in (*sampled, *longest)]
    texts = tuple(text for row in read for text in _texts(row))
    counted = _counted(model, system, texts, tuple(_shape(row) for row in read))
    characters = sum(lengths_of[place] for place in sampled)
    each = sum(lengths_of) / characters * len(sampled) / len(rows) if characters else 1.0
    mean = sum(counted[: len(sampled)]) / len(sampled)
    return Sizes(
        mean=around + max(0.0, mean - around) * each,
        longest=max(counted),
        sampled=counted[: len(sampled)],
    )


@lru_cache(maxsize=64)
def _counted(model: str, system: str, texts: tuple[str, ...], shapes: tuple[Shape, ...]) -> tuple[int, ...]:
    """The tokens of each example. `texts` holds the messages of all of them, one after the other."""
    entry, exact = catalogue.model(model), lengths.exact(model)
    told = lengths.count([system], model)[0] if exact else len(system) / INSTRUCTION_CHARS_PER_TOKEN
    tokens, found, start = lengths.count(list(texts), model), [], 0
    for roles, learned in shapes:
        own = tokens[start : start + len(roles)]
        start += len(roles)
        total = told + lengths.of_messages([("system", 0), *zip(roles, own, strict=True)])
        if not entry.thinking_switch:
            total -= THOUGHT_TOKENS * roles.count("assistant")
        if entry.forgets_thoughts:
            total -= THOUGHT_TOKENS * (roles.count("assistant") - 1)
            total += sum(own[place] + READ_AGAIN_TOKENS for place in learned)
        found.append(math.ceil(total))
    return tuple(found)


Past = dict[str, list[tuple[dict, dict]]]


def past(connection: sqlite3.Connection) -> Past:
    """Inputs and outputs of the latest jobs, read once for all the prices of a page."""
    return {step: _finished(connection, step) for step in ("train", "export")}


def _finished(connection: sqlite3.Connection, step: str) -> list[tuple[dict, dict]]:
    rows = connection.execute(
        """SELECT inputs, outputs FROM steps WHERE name = ? AND status = 'done'
           AND json_extract(outputs, '$.ended') IS NOT 'asked' ORDER BY ended_at DESC LIMIT 50""",
        (step,),
    ).fetchall()
    return [(json.loads(row["inputs"]), json.loads(row["outputs"])) for row in rows]


def _same_kind(earlier: Past, *, model: str, settings: TrainSettings) -> list[dict]:
    """Trainings of the same model with the same method, machine and batch. Their texts may be longer."""
    return [
        outputs
        for inputs, outputs in earlier["train"]
        if inputs["model"] == model
        and all(
            inputs["settings"][name] == getattr(settings, name) for name in ("method", "gpu", "batch_size")
        )
    ]


def _same_size(found: list[dict], tokens_per_step: float, reads: float, batch: int) -> list[dict]:
    """Those whose steps held about as much text, read in about as many times. A training from before this
    was written down never read its examples one by one."""

    def close(asked: float, earlier: float) -> bool:
        return 1 / SAME_SIZE <= asked / earlier <= SAME_SIZE

    return [
        outputs
        for outputs in found
        if close(reads, outputs.get("readings_per_step", reads if reads < batch else 1))
        and close(tokens_per_step, outputs["tokens_per_step"])
    ][:MEASURED_RUNS]


def _guessed_step(model: str, settings: TrainSettings, tokens_per_step: float, reads: float) -> float:
    """The time of the text. A rented card waits for its computer at each reading, so a short text takes as
    long as a longer one."""
    return max(_step_parts(model, settings, tokens_per_step, reads))


def _step_parts(
    model: str, settings: TrainSettings, tokens_per_step: float, reads: float
) -> tuple[float, float]:
    """What the readings take at least, and what the text takes."""
    machine = catalogue.gpu(settings.gpu)
    speed = machine.seconds_per_1k_tokens * catalogue.model(model).training_time[machine.place]
    return reads * SHORTEST_READING_SECONDS[machine.place], tokens_per_step / 1000 * speed


def _measured_training(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    tokens_per_step: float,
    reads: float,
    filled: float = 0,
) -> tuple[float, float, bool] | None:
    """Seconds per step and around the training, as in the slowest of these runs, and whether steps of this
    size were measured. If not, the time follows the first guess for each size. `filled` counts the filler.
    A training that mostly waited never makes one that mostly reads look quicker, nor the reverse."""
    known = _same_kind(earlier, model=model, settings=settings)
    alike = _same_size(known, tokens_per_step, reads, settings.batch_size)
    found = alike or known[:MEASURED_RUNS]
    if not found:
        return None
    waiting, reading = _step_parts(model, settings, filled or tokens_per_step, reads)

    def scaled(outputs: dict) -> float:
        before = outputs["tokens_per_step"], outputs.get("readings_per_step", 1)
        waited, read = _step_parts(model, settings, *before)
        pace = outputs["seconds_per_step"] / max(waited, read)
        alike_inside = (waited > read) == (waiting > reading)
        return max(waiting, reading) * (pace if alike_inside else max(1.0, pace))

    step = max(outputs["seconds_per_step"] if alike else scaled(outputs) for outputs in found)
    around = max(outputs["job_seconds"] - outputs["training_seconds"] for outputs in found)
    return step, around, bool(alike)


def memory(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    tokens_per_step: float,
    longest: int,
    reads: float = 1,
) -> tuple[float, bool]:
    """The most memory used, in GB, and whether a real run of this kind measured it. The longest example
    decides, because the texts of a step are read a few at a time. The model costs its weights, and each token
    what every block passes on to the next. On a Mac a part doesn't depend on the model, and the first guess
    keeps a margin: a training that lacks memory there slows everything down."""
    known = [
        outputs["peak_memory_gb"]
        for outputs in _same_size(
            _same_kind(earlier, model=model, settings=settings), tokens_per_step, reads, settings.batch_size
        )
        if "peak_memory_gb" in outputs
    ]
    if known:
        return max(known), True
    asked, reference = catalogue.model(model), catalogue.model(catalogue.MEMORY_MEASURED_ON)
    size = asked.weights / reference.weights
    place = catalogue.gpu(settings.gpu).place
    tested = catalogue.method(settings.method).memory_gb[place]
    if place != "mac" and longest > SHORT_TOKENS:
        return round(tested * size * LONG_TEXT_MEMORY * max(1.0, longest / ONE_READING_TOKENS), 1), False
    passed_on = asked.blocks * asked.width / (reference.blocks * reference.width)
    texts = GB_PER_TOKEN[place] * passed_on * _tokens_at_once(settings.batch_size, longest, place)
    if place != "mac":
        return round(tested * size + texts, 1), False
    empty = tested * (FIXED_MAC_MEMORY + (1 - FIXED_MAC_MEMORY) * size)
    return round((empty + texts) * MAC_MEMORY_SPARE, 1), False


def _tokens_at_once(batch: int, longest: int, place: str) -> int:
    """What the memory holds beyond the tests with short texts, as the training splits a step."""
    if longest <= SHORT_TOKENS:
        return max(0, batch * longest - TESTED_TOKENS[place])
    return longest if longest > LONG_TOKENS else batch // min(batch, LONG_PIECES) * longest


def _measured_export(earlier: Past, *, model: str) -> float | None:
    found = [outputs["job_seconds"] for inputs, outputs in earlier["export"] if inputs["model"] == model]
    return median(found[:MEASURED_RUNS]) if found else None


def _training_time(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    tokens_per_step: float,
    reads: float,
    filled: float = 0,
) -> tuple[float, float, bool]:
    """Seconds per step and around the training. An unknown method is guessed from LoRA's time here."""
    size = {"tokens_per_step": tokens_per_step, "reads": reads, "filled": filled}
    measured = _measured_training(earlier, model=model, settings=settings, **size)
    if measured is not None:
        return measured
    machine, method = catalogue.gpu(settings.gpu), catalogue.method(settings.method)
    usual = STARTING_SETTINGS.method
    lora = _measured_training(
        earlier, model=model, settings=settings.model_copy(update={"method": usual}), **size
    )
    guessed = _guessed_step(model, settings, filled or tokens_per_step, reads)
    step, around, _ = lora or (guessed, machine.overhead_seconds, False)
    return max(MIN_STEP_SECONDS, step * method.time[machine.place]), around, False


def ruled_seconds(project: Project) -> float:
    """What the judge takes for one answer: as measured during the person's check, or from its rules."""
    return (project.check or {}).get("seconds") or RULE_SECONDS * len(project.rules)


def usual_length(project: Project) -> float:
    """The characters of a usual right answer, on the test that decides."""
    test = next(test for test in project.tests if test.id == project.main_test)
    return mean([len(row.get("reference", "")) for row in test.rows] or [0])


def answer_seconds(project: Project, name: str, model: str) -> float:
    """What one answer takes on this Mac, four at a time, when the model writes about as much as the examples
    do. Emoji were timed way by way. Elsewhere the time follows the characters, as timed on tool calls and
    sums with LFM3 1.7B, and on SQL with Qwen3 1.7B. A trained version writes as much as the examples, a
    prompt a little more, and much more when it works out a number. A thought follows the room it has: 0.65 s
    with 2,048 tokens and 1.3 s with 4,096."""
    speed = catalogue.model(model).answering_time
    if project.form.name == EMOJI:
        return EMOJI_SECONDS[name] * speed
    length = usual_length(project)
    more = 1.0 if name == TRAINED else PROMPTS_WRITE
    if name != TRAINED and project.form.name == NUMBER and length > NUMBER_ALONE_CHARS:
        more = PROMPTS_WORK_OUT
    writing = (READING_SECONDS + CHARACTER_SECONDS * length * more) * speed
    return writing + thought_seconds(project, name, model)


def thought_seconds(project: Project, name: str, model: str) -> float:
    room = project.baseline_thinking_tokens if name == THINKING else 0
    return THOUGHT_SECONDS * room * catalogue.model(model).answering_time


def _longest_answer_tokens(project: Project, name: str) -> float:
    """A forced format ends an answer by itself, except one that leaves room to work out a number."""
    most = project.answer["max_tokens"]
    if name not in FORCED or not project.grammar or project.form.name == NUMBER:
        return most
    return min(most, project.answer_chars / FORCED_CHARS_PER_TOKEN)


def answer_span(project: Project, name: str, model: str, paces: Mapping[str, float]) -> Span:
    """`paces` holds the seconds per answer of the set-ups measured in this use case with this model. Without
    one, only the limits are sure: on the same SQL questions, one model writes the query alone and another
    thinks aloud for 1,300 tokens first."""
    if name in paces:
        return Span.exactly(paces[name])
    usual = answer_seconds(project, name, model)
    if name == TRAINED or (project.form.name == EMOJI and model == catalogue.DEFAULT_MODEL):
        return Span.exactly(usual)
    thought = project.baseline_thinking_tokens if name == THINKING else 0
    tokens = _longest_answer_tokens(project, name) + thought
    limits = (READING_SECONDS + TOKEN_SECONDS * tokens) * catalogue.model(model).answering_time
    thinking = thought_seconds(project, name, model)
    least = (usual - thinking) / NEAR + thinking * SHORTEST_THOUGHT
    return Span(least=least, most=max(usual * NEAR, limits))


def read_seconds(project: Project) -> float:
    """What the judge takes for one answer, or nothing when code compares them."""
    return ruled_seconds(project) if project.ruled else JUDGE_SECONDS if project.judged else 0.0


def score_span(
    project: Project, model: str, answers: Mapping[str, int], *, judged: int, paces: Mapping[str, float]
) -> Span:
    """`answers` counts the questions put to each variant that is not measured yet, and `judged` the answers
    that a judge reads."""
    asked = (answer_span(project, name, model, paces).times(count) for name, count in answers.items())
    around = SCORE_OVERHEAD_SECONDS + GENERAL_SECONDS + judged * read_seconds(project)
    return sum(asked, Span.exactly(around))


def plan(
    earlier: Past,
    *,
    model: str,
    settings: TrainSettings,
    rows: list[dict],
    system: str,
    scoring: Span,
    checks_seconds: float = 0,
    games_seconds: float = 0,
    done: int = 0,
    most_tokens: int = 0,
) -> dict:
    """`system` holds the instructions that the model reads with each example. `checks_seconds` is
    the time of the general checks that a person added to the run, and `games_seconds` that of the games that
    compare the new version with the one it goes on from.
    `most_tokens` is the limit of the use case, which a long question of its test can raise.
    `done` counts the steps that an earlier job of this training left in a checkpoint."""
    train_rows = max(1, len(rows))
    read = sizes(rows, system=system, model=model)
    tokens_per_step = read.mean * settings.batch_size
    total_steps = -(-train_rows // settings.batch_size) * settings.epochs
    size = max(most_tokens, read.longest)
    grouped, reads, filled = read_alone(rows, size), readings(settings.batch_size, size), tokens_per_step
    if grouped and read.sampled:
        most = turns.AT_ONCE_TOKENS[catalogue.gpu(settings.gpu).place]
        reads, filled = turns.readings(read.sampled, settings.batch_size, most)
    asked = {"model": model, "settings": settings, "tokens_per_step": tokens_per_step, "reads": reads}
    step_seconds, around, measured = _training_time(earlier, **asked, filled=filled)
    memory_gb, memory_measured = memory(earlier, **asked, longest=read.longest)
    assert 0 <= done < total_steps, f"{done} steps done out of {total_steps}"
    train_seconds = around + (total_steps - done) * step_seconds
    longest = settings.most_minutes * MINUTE or TRAIN_MAX_SECONDS
    assert longest <= TRAIN_LONGEST_SECONDS, f"a training of {longest} s is longer than the studio allows"
    train_limit = round(min(longest, max(TRAIN_MIN_SECONDS, train_seconds * SAFETY_FACTOR)))
    left = train_limit - around - ENDING_SECONDS
    ahead = _ahead(settings, total_steps, total_steps - done, left / step_seconds)
    train_seconds = around + ahead * step_seconds
    export_seconds = _measured_export(earlier, model=model) or EXPORT_EXPECTED_SECONDS
    jobs = [
        _job("train", settings, train_seconds, train_limit, catalogue.download_gb(model, settings.method)),
        _job("export", HERE, export_seconds, EXPORT_MAX_SECONDS, 0.0),
        {
            **_job("score", HERE, scoring.least, SCORE_MAX_SECONDS, 0.0),
            "slowest_seconds": round(scoring.most),
        },
    ]
    if checks_seconds:
        jobs.append(_job("benchmark", HERE, checks_seconds, BENCHMARK_MAX_SECONDS, 0.0))
    if games_seconds:
        jobs.append(_job("games", HERE, games_seconds, PLAY_MAX_SECONDS, 0.0))
    return {
        "jobs": jobs,
        "expected_usd": round(sum(job["expected_usd"] for job in jobs), 4),
        "worst_usd": round(sum(job["worst_usd"] for job in jobs), 4),
        "expected_seconds": round(sum(job["expected_seconds"] for job in jobs)),
        "slowest_seconds": round(sum(job.get("slowest_seconds", job["expected_seconds"]) for job in jobs)),
        "train_seconds": round(train_seconds),
        "total_steps": total_steps,
        "reaches_step": done + ahead,
        "goes_on_from": done,
        "tokens_per_step": round(tokens_per_step),
        "readings_per_step": round(reads, 2),
        "seconds_per_step": round(step_seconds, 4),
        "measured": measured,
        "memory_gb": memory_gb,
        "memory_measured": memory_measured,
        "lacks_memory": _lacks_memory(catalogue.gpu(settings.gpu), memory_gb),
        "fits": ahead > 0
        and train_seconds <= train_limit
        and scoring.least <= SCORE_MAX_SECONDS
        and checks_seconds <= BENCHMARK_MAX_SECONDS
        and games_seconds <= PLAY_MAX_SECONDS,
    }


def _ahead(settings: TrainSettings, total_steps: int, wanted: int, affordable: float) -> int:
    """The steps that a training limited in time should do, or 0 when there is no time for a check."""
    if not settings.most_minutes or affordable >= wanted:
        return wanted
    steps = int(max(0.0, affordable))
    return steps if steps >= total_steps // settings.checks else 0


def _lacks_memory(machine: catalogue.Gpu, needed: float) -> str:
    """What this Mac has free changes all the time, so it is only compared with all the memory it has."""
    has = mac_memory.total_gb() if machine.place == "mac" else machine.memory_gb
    if needed <= has * USABLE_MEMORY:
        return ""
    return (
        f"This needs about {needed:.0f} GB of memory and {machine.name.removeprefix('Modal, ')} has "
        f"{has:.0f}. Choose a machine with more, or a method that needs less."
    )


def highest(machine: catalogue.Rented, limit: int, download_gb: float) -> float:
    """What a job can cost at most, at the price of today."""
    files = DOWNLOAD_ATTEMPTS * catalogue.download_usd(machine.gpu, download_gb)
    return round(most_paid_seconds(limit) * catalogue.most_usd_per_second(machine) + files, 4)


def _job(kind: str, machine: catalogue.Rented, seconds: float, limit: int, download_gb: float) -> dict:
    files = catalogue.download_usd(machine.gpu, download_gb)
    return {
        "kind": kind,
        "gpu": machine.gpu,
        "expected_seconds": round(seconds),
        "expected_usd": round(seconds * catalogue.usd_per_second(machine) + files, 4),
        "max_seconds": limit,
        "download_gb": download_gb,
        "worst_usd": highest(machine, limit, download_gb),
    }


def automatic(plans: dict[str, dict]) -> str:
    """The cheapest card that has the memory and the time, among those whose speed real trainings gave. One
    that does every step comes first. When none can, the usual card's own plan says why."""
    able = [
        (plan["reaches_step"] < plan["total_steps"], plan["expected_usd"], card.id)
        for card, plan in ((card, plans[card.id]) for card in catalogue.CARDS)
        if (card.tried or plan["measured"]) and plan["fits"] and not plan["lacks_memory"]
    ]
    return min(able)[2] if able else catalogue.USUAL_CARD


def typical(
    earlier: Past,
    *,
    model: str,
    examples: int,
    settings: TrainSettings,
    system: str,
    like: Sequence[dict] = (),
    most_tokens: int = 0,
) -> list[dict]:
    """A first idea of one training with each method on each machine, and these other settings. `automatic`
    marks the card that the studio would take.
    `like` holds the examples that the use case has, so that this price and the one to approve agree."""
    usual = {"question": "x" * TYPICAL_QUESTION_CHARS, "answer": "x" * TYPICAL_ANSWER_CHARS}
    rows = [like[index % len(like)] if like else usual for index in range(examples)]
    ideas = []
    for method in catalogue.METHODS:
        asked = {machine.id: _with(settings, machine, method) for machine in catalogue.GPUS}
        plans = {
            gpu: plan(
                earlier,
                model=model,
                settings=chosen,
                rows=rows,
                system=system,
                scoring=NO_TIME,
                most_tokens=most_tokens,
            )
            for gpu, chosen in asked.items()
        }
        taken = automatic(plans)
        ideas += [
            {
                "gpu": gpu,
                "method": method.id,
                "automatic": gpu == taken,
                **_first_idea(asked[gpu], guess),
            }
            for gpu, guess in plans.items()
        ]
    return ideas


def _with(asked: TrainSettings, machine: catalogue.Gpu, method: catalogue.Method) -> TrainSettings:
    return asked.model_copy(
        update={
            "gpu": machine.id,
            "batch_size": asked.batch_size if asked.gpu == machine.id else machine.batch_size,
            "most_minutes": minutes_on(machine.id, asked.most_minutes),
            "method": method.id,
            "learning_rate": method.learning_rate,
        }
    )


def _first_idea(settings: TrainSettings, guess: dict) -> dict:
    train = guess["jobs"][0]
    names = ("expected_usd", "worst_usd", "measured", "memory_gb", "memory_measured", "lacks_memory", "fits")
    return {
        "expected_seconds": guess["train_seconds"],
        "most_seconds": train["max_seconds"],
        "usd_per_minute": round(catalogue.usd_per_second(settings) * MINUTE, 4),
        **{name: guess[name] for name in names},
    }
