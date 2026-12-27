"""The tokens, the time and the memory that a training is announced with, against what real ones took."""

from __future__ import annotations

import random

import pytest
from conftest import PROJECTS
from studio.games import opening, teach, worlds
from studio.settings import STARTING_SETTINGS
from studio.traces import lengths
from studio_gpu import turns

from studio import catalogue, estimate, tools
from studio.projects import load_project

NONE = {"train": [], "export": []}
QWEN, LFM = "Qwen/Qwen3-1.7B", "LiquidAI/LFM3-1.7B"
SHORT = [{"question": "Where is my parcel? It was due on Monday.", "answer": "📦❓"}] * 40
EMOJI_RULE = load_project(PROJECTS, "emoji").training_prompt

GAMES = [teach._conversation(game) for game in worlds.batch(20, 400)]


@pytest.fixture
def no_tokenizer(monkeypatch):
    monkeypatch.setattr(lengths, "_tokenizer", lambda _: None)
    estimate._counted.cache_clear()
    yield
    estimate._counted.cache_clear()


def guess(rows, *, system, model, **settings) -> dict:
    chosen = STARTING_SETTINGS.model_copy(update={"gpu": "mac", "batch_size": 4, "epochs": 1, **settings})
    return estimate.plan(
        NONE, model=model, settings=chosen, rows=rows, system=system, scoring=estimate.NO_TIME
    )


def test_long_instructions_count_in_every_example(no_tokenizer):
    few, many = (estimate.sizes(SHORT, system=text, model=LFM).mean for text in ("", "Rule. " * 200))
    assert many - few == pytest.approx(1200 / estimate.INSTRUCTION_CHARS_PER_TOKEN, abs=1)


def test_a_short_text_is_announced_as_before_when_no_tokenizer_can_count(no_tokenizer):
    characters = len(SHORT[0]["question"]) + len(SHORT[0]["answer"])
    before = characters / 2.5 + 45
    assert estimate.sizes(SHORT, system=EMOJI_RULE, model=LFM).mean == pytest.approx(before, rel=0.08)


def test_earlier_answers_are_read_again_only_by_a_model_that_forgets_its_thoughts(no_tokenizer):
    alone = [{**row, "learned": []} for row in GAMES]
    for model, again in ((QWEN, True), (LFM, False)):
        every, last = (estimate.sizes(rows, system="", model=model).mean for rows in (GAMES, alone))
        assert (every > 1.1 * last) if again else every == last


def test_a_sample_gives_the_length_of_all_the_examples(no_tokenizer):
    rows = [{"question": "x" * (20 + at % 97), "answer": "y" * (at % 31)} for at in range(3000)]
    every = sum(estimate.sizes([row], system="", model=LFM).mean for row in rows) / len(rows)
    found = estimate.sizes(rows, system="", model=LFM)
    assert found.mean == pytest.approx(every, rel=0.02)
    assert found.longest == max(estimate.sizes([row], system="", model=LFM).longest for row in rows)


def test_the_longest_example_decides_the_memory():
    short, long, whole = (
        [_first_guess("mac", QWEN, "lora", 8, longest) for longest in lengths_read]
        for lengths_read in ((85, 256), (257, 1024), (1025, 4096, 5120))
    )
    for needed in (short, long, whole):
        assert needed == sorted(set(needed)), "one long text among short ones needs the room"


@pytest.mark.skipif(not lengths.exact(QWEN), reason="the tokenizer of this model isn't on this Mac")
def test_the_estimate_of_the_real_crafting_training_is_close_and_never_under():
    """Measured on 27 December 2026: 7,195 tokens and 9.84 s a step, 3,930 tokens at most, 23.6 GB."""
    shown = [
        {"role": role, "content": text}
        for turn in opening.solved()
        for role, text in zip(("user", "assistant"), turn, strict=True)
    ]
    rows = [
        {**row, "history": shown + row["history"], "learned": [len(shown) + at for at in row["learned"]]}
        for row in (teach._conversation(game) for game in worlds.batch(20, 3000))
    ]
    told = guess(rows, system=opening.RULES, model=QWEN)
    assert told["tokens_per_step"] == pytest.approx(7195, rel=0.03)
    assert 9.84 <= told["seconds_per_step"] <= 1.2 * 9.84
    assert 23.6 <= told["memory_gb"] <= 1.2 * 23.6


MEASURED_SECONDS_FOR_1000_TOKENS = [
    ("mac", LFM, 0.80 / 0.497),
    ("mac", LFM, 6.06 / 3.502),
    ("mac", "Qwen/Qwen3-0.6B", 0.47 / 0.472),
    ("mac", "Qwen/Qwen3-0.6B", 1.50 / 1.311),
    ("mac", QWEN, 9.84 / 7.195),
    ("L4", LFM, 0.58 / 0.993),
    ("L4", QWEN, 0.63 / 0.950),
]


@pytest.mark.parametrize(("gpu", "model", "took"), MEASURED_SECONDS_FOR_1000_TOKENS)
def test_the_first_guess_of_speed_holds_every_real_training(gpu, model, took):
    machine = catalogue.gpu(gpu)
    guessed = machine.seconds_per_1k_tokens * catalogue.model(model).training_time[machine.place]
    assert 0.95 * took <= guessed <= 1.5 * took


LFM_SMALL, QWEN_SMALL = "LiquidAI/LFM2.5-1.2B-Instruct", "Qwen/Qwen3-0.6B"
MEASURED_STEPS_AT_MODAL = [
    (LFM, 16, 993, 1, 0.58),
    (QWEN, 16, 950, 1, 0.63),
    (QWEN_SMALL, 16, 904, 1, 0.67),
    (LFM, 16, 3725, 4, 2.35),
    (QWEN, 8, 2043, 8, 4.61),
    (LFM, 8, 14830, 8, 7.19),
]


def rented(**settings):
    return STARTING_SETTINGS.model_copy(update={"gpu": "L4", "batch_size": 8, "epochs": 1, **settings})


@pytest.mark.parametrize(("model", "batch", "tokens", "reads", "took"), MEASURED_STEPS_AT_MODAL)
def test_no_real_step_at_modal_took_longer_than_its_first_guess(model, batch, tokens, reads, took):
    """L4, December 2026. The card was busy 20 to 28% of the time in the third and fifth ones, whose readings
    are short, and 100% in the last one, where each example is read alone and holds 1,850 tokens."""
    asked = {"model": model, "settings": rented(batch_size=batch), "tokens_per_step": tokens}
    assert took <= estimate._training_time(NONE, **asked, reads=reads)[0] <= 1.7 * took


ONE_ANSWER = [{"question": "word " * 180, "answer": "SELECT 1"}] * 80
SEVERAL = [{**row, "history": GAMES[0]["history"][:2], "learned": [1]} for row in ONE_ANSWER]


@pytest.mark.parametrize(
    ("rows", "limit"), [(SEVERAL, 1024), (ONE_ANSWER, 4096), ([*ONE_ANSWER, *SEVERAL[:1]], 1024)]
)
def test_examples_of_about_200_tokens_are_announced_as_read_in_a_few_groups(one_token_a_word, rows, limit):
    asked = {"model": LFM, "settings": rented(batch_size=16), "system": "", "scoring": estimate.NO_TIME}
    told = estimate.plan(NONE, **asked, rows=rows, most_tokens=limit)
    assert 1 < told["readings_per_step"] <= 3
    assert told["seconds_per_step"] >= told["readings_per_step"] * 0.7


SPREADS = {
    "short": lambda draw: draw.randint(40, 120),
    "sql": lambda draw: min(4000, 80 + int(draw.lognormvariate(5, 0.6))),
    "talks": lambda draw: max(150, int(draw.gauss(540, 130))),
    "mixed": lambda draw: min(4000, 60 + int(draw.lognormvariate(6, 0.9))),
}


@pytest.fixture(params=SPREADS)
def spread(request, monkeypatch):
    """Examples of many lengths, counted as they are drawn."""
    draw = random.Random(4)
    made = [SPREADS[request.param](draw) for _ in range(estimate.SAMPLED_ROWS)]
    known = estimate.Sizes(mean=sum(made) / len(made), longest=max(made), sampled=tuple(made))
    monkeypatch.setattr(estimate, "sizes", lambda *_, **__: known)
    return made


@pytest.mark.parametrize("model", [LFM, QWEN])
def test_the_price_counts_the_wait_and_the_filler_of_each_group(spread, model):
    settings, draw = rented(), random.Random(9)
    asked = {"settings": settings, "system": "", "scoring": estimate.NO_TIME, "most_tokens": 4096}
    told = estimate.plan(NONE, model=model, **asked, rows=ONE_ANSWER)["seconds_per_step"]
    took, steps = 0.0, 400
    for _ in range(steps):
        lengths_read = draw.choices(spread, k=settings.batch_size)
        for group in turns.grouped(lengths_read, turns.AT_ONCE_TOKENS["modal"]):
            filled = len(group) * max(lengths_read[place] for place in group)
            took += estimate._guessed_step(model, settings, filled, 1)
    assert 0.94 * took / steps <= told <= 1.1 * took / steps


def test_a_group_at_modal_holds_less_than_the_longest_text_that_was_measured_there():
    """Games of up to 2,337 tokens used 7.8 GB, read one at a time, where the studio announced 9.7."""
    assert turns.AT_ONCE_TOKENS["modal"] < 2337
    assert _first_guess("L4", LFM, "lora", 16, 300) >= 7.8


def test_this_mac_reads_one_example_at_a_time_as_before(spread):
    reads, filled = turns.readings(spread, 8, turns.AT_ONCE_TOKENS["mac"])
    assert reads == 8 and filled == pytest.approx(8 * sum(spread) / len(spread))


def test_a_run_that_only_waited_says_nothing_good_of_the_speed_of_a_run_that_reads():
    waited = past_run(4.61, 2043, readings_per_step=8)
    asked = {"model": QWEN, "settings": rented(), "tokens_per_step": 2043, "reads": 1.9}
    first, *_ = estimate._training_time(NONE, **asked, filled=2500)
    after, _, measured = estimate._training_time({"train": [waited], "export": []}, **asked, filled=2500)
    assert not measured and after == first, "4.61 s for 8 readings is quicker than the first guess"


def test_a_long_test_question_reaches_every_page_that_shows_a_price(studio, client, monkeypatch):
    asked = {**STARTING_SETTINGS.model_dump(), "project": "emoji", "new_examples": 200, "max_loops": 1}
    asked |= {"writer": "stand-in", "writer_model": "claude-sonnet-5-6", "pilot_model": "claude-sonnet-5-6"}

    def shown() -> list[float]:
        pipeline_id = studio.create(gpu="L4", batch_size=16)
        studio.advance(pipeline_id)
        studio.approve_examples(pipeline_id)
        studio.advance(pipeline_id)
        ideas = client.get("/api/ceiling", params=asked).json()["estimates"][LFM]
        idea = next(one for one in ideas if (one["gpu"], one["method"]) == ("L4", "lora"))
        desk = tools.Desk(
            connection=studio.connection, paths=studio.paths, project=studio.project, writer="stand-in"
        )
        told = tools._models(desk, tools.Read(tool="models", version=0, other=0))[1]["models"][0]
        said = next(one for one in told["one_training_with_lora"] if one["machine"] == "L4")
        priced = studio.step(pipeline_id, "price")["outputs"]["train_seconds"]
        return [priced, idea["expected_seconds"], 60 * said["minutes"]]

    before, real = shown(), estimate.plan
    seen = []

    def with_a_long_question(*given, most_tokens: int = 0, **more) -> dict:
        seen.append(most_tokens)
        return real(*given, most_tokens=1024 if most_tokens else 0, **more)

    monkeypatch.setattr(estimate, "plan", with_a_long_question)
    assert all(after >= before + 60 for before, after in zip(before, shown(), strict=True))
    assert set(seen) == {studio.project.most_tokens}


def past_run(seconds: float, tokens: int, **more) -> tuple[dict, dict]:
    took = {"seconds_per_step": seconds, "tokens_per_step": tokens, "training_seconds": 100}
    ran = {**took, "job_seconds": 200, "peak_memory_gb": 4.4, **more}
    return {"model": QWEN, "settings": rented().model_dump()}, ran


def test_a_training_is_measured_only_by_those_that_read_as_many_times():
    usual, alone = past_run(1.4, 2043), past_run(4.7, 2043, readings_per_step=8, peak_memory_gb=5.5)
    earlier = {"train": [usual, alone], "export": []}
    asked = {"model": QWEN, "settings": rented(), "tokens_per_step": 2043}
    for reads, took, used in ((1, 1.4, 4.4), (8, 4.7, 5.5)):
        assert estimate._training_time(earlier, **asked, reads=reads) == (took, 100, True)
        assert estimate.memory(earlier, **asked, longest=300, reads=reads) == (used, True)
    step, _, measured = estimate._training_time({**earlier, "train": [usual]}, **asked, reads=8)
    assert not measured and step > 3 * 1.4, "a run that read them together says nothing of the wait"


@pytest.mark.parametrize("reads", [1, 8])
def test_an_estimate_is_never_below_a_measured_run(reads):
    took = [4.2, 4.9, 4.4]
    train = [past_run(seconds, 2043, readings_per_step=reads, job_seconds=100 + seconds) for seconds in took]
    asked = {"model": QWEN, "settings": rented(), "tokens_per_step": 2043, "reads": reads}
    assert estimate._training_time({"train": train, "export": []}, **asked) == (4.9, pytest.approx(4.9), True)


MEASURED_MEMORY = [
    ("mac", LFM, "lora", 8, 85, 10.0),
    ("mac", LFM, "loraplus", 8, 85, 10.0),
    ("mac", LFM, "dora", 8, 85, 13.2),
    ("mac", LFM, "qlora", 8, 85, 6.6),
    ("mac", LFM, "full", 8, 85, 41.7),
    ("mac", LFM, "lora", 8, 183, 12.2),
    ("mac", LFM, "lora", 8, 968, 14.6),
    ("mac", LFM, "lora", 16, 1024, 21.9),
    ("mac", LFM_SMALL, "lora", 8, 107, 7.3),
    ("mac", QWEN_SMALL, "lora", 8, 87, 5.2),
    ("mac", QWEN_SMALL, "lora", 8, 456, 6.4),
    ("mac", QWEN, "lora", 4, 3930, 23.6),
    ("L4", LFM, "lora", 16, 85, 4.4),
    ("L4", LFM_SMALL, "full", 16, 83, 12.7),
    ("L4", QWEN, "lora", 16, 87, 4.4),
    ("L4", QWEN_SMALL, "full", 16, 176, 7.1),
]


def _first_guess(gpu, model, method, batch, longest) -> float:
    settings = STARTING_SETTINGS.model_copy(update={"gpu": gpu, "method": method, "batch_size": batch})
    return estimate.memory(NONE, model=model, settings=settings, tokens_per_step=1, longest=longest)[0]


@pytest.mark.parametrize(("gpu", "model", "method", "batch", "longest", "used"), MEASURED_MEMORY)
def test_no_real_training_used_more_memory_than_its_first_guess(gpu, model, method, batch, longest, used):
    assert used <= _first_guess(gpu, model, method, batch, longest) <= 1.3 * used


def test_two_models_with_as_many_weights_need_as_much_memory():
    here, there = (_first_guess("mac", model, "lora", 8, 85) for model in (LFM, QWEN))
    assert abs(here - there) < 0.2, "the size of a file says nothing: Qwen's holds its vocabulary twice"


@pytest.mark.parametrize("model", [LFM, LFM_SMALL, QWEN_SMALL, QWEN])
@pytest.mark.parametrize("method", [method.id for method in catalogue.METHODS])
def test_the_margin_refuses_no_short_training_on_a_mac_with_64_gb(monkeypatch, model, method):
    monkeypatch.setattr(estimate.mac_memory, "total_gb", lambda: 68.7)
    for longest in (85, 256):
        needed = _first_guess("mac", model, method, 8, longest)
        assert estimate._lacks_memory(catalogue.gpu("mac"), needed) == ""
