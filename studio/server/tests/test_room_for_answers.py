"""How long an answer and a thought may be in an imported use case, inside the room of one answer."""

from __future__ import annotations

from dataclasses import replace

import pytest
from studio.traces import lengths
from studio.traces.usecase import CALLS, LABELS, NUMBERS, TEXT, Shape, answer_room, thought_room

from studio import catalogue, llama, measure, prompt_check
from studio.projects import load_project

MODEL = catalogue.DEFAULT_MODEL
HELD = llama.CONTEXT_TOKENS // llama.PARALLEL


def shape(kind: str, marker: str = "") -> Shape:
    return Shape(kind=kind, tools={}, values={}, labels=(), problem="", marker=marker)


@pytest.mark.parametrize(
    ("asked", "longest", "room"),
    [
        (shape(NUMBERS, "####"), 300, 2048),
        (shape(NUMBERS), 5, 15),
        (shape(LABELS), 5, 15),
        (shape(CALLS), 900, 512),
        (shape(TEXT), 400, 528),
        (shape(TEXT), 3000, 2048),
    ],
)
def test_only_answers_that_reason_or_talk_get_more_room(asked, longest, room):
    assert answer_room(asked, longest) == room


def fixed(prompt: str, shown: list) -> int:
    said = [prompt, *(text for pair in shown for text in pair)]
    roles = ["system", *("user", "assistant") * len(shown)]
    return lengths.of_messages(list(zip(roles, lengths.most(said), strict=True)))


@pytest.mark.parametrize("message", [256, 1024, 4096])
def test_the_longest_message_its_thought_and_its_answer_fit_together(message):
    shown = [("why " * size, "because " * size) for size in (150, 120, 90, 60, 30, 10)]
    thought, kept = thought_room("Answer.", shown, message=message, answer=2048)
    assert 512 <= thought <= 2048
    assert fixed("Answer.", kept) + message + thought + 2048 <= HELD
    assert kept == shown[len(shown) - len(kept) :], "the longest solved examples go first"


def test_short_messages_keep_every_solved_example_and_the_whole_thought():
    shown = [("2 + 2", "4")] * 6
    assert thought_room("Add.", shown, message=256, answer=2048) == (2048, shown)


def test_a_thought_without_room_is_left_out_and_never_cut(one_token_a_word):
    prompt, shown = "Answer with care. " * 560, [("why " * size, "because " * size) for size in (90, 60, 30)]
    thought, kept = thought_room(prompt, shown, message=4096, answer=2048)
    assert thought == 0, "less than 512 tokens would cut most thoughts"
    assert kept, "the other prompts keep their examples"
    assert fixed(prompt, kept) + 4096 + 2048 <= HELD


@pytest.mark.parametrize(("room", "tried"), [(0, False), (511, False), (512, True), (2048, True)])
def test_the_page_says_when_the_set_up_that_thinks_is_not_tried(paths, connection, trainer, room, tried):
    project = replace(load_project(paths.projects, "tool-call"), baseline_thinking_tokens=room)
    assert ("thinking" in measure.baselines(project, MODEL)) == tried
    said = prompt_check.view(connection, paths, trainer, project, MODEL)["left_out"]
    assert said == ("" if tried else measure.NO_ROOM_TO_THINK)


def test_a_model_that_never_thinks_misses_nothing(paths):
    project = replace(load_project(paths.projects, "tool-call"), baseline_thinking_tokens=0)
    assert measure.left_out(project, "LiquidAI/LFM2.5-1.2B-Instruct") == ""


def test_every_use_case_of_the_studio_leaves_room_to_think(paths):
    for folder in paths.projects.iterdir():
        if (folder / "project.toml").is_file():
            assert measure.left_out(load_project(paths.projects, folder.name), MODEL) == "", folder.name
