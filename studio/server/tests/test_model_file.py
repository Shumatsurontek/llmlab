"""The exported file must work alone, and carrying a prompt must change neither the weights nor a score."""

import struct
from pathlib import Path

import jinja2
import pytest
from studio.errors import Refused, StudioError

from studio import library, model_file

PROMPT = 'Reply only with emoji 🐿️. Never "words"\nor \\ letters.'
PLAIN = (
    "{%- set enable_thinking = enable_thinking | default(true) -%}"
    "{%- for message in messages -%}<{{ message.role }}>{{ message.content }}{%- endfor -%}"
    "{%- if enable_thinking -%}<think>{%- endif -%}"
)
ASKED = [{"role": "user", "content": "Hello"}]


def whole_file(template: str, *, weights: bytes, alignment: int = 32) -> bytes:
    """Settings before and after the template, a list of words, and one tensor."""

    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value.encode())) + value.encode()

    settings = [
        text("general.alignment") + struct.pack("<II", 4, alignment),
        text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("é"),
        text(model_file.TEMPLATE) + struct.pack("<I", 8) + text(template),
        text("tokenizer.ggml.add_bos_token") + struct.pack("<IB", 7, 1),
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(settings)) + b"".join(settings)
    head += text("output.weight") + struct.pack("<IQIQ", 1, len(weights), 24, 0)
    return head + b"\0" * (-len(head) % alignment) + weights


@pytest.mark.parametrize("alignment", [32, 64])
@pytest.mark.parametrize("prompt", [PROMPT, "x" * 5000])
def test_the_file_keeps_its_weights_and_its_own_template_behind_the_prompt(tmp_path, alignment, prompt):
    path, weights = tmp_path / "model.gguf", bytes(range(256)) * 3
    path.write_bytes(whole_file(PLAIN, weights=weights, alignment=alignment))
    assert model_file.carried_prompt(path) is None and model_file.own_template(path) is None
    size = model_file.add_prompt(path, prompt)
    content = path.read_bytes()
    assert size == len(content) and content.endswith(weights)
    assert (len(content) - len(weights)) % alignment == 0, "llama.cpp reads the weights at an aligned place"
    assert model_file.carried_prompt(path) == prompt
    assert model_file.own_template(path) == PLAIN
    assert list(tmp_path.iterdir()) == [path], "no draft is left behind"


def test_a_second_prompt_replaces_the_first(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(model_file.simulated(PLAIN))
    model_file.add_prompt(path, "One")
    model_file.add_prompt(path, "Two")
    assert model_file.carried_prompt(path) == "Two" and model_file.own_template(path) == PLAIN


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (ASKED, f"<system>{PROMPT}<user>Hello"),
        ([{"role": "system", "content": "Mine"}, *ASKED], "<system>Mine<user>Hello"),
        ([{"role": "developer", "content": "Mine"}, *ASKED], "<developer>Mine<user>Hello"),
    ],
)
def test_the_prompt_is_a_default_that_an_app_can_replace(tmp_path, messages, expected):
    path = tmp_path / "model.gguf"
    path.write_bytes(model_file.simulated(PLAIN))
    model_file.add_prompt(path, PROMPT)
    assert jinja2.Template(model_file.template(path)).render(messages=messages) == expected


def test_a_cut_or_foreign_file_is_refused_and_left_as_it_was(tmp_path):
    path = tmp_path / "model.gguf"
    for content in (whole_file(PLAIN, weights=b"1234")[:90], b"GGUF" + b"\xff" * 40, b"PK not a model"):
        path.write_bytes(content)
        with pytest.raises(StudioError):
            model_file.add_prompt(path, PROMPT)
        assert path.read_bytes() == content


def test_an_exported_model_carries_the_prompt_it_was_trained_with(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    (version,) = library.models(studio.connection, studio.paths, studio.project)
    assert version["prompt_in_file"] == studio.project.training_prompt
    path = studio.paths.run_dir(pipeline_id, 1) / "model.gguf"
    path.write_bytes(model_file.simulated())
    (version,) = library.models(studio.connection, studio.paths, studio.project)
    assert version["prompt_in_file"] is None, "an older file is reported as it is, and not changed"
    library.add_prompt(studio.connection, studio.paths, studio.project, pipeline_id, 1)
    assert model_file.carried_prompt(path) == studio.project.training_prompt
    studio.connection.execute("UPDATE pipelines SET status = 'running' WHERE id = ?", (pipeline_id,))
    with pytest.raises(Refused, match="still working"):
        library.add_prompt(studio.connection, studio.paths, studio.project, pipeline_id, 1)


def test_the_studio_measures_with_the_template_of_the_model_and_not_with_the_prompt(tmp_path, monkeypatch):
    from studio import llama

    started = []
    monkeypatch.setattr(llama.subprocess, "Popen", lambda command, **_: started.append(command))
    monkeypatch.setattr(llama.LlamaServer, "_wait", lambda self, log: None)
    path = tmp_path / "model.gguf"
    path.write_bytes(model_file.simulated(PLAIN))
    llama.LlamaServer("server", path, life_seconds=5, log=tmp_path / "chat.txt")
    model_file.add_prompt(path, PROMPT)
    llama.LlamaServer("server", path, life_seconds=5, log=tmp_path / "chat.txt")
    assert "--chat-template-file" not in started[0]
    given = started[1][started[1].index("--chat-template-file") + 1]
    assert Path(given).read_text(encoding="utf-8") == PLAIN


def test_a_damaged_file_is_said_on_its_version_and_hides_no_score(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    path = Path(studio.step(pipeline_id, "export")["outputs"]["path"])
    path.write_bytes(b"not a model")
    line = library.models(studio.connection, studio.paths, studio.project)[0]
    assert line["on_this_mac"] and line["prompt_in_file"] is None and "GGUF" in line["file_problem"]
    assert line["path"] == str(path)
    assert library.benchmark(studio.connection, studio.paths, studio.project)["lines"]


def test_the_address_of_a_file_is_given_only_while_the_file_is_there(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    path = Path(studio.step(pipeline_id, "export")["outputs"]["path"])
    path.unlink()
    line = library.models(studio.connection, studio.paths, studio.project)[0]
    assert line["path"] is None and not line["on_this_mac"] and line["bytes"]
