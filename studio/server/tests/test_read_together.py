"""The examples of a step are read in groups, with filler. The model must learn exactly what it learns when it
reads them one by one. Tiny models with random weights say so, on the processor, with the real trainer."""

import json
import os
import random
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
from studio.trainer.mac import gpu_python
from studio_gpu import train, turns
from test_every_answer import MadeUp, conversations

ROWS, ASIDE, BATCH, EPOCHS = 13, 11, 8, 2
MOST = turns.AT_ONCE_TOKENS["modal"]
ROUNDING_OF_32_BITS = 1.2e-7
SAME = 8 * ROUNDING_OF_32_BITS
TRAIN = """
import json, sys, tempfile
import torch
from datasets import Dataset
from transformers import Lfm3Config, Lfm3ForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from tokenizers import Tokenizer, models
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from studio_gpu import turns

asked = json.loads(sys.stdin.read())
torch.set_num_threads(2)
size = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=4, head_dim=8,
            num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
layers = ["conv", "full_attention", "sliding_attention", "conv"]
KINDS = {
    "qwen": lambda: Qwen3ForCausalLM(Qwen3Config(**size, num_hidden_layers=3)),
    "lfm": lambda: Lfm3ForCausalLM(
        Lfm3Config(**size, num_hidden_layers=4, layer_types=layers, sliding_window=16)),
}
words = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(models.WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2}, unk_token="<pad>")),
    pad_token="<pad>", eos_token="</s>")


def mean_loss_of_plain_texts(model, texts):
    means = []
    for answers in texts:
        found = []
        for ids, first in answers:
            logits = model(input_ids=torch.tensor([ids])).logits[0, first - 1 : -1]
            said = torch.tensor(ids[first:])
            found.append(torch.nn.functional.cross_entropy(logits, said, reduction="none"))
        means.append(torch.cat(found).mean())
    return float(torch.stack(means).mean())


def run(kind, most):
    torch.manual_seed(5)
    model = KINDS[kind]().to(torch.float64)
    start = torch.cat([p.detach().flatten() for p in model.parameters()])
    seen = {"order": [], "gradient": None}
    with torch.no_grad():
        reference = mean_loss_of_plain_texts(model, asked[kind]["texts"])

    class Watch(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **_):
            if seen["gradient"] is None:
                seen["gradient"] = torch.cat([p.grad.flatten() for p in model.parameters()])

    collate = turns.in_groups(most)

    def watched(rows):
        seen["order"].append(sorted(len(row["input_ids"]) for row in rows))
        return collate(rows)

    with tempfile.TemporaryDirectory() as folder:
        trainer = turns.with_every_answer(SFTTrainer)(
            model=model, processing_class=words, data_collator=watched, callbacks=[Watch()],
            train_dataset=Dataset.from_list(asked[kind]["rows"]),
            eval_dataset=Dataset.from_list(asked[kind]["aside"]),
            args=SFTConfig(
                output_dir=folder, use_cpu=True, num_train_epochs=asked["epochs"], learning_rate=1e-3,
                per_device_train_batch_size=asked["batch"], per_device_eval_batch_size=asked["batch"],
                max_grad_norm=0, logging_steps=1, eval_strategy="epoch", save_strategy="no", bf16=False,
                report_to="none", disable_tqdm=True, max_length=4096, seed=7,
                dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False))
        untrained = trainer.evaluate()["eval_loss"]
        trainer.train()
    moved = torch.cat([p.detach().flatten() for p in model.parameters()]) - start
    logs = trainer.state.log_history
    return {
        "steps": trainer.state.global_step, "readings": trainer.readings, "order": seen["order"],
        "losses": [log["loss"] for log in logs if "loss" in log],
        "validation": [log["eval_loss"] for log in logs if "eval_loss" in log and log["step"]],
        "plain": reference, "untrained": untrained,
    }, seen["gradient"], moved


found = {}
for kind in KINDS:
    (alone, one, moved), (together, other, also) = run(kind, 1), run(kind, asked["most"])
    found[kind] = {
        "alone": alone, "together": together,
        "gradient": float((one - other).norm() / one.norm()),
        "moved": float((moved - also).norm() / moved.norm()),
    }
print(json.dumps(found))
"""


SPEC = {"system": "Play.", "thinking_switch": True}


def small(token: int) -> int:
    """The same token in a small vocabulary."""
    return token if token == turns.IGNORED else 3 + token % 125


def encoded(kind: str, rows: list[dict]) -> list[dict]:
    made = []
    for row in rows:
        entry = train.every_answer_of(SPEC, row, MadeUp(kind))
        made.append({**entry, **{name: list(map(small, entry[name])) for name in ("input_ids", "labels")}})
    return made


def read_by_the_model(kind: str, row: dict) -> list[tuple[list[int], int]]:
    """For each answer to learn, the whole text when the model has just given it, and where it starts."""
    asked = train.conversation(SPEC, row)
    said, model = [*asked["prompt"], *asked["completion"]], MadeUp(kind)
    options, found = {"return_dict": True, "enable_thinking": False}, []
    for place in (*(place + 1 for place in row.get("learned", ())), len(said) - 1):
        question = model.apply_chat_template(said[:place], add_generation_prompt=True, **options)
        whole = model.apply_chat_template(said[: place + 1], **options)["input_ids"]
        found.append((list(map(small, whole)), len(question["input_ids"])))
    return found


@pytest.fixture(scope="module")
def trained():
    if not gpu_python().is_file():
        pytest.skip("the training tools aren't on this Mac")
    asked = {"epochs": EPOCHS, "batch": BATCH, "most": MOST}
    for name, kind in (("qwen", "dropped later"), ("lfm", "always there")):
        said = conversations(ROWS + ASIDE)
        rows = encoded(kind, said)
        texts = [read_by_the_model(kind, row) for row in said[ROWS:]]
        asked[name] = {"rows": rows[:ROWS], "aside": rows[ROWS:], "texts": texts}
    assert any(max(row["branch"]) for row in asked["qwen"]["rows"]), "some answers have a branch"
    path = {"PYTHONPATH": str(Path(turns.__file__).parents[1]), "HF_HUB_OFFLINE": "1"}
    done = subprocess.run(
        [str(gpu_python()), "-c", TRAIN],
        input=json.dumps(asked),
        env={**os.environ, **path, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout.splitlines()[-1])


def test_a_group_holds_close_lengths_and_never_more_than_the_limit():
    draw = random.Random(2)
    for _ in range(500):
        most = draw.choice([1, 300, 1024, 2048])
        read = [draw.randint(5, 2500) for _ in range(draw.randint(1, 16))]
        groups = turns.grouped(read, most)
        assert sorted(place for group in groups for place in group) == list(range(len(read)))
        for group in groups:
            assert len(group) == 1 or len(group) * max(read[place] for place in group) <= most
        spans = [[read[place] for place in group] for group in groups]
        assert all(max(one) <= min(two) for one, two in pairwise(spans))


def test_a_step_is_read_in_the_fewest_groups_and_they_are_about_as_large():
    assert turns.grouped([100] * 8, 2048) == [list(range(8))]
    assert turns.grouped([3000, 50, 2500], 2048) == [[1], [2], [0]]
    sizes = [len(group) for group in turns.grouped([250] * 10, 2048)]
    assert sizes == [5, 5], "eight and two would make the card wait for the second"


@pytest.mark.parametrize("model", ["qwen", "lfm"])
def test_examples_read_together_teach_what_they_teach_one_by_one(trained, model):
    alone, together = trained[model]["alone"], trained[model]["together"]
    assert alone["readings"] == EPOCHS * ROWS and together["readings"] <= alone["readings"] / 2
    assert alone["losses"] == pytest.approx(together["losses"], rel=SAME)
    assert trained[model]["gradient"] < SAME, "each weight is pushed the same way, as far"
    assert trained[model]["moved"] < SAME, "each weight ends at the same place"


@pytest.mark.parametrize("model", ["qwen", "lfm"])
@pytest.mark.parametrize("way", ["alone", "together"])
def test_each_answer_is_judged_after_what_the_model_reads_when_it_gives_it(trained, model, way):
    found = trained[model][way]
    assert found["untrained"] == pytest.approx(found["plain"], rel=SAME)


@pytest.mark.parametrize("model", ["qwen", "lfm"])
def test_the_validation_counts_each_example_once_whatever_its_group(trained, model):
    alone, together = trained[model]["alone"], trained[model]["together"]
    assert len(alone["validation"]) == EPOCHS
    assert alone["validation"] == pytest.approx(together["validation"], rel=SAME)


@pytest.mark.parametrize("model", ["qwen", "lfm"])
def test_the_steps_stay_the_same_with_the_same_examples_in_each(trained, model):
    alone, together = trained[model]["alone"], trained[model]["together"]
    assert alone["steps"] == together["steps"] == EPOCHS * -(-ROWS // BATCH)
    assert alone["order"] == together["order"]
