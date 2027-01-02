"""A version learns further from where it stands. A tiny model with random weights says so, on the processor,
with the real trainer and a real add-on written and read again."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from studio.trainer.mac import gpu_python
from studio_gpu import train

LEARNED = 0.2
GO_ON = """
import json, sys, tempfile
from pathlib import Path
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig
from studio_gpu import methods

torch.set_num_threads(2)
RANK = 4
words = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(models.WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2}, unk_token="<pad>")),
    pad_token="<pad>", eos_token="</s>")


def original():
    torch.manual_seed(5)
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=4, head_dim=8,
        num_key_value_heads=2, num_hidden_layers=2, pad_token_id=0, bos_token_id=1, eos_token_id=2))


def loss(model, ids):
    model.eval()
    with torch.no_grad():
        return float(model(input_ids=torch.tensor([ids]), labels=torch.tensor([ids])).loss)


def learn(model, ids, add_on):
    with tempfile.TemporaryDirectory() as folder:
        trainer = methods.trainer_class("lora", learning_rate=0.01, device="cpu")(
            model=model, peft_config=add_on, processing_class=words,
            train_dataset=Dataset.from_list([{"input_ids": ids}] * 8),
            args=SFTConfig(output_dir=folder, max_steps=20, per_device_train_batch_size=2, learning_rate=0.01,
                           report_to="none", disable_tqdm=True, save_strategy="no", use_cpu=True, bf16=False,
                           max_length=64, seed=42))
        trainer.train()
        return trainer.model


first, second = [1, *range(10, 40), 2], [1, *range(90, 60, -1), 2]
out = Path(tempfile.mkdtemp())
MODULES = ("q_proj", "v_proj", "up_proj", "down_proj")
add_on = methods.adapter("lora", rank=RANK, modules=MODULES, untouched=[])
taught = learn(original(), first, add_on)
taught.save_pretrained(out)
found = {"untrained": loss(original(), first), "taught": loss(taught, first)}
again = methods.go_on("lora", original(), out, rank=RANK)
found["read_again"] = loss(again, first)
found["second_before"] = loss(again, second)
frozen = {name: held.detach().clone() for name, held in again.named_parameters() if not held.requires_grad}
learns = [name for name, held in again.named_parameters() if held.requires_grad]
found["trained"] = sorted({name.split(".")[-3] for name in learns})
further = learn(again, second, None)
found["second_after"] = loss(further, second)
found["original_moved"] = [
    name for name, held in further.named_parameters()
    if name in frozen and not torch.equal(held, frozen[name])]
try:
    methods.go_on("lora", original(), out, rank=RANK * 2)
    found["other_rank"] = ""
except AssertionError as refused:
    found["other_rank"] = str(refused)
print("FOUND" + json.dumps(found))
"""


@pytest.fixture(scope="module")
def found():
    python = gpu_python()
    if not python.is_file():
        pytest.skip("the training tools aren't on this Mac")
    package = str(Path(train.__file__).parents[1])
    said = subprocess.run(
        [str(python), "-c", GO_ON],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": package, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
    )
    assert said.returncode == 0, said.stderr[-3000:]
    return json.loads(said.stdout.rsplit("FOUND", 1)[1])


def test_it_starts_where_the_version_stands_and_not_from_the_original(found):
    assert found["taught"] < found["untrained"] - LEARNED, "the first training taught something"
    assert found["read_again"] == pytest.approx(found["taught"], rel=1e-5)


def test_it_learns_further_and_only_the_add_on_moves(found):
    assert found["second_after"] < found["second_before"] - LEARNED
    assert found["trained"] == ["lora_A", "lora_B"] and found["original_moved"] == []


def test_an_add_on_of_another_size_is_refused(found):
    assert "rank 4, and rank 8 was approved" in found["other_rank"]
