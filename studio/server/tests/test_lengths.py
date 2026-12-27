"""The import must never accept a conversation that the training then finds too long."""

import json
import subprocess

import pytest
from studio.traces import lengths
from studio.trainer.mac import gpu_python

from studio import catalogue

SAID = [
    {"role": "system", "content": "Answer with one tool call."},
    {"role": "user", "content": "Which films are on tonight in Lyon?"},
    {"role": "assistant", "content": '{"tool": "find_movies", "arguments": {"location": "Lyon"}}'},
    {"role": "tool", "content": '{"name.movie_1": "The Long Road", "time.showing": "9:10pm"}'},
    {
        "role": "assistant",
        "content": '{"tool": "find_theaters", "arguments": {"name.movie": "The Long Road"}}',
    },
    {"role": "tool", "content": '{"name.theater_1": "Le Rex"}'},
    {"role": "assistant", "content": "It is on at Le Rex."},
    {"role": "user", "content": "Two seats, please."},
    {"role": "assistant", "content": '{"tool": "book_tickets", "arguments": {"num.tickets": 2}}'},
]
COUNT = """
import json, sys
from transformers import AutoTokenizer
model, revision, said = json.loads(sys.stdin.read())
tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
kept = tokenizer.apply_chat_template(said, return_dict=True, enable_thinking=False)
print(len(kept["input_ids"]))
"""


@pytest.mark.parametrize("model", catalogue.MODELS, ids=lambda model: model.name)
def test_the_import_never_counts_fewer_tokens_than_the_training(model):
    if not lengths.exact(model.id) or not gpu_python().is_file():
        pytest.skip("This model or the training tools aren't on this Mac")
    asked = json.dumps([model.id, model.revision, SAID])
    done = subprocess.run(
        [str(gpu_python()), "-c", COUNT], input=asked, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-500:]
    counted = lengths.most([message["content"] for message in SAID])
    bound = lengths.of_messages([(m["role"], n) for m, n in zip(SAID, counted, strict=True)])
    real = int(done.stdout.split()[-1])
    assert real <= bound <= real * 1.35, f"{bound} counted for {real} real tokens"
