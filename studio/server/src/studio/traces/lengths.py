"""Counts tokens with the model's own tokenizer when it is on this Mac, or gives a careful guess."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from studio import catalogue

HUB = Path.home() / ".cache" / "huggingface" / "hub"
CHARS_PER_TOKEN = 2.5
TOKENS_PER_MESSAGE = 6
TOKENS_TO_START = 4


@lru_cache(maxsize=4)
def _tokenizer(model_id: str):
    model = catalogue.model(model_id)
    folder = HUB / f"models--{model.id.replace('/', '--')}" / "snapshots" / model.revision
    if not (folder / "tokenizer.json").is_file():
        return None
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(folder / "tokenizer.json")).compile()


def exact(model_id: str) -> bool:
    return _tokenizer(model_id) is not None


def count(texts: list[str], model_id: str) -> list[int]:
    tokenizer = _tokenizer(model_id)
    if tokenizer is None:
        return [math.ceil(len(text) / CHARS_PER_TOKEN) for text in texts]
    found = tokenizer.encode_batch(texts, add_special_tokens=False, padding=None, truncation=None)
    return [len(encoding.ids) for encoding in found]


def of_messages(tokens: list[int]) -> int:
    """What the chat format adds is bounded from above, so that nothing is found too long once in training."""
    return TOKENS_TO_START + sum(count + TOKENS_PER_MESSAGE for count in tokens)
