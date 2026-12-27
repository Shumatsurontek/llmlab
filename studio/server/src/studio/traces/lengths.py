"""Counts tokens with the models' own tokenizers when they are on this Mac, or gives a careful guess."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from studio import catalogue

HUB = Path.home() / ".cache" / "huggingface" / "hub"
CHARS_PER_TOKEN = 2.5
FORMAT_TOKENS = {"system": 5, "user": 5, "assistant": 9, "tool": 8}
TOKENS_TO_START = 1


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


def most(texts: list[str]) -> list[int]:
    """The count of the model that needs the most tokens, since any of them can be chosen later."""
    present = [model.id for model in catalogue.MODELS if exact(model.id)] or [catalogue.DEFAULT_MODEL]
    return [max(counts) for counts in zip(*(count(texts, model) for model in present), strict=True)]


def of_messages(messages: list[tuple[str, int]]) -> int:
    """`FORMAT_TOKENS` is the most that a model of the catalogue adds around a message of each role."""
    return TOKENS_TO_START + sum(tokens + FORMAT_TOKENS[role] for role, tokens in messages)
