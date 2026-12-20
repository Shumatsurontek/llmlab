"""Byte-level tokenizer: one token per UTF-8 byte, vocabulary of 256."""

from __future__ import annotations

from collections.abc import Sequence

VOCAB_SIZE = 256


class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(ids).decode("utf-8")
