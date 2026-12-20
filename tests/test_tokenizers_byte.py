from __future__ import annotations

import pytest

from llmlab.tokenizers.byte import ByteTokenizer

SAMPLES = [
    "",
    "plain ascii",
    "élève, naïve, œuvre",
    "def f(x):\n\treturn x ** 2  # 日本語",
    '{"a": [1, 2.5e-3, null]}',
    "∑_{i=0}^{n} i² = n(n+1)(2n+1)/6",
    "🙂🙃",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_parity_with_utf8_encoding(text):
    assert ByteTokenizer().encode(text) == list(text.encode("utf-8"))


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip_is_lossless(text):
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_every_id_is_inside_the_vocabulary():
    tokenizer = ByteTokenizer()
    assert tokenizer.vocab_size == 256
    assert all(0 <= token < tokenizer.vocab_size for sample in SAMPLES for token in tokenizer.encode(sample))


def test_invalid_utf8_raises_instead_of_being_replaced():
    with pytest.raises(UnicodeDecodeError):
        ByteTokenizer().decode([0xFF, 0xFE])
