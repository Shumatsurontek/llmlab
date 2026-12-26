"""Answers of a trained model when only some of its blocks keep their training."""

from __future__ import annotations

import gc
import resource
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from studio_gpu import methods
from studio_gpu.report import Report
from studio_gpu.train import conversation, fetch

FIRST, LAST = "first", "last"
MAX_BLOCKS = 128
MAX_MESSAGES = 200
MAX_PROMPT_TOKENS = 512
LEAST_ANSWER_TOKENS = 48
SPARE_TOKENS = 16
MAX_ANSWER_TOKENS = 272
GLOBAL = "full_attention"


def order(blocks: int) -> list[int]:
    """Every size of the kept part between none and all, the coarsest first, so a stop leaves an even line."""
    assert 0 < blocks <= MAX_BLOCKS, f"{blocks} blocks"
    return sorted(range(1, blocks), key=lambda size: (-(size & -size), size))


def points(blocks: int) -> list[tuple[str, int]]:
    """Both ends of the line, then each size from both sides. None and all are the same model on both."""
    ends = [(FIRST, 0), (FIRST, blocks)]
    return ends + [(side, size) for size in order(blocks) for side in (FIRST, LAST)]


def kept(side: str, size: int, blocks: int) -> set[int]:
    assert side in (FIRST, LAST) and 0 <= size <= blocks, f"{side} {size} of {blocks}"
    return set(range(size)) if side == FIRST else set(range(blocks - size, blocks))


def kinds_of(config) -> list[str]:
    """A model that doesn't name the kinds of its blocks only has global attention."""
    kinds = list(getattr(config, "layer_types", None) or [GLOBAL] * config.num_hidden_layers)
    assert len(kinds) == config.num_hidden_layers, "one kind per block"
    return kinds


@contextmanager
def mixed(trained, original, keep: set[int]) -> Iterator[None]:
    """`trained` runs with the blocks of `original` everywhere but at `keep`. Everything is put back after."""
    here, there = trained.model.layers, original.model.layers
    own = list(here)
    try:
        for index in range(len(own)):
            if index not in keep:
                here[index] = there[index]
        yield
    finally:
        for index, block in enumerate(own):
            here[index] = block


def _byte_names() -> dict[str, int]:
    """How byte-level tokenizers write each byte as one visible character."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in plain]
    return {chr(byte): byte for byte in plain} | {chr(256 + n): byte for n, byte in enumerate(others)}


def pieces(tokenizer, ids: list[int]) -> list[str]:
    """The bytes of each token in hexadecimal, because half an emoji has no text of its own."""
    names, special = _byte_names(), set(tokenizer.all_special_ids)
    tokens = tokenizer.convert_ids_to_tokens([one for one in ids if one not in special])
    found = [bytes(names[character] for character in token) for token in tokens]
    said = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert b"".join(found).decode("utf-8", "replace") == said, "the pieces make up the answer"
    return [piece.hex(" ").upper() for piece in found]


def inside(spec: dict, out: Path, report: Report) -> dict:
    """Sends one `point` event per measured place of the line: every answer, and whether it was finished."""
    rows, shown = spec["rows"], spec["shown"]
    assert 0 < len(rows) <= MAX_MESSAGES, f"{len(rows)} messages"
    report.send("phase", name="Loading the tools")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("This Mac has no GPU that PyTorch can use")
    started = time.monotonic()
    folder = fetch(spec, report)
    report.send("phase", name="Loading both models")
    trained = methods.merged(spec["method"], original=folder, trained=spec["adapter"]).to("mps").eval()
    gc.collect()
    original = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).to("mps").eval()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    config, count = original.config, len(original.model.layers)
    assert count == len(trained.model.layers), "both models have the same blocks"
    ends = original.generation_config.eos_token_id
    ends = set(ends if isinstance(ends, list) else [ends])
    switch = {"enable_thinking": False} if spec["thinking_switch"] else {}
    prompts = [
        tokenizer.encode(
            tokenizer.apply_chat_template(
                conversation(spec, {**row, "answer": ""})["prompt"],
                add_generation_prompt=True,
                tokenize=False,
                **switch,
            ),
            add_special_tokens=False,
        )
        for row in rows
    ]
    longest = max(len(tokenizer.encode(row["answer"], add_special_tokens=False)) for row in rows)
    limit = max(LEAST_ANSWER_TOKENS, longest + SPARE_TOKENS)
    assert limit <= MAX_ANSWER_TOKENS, f"a right answer has {longest} tokens"
    width = max(map(len, prompts))
    assert width <= MAX_PROMPT_TOKENS, f"a prompt has {width} tokens"
    pad = tokenizer.pad_token_id
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device="mps")
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device="mps")
    memory = 0.0

    def answers() -> list[list[int]]:
        nonlocal memory
        with torch.no_grad():
            made = trained.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=limit,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=1.0,
                pad_token_id=pad,
            )[:, width:].tolist()
        memory = max(memory, torch.mps.driver_allocated_memory() / 1e9)
        return [
            row[: next((place + 1 for place, token in enumerate(row) if token in ends), len(row))]
            for row in made
        ]

    report.send(
        "model",
        kinds=kinds_of(config),
        window=getattr(config, "sliding_window", None),
        conv=getattr(config, "conv_L_cache", None),
        loading_seconds=round(time.monotonic() - started, 1),
    )
    done, measured = {(side, size) for side, size in spec["done"]}, 0
    report.send("phase", name="Measuring")
    began = time.monotonic()
    for side, size in points(count):
        if (side, size) in done:
            continue
        with mixed(trained, original, kept(side, size, count)):
            made = answers()
        texts = [tokenizer.decode(one, skip_special_tokens=True).strip() for one in made]
        finished = [bool(one) and one[-1] in ends for one in made]
        whole = side == FIRST and size == count
        report.send(
            "point",
            side=side,
            blocks=size,
            answers=[
                {"answer": text, "finished": ended} for text, ended in zip(texts, finished, strict=True)
            ],
            **({"pieces": [pieces(tokenizer, made[index]) for index in shown]} if whole else {}),
            **({"prompt_tokens": [len(prompts[index]) for index in shown]} if whole else {}),
        )
        measured += 1
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    return {
        "points": measured,
        "seconds": round(time.monotonic() - began, 1),
        "job_seconds": round(time.monotonic() - started, 1),
        "memory_gb": round(max(peak, memory), 1),
    }
