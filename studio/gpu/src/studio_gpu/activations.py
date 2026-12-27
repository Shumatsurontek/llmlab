"""What goes through each block while a model reads a message and answers it, before and after training."""

from __future__ import annotations

import gc
import resource
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from studio_gpu import methods
from studio_gpu.inside import MAX_BLOCKS, _byte_names, kinds_of
from studio_gpu.report import Report
from studio_gpu.train import SHORT_TOKENS, conversation, fetch

MAX_MESSAGES = 5
MAX_PROMPT_TOKENS = 1024
MAX_MESSAGE_TOKENS = 256
MAX_ANSWER_TOKENS = 64
CONTROLS = (1, 2, 3)
TOP = 6
MESSAGE, MARK, ANSWER = "message", "mark", "answer"


@contextmanager
def recorded(model) -> Iterator[list[list]]:
    """What the first block is given, then what each block hands on: one [tokens, width] for each run."""
    kept: list[list] = [[] for _ in range(len(model.model.layers) + 1)]

    def given(_module, inputs, named) -> None:
        state = inputs[0] if inputs else named["hidden_states"]
        kept[0].append(state[0].detach().float())

    def keep(index: int):
        def hook(_module, _inputs, output) -> None:
            state = output[0] if isinstance(output, tuple) else output
            kept[index].append(state[0].detach().float())

        return hook

    layers = model.model.layers
    hooks = [block.register_forward_hook(keep(index)) for index, block in enumerate(layers, start=1)]
    hooks.append(layers[0].register_forward_pre_hook(given, with_kwargs=True))
    try:
        yield kept
    finally:
        for hook in hooks:
            hook.remove()


def used(passes: list, made: list[int], ends: set[int]) -> list:
    """One pass per token written. On a Mac, `generate` starts one more after the end token and drops it."""
    spare = 1 if made and made[-1] in ends else 0
    assert len(made) <= len(passes) <= len(made) + spare, f"{len(passes)} passes for {len(made)} tokens"
    return passes[: len(made)]


def size(states):
    """The usual size of one number of an activation, so that models of any width compare."""
    return states.pow(2).mean(-1).sqrt()


def added(states):
    """How far each block moves what it is given, against the size of that. `states` starts with the
    input of the first block."""
    return size(states[1:] - states[:-1]) / size(states[:-1])


def rounded(values, digits: int = 3) -> list:
    if isinstance(values, list):
        return [rounded(value, digits) for value in values]
    return float(f"{values:.{digits}g}")


def message_at(offsets: list[tuple[int, int]], text: str, question: str) -> tuple[int, int]:
    """The first and the last token of the message, in the whole text given to the model."""
    start = text.rfind(question)
    assert start >= 0, "the message is in the text the model reads"
    end = start + len(question)
    inside = [place for place, (low, high) in enumerate(offsets) if low < end and high > start]
    assert inside, "a message has at least one token"
    return inside[0], inside[-1]


def prompt_of(tokenizer, spec: dict, message: dict) -> tuple[list[int], int, int]:
    """The whole text given to the model, and where the message is in it."""
    text = tokenizer.apply_chat_template(
        conversation(spec, {**message, "answer": ""})["prompt"],
        add_generation_prompt=True,
        tokenize=False,
        **({"enable_thinking": False} if spec["thinking_switch"] else {}),
    )
    coded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    prompt = coded["input_ids"]
    if len(prompt) > MAX_PROMPT_TOKENS:
        raise ValueError(f"The whole text has {len(prompt)} pieces. The most is {MAX_PROMPT_TOKENS}.")
    start, end = message_at(coded["offset_mapping"], text, message["question"].strip())
    if end - start >= MAX_MESSAGE_TOKENS:
        raise ValueError(f"This message has {end - start + 1} pieces. The most is {MAX_MESSAGE_TOKENS}.")
    return prompt, start, end


def told(tokenizer, ids: list[int], parts: list[str]) -> list[dict]:
    """Each token as its text and its bytes, because a part of an emoji has no text of its own."""
    names, special = _byte_names(), set(tokenizer.all_special_ids)
    found = []
    for one, part in zip(ids, parts, strict=True):
        name = tokenizer.convert_ids_to_tokens(one)
        if one in special or any(character not in names for character in name):
            found.append({"text": name, "bytes": "", "part": part, "special": True})
            continue
        piece = bytes(names[character] for character in name)
        try:
            text = piece.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        found.append({"text": text, "bytes": piece.hex(" ").upper(), "part": part, "special": False})
    return found


def moved(before, after, top: int = TOP) -> list:
    """For each block and token, the numbers of the activation that changed most: [place, before, after]."""
    places = (after - before).abs().topk(top, dim=-1).indices
    olds, news = before.gather(-1, places).tolist(), after.gather(-1, places).tolist()
    return [
        [
            [[place, *rounded([old, new])] for place, old, new in zip(*cell, strict=True)]
            for cell in zip(*block, strict=True)
        ]
        for block in zip(places.tolist(), olds, news, strict=True)
    ]


def changes(original, trained) -> dict[str, float]:
    """The size of the change of every weight that the training touched."""
    before, found = dict(original.named_parameters()), {}
    for name, weight in trained.named_parameters():
        change = (weight.float() - before[name].float()).norm().item()
        if change > 0:
            found[name] = change
    assert found, "the trained model is identical to the original"
    return found


def shake(original, host, wanted: dict[str, float], seed: int) -> None:
    """Turns `host` into the original plus a random change of the same size in the same weights."""
    import torch

    dice = torch.Generator(device=host.device).manual_seed(seed)
    before = dict(original.named_parameters())
    with torch.no_grad():
        for name, weight in host.named_parameters():
            if name in wanted:
                noise = torch.randn(weight.shape, generator=dice, device=weight.device)
                noise *= wanted[name] / noise.norm()
                weight.copy_((before[name].float() + noise).to(weight.dtype))


def activations(spec: dict, out: Path, report: Report) -> dict:
    """Sends one `message` event per message, once its control is measured."""
    messages = spec["messages"]
    assert 0 < len(messages) <= MAX_MESSAGES, f"{len(messages)} messages"
    report.send("phase", name="Loading the tools")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("This Mac has no GPU that PyTorch can use")
    started = time.monotonic()
    folder = fetch(spec, report)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    asked = [prompt_of(tokenizer, spec, message) for message in messages]
    report.send("phase", name="Loading both models")
    long_texts = spec["most_tokens"] > SHORT_TOKENS
    trained = methods.merged(spec["method"], original=folder, trained=spec["adapter"], long_texts=long_texts)
    trained = trained.to("mps").eval()
    gc.collect()
    config = methods.positions(folder, long_texts=long_texts)
    original = AutoModelForCausalLM.from_pretrained(folder, config=config, dtype=torch.bfloat16)
    original = original.to("mps").eval()
    config, count = original.config, len(original.model.layers)
    assert 0 < count == len(trained.model.layers) <= MAX_BLOCKS, "both models have the same blocks"
    ends = original.generation_config.eos_token_id
    ends = set(ends if isinstance(ends, list) else [ends])
    loading = round(time.monotonic() - started, 1)
    report.send(
        "model",
        kinds=kinds_of(config),
        window=getattr(config, "sliding_window", None),
        conv=getattr(config, "conv_L_cache", None),
        width=config.hidden_size,
        loading_seconds=loading,
    )

    @torch.no_grad()
    def write(model, prompt: list[int]) -> tuple[list[int], object]:
        """The answer, and what each block handed on at each pass, for the last token it was given."""
        with recorded(model) as kept:
            made = model.generate(
                input_ids=torch.tensor([prompt], device="mps"),
                attention_mask=torch.ones((1, len(prompt)), dtype=torch.long, device="mps"),
                max_new_tokens=MAX_ANSWER_TOKENS,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )[0, len(prompt) :].tolist()
        return made, torch.stack([torch.stack([s[-1] for s in used(p, made, ends)]) for p in kept])

    @torch.no_grad()
    def read(model, ids: list[int], start: int):
        """[input and blocks, token, width], from the token `start` on."""
        with recorded(model) as kept:
            model(input_ids=torch.tensor([ids], device="mps"), use_cache=False)
        return torch.stack([passes[0][start:] for passes in kept])

    def loop(model, prompt: list[int]) -> tuple[list[int], dict]:
        made, states = write(model, prompt)
        return made, {
            "tokens": told(tokenizer, made, [ANSWER] * len(made)),
            "text": tokenizer.decode(made, skip_special_tokens=True).strip(),
            "finished": bool(made) and made[-1] in ends,
            "added": rounded(added(states).tolist()),
        }

    found, texts = [], []
    report.send("phase", name="Reading and answering")
    for message, (prompt, start, end) in zip(messages, asked, strict=True):
        began = time.monotonic()
        _, before_loop = loop(original, prompt)
        made, after_loop = loop(trained, prompt)
        ids = prompt + made
        whole = read(original, ids, start), read(trained, ids, start)
        before, after = whole[0][1:], whole[1][1:]
        parts = [MESSAGE] * (end - start + 1) + [MARK] * (len(prompt) - end - 1) + [ANSWER] * len(made)
        turned = torch.nn.functional.cosine_similarity(before, after, dim=-1)
        found.append(
            {
                "question": message["question"],
                "before_tokens": start,
                "tokens": told(tokenizer, ids[start:], parts),
                "before": rounded(added(whole[0]).tolist()),
                "after": rounded(added(whole[1]).tolist()),
                "size_before": rounded(size(before).tolist()),
                "size_after": rounded(size(after).tolist()),
                "difference": rounded((size(after - before) / size(before)).tolist()),
                "same_direction": rounded(turned.tolist()),
                "moved": moved(before, after),
                "loop": {"original": before_loop, "trained": after_loop},
                "seconds": time.monotonic() - began,
            }
        )
        texts.append((ids, start, before, torch.zeros(before.shape[:2], device="mps")))
    memory = torch.mps.driver_allocated_memory() / 1e9
    report.send("phase", name="Measuring the control")
    wanted = changes(original, trained)
    for seed in CONTROLS:
        shake(original, trained, wanted, seed)
        for ids, start, before, total in texts:
            total += size(read(trained, ids, start)[1:] - before) / size(before)
    for index, (entry, (_, _, _, total)) in enumerate(zip(found, texts, strict=True)):
        entry["control"] = rounded((total / len(CONTROLS)).tolist())
        entry["seconds"] = round(entry["seconds"], 1)
        report.send("message", index=index, **entry)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    memory = max(memory, torch.mps.driver_allocated_memory() / 1e9)
    return {
        "messages": len(found),
        "loading_seconds": loading,
        "job_seconds": round(time.monotonic() - started, 1),
        "memory_gb": round(max(peak, memory), 1),
    }
