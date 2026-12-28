"""How a model on offer is built: the values of its own configuration file, and what follows from them.

The values are kept under the exact revision they were read in, so another revision is unknown until its own
are added. No weight is read, and nothing is asked of Hugging Face."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from studio import catalogue, inside
from studio.swarms.limits import TALK_CONTEXT_TOKENS

PARTS = ("vocabulary", "attention", "convolution", "feed_forward", "norms")
VOCABULARY, ATTENTION, CONVOLUTION, FEED_FORWARD, NORMS = PARTS
FULL, SLIDING, CONV = "full_attention", "sliding_attention", "conv"
BIASES = ("attention_bias", "conv_bias")
ORIGINAL_BYTES_PER_WEIGHT = 2
FILE_BYTES_PER_WEIGHT = 34 / 32
THREAD_BYTES_PER_NUMBER = 2
PROGRAM_GB = 0.3

QWEN3 = {
    "model_type": "qwen3",
    "attention_bias": False,
    "head_dim": 128,
    "max_position_embeddings": 40960,
    "num_attention_heads": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "vocab_size": 151936,
}
CONFIGS = {
    ("LiquidAI/LFM3-1.7B", "f72dfe953f534820b0cbbbff63b003fd2d43ced5"): {
        "model_type": "lfm3",
        "conv_L_cache": 7,
        "conv_bias": False,
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "layer_types": [CONV, CONV, FULL, CONV, *(5 * [SLIDING, CONV, FULL, CONV])],
        "max_position_embeddings": 262144,
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "num_key_value_heads": 4,
        "sliding_window": 256,
        "tie_word_embeddings": True,
        "use_sandwich_norm": True,
        "vocab_size": 128000,
    },
    ("LiquidAI/LFM2.5-1.2B-Instruct", "b9d816ab510f9a28dca37cb182e9da8b0226e13c"): {
        "model_type": "lfm2",
        "block_auto_adjust_ff_dim": True,
        "block_ff_dim": 12288,
        "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 256,
        "conv_L_cache": 3,
        "conv_bias": False,
        "hidden_size": 2048,
        "layer_types": [*(3 * [CONV, CONV, FULL]), *(3 * [CONV, FULL]), CONV],
        "max_position_embeddings": 128000,
        "num_attention_heads": 32,
        "num_hidden_layers": 16,
        "num_key_value_heads": 8,
        "tie_embedding": True,
        "vocab_size": 65536,
    },
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"): {
        **QWEN3,
        "hidden_size": 1024,
        "intermediate_size": 3072,
    },
    ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"): {
        **QWEN3,
        "hidden_size": 2048,
        "intermediate_size": 6144,
    },
}


@dataclass(frozen=True)
class Weights:
    """`copies` tables of the same size. LoRA puts two thin tables beside each one it trains."""

    part: str
    name: str
    inputs: int
    outputs: int
    copies: int

    @property
    def size(self) -> int:
        return self.inputs * self.outputs * self.copies


def _kinds(config: dict) -> Counter:
    kinds = Counter(inside.blocks_in(config)["kinds"])
    assert set(kinds) <= {FULL, SLIDING, CONV}, f"unknown blocks in {sorted(kinds)}"
    assert kinds.total() == config["num_hidden_layers"], "one kind for each block"
    assert not any(config.get(name) for name in BIASES), "biases aren't counted here"
    return kinds


def _around(config: dict, *, tied: bool, norms: int) -> list[Weights]:
    """The table of the vocabulary, used twice when it is tied, and the scales between the blocks."""
    width, blocks = config["hidden_size"], config["num_hidden_layers"]
    return [
        Weights(VOCABULARY, "embed_tokens", config["vocab_size"], width, 1 if tied else 2),
        Weights(NORMS, "norm", 1, width, norms * blocks + 1),
    ]


def _attention(config: dict, *, head: int, out: str, copies: int) -> list[Weights]:
    width = config["hidden_size"]
    asked, kept = config["num_attention_heads"] * head, config["num_key_value_heads"] * head
    return [
        Weights(ATTENTION, "q_proj", width, asked, copies),
        Weights(ATTENTION, "k_proj", width, kept, copies),
        Weights(ATTENTION, "v_proj", width, kept, copies),
        Weights(ATTENTION, out, asked, width, copies),
        Weights(NORMS, "head_norm", 1, head, 2 * copies),
    ]


def _convolution(config: dict, copies: int) -> list[Weights]:
    width = config["hidden_size"]
    return [
        Weights(CONVOLUTION, "in_proj", width, 3 * width, copies),
        Weights(CONVOLUTION, "conv", config["conv_L_cache"], width, copies),
        Weights(CONVOLUTION, "out_proj", width, width, copies),
    ]


def _feed_forward(config: dict, wide: int, names: tuple[str, str, str]) -> list[Weights]:
    width, blocks = config["hidden_size"], config["num_hidden_layers"]
    gate, up, down = names
    return [
        Weights(FEED_FORWARD, gate, width, wide, blocks),
        Weights(FEED_FORWARD, up, width, wide, blocks),
        Weights(FEED_FORWARD, down, wide, width, blocks),
    ]


def _lfm3(config: dict) -> list[Weights]:
    """Each head also has a gate, which its file doesn't mention and its weights hold."""
    kinds = _kinds(config)
    heads, attention = config["num_attention_heads"], kinds[FULL] + kinds[SLIDING]
    gates = attention if config.get("use_attention_gate", True) else 0
    norms = 4 if config["use_sandwich_norm"] else 2
    return [
        *_around(config, tied=config["tie_word_embeddings"], norms=norms),
        *_attention(config, head=config["head_dim"], out="o_proj", copies=attention),
        Weights(ATTENTION, "gate_proj", config["hidden_size"], heads, gates),
        *_convolution(config, kinds[CONV]),
        *_feed_forward(config, config["intermediate_size"], ("w1", "w3", "w2")),
    ]


def _lfm2_wide(config: dict) -> int:
    """LFM2 writes a width that it then cuts by a third and rounds up, unless its file says not to."""
    wide = config["block_ff_dim"]
    if not config["block_auto_adjust_ff_dim"]:
        return wide
    step = config["block_multiple_of"]
    return -(-int(config["block_ffn_dim_multiplier"] * int(2 * wide / 3)) // step) * step


def _lfm2(config: dict) -> list[Weights]:
    kinds = _kinds(config)
    head = config["hidden_size"] // config["num_attention_heads"]
    return [
        *_around(config, tied=config["tie_embedding"], norms=2),
        *_attention(config, head=head, out="out_proj", copies=kinds[FULL] + kinds[SLIDING]),
        *_convolution(config, kinds[CONV]),
        *_feed_forward(config, _lfm2_wide(config), ("w1", "w3", "w2")),
    ]


def _qwen3(config: dict) -> list[Weights]:
    kinds = _kinds(config)
    assert not kinds[CONV], "Qwen3 only has attention"
    return [
        *_around(config, tied=config["tie_word_embeddings"], norms=2),
        *_attention(config, head=config["head_dim"], out="o_proj", copies=kinds.total()),
        *_feed_forward(config, config["intermediate_size"], ("gate_proj", "up_proj", "down_proj")),
    ]


BUILDS: dict[str, Callable[[dict], list[Weights]]] = {"lfm3": _lfm3, "lfm2": _lfm2, "qwen3": _qwen3}


def _parts(tables: list[Weights], trained: tuple[str, ...]) -> dict[str, dict]:
    """`lora` is what LoRA trains in this part for each unit of rank, and `dora` what DoRA adds to it."""
    found = {}
    for part in PARTS:
        own = [table for table in tables if table.part == part]
        learns = [table for table in own if table.name in trained]
        found[part] = {
            "parameters": sum(table.size for table in own),
            "lora": sum((table.inputs + table.outputs) * table.copies for table in learns),
            "dora": sum(table.outputs * table.copies for table in learns),
        }
    return found


def running_gb(config: dict, tables: list[Weights]) -> float:
    """Its file in 8 bits, the text of a conversation of the agents, and what llama.cpp takes for itself."""
    kinds, window = _kinds(config), config.get("sliding_window") or TALK_CONTEXT_TOKENS
    kept = next(table.outputs for table in tables if table.name == "k_proj")
    places = kinds[FULL] * TALK_CONTEXT_TOKENS + kinds[SLIDING] * min(window, TALK_CONTEXT_TOKENS)
    text = 2 * kept * places * THREAD_BYTES_PER_NUMBER
    return (sum(table.size for table in tables) * FILE_BYTES_PER_WEIGHT + text) / 1e9 + PROGRAM_GB


def described(config: dict, trained: tuple[str, ...]) -> dict:
    tables = BUILDS[config["model_type"]](config)
    parameters = sum(table.size for table in tables)
    return {
        **inside.blocks_in(config),
        "heads": config["num_attention_heads"],
        "key_value_heads": config["num_key_value_heads"],
        "width": config["hidden_size"],
        "feed_forward": next(table.outputs for table in tables if table.part == FEED_FORWARD),
        "context": config["max_position_embeddings"],
        "vocabulary": config["vocab_size"],
        "parameters": parameters,
        "gb": round(parameters * ORIGINAL_BYTES_PER_WEIGHT / 1e9, 1),
        "parts": _parts(tables, trained),
        "running_gb": round(running_gb(config, tables), 1),
        "running_tokens": TALK_CONTEXT_TOKENS,
    }


def of(model: catalogue.Model) -> dict | None:
    """Nothing for a revision whose values the studio doesn't have."""
    config = CONFIGS.get((model.id, model.revision))
    return None if config is None else described(config, model.lora_modules)
