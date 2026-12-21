"""Strict experiment configuration: every field is required, unknown keys are rejected.

Two kinds of experiment share one file name, `config.toml`:
- `kind = "train"`: one bounded training run, or a sweep when the file lists `[[variant]]` overrides.
- `kind = "script"`: the experiment directory's own `run.py`, executed in a subprocess under a wall bound.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import tomllib
import types
import typing
from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_ID = re.compile(r"^(core|data|tok|arch|opt|scale|rl|kern)-[a-z0-9]+(-[a-z0-9]+)*$")
VARIANT_NAME = re.compile(r"^[a-z0-9]+([.-][a-z0-9]+)*$")
TIER_LOCAL = 0
TIER_MAX = 3
KIND_TRAIN = "train"
KIND_SCRIPT = "script"
KINDS = (KIND_TRAIN, KIND_SCRIPT)
SUPPORTED_TOKENIZERS = ("byte", "bpe")
BYTE_VOCAB_SIZE = 256
VARIANTS_MAX = 64
SOURCE_URL = "url"
SOURCE_HUB = "hub"
HUB_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HUB_REVISION = re.compile(r"^[0-9a-f]{40}$")
HUB_FILE_SUFFIX = ".parquet"
VARIANT_KEYS = {"name", "set"}
OVERRIDABLE_SECTIONS = ("model", "data", "train")
OVERRIDABLE_TOP_LEVEL = ("tokenizer",)
BASE_VARIANT = "base"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    vocab_size: int
    context_length: int
    d_model: int
    n_layers: int
    n_heads: int
    mlp_ratio: int
    dropout: float
    linear_bias: bool
    tie_embeddings: bool


@dataclass(frozen=True, kw_only=True)
class DataConfig:
    """One text file behind a URL, pinned by the checksum of its bytes."""

    name: str
    source: str
    url: str
    sha256: str
    max_bytes: int
    download_timeout_seconds: float
    val_fraction: float


@dataclass(frozen=True, kw_only=True)
class HubDataConfig:
    """Whole documents of one column of one parquet file of a Hugging Face dataset, at one commit.

    Documents are taken in file order, each followed by `separator`, until the next one would exceed
    `take_bytes`. `sha256` is the checksum of the text so produced.
    """

    name: str
    source: str
    repo: str
    revision: str
    file: str
    column: str
    separator: str
    take_bytes: int
    sha256: str
    download_timeout_seconds: float
    val_fraction: float


DATA_SOURCES: dict[str, type] = {SOURCE_URL: DataConfig, SOURCE_HUB: HubDataConfig}


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    batch_size: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    grad_clip_norm: float
    max_steps: int
    max_tokens: int
    max_wall_seconds: float
    eval_every_steps: int
    eval_regions: int
    eval_region_tokens: int
    seed: int


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    experiment: str
    kind: str
    tier: int
    device: str
    tokenizer: str
    model: ModelConfig
    data: DataConfig | HubDataConfig
    train: TrainConfig


@dataclass(frozen=True, kw_only=True)
class ScriptConfig:
    experiment: str
    kind: str
    tier: int
    uses_accelerator: bool
    seed: int
    max_wall_seconds: float
    params: dict


def planned_tokens(model: ModelConfig, train: TrainConfig) -> int:
    return train.max_steps * train.batch_size * model.context_length


def _data_class(table: object, where: str) -> type:
    source = table.get("source") if isinstance(table, dict) else None
    if source not in DATA_SOURCES:
        raise ConfigError(f"{where}.source: expected one of {sorted(DATA_SOURCES)}, got {source!r}")
    return DATA_SOURCES[source]


def _build(cls: type, table: object, where: str) -> object:
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: expected a table, got {type(table).__name__}")
    hints = typing.get_type_hints(cls)
    names = [field.name for field in dataclasses.fields(cls)]
    missing = sorted(set(names) - set(table))
    unknown = sorted(set(table) - set(names))
    if missing or unknown:
        raise ConfigError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    values = {}
    for name in names:
        expected = hints[name]
        raw = table[name]
        here = f"{where}.{name}"
        if isinstance(expected, types.UnionType):
            values[name] = _build(_data_class(raw, here), raw, here)
        elif dataclasses.is_dataclass(expected):
            values[name] = _build(expected, raw, here)
        elif expected is float and type(raw) is int:
            values[name] = float(raw)
        elif type(raw) is not expected:
            raise ConfigError(f"{here}: expected {expected.__name__}, got {type(raw).__name__} ({raw!r})")
        else:
            values[name] = raw
    return cls(**values)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _validate_header(experiment: str, tier: int) -> None:
    _require(EXPERIMENT_ID.match(experiment) is not None, f"experiment id {experiment!r} is malformed")
    _require(TIER_LOCAL <= tier <= TIER_MAX, f"tier {tier} outside [{TIER_LOCAL}, {TIER_MAX}]")


def _validate_hub_data(data: HubDataConfig) -> None:
    _require(HUB_REPO.match(data.repo) is not None, f"data.repo {data.repo!r} is not 'owner/name'")
    _require(
        HUB_REVISION.match(data.revision) is not None,
        "data.revision must be a 40-character commit hash: a branch name can move",
    )
    _require(data.file.endswith(HUB_FILE_SUFFIX), f"data.file must end with {HUB_FILE_SUFFIX!r}")
    _require(not data.file.startswith("/") and ".." not in data.file, "data.file must be a repository path")
    _require(len(data.column) >= 1, "data.column must name a column")
    _require(len(data.separator) >= 1, "data.separator must not be empty")
    _require(data.take_bytes >= 1, "data.take_bytes must be >= 1")


def validate(cfg: RunConfig) -> None:
    model, data, train = cfg.model, cfg.data, cfg.train
    _validate_header(cfg.experiment, cfg.tier)
    _require(cfg.kind == KIND_TRAIN, f"kind {cfg.kind!r} is not {KIND_TRAIN!r}")
    _require(
        cfg.tokenizer in SUPPORTED_TOKENIZERS, f"tokenizer {cfg.tokenizer!r} not in {SUPPORTED_TOKENIZERS}"
    )
    for name in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "mlp_ratio"):
        _require(getattr(model, name) >= 1, f"model.{name} must be >= 1")
    if cfg.tokenizer == "byte":
        _require(model.vocab_size == BYTE_VOCAB_SIZE, "model.vocab_size must be 256 with the byte tokenizer")
    else:
        _require(
            model.vocab_size > BYTE_VOCAB_SIZE, "model.vocab_size must exceed 256 with the bpe tokenizer"
        )
    _require(model.d_model % model.n_heads == 0, "model.d_model must be divisible by model.n_heads")
    _require(0.0 <= model.dropout < 1.0, "model.dropout must be in [0, 1)")
    if isinstance(data, HubDataConfig):
        _validate_hub_data(data)
    else:
        _require(data.max_bytes >= 1, "data.max_bytes must be >= 1")
    _require(len(data.sha256) == 64, "data.sha256 must be a 64-character hex digest")
    _require(data.download_timeout_seconds > 0, "data.download_timeout_seconds must be > 0")
    _require(0.0 < data.val_fraction < 1.0, "data.val_fraction must be in (0, 1)")
    for name in ("batch_size", "max_steps", "max_tokens", "eval_every_steps", "eval_regions"):
        _require(getattr(train, name) >= 1, f"train.{name} must be >= 1")
    _require(
        train.eval_region_tokens >= model.context_length
        and train.eval_region_tokens % model.context_length == 0,
        f"train.eval_region_tokens {train.eval_region_tokens} must be a positive multiple of "
        f"model.context_length {model.context_length}, so that every arm scores the same tokens",
    )
    _require(train.learning_rate > 0, "train.learning_rate must be > 0")
    _require(0.0 <= train.min_lr_ratio <= 1.0, "train.min_lr_ratio must be in [0, 1]")
    _require(0 <= train.warmup_steps < train.max_steps, "train.warmup_steps must be in [0, max_steps)")
    _require(train.max_wall_seconds > 0, "train.max_wall_seconds must be > 0")
    _require(train.grad_clip_norm > 0, "train.grad_clip_norm must be > 0")
    planned = planned_tokens(model, train)
    _require(
        planned <= train.max_tokens,
        f"planned tokens {planned} (max_steps*batch_size*context_length) "
        f"exceed train.max_tokens {train.max_tokens}",
    )


def parse_config(table: dict) -> RunConfig:
    cfg = _build(RunConfig, table, "config")
    assert isinstance(cfg, RunConfig)
    validate(cfg)
    return cfg


def parse_script_config(table: dict) -> ScriptConfig:
    cfg = _build(ScriptConfig, table, "config")
    assert isinstance(cfg, ScriptConfig)
    _validate_header(cfg.experiment, cfg.tier)
    _require(cfg.kind == KIND_SCRIPT, f"kind {cfg.kind!r} is not {KIND_SCRIPT!r}")
    _require(cfg.max_wall_seconds > 0, "max_wall_seconds must be > 0")
    return cfg


def _apply_overrides(table: dict, overrides: object, where: str) -> dict:
    if not isinstance(overrides, dict) or not overrides:
        raise ConfigError(f"{where}.set: expected a non-empty table of 'section.key' = value")
    result = copy.deepcopy(table)
    for dotted, value in overrides.items():
        if dotted in OVERRIDABLE_TOP_LEVEL:
            result[dotted] = value
            continue
        section, _, key = dotted.partition(".")
        if section not in OVERRIDABLE_SECTIONS or key not in result.get(section, {}):
            raise ConfigError(
                f"{where}.set: {dotted!r} is neither one of {OVERRIDABLE_TOP_LEVEL} "
                f"nor an existing key of one of {OVERRIDABLE_SECTIONS}"
            )
        result[section][key] = value
    return result


def expand_variants(table: dict) -> list[tuple[str, dict, RunConfig]]:
    base = copy.deepcopy(table)
    variants = base.pop("variant", None)
    if variants is None:
        return [(BASE_VARIANT, {}, parse_config(base))]
    if not isinstance(variants, list) or not 1 <= len(variants) <= VARIANTS_MAX:
        raise ConfigError(f"variant: expected between 1 and {VARIANTS_MAX} [[variant]] tables")
    parse_config(base)
    expanded: list[tuple[str, dict, RunConfig]] = []
    seen: set[str] = set()
    for index, variant in enumerate(variants):
        where = f"variant[{index}]"
        if not isinstance(variant, dict) or set(variant) != VARIANT_KEYS:
            raise ConfigError(f"{where}: expected exactly the keys {sorted(VARIANT_KEYS)}")
        name = variant["name"]
        if not isinstance(name, str) or not VARIANT_NAME.match(name) or name in seen:
            raise ConfigError(f"{where}: name {name!r} is malformed or duplicated")
        seen.add(name)
        try:
            cfg = parse_config(_apply_overrides(base, variant["set"], where))
        except ConfigError as error:
            raise ConfigError(f"{where} ({name}): {error}") from error
        expanded.append((name, dict(variant["set"]), cfg))
    return expanded


def read_table(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def kind_of(table: dict) -> str:
    kind = table.get("kind")
    if kind not in KINDS:
        raise ConfigError(f"config.kind: expected one of {KINDS}, got {kind!r}")
    return kind


def load_config(path: Path) -> RunConfig:
    return parse_config(read_table(path))
