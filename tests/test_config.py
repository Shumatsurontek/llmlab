from __future__ import annotations

import dataclasses

import pytest

from llmlab import config
from llmlab.config import (
    ConfigError,
    expand_variants,
    kind_of,
    parse_config,
    parse_script_config,
    planned_tokens,
)


def test_no_config_field_has_a_default_so_every_run_states_its_choices():
    classes = [value for value in vars(config).values() if dataclasses.is_dataclass(value)]
    assert len(classes) == 6
    for cls in classes:
        for field in dataclasses.fields(cls):
            assert field.default is dataclasses.MISSING, f"{cls.__name__}.{field.name} has a default"
            assert field.default_factory is dataclasses.MISSING, f"{cls.__name__}.{field.name} has a default"


def test_valid_table_parses(tiny_table):
    cfg = parse_config(tiny_table)
    assert cfg.model.d_model == 32
    assert planned_tokens(cfg.model, cfg.train) == 20 * 8 * 16


def test_unknown_key_is_rejected_instead_of_ignored(tiny_table):
    tiny_table["train"]["learning_rate_typo"] = 1.0
    with pytest.raises(ConfigError, match="unknown keys"):
        parse_config(tiny_table)


def test_missing_key_is_rejected_instead_of_defaulted(tiny_table):
    del tiny_table["train"]["seed"]
    with pytest.raises(ConfigError, match="missing keys"):
        parse_config(tiny_table)


def test_wrong_type_is_rejected(tiny_table):
    tiny_table["model"]["n_layers"] = "2"
    with pytest.raises(ConfigError, match="expected int"):
        parse_config(tiny_table)


def test_planned_tokens_above_max_tokens_is_rejected_before_any_compute(tiny_table):
    tiny_table["train"]["max_tokens"] = 2559
    with pytest.raises(ConfigError, match=r"exceed train\.max_tokens"):
        parse_config(tiny_table)


@pytest.mark.parametrize("bad", ["byte-gpt", "core_Byte", "core-", "0001-smoke"])
def test_malformed_experiment_id_is_rejected(tiny_table, bad):
    tiny_table["experiment"] = bad
    with pytest.raises(ConfigError, match="malformed"):
        parse_config(tiny_table)


def test_heads_must_divide_width(tiny_table):
    tiny_table["model"]["n_heads"] = 5
    with pytest.raises(ConfigError, match="divisible"):
        parse_config(tiny_table)


def test_config_without_variants_is_a_single_base_run(tiny_table):
    [(name, overrides, cfg)] = expand_variants(tiny_table)
    assert (name, overrides) == ("base", {})
    assert cfg == parse_config(tiny_table)


def test_variants_override_named_keys_and_leave_the_rest(tiny_table):
    tiny_table["variant"] = [
        {"name": "lr-high", "set": {"train.learning_rate": 0.01}},
        {"name": "seed-2", "set": {"train.seed": 2, "model.n_layers": 1}},
    ]
    plan = expand_variants(tiny_table)
    assert [name for name, _, _ in plan] == ["lr-high", "seed-2"]
    assert plan[0][2].train.learning_rate == 0.01 and plan[0][2].train.seed == 7
    assert plan[1][2].train.seed == 2 and plan[1][2].model.n_layers == 1
    assert plan[1][1] == {"train.seed": 2, "model.n_layers": 1}


@pytest.mark.parametrize(
    "variant",
    [
        {"name": "x", "set": {"train.learning_rate_typo": 0.01}},
        {"name": "x", "set": {"experiment": "core-other"}},
        {"name": "x", "set": {}},
        {"name": "Bad Name", "set": {"train.seed": 1}},
        {"name": "x", "set": {"train.seed": 1}, "extra": 1},
        {"name": "x", "set": {"train.max_steps": 21}},
    ],
)
def test_malformed_or_out_of_envelope_variant_is_rejected_before_any_compute(tiny_table, variant):
    tiny_table["variant"] = [variant]
    with pytest.raises(ConfigError):
        expand_variants(tiny_table)


def test_duplicate_variant_names_and_oversized_sweeps_are_rejected(tiny_table):
    tiny_table["variant"] = [{"name": "a", "set": {"train.seed": 1}}] * 2
    with pytest.raises(ConfigError, match="duplicated"):
        expand_variants(tiny_table)
    tiny_table["variant"] = [{"name": f"s{n}", "set": {"train.seed": n}} for n in range(65)]
    with pytest.raises(ConfigError, match="between 1 and 64"):
        expand_variants(tiny_table)


def test_a_variant_can_switch_tokenizer_with_a_matching_vocabulary(tiny_table):
    tiny_table["variant"] = [{"name": "bpe", "set": {"tokenizer": "bpe", "model.vocab_size": 300}}]
    assert expand_variants(tiny_table)[0][2].tokenizer == "bpe"
    tiny_table["variant"] = [{"name": "bpe", "set": {"tokenizer": "bpe"}}]
    with pytest.raises(ConfigError, match="must exceed 256"):
        expand_variants(tiny_table)


def test_byte_tokenizer_requires_a_vocabulary_of_256(tiny_table):
    tiny_table["model"]["vocab_size"] = 300
    with pytest.raises(ConfigError, match="must be 256"):
        parse_config(tiny_table)


SCRIPT_TABLE = {
    "experiment": "data-unit-test",
    "kind": "script",
    "tier": 0,
    "uses_accelerator": False,
    "seed": 0,
    "max_wall_seconds": 30.0,
    "params": {"pairs": 10},
}


def test_script_config_parses_and_rejects_missing_or_unknown_keys():
    assert parse_script_config(dict(SCRIPT_TABLE)).params == {"pairs": 10}
    assert kind_of(SCRIPT_TABLE) == "script"
    with pytest.raises(ConfigError, match="missing keys"):
        parse_script_config({key: value for key, value in SCRIPT_TABLE.items() if key != "seed"})
    with pytest.raises(ConfigError, match="unknown keys"):
        parse_script_config(SCRIPT_TABLE | {"device": "mps"})


def test_config_without_a_known_kind_is_rejected(tiny_table):
    with pytest.raises(ConfigError, match=r"config\.kind"):
        kind_of({"experiment": "core-x"})


def test_data_table_without_a_known_source_is_rejected(tiny_table):
    tiny_table["data"]["source"] = "s3"
    with pytest.raises(ConfigError, match=r"data\.source: expected one of \['hub', 'url'\], got 's3'"):
        parse_config(tiny_table)
    del tiny_table["data"]["source"]
    with pytest.raises(ConfigError, match=r"data\.source: expected one of"):
        parse_config(tiny_table)


def test_keys_of_one_data_source_are_unknown_keys_of_the_other(tiny_table):
    tiny_table["data"]["repo"] = "owner/dataset"
    with pytest.raises(ConfigError, match=r"unknown keys \['repo'\]"):
        parse_config(tiny_table)


@pytest.mark.parametrize("region_tokens", [8, 24, 0])
def test_evaluation_region_that_is_not_a_multiple_of_the_context_length_is_rejected(
    tiny_table, region_tokens
):
    tiny_table["train"]["eval_region_tokens"] = region_tokens
    with pytest.raises(ConfigError, match=r"positive multiple of model\.context_length 16"):
        parse_config(tiny_table)


def test_evaluation_region_can_span_several_windows(tiny_table):
    tiny_table["train"]["eval_region_tokens"] = 64
    assert parse_config(tiny_table).train.eval_region_tokens == 64
