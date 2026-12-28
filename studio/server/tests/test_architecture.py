"""How a model is built, from the values of its own file. The real counts were read on 27 December 2026 in the
headers of the weights, without the vocabulary that both Qwen files hold twice."""

from __future__ import annotations

import dataclasses

import pytest

from studio import architecture, catalogue

LFM3, LFM2, SMALL_QWEN, QWEN = (model.id for model in catalogue.MODELS)
REAL_WEIGHTS = {LFM3: 1_728_801_536, LFM2: 1_170_340_608, SMALL_QWEN: 596_049_920, QWEN: 1_720_574_976}
REAL_ADAPTERS_OF_RANK_16 = {LFM3: 16_105_472, SMALL_QWEN: 10_092_544, QWEN: 17_432_576}
MEASURED_ROOM_GB = {LFM3: 0.4, LFM2: 0.4, QWEN: 1.2}


def _config(model: str, **changed) -> dict:
    return architecture.CONFIGS[model, catalogue.model(model).revision] | changed


def _described(model: str, **changed) -> dict:
    return architecture.described(_config(model, **changed), catalogue.model(model).lora_modules)


def _sum(found: dict, name: str) -> int:
    return sum(part[name] for part in found["parts"].values())


def test_every_model_on_offer_comes_with_the_values_of_its_revision():
    missing = [model.id for model in catalogue.MODELS if architecture.of(model) is None]
    assert not missing, "add the values of its config.json to CONFIGS, under this revision"


def test_every_model_on_offer_is_counted_to_the_last_weight():
    assert {model.id: _described(model.id)["parameters"] for model in catalogue.MODELS} == REAL_WEIGHTS
    for model in catalogue.MODELS:
        assert _sum(_described(model.id), "parameters") == REAL_WEIGHTS[model.id], "the parts make it up"


def test_lora_trains_what_the_real_adapters_hold():
    for model, real in REAL_ADAPTERS_OF_RANK_16.items():
        assert 16 * _sum(_described(model), "lora") == real


def test_dora_adds_one_number_for_each_row_it_trains():
    """The real one of LFM3 left three layers out because they have rows of zeros, which no file says."""
    found = _described(LFM3)
    three_layers = 3 * (16 * (2048 + 3 * 2048) + 3 * 2048)
    assert 16 * _sum(found, "lora") + _sum(found, "dora") - three_layers == 16_274_432


def test_lora_leaves_the_vocabulary_and_the_scales_alone():
    for model in catalogue.MODELS:
        parts = _described(model.id)["parts"]
        assert parts["vocabulary"]["lora"] == parts["norms"]["lora"] == 0


def test_lfm2_is_as_wide_as_its_weights_and_not_as_its_file_says():
    assert _described(LFM2)["feed_forward"] == 8192
    assert _described(LFM2, block_auto_adjust_ff_dim=False)["feed_forward"] == 12288


def test_a_vocabulary_that_is_not_shared_counts_twice():
    apart = _described(QWEN, tie_word_embeddings=False)["parameters"]
    assert apart - REAL_WEIGHTS[QWEN] == 151936 * 2048


def test_the_room_of_a_conversation_is_close_to_what_was_measured():
    for model, room in MEASURED_ROOM_GB.items():
        file = REAL_WEIGHTS[model] * architecture.FILE_BYTES_PER_WEIGHT / 1e9
        assert _described(model)["running_gb"] - file == pytest.approx(room, abs=0.1)


def test_blocks_that_look_at_the_last_words_only_keep_those():
    short, whole = _config(LFM3), _config(LFM3, sliding_window=architecture.TALK_CONTEXT_TOKENS)
    one, other = (
        architecture.running_gb(config, architecture.BUILDS["lfm3"](config)) for config in (short, whole)
    )
    numbers = 5 * 2 * 4 * 128 * (architecture.TALK_CONTEXT_TOKENS - 256)
    assert other - one == pytest.approx(2 * numbers / 1e9)


@pytest.mark.parametrize(
    "changed",
    [
        {"attention_bias": True},
        {"layer_types": ["linear_attention"] * 28},
        {"layer_types": ["full_attention"] * 27},
        {"layer_types": ["conv"] * 28},
    ],
    ids=str,
)
def test_a_build_that_would_be_counted_wrong_is_refused(changed):
    with pytest.raises(AssertionError):
        _described(QWEN, **changed)


def test_the_page_gets_the_blocks_in_their_order_and_nothing_for_an_unknown_revision(client, monkeypatch):
    first, *others = catalogue.MODELS
    monkeypatch.setattr(catalogue, "MODELS", (first, *(_newer(model) for model in others)))
    told = [model["architecture"] for model in client.get("/api/studio").json()["models"]]
    assert told == [_described(LFM3), None, None, None]
    assert told[0]["kinds"][:5] == ["conv", "conv", "full_attention", "conv", "sliding_attention"]


def _newer(model: catalogue.Model) -> catalogue.Model:
    return dataclasses.replace(model, revision="0" * 40)
