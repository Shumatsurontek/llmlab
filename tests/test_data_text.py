from __future__ import annotations

import dataclasses
import fcntl
import os

import pytest
import torch

from llmlab.config import parse_config
from llmlab.data import text
from llmlab.data.text import DatasetError, fetch, fixed_batches, load_splits, sample_batch


@pytest.fixture
def data_cfg(tiny_table, corpus):
    path, digest = corpus
    tiny_table["data"] |= {"url": path.as_uri(), "sha256": digest}
    return parse_config(tiny_table).data


def test_fetch_stores_the_file_under_its_digest(isolated_cache, data_cfg, corpus):
    stored = fetch(data_cfg)
    assert stored == isolated_cache / "datasets" / data_cfg.sha256
    assert stored.read_bytes() == corpus[0].read_bytes()


def test_second_fetch_reuses_the_cache_without_touching_the_source(isolated_cache, data_cfg, corpus):
    first = fetch(data_cfg)
    corpus[0].unlink()
    assert fetch(data_cfg) == first


def test_checksum_mismatch_raises_and_leaves_nothing_in_the_cache(isolated_cache, data_cfg):
    wrong = dataclasses.replace(data_cfg, sha256="f" * 64)
    with pytest.raises(DatasetError, match="sha256 mismatch"):
        fetch(wrong)
    assert not (isolated_cache / "datasets" / wrong.sha256).exists()
    assert not list((isolated_cache / "datasets").glob("*.partial"))


def test_download_larger_than_max_bytes_raises(isolated_cache, data_cfg):
    with pytest.raises(DatasetError, match=r"exceeds data\.max_bytes"):
        fetch(dataclasses.replace(data_cfg, max_bytes=100))


def test_plain_http_is_refused(isolated_cache, data_cfg):
    with pytest.raises(DatasetError, match="scheme"):
        fetch(dataclasses.replace(data_cfg, url="http://example.invalid/corpus.txt"))


def test_split_is_contiguous_and_covers_the_file(isolated_cache, data_cfg, corpus):
    train, val = load_splits(fetch(data_cfg), data_cfg.val_fraction)
    raw = corpus[0].read_bytes()
    assert train.numel() + val.numel() == len(raw)
    assert bytes(torch.cat([train, val]).tolist()) == raw
    assert val.numel() == pytest.approx(len(raw) * data_cfg.val_fraction, abs=1)


def test_targets_are_inputs_shifted_by_one():
    tokens = torch.arange(1000)
    inputs, targets = sample_batch(tokens, 8, 16, torch.Generator().manual_seed(0), torch.device("cpu"))
    assert inputs.shape == targets.shape == (8, 16)
    assert torch.equal(targets, inputs + 1)


def test_fixed_batches_are_identical_across_calls_and_span_the_split():
    tokens = torch.arange(1000)
    first = fixed_batches(tokens, 3, 4, 16)
    second = fixed_batches(tokens, 3, 4, 16)
    assert len(first) == 3
    assert all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(first, second, strict=True)
    )
    assert first[0][0][0, 0].item() == 0
    assert first[-1][1][-1, -1].item() == 999


def test_fetch_gives_up_with_a_blocked_report_when_another_session_holds_the_download(
    isolated_cache, data_cfg, monkeypatch
):
    monkeypatch.setattr(text, "LOCK_WAIT_MAX_SECONDS", 0.03)
    monkeypatch.setattr(text, "LOCK_POLL_SECONDS", 0.01)
    directory = isolated_cache / "datasets"
    directory.mkdir(parents=True)
    holder = os.open(directory / f"{data_cfg.sha256}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        with pytest.raises(DatasetError, match=r"dataset lock timeout after 0s.*report blocked"):
            fetch(data_cfg)
    finally:
        os.close(holder)
    assert fetch(data_cfg).is_file()


def test_cached_file_above_max_bytes_raises_instead_of_ignoring_the_bound(isolated_cache, data_cfg):
    fetch(data_cfg)
    with pytest.raises(DatasetError, match="above max_bytes"):
        fetch(dataclasses.replace(data_cfg, max_bytes=10))


def test_bpe_cache_is_keyed_by_the_tokenizer_code_so_a_changed_trainer_retrains(
    isolated_cache, data_cfg, monkeypatch
):
    path = fetch(data_cfg)
    text.load_bpe_splits(path, data_cfg.sha256, data_cfg.val_fraction, 260)
    [first] = sorted((isolated_cache / "tokenized").glob("*.npz"))
    assert text.bpe_code_id() in first.name
    monkeypatch.setattr(text, "bpe_code_id", lambda: "changedcode00")
    text.load_bpe_splits(path, data_cfg.sha256, data_cfg.val_fraction, 260)
    names = sorted(entry.name for entry in (isolated_cache / "tokenized").glob("*.npz"))
    assert len(names) == 2 and any("changedcode00" in name for name in names)
