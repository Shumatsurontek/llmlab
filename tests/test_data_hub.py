from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

from llmlab.config import HubDataConfig, parse_config
from llmlab.data import hub, text
from llmlab.data.text import DatasetError, fetch

DOCUMENTS = ["first document", "second, longer document", "third", "fourth document"]
SEPARATOR = "\x00"
FAKE_WORKER = """
import json, pathlib, sys, time
here = pathlib.Path(__file__).parent
mode = (here / "mode").read_text()
calls = here / "calls"
calls.write_text((calls.read_text() if calls.exists() else "") + json.loads(sys.argv[1])["name"] + "\\n")
if mode == "ok":
    pathlib.Path(sys.argv[2]).write_bytes((here / "payload").read_bytes())
elif mode == "fail":
    print("hub unreachable", file=sys.stderr)
    sys.exit(2)
elif mode == "sleep":
    time.sleep(30)
"""


def rows(texts: list[str]) -> list[dict]:
    return [{"text": text, "score": index} for index, text in enumerate(texts)]


def joined(texts: list[str]) -> bytes:
    return "".join(text + SEPARATOR for text in texts).encode()


def hub_cfg(texts: list[str], take_bytes: int) -> HubDataConfig:
    return HubDataConfig(
        name="unit-test-hub",
        source="hub",
        repo="owner/dataset",
        revision="a" * 40,
        file="data/part-0.parquet",
        column="text",
        separator=SEPARATOR,
        take_bytes=take_bytes,
        sha256=hashlib.sha256(joined(texts)).hexdigest(),
        download_timeout_seconds=20.0,
        val_fraction=0.2,
    )


@pytest.fixture
def fake_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cache: Path) -> Path:
    directory = tmp_path / "worker"
    directory.mkdir()
    (directory / "worker.py").write_text(FAKE_WORKER)
    (directory / "mode").write_text("ok")
    (directory / "payload").write_bytes(joined(DOCUMENTS))
    monkeypatch.setattr(text, "HUB_WORKER", (sys.executable, str(directory / "worker.py")))
    return directory


def test_whole_documents_are_taken_in_order_until_the_next_would_exceed_take_bytes(tmp_path):
    kept = DOCUMENTS[:2]
    bound = len(joined(kept)) + len(DOCUMENTS[2])
    destination = tmp_path / "out"
    report = hub.write_documents(rows(DOCUMENTS), hub_cfg(kept, bound), destination)
    assert destination.read_bytes() == joined(kept)
    assert report == {
        "sha256": hashlib.sha256(joined(kept)).hexdigest(),
        "bytes": len(joined(kept)),
        "documents": 2,
    }


def test_a_document_that_fits_exactly_is_kept(tmp_path):
    kept = DOCUMENTS[:3]
    destination = tmp_path / "out"
    hub.write_documents(rows(DOCUMENTS), hub_cfg(kept, len(joined(kept))), destination)
    assert destination.read_bytes() == joined(kept)


def test_sizes_are_counted_in_bytes_not_characters(tmp_path):
    texts = ["h\u00e9t\u00e9rog\u00e8ne", "plain"]
    assert len(joined(texts[:1])) > len(texts[0]) + 1
    destination = tmp_path / "out"
    hub.write_documents(rows(texts), hub_cfg(texts[:1], len(joined(texts[:1]))), destination)
    assert destination.read_bytes() == joined(texts[:1])


def test_a_column_that_is_missing_or_not_text_raises_and_lists_the_columns(tmp_path):
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), column="body")
    with pytest.raises(DatasetError, match=r"column 'body' of document 0 is NoneType.*\['score', 'text'\]"):
        hub.write_documents(rows(DOCUMENTS), cfg, tmp_path / "out")
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), column="score")
    with pytest.raises(DatasetError, match="column 'score' of document 0 is int"):
        hub.write_documents(rows(DOCUMENTS), cfg, tmp_path / "out")


def test_a_document_that_contains_the_separator_raises_so_that_documents_stay_separable(tmp_path):
    texts = ["clean", f"dirty{SEPARATOR}text"]
    with pytest.raises(DatasetError, match="document 1 contains the separator"):
        hub.write_documents(rows(texts), hub_cfg(texts, 10_000), tmp_path / "out")


def test_more_documents_than_the_bound_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "DOCUMENTS_MAX", 3)
    with pytest.raises(DatasetError, match="more than 3 documents"):
        hub.write_documents(rows(DOCUMENTS), hub_cfg(DOCUMENTS, 10_000), tmp_path / "out")


def test_taken_documents_keep_every_column_for_experiments_that_need_metadata():
    cfg = hub_cfg(DOCUMENTS[:2], len(joined(DOCUMENTS[:2])))
    assert list(hub.taken_documents(rows(DOCUMENTS), cfg)) == rows(DOCUMENTS)[:2]


def test_stream_is_requested_at_the_pinned_commit_without_credentials(monkeypatch):
    seen = {}

    def fake_load(path: str, **options: object) -> list[dict]:
        seen.update(options, path=path)
        return rows(DOCUMENTS)

    monkeypatch.setattr(hub.datasets, "load_dataset", fake_load)
    assert list(hub.stream_rows(hub_cfg(DOCUMENTS, 10_000))) == rows(DOCUMENTS)
    assert seen == {
        "path": "parquet",
        "data_files": f"hf://datasets/owner/dataset@{'a' * 40}/data/part-0.parquet",
        "split": "train",
        "streaming": True,
        "token": False,
    }


def test_worker_writes_the_documents_reports_them_and_closes_a_stream_it_did_not_exhaust(
    tmp_path, monkeypatch, capsys
):
    closed = []

    def tracked(requested: HubDataConfig):
        try:
            yield from rows(DOCUMENTS)
        finally:
            closed.append(requested.name)

    monkeypatch.setattr(hub, "stream_rows", tracked)
    cfg = hub_cfg(DOCUMENTS[:1], len(joined(DOCUMENTS[:1])))
    destination = tmp_path / "out"
    assert hub.main([json.dumps(dataclasses.asdict(cfg)), str(destination)]) == hub.EXIT_OK
    assert destination.read_bytes() == joined(DOCUMENTS[:1])
    assert json.loads(capsys.readouterr().out) == {
        "sha256": cfg.sha256,
        "bytes": len(joined(DOCUMENTS[:1])),
        "documents": 1,
    }
    assert closed == [cfg.name]


def test_worker_turns_a_dataset_error_into_its_own_exit_code_and_a_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hub, "stream_rows", lambda requested: iter(rows(DOCUMENTS)))
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), column="body")
    code = hub.main([json.dumps(dataclasses.asdict(cfg)), str(tmp_path / "out")])
    assert code == hub.EXIT_DATASET_ERROR
    assert "column 'body'" in capsys.readouterr().err


def test_fetch_materialises_a_hub_dataset_once_and_then_reads_the_cache(fake_worker, isolated_cache):
    cfg = hub_cfg(DOCUMENTS, 10_000)
    first = fetch(cfg)
    second = fetch(cfg)
    assert first == second == isolated_cache / "datasets" / cfg.sha256
    assert first.read_bytes() == joined(DOCUMENTS)
    assert (fake_worker / "calls").read_text() == "unit-test-hub\n"


def test_checksum_is_verified_by_the_caller_and_a_mismatch_leaves_nothing_in_the_cache(
    fake_worker, isolated_cache
):
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), sha256="0" * 64)
    obtained = hashlib.sha256(joined(DOCUMENTS)).hexdigest()
    with pytest.raises(
        DatasetError, match=f"sha256 mismatch over {len(joined(DOCUMENTS))} bytes.*got {obtained}"
    ):
        fetch(cfg)
    assert [path.name for path in (isolated_cache / "datasets").iterdir()] == [f"{cfg.sha256}.lock"]


def test_worker_output_above_take_bytes_raises_even_if_the_worker_reports_success(fake_worker):
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), take_bytes=10)
    with pytest.raises(DatasetError, match="more than its bound of 10 bytes"):
        fetch(cfg)


def test_failing_worker_is_a_dataset_error_that_quotes_its_stderr(fake_worker):
    (fake_worker / "mode").write_text("fail")
    with pytest.raises(DatasetError, match="hub worker exited 2: hub unreachable"):
        fetch(hub_cfg(DOCUMENTS, 10_000))


def test_worker_slower_than_the_timeout_is_killed_and_reported_blocked(fake_worker):
    (fake_worker / "mode").write_text("sleep")
    cfg = dataclasses.replace(hub_cfg(DOCUMENTS, 10_000), download_timeout_seconds=0.5)
    with pytest.raises(DatasetError, match=r"within data\.download_timeout_seconds 0s; report blocked"):
        fetch(cfg)


def test_cached_hub_file_above_take_bytes_raises(fake_worker):
    cfg = hub_cfg(DOCUMENTS, 10_000)
    fetch(cfg)
    with pytest.raises(DatasetError, match="above its bound 10"):
        fetch(dataclasses.replace(cfg, take_bytes=10))


def hub_table(tiny_table: dict) -> dict:
    tiny_table["data"] = dataclasses.asdict(hub_cfg(DOCUMENTS, 10_000))
    return tiny_table


def test_config_with_a_hub_source_parses_to_the_hub_data_class(tiny_table):
    assert isinstance(parse_config(hub_table(tiny_table)).data, HubDataConfig)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("revision", "main", "40-character commit hash"),
        ("repo", "no-owner", "owner/name"),
        ("file", "data/part-0.csv", "must end with"),
        ("file", "../part-0.parquet", "repository path"),
        ("separator", "", "must not be empty"),
        ("take_bytes", 0, "take_bytes must be >= 1"),
    ],
)
def test_hub_source_that_is_not_pinned_or_malformed_is_rejected(tiny_table, field, value, message):
    table = hub_table(tiny_table)
    table["data"][field] = value
    with pytest.raises(ValueError, match=message):
        parse_config(table)
