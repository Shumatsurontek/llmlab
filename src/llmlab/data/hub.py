"""Hugging Face Hub datasets: one parquet file at one commit, streamed in file order, never authenticated.

Run as `python -m llmlab.data.hub <config.json> <destination>`: writes the taken documents to the
destination and prints `{"sha256", "bytes", "documents"}`. `llmlab.data.text.fetch` runs it in a subprocess
under `data.download_timeout_seconds`, so that a stalled network read cannot outlive its bound.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import datasets

from llmlab.config import HubDataConfig
from llmlab.data import DatasetError

HUB_FILE_URL = "hf://datasets/{repo}@{revision}/{file}"
DOCUMENTS_MAX = 5_000_000
ANONYMOUS = False
EXIT_OK = 0
EXIT_DATASET_ERROR = 2


def stream_rows(cfg: HubDataConfig) -> Iterator[dict]:
    location = HUB_FILE_URL.format(repo=cfg.repo, revision=cfg.revision, file=cfg.file)
    dataset = datasets.load_dataset(
        "parquet", data_files=location, split="train", streaming=True, token=ANONYMOUS
    )
    return iter(dataset)


@contextlib.contextmanager
def open_rows(cfg: HubDataConfig) -> Iterator[Iterator[dict]]:
    """Rows of the pinned file, all columns, in file order. Reads over the network; nothing is cached."""
    rows = stream_rows(cfg)
    try:
        yield rows
    finally:
        close = getattr(rows, "close", None)
        if close is not None:
            close()


def taken_documents(rows: Iterable[dict], cfg: HubDataConfig) -> Iterator[dict]:
    """The leading rows whose documents, separators included, fit in `take_bytes`; none is ever cut."""
    separator_bytes = len(cfg.separator.encode())
    taken = 0
    for index, row in enumerate(itertools.islice(rows, DOCUMENTS_MAX + 1)):
        if index == DOCUMENTS_MAX:
            raise DatasetError(
                f"{cfg.name}: more than {DOCUMENTS_MAX} documents before take_bytes was reached"
            )
        text = row.get(cfg.column)
        if not isinstance(text, str):
            raise DatasetError(
                f"{cfg.name}: column {cfg.column!r} of document {index} is {type(text).__name__}, "
                f"expected text; columns are {sorted(row)}"
            )
        if cfg.separator in text:
            raise DatasetError(
                f"{cfg.name}: document {index} contains the separator {cfg.separator!r}, "
                "so documents could not be told apart"
            )
        size = len(text.encode()) + separator_bytes
        if taken + size > cfg.take_bytes:
            return
        taken += size
        yield row


def write_documents(rows: Iterable[dict], cfg: HubDataConfig, destination: Path) -> dict:
    digest = hashlib.sha256()
    written = 0
    documents = 0
    with destination.open("wb") as out:
        for row in taken_documents(rows, cfg):
            document = (row[cfg.column] + cfg.separator).encode()
            digest.update(document)
            out.write(document)
            written += len(document)
            documents += 1
    return {"sha256": digest.hexdigest(), "bytes": written, "documents": documents}


def main(argv: list[str]) -> int:
    assert len(argv) == 2, "usage: python -m llmlab.data.hub <config.json> <destination>"
    cfg = HubDataConfig(**json.loads(argv[0]))
    try:
        with open_rows(cfg) as rows:
            report = write_documents(rows, cfg, Path(argv[1]))
    except DatasetError as error:
        print(error, file=sys.stderr)
        return EXIT_DATASET_ERROR
    print(json.dumps(report))
    return EXIT_OK


def exit_without_waiting_for_the_arrow_thread_pool(code: int) -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    exit_without_waiting_for_the_arrow_thread_pool(main(sys.argv[1:]))
