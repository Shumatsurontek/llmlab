"""What was read of a dataset stays on this Mac, so that a studio that starts again doesn't read it twice."""

import datetime
import os

import pytest

from studio import hub_rows

HELD = {"rows": [["0-0-1", {"said": [{"role": "user", "n": None}], "few": [], "score": 0.5}]], "bytes": 1234}


@pytest.fixture
def reading():
    """Counts the readings of the network."""

    class Reading:
        held, times = HELD, 0

        def __call__(self) -> dict:
            self.times += 1
            return self.held

    return Reading()


def test_the_same_question_is_read_once_and_comes_back_the_same(tmp_path, reading):
    folder = tmp_path / "rows"
    assert [hub_rows.once(folder, ["a", ("b",)], reading) for _ in range(2)] == [HELD, HELD]
    assert reading.times == 1
    hub_rows.once(folder, ["a", ("c",)], reading)
    assert reading.times == 2 and len(list(folder.iterdir())) == 2, "no partial file stays"


@pytest.mark.parametrize("value", [datetime.date(2026, 12, 27), b"image", ("key", "value")])
def test_a_value_that_would_change_is_never_kept(tmp_path, reading, value):
    reading.held = {"rows": [["0", {"at": value}]], "bytes": 1}
    assert [hub_rows.once(tmp_path, ["a"], reading) for _ in range(2)] == [reading.held] * 2
    assert reading.times == 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("cut", [0, 5, -4])
def test_a_damaged_file_is_read_again(tmp_path, reading, cut):
    hub_rows.once(tmp_path, ["a"], reading)
    (file,) = tmp_path.iterdir()
    file.write_bytes(file.read_bytes()[:cut])
    assert hub_rows.once(tmp_path, ["a"], reading) == HELD and reading.times == 2


def test_the_least_used_go_when_the_folder_is_full(tmp_path, reading, monkeypatch):
    for age, name in ((200, "a"), (100, "b")):
        hub_rows.once(tmp_path, [name], reading)
        new = max(tmp_path.iterdir(), key=lambda one: one.stat().st_mtime)
        os.utime(new, (new.stat().st_mtime - age,) * 2)
    monkeypatch.setattr(hub_rows, "HUB_KEPT_BYTES", int(new.stat().st_size * 2.5))
    hub_rows.once(tmp_path, ["a"], reading)
    hub_rows.once(tmp_path, ["c"], reading)
    assert reading.times == 3
    hub_rows.once(tmp_path, ["a"], reading)
    assert reading.times == 3, "it was used after b"
    hub_rows.once(tmp_path, ["b"], reading)
    assert reading.times == 4
