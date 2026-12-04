import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from curveline import io


@dataclass
class Rec:
    a: int
    b: list


def test_jsonable_makes_strict_json():
    obj = {
        1: np.float32(0.5),
        "nan": float("nan"),
        "inf": np.inf,
        "arr": np.array([[1, 2], [3, 4]]),
        "path": Path("x/y"),
        "rec": Rec(1, [np.int64(2)]),
        "set": {3, 1},
        "tuple": (np.bool_(True), None),
    }
    out = io.jsonable(obj)
    assert out == {
        "1": 0.5,
        "nan": None,
        "inf": None,
        "arr": [[1, 2], [3, 4]],
        "path": "x/y",
        "rec": {"a": 1, "b": [2]},
        "set": [1, 3],
        "tuple": [True, None],
    }
    json.dumps(out, allow_nan=False)


def test_jsonl_round_trip_and_append(tmp_path):
    path = tmp_path / "sub" / "rows.jsonl"
    rows = [{"id": "a", "x": np.float64(1.5)}, {"id": "b", "x": float("nan"), "text": "naïve ✓"}]
    io.write_jsonl(path, rows)
    assert io.read_jsonl(path) == [{"id": "a", "x": 1.5}, {"id": "b", "x": None, "text": "naïve ✓"}]
    io.append_jsonl(path, {"id": "c"})
    assert [r["id"] for r in io.read_jsonl(path)] == ["a", "b", "c"]
    assert list(path.parent.iterdir()) == [path]  # no temporary files left behind


def test_json_round_trip(tmp_path):
    path = io.write_json(tmp_path / "m.json", {"a": [1, 2], "b": np.int32(3)})
    assert io.read_json(path) == {"a": [1, 2], "b": 3}
    assert path.read_text().endswith("\n")


def test_atomic_write_keeps_the_old_file_on_failure(tmp_path):
    path = io.atomic_write_text(tmp_path / "f.txt", "old")

    def boom(f):
        f.write(b"partial")
        raise RuntimeError("crash mid-write")

    with pytest.raises(RuntimeError):
        io._atomic(path, boom)
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_npz_round_trip_without_pickles(tmp_path):
    arrays = {"acts": np.arange(12, dtype=np.float32).reshape(3, 4), "levels": np.array([1, 2, 3])}
    path = io.save_npz(tmp_path / "acts.npz", **arrays)
    back = io.load_npz(path)
    assert set(back) == set(arrays)
    assert all(np.array_equal(back[k], arrays[k]) and back[k].dtype == arrays[k].dtype for k in arrays)
    with pytest.raises(ValueError):
        io.save_npz(tmp_path / "obj.npz", bad=np.array([{"a": 1}], dtype=object))
    assert not (tmp_path / "obj.npz").exists()


def test_sha256(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"curve or line")
    assert io.sha256(path) == hashlib.sha256(b"curve or line").hexdigest()
