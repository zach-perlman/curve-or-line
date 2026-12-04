"""Run files: JSON/JSONL and npz written atomically, read back, and hashed.

Conventions
- Every write goes to a temporary file in the same directory and is renamed into place, so a crash never leaves a
  half-written run file (append_jsonl is the exception: one line per call, for rows streamed during a long run).
- JSON is strict: numpy scalars and arrays become numbers and lists, NaN and infinities become null (browsers and the
  stdlib recompute scripts read the same files).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


def jsonable(obj: Any) -> Any:
    """obj as plain JSON values: numpy -> Python, NaN/inf -> None, Path -> str, dataclass -> dict, set -> sorted list."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, set | frozenset):
        return [jsonable(v) for v in sorted(obj, key=repr)]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(dataclasses.asdict(obj))
    return obj


def dumps(obj: Any, indent: int | None = None) -> str:
    return json.dumps(jsonable(obj), ensure_ascii=False, indent=indent, allow_nan=False)


def _atomic(path: str | Path, write: Callable[[BinaryIO], object]) -> Path:
    """Call write(f) on a temporary file next to `path`, then rename it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    return _atomic(path, lambda f: f.write(data))


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: str | Path, obj: Any) -> Path:
    return atomic_write_text(path, dumps(obj, indent=2) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    """One JSON value per line, written atomically."""
    return atomic_write_text(path, "".join(dumps(r) + "\n" for r in rows))


def append_jsonl(path: str | Path, row: Any) -> None:
    """Append one row (not atomic across rows: for streaming results as a long run goes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(dumps(row) + "\n")


def read_jsonl(path: str | Path) -> list[Any]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    """Compressed npz of named arrays, written atomically; no pickled objects."""
    arrs: dict[str, Any] = {k: np.asarray(v) for k, v in arrays.items()}
    return _atomic(path, lambda f: np.savez_compressed(f, allow_pickle=False, **arrs))


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def sha256(path: str | Path) -> str:
    """Hex sha256 of a file's bytes (for manifests and VERIFIED cards)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()
