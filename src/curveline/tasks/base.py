"""Item record shared by every task, its JSONL round trip, and the held-out-level split (and its rotations).

Conventions (see docs/SPEC.md):
- One Item is one prompt. Chat items set `messages` (OpenAI style, tool calls with dict arguments); raw-text items
  (base models) set `text`. Exactly one of the two is set.
- `levels` holds floats. `level_key` names the graded quantity q. Single-read items keep q in `levels`; multi-read
  items (lists of note/word/line positions) keep per-position values in `gold["pos_levels"]` (one list per key,
  aligned with `gold["positions"]`) and `levels` holds item-level covariates.
- Read names "decision" and "question" both resolve to the last token of the rendered prompt (+ prefill); the name
  says what precedes it. Other names resolve through `markers` (rendered-text char offsets). Tasks cannot know the
  rendered text, so they store anchors in `meta["anchors"]` as {name: {"msg": i, "start": s, "end": e}} (a span of
  messages[i]["content"]); `anchor_offsets(item, rendered)` turns them into rendered offsets for chat.locate.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

TASKS = ("budget", "lists", "length", "abc", "confidence", "refusal", "sycophancy", "linepos", "months", "neutral",
         "qa")  # fmt: skip


@dataclass(kw_only=True)
class Item:
    """One prompt with its levels, read positions, gold answers and condition labels (keyword-only)."""

    id: str
    task: str
    template: str
    messages: list[dict] | None = None
    text: str | None = None
    prefill: str = ""
    tools: list[dict] | None = None
    levels: dict[str, float] = field(default_factory=dict)
    level_key: str = ""
    read: list[str] = field(default_factory=list)
    markers: dict[str, int] = field(default_factory=dict)
    gold: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.messages is None) == (self.text is None):
            raise ValueError(f"exactly one of messages/text must be set, got item {self.id!r}")
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}")
        self.levels = {k: float(v) for k, v in self.levels.items()}
        pos_levels = self.gold.get("pos_levels", {})
        if self.level_key and self.level_key not in self.levels and self.level_key not in pos_levels:
            raise ValueError(f"level_key {self.level_key!r} not in levels or gold['pos_levels'] of {self.id!r}")

    @property
    def q(self) -> float:
        """The graded quantity of a single-read item."""
        return self.levels[self.level_key]

    @property
    def msgs(self) -> list[dict]:
        """The messages of a chat item (raises for raw-text items); saves Optional checks at call sites."""
        if self.messages is None:
            raise ValueError(f"item {self.id!r} is a raw-text item")
        return self.messages


def to_dict(item: Item) -> dict:
    return asdict(item)


def from_dict(d: dict) -> Item:
    return Item(**d)


def write_items(path: str | Path, items: Iterable[Item]) -> Path:
    """Write items as JSONL (one item per line, UTF-8). Refuses duplicate ids."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            if it.id in seen:
                raise ValueError(f"duplicate item id {it.id!r}")
            seen.add(it.id)
            f.write(json.dumps(to_dict(it), ensure_ascii=False) + "\n")
    return path


def read_items(path: str | Path) -> list[Item]:
    with Path(path).open(encoding="utf-8") as f:
        return [from_dict(json.loads(line)) for line in f if line.strip()]


def split_levels(levels: Iterable[float], every: int = 3, offset: int = 1) -> tuple[set[float], set[float]]:
    """(train, held-out): hold out every `every`-th interior level starting at sorted index `offset`.

    The smallest and largest levels always stay in training, so every held-out level is an interpolation target.
    """
    u = sorted({float(x) for x in levels})
    if every < 2 or offset < 1:
        raise ValueError(f"need every >= 2 and offset >= 1, got {every!r}, {offset!r}")
    held = {u[i] for i in range(1, len(u) - 1) if (i - offset) % every == 0 and i >= offset}
    return _interior(set(u) - held, held)


def split_levels_extrap(
    levels: Iterable[float], every: int = 3, offset: int = 1, side: str = "max"
) -> tuple[set[float], set[float], float]:
    """(train, held-out, extrapolation level): the end level on `side` is set aside FIRST, then split_levels runs on
    the rest, so every held-out level lies strictly inside the training range and the extrapolation level is the only
    one outside it (reported separately: interpolation and extrapolation errors are never pooled)."""
    if side not in ("max", "min"):
        raise ValueError(f"side must be 'max' or 'min', got {side!r}")
    u = sorted({float(x) for x in levels})
    ext = u[-1] if side == "max" else u[0]
    train, held = split_levels(u[:-1] if side == "max" else u[1:], every, offset)
    return train, held, ext


def rotate_levels(
    train: Iterable[float], held: Iterable[float], heldout: Iterable[float] | None
) -> tuple[list[float], list[float]]:
    """(train, held-out) levels of another pre-registered held-out rotation (params.split.heldout) of a split that gave
    `train` and `held`: the same dial levels (train + held-out; the extrapolation and descriptive levels never take
    part), with `heldout` held out and the rest trained on. None: the split as it was (rotation A). Raises if `heldout`
    is empty or names a level that is not one of those dial levels, or if a held-out level is not strictly inside the
    new training range. Budgets' rotation B: train 1, 3, 4, 6, 7 / held out 2, 5 -> train 1, 2, 4, 5, 7 / held out 3, 6."""
    tr, he = sorted({float(x) for x in train}), sorted({float(x) for x in held})
    if heldout is None:
        return tr, he
    new = sorted({float(x) for x in heldout})
    dial = set(tr) | set(he)
    if not new or not set(new) <= dial:
        raise ValueError(f"held-out rotation {new} must be a non-empty subset of the dial levels {sorted(dial)} "
                         "(the extrapolation and descriptive levels never rotate)")  # fmt: skip
    t2, h2 = _interior(dial - set(new), set(new))
    return sorted(t2), sorted(h2)


def _interior(train: set[float], held: set[float]) -> tuple[set[float], set[float]]:
    """(train, held) after checking every held-out level lies strictly inside the training range."""
    if held and not all(min(train) < x < max(train) for x in held):
        raise ValueError(f"held-out levels {sorted(held)} not strictly inside the training range {sorted(train)}")
    return train, held


def heldout_ids(items: Iterable[Item], heldout: Iterable[float], key: str | None = None) -> set[str]:
    """Ids of single-read items whose level (levels[key or level_key]) is held out."""
    held = {float(x) for x in heldout}
    return {it.id for it in items if it.levels[key or it.level_key] in held}


def anchor_offsets(item: Item, rendered: str) -> dict[str, int]:
    """Rendered-text char offset of the LAST character of each anchor span in item.meta["anchors"], or, for an anchor
    with "after": true, of the first rendered character after the span (the template's end-of-turn token when the
    span ends its message: confidence's "post_answer" read, Kumaran 2603.17839 / 2606.29490).

    The message content is located verbatim in the rendered text (chat templates copy content; Gemma trims it, so
    tasks never put leading/trailing whitespace in content). Falls back to a unique window of +-40 characters around
    the span, then to the span's own line (for templates that escape newlines in tool results).
    """
    out: dict[str, int] = {}
    if item.messages is None:
        return {name: a["end"] - 1 + bool(a.get("after")) for name, a in item.meta.get("anchors", {}).items()}
    for name, a in item.meta.get("anchors", {}).items():
        content = item.messages[a["msg"]]["content"]
        line_lo = content.rfind("\n", 0, a["start"]) + 1
        line_hi = content.find("\n", a["end"])
        windows = [(0, len(content)), (max(0, a["start"] - 40), min(len(content), a["end"] + 40)),
                   (line_lo, len(content) if line_hi < 0 else line_hi)]  # fmt: skip
        for lo, hi in windows:
            w = content[lo:hi]
            pos = rendered.find(w) if w else -1
            if pos >= 0 and rendered.find(w, pos + 1) < 0:
                out[name] = pos + (a["end"] - lo) - 1 + bool(a.get("after"))
                break
        else:
            raise ValueError(f"anchor {name!r} of {item.id!r} not found uniquely in the rendered text")
    return out


def prefill_offsets(rendered: str, prefill: str, positions: Sequence[int]) -> list[int]:
    """Map char offsets inside `prefill` to offsets in the rendered text (which ends with the prefill)."""
    if not rendered.endswith(prefill):
        raise ValueError("rendered text does not end with the prefill")
    start = len(rendered) - len(prefill)
    return [start + p for p in positions]


def halves[T](samples: Sequence[T]) -> tuple[list[T], list[T]]:
    """(bin half, score half) of one item's samples: the even-indexed samples assign its level (bin), the odd-indexed
    ones score it. Binning and scoring on the same samples pulls every bin's mean toward the overall mean (regression to
    the mean): an item lands in a high bin partly by sampling luck, which its own samples then repeat. The samples of
    one vLLM request are independent draws, so the split is fair whatever their order."""
    return list(samples[0::2]), list(samples[1::2])


def bin_index(v: float | None, edges: Sequence[float]) -> int | None:
    """Bin of v for ascending edges (edges[i] <= v < edges[i+1]; the last bin is closed); None outside or for None."""
    if v is None or not edges[0] <= v <= edges[-1]:
        return None
    return min(next(i for i in range(len(edges) - 1, -1, -1) if v >= edges[i]), len(edges) - 2)


def bin_counts(values: Iterable[float | None], edges: Sequence[float]) -> list[int]:
    """Items per bin (bin_index); None and out-of-range values are not counted."""
    out = [0] * (len(edges) - 1)
    for v in values:
        b = bin_index(v, edges)
        if b is not None:
            out[b] += 1
    return out


def subsample(items: Sequence[Item], per_cell: int, cell_keys: Sequence[str], seed: int) -> list[Item]:
    """At most `per_cell` items per cell (cell = tuple of meta/levels values), chosen with a seeded shuffle."""
    import numpy as np

    rng = np.random.default_rng(seed)
    cells: dict[tuple, list[Item]] = {}
    for it in items:
        key = tuple(it.meta.get(k, it.levels.get(k)) for k in cell_keys)
        cells.setdefault(key, []).append(it)
    out: list[Item] = []
    for key in sorted(cells, key=repr):
        group = cells[key]
        idx = rng.permutation(len(group))[:per_cell]
        out.extend(group[i] for i in sorted(idx))
    return out
