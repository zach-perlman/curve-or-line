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
- Formats (contract C1, the shared-prefix anchor): a task with several prompts per record (report, action, modulator
  values) builds them with `TASKS[task].formats(item, names) -> {name: Item}` (tasks/confidence.py, tasks/refusal.py).
  Every rendering carries meta["format"], meta["record"] (the record every rendering of it shares; the probe and harm
  runs key their per_item.jsonl by it) and meta["anchors"][ANCHOR]: the LAST
  alphanumeric character of the question (confidence), the request (refusal) or the last tool message (budget), never
  trailing punctuation (Qwen glues "?\\n\\n" and ".\\n\\n", so punctuation tokens differ between formats). Every
  rendering is the same messages up to that character; format-specific text comes only after it, so by causality the
  anchor's activation is identical across formats (rendering() builds one, same_prefix() checks the text; the token
  check is screen.anchor_prefix, on the real tokenizer).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

TASKS = ("budget", "lists", "length", "abc", "confidence", "refusal", "sycophancy", "linepos", "months", "neutral",
         "qa", "failure_evidence", "mcconf")  # fmt: skip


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


ANCHOR = "anchor"  # the shared-prefix anchor read of every format rendering (module docstring, "Formats")
NEUTRAL_SYSTEM = "You are a helpful assistant."  # the one system message of every confidence and refusal rendering


def last_alnum(text: str, end: int | None = None) -> int:
    """Index of the last alphanumeric character of text[:end] (raises if there is none)."""
    stop = len(text) if end is None else end
    i = next((j for j in range(stop - 1, -1, -1) if text[j].isalnum()), None)
    if i is None:
        raise ValueError(f"no alphanumeric character in {text[:stop]!r}")
    return i


def rendering(item: Item, fmt: str, record: str, messages: list[dict], anchor_msg: int, anchor_char: int,
              **fields: Any) -> Item:  # fmt: skip
    """One format rendering of `record`: `item`'s fields with these messages, id f"{record}-{fmt}", meta format /
    record and the anchor span (one character, messages[anchor_msg]["content"][anchor_char]); `fields`
    replace Item fields (read, gold, levels, ...; a `meta` dict merges into the item's). The anchor joins `read`."""
    content = messages[anchor_msg]["content"]
    if not content[anchor_char].isalnum():
        raise ValueError(f"anchor character {content[anchor_char]!r} of {record}-{fmt} is not alphanumeric")
    extra_meta = dict(fields.pop("meta", None) or {})
    anchors = {**item.meta.get("anchors", {}),
               ANCHOR: {"msg": anchor_msg, "start": anchor_char, "end": anchor_char + 1}}  # fmt: skip
    meta = {
        **{k: v for k, v in item.meta.items() if k != "measured_id"},
        **extra_meta,
        "format": fmt,
        "record": record,
        "anchors": anchors,
    }  # measured_id (an older run's key) only where extra_meta sets it
    read = list(fields.pop("read", None) or item.read)
    return replace(item, id=f"{record}-{fmt}", messages=messages, text=None, meta=meta,
                   read=[*read, *([] if ANCHOR in read else [ANCHOR])], **fields)  # fmt: skip


def same_prefix(renderings: Iterable[Item]) -> bool:
    """Whether every rendering has the same tools and the same messages up to and including its anchor character (the
    text half of the shared-prefix check; screen.anchor_prefix checks the tokens)."""

    def head(it: Item) -> tuple[str, str]:
        a = it.meta["anchors"][ANCHOR]
        msgs = it.msgs
        last = {**msgs[a["msg"]], "content": msgs[a["msg"]]["content"][: a["end"]]}
        return json.dumps(it.tools, sort_keys=True), json.dumps([*msgs[: a["msg"]], last], sort_keys=True)

    return len({head(it) for it in renderings}) <= 1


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
