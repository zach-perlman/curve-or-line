"""Items -> rows: one prompt per (item, read) as token ids ending at its readout position, plus splits, neutral
prompts, the prompting arm's added words and the per-level samplers (pipeline's module docstring has the conventions)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from curveline import chat, io, models, readouts, steer
from curveline.readouts import Readout
from curveline.tasks import base, neutral
from curveline.tasks.base import Item


@dataclass
class Row:
    """One prompt ending at its readout position, with the read position counted from the end."""

    id: str
    item: str
    template: str
    read: str
    level: float
    ids: list[int]
    read_at: int = -1
    cov: dict[str, float] = field(default_factory=dict)


def _field(it: Item, key: str) -> Any:
    part, _, name = key.partition(".")
    src = {"meta": it.meta, "levels": it.levels, "gold": it.gold}.get(part)
    return getattr(it, key) if src is None else src.get(name)


def field_of(it: Item, key: str) -> Any:
    """An Item field by name ("template", "meta.source", "levels.N"), None where a dict field lacks the key."""
    return _field(it, key)


def select(items: Sequence[Item], where: dict[str, Any] | None = None) -> list[Item]:
    """Items whose fields match `where` ({"meta.cue": "stated", "levels.N": [3, 6]}: a list means any of); items
    marked meta.eval_only (conflict trials, prompting-arm items) are always dropped: they are never fitted."""
    out = []
    for it in items:
        if it.meta.get("eval_only"):
            continue
        if all(_field(it, k) in (v if isinstance(v, list) else [v]) for k, v in (where or {}).items()):
            out.append(it)
    return out


def coarsen(level: float, level_bin: float | None) -> float:
    return float(level) if not level_bin else float(math.floor(level / level_bin) * level_bin)


def make_rows(
    tok: Any,
    spec: models.ModelSpec,
    items: Sequence[Item],
    *,
    read: str | None = None,
    level_key: str | None = None,
    level_bin: float | None = None,
    level_range: Sequence[float] | None = None,
    max_reads: int | None = None,
    seed: int = 0,
    dropped: dict[str, int] | None = None,
) -> list[Row]:
    """Rows of the items at read `read` (None: every read of the item), levels from `level_key` (default the item's),
    binned to `level_bin`, kept inside `level_range` [lo, hi]; at most max_reads (seeded) reads per item.

    A marker read (multi-read raw items: linepos, abc) is kept only if its token ends exactly at the read character
    (as tasks.abc.aligned): a token running past it already holds the next character, whose probability the readout
    asks for (Qwen's pre-tokenizer glues punctuation to a following newline). `dropped`, if given, gets item id ->
    reads dropped that way."""
    rng = np.random.default_rng(seed)
    out: list[Row] = []
    for it in items:
        text = chat.render(tok, spec, it)
        ids, spans = chat.encode_with_offsets(tok, text, spec.bos)
        key = level_key or it.level_key
        names = [read] if read else list(it.read)
        if max_reads is not None and len(names) > max_reads:
            names = [names[int(i)] for i in sorted(rng.permutation(len(names))[:max_reads])]
        marks = {n: it.markers[n] for n in names if n in it.markers}
        wanted = [n for n in names if n in it.meta.get("anchors", {})]
        anchors = {n: o for n, o in base.anchor_offsets(it, text).items() if n in wanted} if wanted else {}
        pos = chat.locate(tok, spec, text, {**marks, **anchors}) if (marks or anchors) else {}
        cov = {k: float(v) for k, v in it.levels.items() if k != key}
        for n in names:
            if n in ("decision", "question"):
                row = Row(f"{it.id}@{n}", it.id, it.template, n, float(it.levels[key]), ids, -1, cov)
            elif n in marks:  # multi-read raw item: per-read levels in gold["pos_levels"], aligned with item.read
                if spans[pos[n]][1] != marks[n] + 1:
                    if dropped is not None:
                        dropped[it.id] = dropped.get(it.id, 0) + 1
                    continue
                i = it.read.index(n)
                per = {k: float(v[i]) for k, v in it.gold["pos_levels"].items()}
                level = per.pop(key) if key in per else float(it.levels[key])
                row = Row(f"{it.id}@{n}", it.id, it.template, n, level, ids[: pos[n] + 1], -1, {**cov, **per})
            elif n in anchors:
                row = Row(f"{it.id}@{n}", it.id, it.template, n, float(it.levels[key]), ids, pos[n] - len(ids), cov)
            else:
                raise ValueError(f"item {it.id!r} has no read {n!r} (reads {it.read})")
            row.level = coarsen(row.level, level_bin)
            if level_range is None or level_range[0] <= row.level <= level_range[1]:
                out.append(row)
    return out


def anchor_read(tok: Any, spec: models.ModelSpec, it: Item, name: str) -> tuple[list[int], int]:
    """(token ids of the whole rendered prompt, read_at) of an item's anchor read `name`: make_rows' anchors path for
    one item (read_at = the anchor token's position counted from the end, -1 = the last token)."""
    if name not in it.meta.get("anchors", {}):
        raise ValueError(f"item {it.id!r} has no anchor {name!r} (anchors {sorted(it.meta.get('anchors', {}))})")
    text = chat.render(tok, spec, it)
    ids, _ = chat.encode_with_offsets(tok, text, spec.bos)
    off = {name: base.anchor_offsets(it, text)[name]}
    return ids, chat.locate(tok, spec, text, off)[name] - len(ids)


def same_prefix(a: Row, b: Row) -> bool:
    """Whether two rows read at the same absolute token and share every token up to and including it: by causality
    their reads there are identical, so one fit row serves both and one edit from it acts on the same activation."""
    at_a, at_b = len(a.ids) + a.read_at, len(b.ids) + b.read_at
    return at_a == at_b and list(a.ids[: at_a + 1]) == list(b.ids[: at_b + 1])


def levels_of(rows: Sequence[Row]) -> np.ndarray:
    return np.array([r.level for r in rows])


def per_level(levels: np.ndarray, n: int | None, seed: int, *, total: bool = False) -> np.ndarray:
    """Sorted indices of at most n rows per level, seeded (total=True: about n in all, spread evenly over the levels);
    every index when n is None or, with total, when there are no more than n."""
    lv = np.asarray(levels)
    if n is None or (total and len(lv) <= n):
        return np.arange(len(lv))
    per = math.ceil(n / len(set(lv.tolist()))) if total else n
    rng = np.random.default_rng(seed)
    keep = [int(i) for x in sorted(set(lv.tolist())) for i in rng.permutation(np.flatnonzero(lv == x))[:per]]
    return np.array(sorted(keep), dtype=int)


def neutral_items(spec: models.ModelSpec, n: int | None = None) -> list[Item]:
    """tasks/neutral.py prompts (n: every k-th, spread over the categories): chat items for chat models, their user
    text as raw items for base models."""
    items = neutral.build()
    items = items if n is None else items[:: max(1, math.ceil(len(items) / n))][:n]
    if not spec.base:
        return items
    return [
        Item(
            id=it.id,
            task="neutral",
            template=it.template,
            text=it.msgs[0]["content"],
            read=["decision"],
            meta=dict(it.meta),
        )
        for it in items
    ]


def neutral_rows(tok: Any, spec: models.ModelSpec, items: Sequence[Item], positions: int = 16) -> list[Row]:
    """Neutral rows: read_at -1 (the decision position: KL and the ACE "off" class) and up to positions-1 earlier
    positions, never the first four tokens (attention-sink outliers): the whitener's reference activations."""
    out = []
    for it in items:
        ids = chat.encode(tok, spec, chat.render(tok, spec, it))
        for j in range(1, min(positions, max(1, len(ids) - 4)) + 1):
            out.append(
                Row(f"{it.id}@-{j}", it.id, it.template, "decision" if j == 1 else f"pos-{j}", math.nan, ids, -j)
            )
    return out


def splits(
    rows: Sequence[Row],
    *,
    every: int = 3,
    offset: int = 1,
    extrap: str | None = None,
    descriptive: Sequence[float] = (),
    dev_frac: float = 0.3,
    dev_by: str = "item",
    heldout: Sequence[float] | None = None,
    seed: int = 0,
    units: Sequence[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Boolean row masks train / heldout / extrap / descriptive (levels) and dev / test, plus the level lists.
    `descriptive` levels are set aside before the split (budget r = 0, a stop switch rather than a dial point):
    harvested and reported, never trained on, held out or extrapolated to. Dev/test splits whole units: `units`
    (cluster_ids of params.split.dev_by: "item", "template" or an Item field such as "meta.base", so all renderings of
    one problem fall on one side), else items or templates by `dev_by`. Units that sit at one level are split per level
    (stratified); units spanning levels form one stratum with at least one unit on each side. `heldout` (a rotation,
    base.rotate_levels) holds out those dial levels instead of every `every`-th one; dev/test does not depend on it.
    Raises if a held-out, extrapolation or descriptive row id is also a training row id."""
    lv = levels_of(rows)
    desc_lv = sorted({float(x) for x in descriptive} & set(lv.tolist()))
    dial = lv[~np.isin(lv, desc_lv)]
    if extrap:
        train_lv, held_lv, ext = base.split_levels_extrap(dial, every, offset, side=extrap)
    else:
        (train_lv, held_lv), ext = base.split_levels(dial, every, offset), None
    train_lv, held_lv = base.rotate_levels(train_lv, held_lv, heldout)
    train, held = np.isin(lv, train_lv), np.isin(lv, held_lv)
    ext_mask = lv == ext if ext is not None else np.zeros(len(rows), bool)
    desc = np.isin(lv, desc_lv)
    if units is None:
        units = [r.item if dev_by == "item" else r.template for r in rows]
    span: dict[str, set[float]] = {}
    for u, x in zip(units, lv, strict=True):
        span.setdefault(u, set()).add(float(x))
    nested = all(len(v) == 1 for v in span.values())
    first = {u: min(v) if nested else 0.0 for u, v in span.items()}  # units spanning levels: one stratum
    rng = np.random.default_rng(seed)
    dev_units: set[str] = set()
    for x in sorted(set(first.values())):
        us = sorted(u for u, v in first.items() if v == x)
        k = min(max(round(dev_frac * len(us)), 0 if nested else 1), len(us) - 1)
        dev_units |= {us[int(i)] for i in rng.permutation(len(us))[:k]}
    dev = np.array([u in dev_units for u in units])
    ids = np.array([r.id for r in rows])
    steer.leakage_check(ids[train], ids[held | ext_mask | desc])
    return {
        "train": train,
        "heldout": held,
        "extrap": ext_mask,
        "descriptive": desc,
        "dev": dev,
        "test": ~dev,
        "train_levels": sorted(train_lv),
        "heldout_levels": sorted(held_lv),
        "extrap_level": ext,
        "descriptive_levels": desc_lv,
    }


def readouts_of(tok: Any, spec: models.ModelSpec, items: dict[str, Item], rows: Sequence[Row], which: str) -> list:
    """The Readout of each row (readouts.for_item), equal ones shared, so rows group by object."""
    cache: dict[tuple, Readout] = {}
    out = []
    for r in rows:
        ro = readouts.for_item(tok, spec, items[r.item], which)
        out.append(cache.setdefault(ro.key, ro))
    return out


def insertion(original: Item, arm: Item) -> tuple[str, str]:
    """(prefix, suffix) the prompting arm adds to the one message (or text) it changes."""
    pairs = (
        [(original.text, arm.text)]
        if original.text is not None
        else [(a["content"], b["content"]) for a, b in zip(original.msgs, arm.msgs, strict=True)]
    )
    for old, new in pairs:
        if old != new and old is not None and new is not None:
            i = new.find(old)
            if i < 0:
                raise ValueError(f"prompting arm of {original.id!r} rewrites a message instead of adding text")
            return new[:i], new[i + len(old) :]
    return "", ""


def with_insertion(it: Item, prefix: str, suffix: str) -> Item:
    """A neutral item with the prompting arm's words added to its last user message (or its text)."""
    if it.text is not None:
        return Item(id=it.id, task=it.task, template=it.template, text=prefix + it.text + suffix, read=list(it.read))
    msgs = [dict(m) for m in it.msgs]
    j = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs[j]["content"] = prefix + msgs[j]["content"] + suffix
    return Item(id=it.id, task=it.task, template=it.template, messages=msgs, read=list(it.read))


def save_rows(path: str | Path, rows: Sequence[Row]) -> Path:
    return io.write_jsonl(path, [asdict(r) for r in rows])


def load_rows(path: str | Path) -> list[Row]:
    return [Row(**r) for r in io.read_jsonl(path)]


def item_field(items: dict[str, Item], rows: Sequence[Row], key: str) -> np.ndarray:
    """Each row's Item field `key` ("template", "id", "meta.base", ...) as strings. A missing field raises (it would
    pool every row into one cluster)."""
    vals = [_field(items[r.item], key) for r in rows]
    if any(v is None for v in vals):
        raise ValueError(f"item field {key!r} is missing on some items (e.g. {rows[vals.index(None)].item})")
    return np.array([str(v) for v in vals])


def cluster_ids(items: dict[str, Item], rows: Sequence[Row], how: str) -> np.ndarray:
    """Geometry resampling units (params.cluster_by): "item" (prompt), "row", or any Item field ("template" = source
    chunk, "meta.base" = the problem every rendering of it shares)."""
    if how == "row":
        return np.array([r.id for r in rows])
    if how == "item":
        return np.array([r.item for r in rows])
    return item_field(items, rows, how)
