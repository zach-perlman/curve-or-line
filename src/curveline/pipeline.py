"""Shared experiment logic for exp01 and exp07-13, so the scripts only do I/O around it.

Pipeline: items -> rows (one prompt per (item, read), as token ids) -> fp32 activations at the read position for a layer
list, plus next-token readouts -> splits (held-out levels, dev/test items) -> geometry by layer -> layer rule -> arms at
held-out levels (one hook, one layer, one position rule for every arm) -> analysis at pre-registered KL budgets.

Conventions
- A row is one prompt that ENDS at its readout position: the last token for chat items ("decision", "question"; an
  anchor read such as budget's "digit" sits earlier in the same prompt), or the read itself for multi-read raw items
  (linepos), whose prompt is the item's token ids cut after the read. `read_at` counts the read position from the end
  (-1 = last token), so re-padded batches stay right. Every edit runs from the read position onward (Yap 2603.16335).
- KL is KL(steered || unsteered) of the next-token distribution at the row's last position, in nats: on the task rows
  and on neutral prompts (tasks/neutral.py, read at their last token, edited there). The frontier's x-axis is the KL on
  neutral prompts unless params say "task".
- Levels are floats; `level_bin` / `level_range` coarsen and clip them before any split. Held-out levels come from
  tasks.base.split_levels(_extrap); dev/test is a seeded split of items (or templates), stratified by level. Steering
  fits use training-level rows only; held-out and extrapolation rows are checked absent (steer.leakage_check).
- Errors are readouts.target_error of a row's readout against the mean readout of REAL unsteered rows at the target
  level (readouts.behaviour_table over all harvested rows). Readout means are non-negative (probabilities, counts, a
  month index), so target_error of a zero readout is the target behaviour itself (target_values).
- KL budgets are read on each arm's own lambda grid (lam > 0). A budget below the smallest lambda's KL is "unreached":
  no number and no verdict (never interpolated toward the unsteered point). "line enough" also needs the steerability
  gate: unsteered error minus the better arm's error must exceed the SESOI (lower 95% bound), else "not steerable".
- Bootstrap units: params.cluster names an Item field per row ("template", "id", "meta.base"), resampled within
  params.strata (or unstratified); with fewer than stats.SMALL_G clusters the wider of the bootstrap and a t interval
  on cluster means is used (stats.small_g_ci).
- Every summary number is a dict with its n and a CI ({mean, lo, hi, n, n_clusters} or {rate, lo, hi, k, n}).
"""

from __future__ import annotations

import glob
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curveline import chat, geometry, hooks, io, models, plotting, readouts, stats, steer
from curveline.readouts import Readout
from curveline.run import get_logger
from curveline.tasks import abc, base, budget, confidence, length, linepos, lists, months, neutral, refusal
from curveline.tasks.base import Item

TASKS: dict[str, Any] = {
    "budget": budget,
    "lists": lists,
    "length": length,
    "abc": abc,
    "confidence": confidence,
    "refusal": refusal,
    "linepos": linepos,
    "months": months,
}
LAMBDA_ARMS = ("random", "line", "affine", "curve")  # steer.arm_fn families indexed by lam
ARMS = ("unsteered", "prompting", *LAMBDA_ARMS, "additive")
GATED = ("line_vs_curve", "affine_vs_curve")  # "line enough" only after the steerability gate
EditFn = Callable[[Any], Any]

# Parameters of every stage (job specs override them in `params`; params_of merges).
DEFAULTS: dict[str, Any] = {
    # items and rows (exp10, exp01)
    "task": None,
    "task_params": {},
    "where": {},
    "read": None,
    "level_key": None,
    "level_bin": None,
    "level_range": None,
    "max_reads": None,
    "per_level": None,
    "layers": "all",
    "readouts": [],
    "split": {"every": 3, "offset": 1, "extrap": None, "dev_frac": 0.3, "dev_by": "item"},
    "neutral_positions": 16,
    "n_neutral": None,
    "bs": 8,
    # geometry (exp11, exp01): reduced nulls for the sweep, full nulls at the candidate layers
    "cluster_by": "item",
    "nuisance": None,
    "whiten": True,
    "n_null_sweep": 200,
    "n_boot_sweep": 200,
    "n_null": 1000,
    "n_boot_geometry": 1000,
    "n_candidates": 6,
    "organisation": {},
    "bh_q": 0.1,
    # steering (exp12, exp01)
    "readout": None,
    "target": "behaviour",
    "behaviour_by": None,
    "period": None,
    "arms": ["prompting", "random", "line", "affine", "curve", "additive"],
    "lams": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    "mults": [0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
    "kl_axis": "neutral",
    "pick_kl": 0.05,
    "rule_frac": 0.9,
    "n_pick": 100,
    "n_eval": 300,
    "n_patch": 100,
    "n_random": 3,
    "k_pca": 3,
    "fit_on": "all",
    "discreteness": {"rows": 8, "per_step": 4},
    "n_examples": 8,
    "n_boot": 10_000,
    # bootstrap units (exp12-13, exp01): an Item field per row ("template", "id", "meta.base"); strata: one too, or None
    "cluster": "template",
    "strata": None,
    # analysis (exp13, exp01): "anchor" = the prompting arm's KL on neutral prompts
    "primary_budget": "anchor",
    "family": [["line_vs_curve", "anchor"], ["affine_vs_curve", "anchor"]],
}
SMOKE: dict[str, Any] = {
    "per_level": 6,
    "layers": {"n": 2},
    "neutral_positions": 3,
    "n_null_sweep": 19,
    "n_boot_sweep": 19,
    "n_null": 19,
    "n_boot_geometry": 19,
    "n_candidates": 2,
    "lams": [0.01, 1.0],
    "mults": [1.0],
    "n_pick": 8,
    "n_eval": 8,
    "n_patch": 6,
    "n_random": 1,
    "discreteness": {"rows": 2, "per_step": 1},
    "n_examples": 2,
    "n_boot": 200,
    "n_neutral": 16,
    "bs": 16,
}

# =====================================================================================================================
# Numbers with their n and CI, and the gate-note draft
# =====================================================================================================================


def mean_ci(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[Any] | np.ndarray | None = None,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Mean with a percentile CI from the two-stage cluster bootstrap (clusters within strata, then items); nan values
    dropped. Fewer than stats.SMALL_G clusters: the wider of that and the t interval on cluster means ("method")."""
    v = np.asarray(values, float)
    c = np.arange(len(v)) if clusters is None else np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    st = None if strata is None else np.asarray(strata)[ok]
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_clusters": 0, "level": level}
    draws = stats.cluster_bootstrap(v, c, np.mean, n_boot, seed, strata=st)
    ci = stats.small_g_ci(np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]), v, c, level)
    return {
        "mean": float(v.mean()),
        "lo": ci["ci"][0],
        "hi": ci["ci"][1],
        "n": len(v),
        "n_clusters": ci["n_clusters"],
        "level": level,
        "method": ci["method"],
        **({"boot": ci["boot"], "t": ci["t"]} if ci["t"] is not None else {}),
    }


def rate_ci(k: int, n: int) -> dict[str, Any]:
    """k/n with its Wilson 95% interval."""
    rate, lo, hi = stats.wilson(int(k), int(n))
    return {"rate": rate, "lo": lo, "hi": hi, "k": int(k), "n": int(n)}


def fmt(d: dict[str, Any] | None, digits: int = 3) -> str:
    """'0.512 [0.401, 0.633] (n=40, 12 clusters)' or '0.250 [0.140, 0.406] (10/40)' for a mean_ci / rate_ci dict."""
    if not d:
        return "n/a"
    value = d.get("mean", d.get("rate", d.get("estimate")))
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return f"{d['verdict']}: {d.get('note', '')}" if "verdict" in d else f"n/a (n={d.get('n', 0)})"

    def f(x: Any) -> str:
        return "n/a" if x is None else f"{x:.{digits}f}"

    if "ci95" in d:  # a stats.decide result
        return (
            f"{f(value)}, 90% CI [{f(d['ci90'][0])}, {f(d['ci90'][1])}], 95% CI [{f(d['ci95'][0])}, "
            f"{f(d['ci95'][1])}] (n={d.get('n')}, {d.get('n_clusters')} clusters) -> {d['verdict']}"
        )
    tail = f"{d['k']}/{d['n']}" if "k" in d else f"n={d['n']}, {d.get('n_clusters', d['n'])} clusters"
    return f"{f(value)} [{f(d.get('lo'))}, {f(d.get('hi'))}] ({tail})"


def gate_note(
    spec: Any,
    *,
    title: str,
    numbers: Sequence[tuple[str, str]],
    figure: str,
    outcome: str,
    dumbest: Sequence[tuple[str, str]],
    extra: str = "",
) -> str:
    """Markdown gate-note draft (docs/EXPERIMENTS.md): numbers with n and CI (each line names its summary.json key),
    one figure, the pre-registered rule applied mechanically, and the three dumbest ways it could be wrong."""
    lines = [
        f"# Gate note draft: {title}",
        "",
        f"EXP {spec.id} | model {spec.model} | n={json.dumps(spec.n)} | seeds={list(spec.seeds)}"
        + (" | SMOKE" if spec.smoke else ""),
        f"Claim tested: {spec.question}",
        "",
        "## Numbers (from summary.json; 95% CIs unless stated)",
        *[f"- {name}: {value}" for name, value in numbers],
        "",
        f"## Figure\n{figure}",
        "",
        "## Decision rule applied",
        f"Rule (job spec): {spec.decision_rule or '(none)'}",
        f"Outcome: {outcome}",
        "",
        "## Deviations",
        *([f"- {d.date}: {d.note}" for d in spec.deviations] or ["none"]),
        "",
        "## Three dumbest ways this could be wrong",
        *[f"{i}. {risk} Checked: {check}" for i, (risk, check) in enumerate(dumbest, 1)],
    ]
    if extra:
        lines += ["", extra]
    lines += ["", "Status: UNVERIFIED draft written by the script; Zach recomputes before anything enters VERIFIED.md."]
    return "\n".join(lines) + "\n"


def resolve_run(pattern: str | Path, smoke: bool = False) -> Path:
    """An earlier run dir: the path itself, or the newest match of a glob whose done.json says "ok". Smoke runs look
    under cache/smoke/ first (where curveline.run --smoke writes) for a pattern starting with results/."""
    path = Path(pattern)
    if path.is_dir():
        return path
    patterns = [str(pattern)]
    if smoke and str(pattern).startswith("results/"):
        patterns.insert(0, "cache/smoke/" + str(pattern)[len("results/") :])
    for pat in patterns:
        ok = [
            Path(p)
            for p in sorted(glob.glob(pat))
            if (Path(p) / "done.json").exists() and io.read_json(Path(p) / "done.json").get("status") == "ok"
        ]
        if ok:
            return ok[-1]  # run dirs start with a sortable stamp
    raise FileNotFoundError(f"no finished run matches {patterns}")


# =====================================================================================================================
# Items and rows
# =====================================================================================================================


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


def per_level(rows: Sequence[Row], n: int | None, seed: int) -> list[Row]:
    """At most n rows per level (seeded; order kept)."""
    if n is None:
        return list(rows)
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for lv in sorted({r.level for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.level == lv]
        keep += [idx[int(j)] for j in rng.permutation(len(idx))[:n]]
    return [rows[i] for i in sorted(keep)]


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
    dev_frac: float = 0.3,
    dev_by: str = "item",
    seed: int = 0,
) -> dict[str, Any]:
    """Boolean row masks train / heldout / extrap (levels) and dev / test (items stratified by level, or templates;
    at least one template on each side), plus the level lists. Raises if a held-out or extrapolation row id is also a
    training row id."""
    lv = np.array([r.level for r in rows])
    if extrap:
        train_lv, held_lv, ext = base.split_levels_extrap(lv, every, offset, side=extrap)
    else:
        (train_lv, held_lv), ext = base.split_levels(lv, every, offset), None
    train, heldout = np.isin(lv, sorted(train_lv)), np.isin(lv, sorted(held_lv))
    ext_mask = lv == ext if ext is not None else np.zeros(len(rows), bool)
    units = [r.item if dev_by == "item" else r.template for r in rows]
    first: dict[str, float] = {}
    for u, x in zip(units, lv, strict=True):
        first.setdefault(u, float(x) if dev_by == "item" else 0.0)  # templates span levels: one stratum
    rng = np.random.default_rng(seed)
    dev_units: set[str] = set()
    for x in sorted(set(first.values())):
        us = sorted(u for u, v in first.items() if v == x)
        k = min(max(round(dev_frac * len(us)), 1 if dev_by != "item" else 0), len(us) - 1)
        dev_units |= {us[int(i)] for i in rng.permutation(len(us))[:k]}
    dev = np.array([u in dev_units for u in units])
    ids = np.array([r.id for r in rows])
    steer.leakage_check(ids[train], ids[heldout | ext_mask])
    return {
        "train": train,
        "heldout": heldout,
        "extrap": ext_mask,
        "dev": dev,
        "test": ~dev,
        "train_levels": sorted(train_lv),
        "heldout_levels": sorted(held_lv),
        "extrap_level": ext,
    }


def readouts_of(tok: Any, spec: models.ModelSpec, items: dict[str, Item], rows: Sequence[Row], which: str) -> list:
    """The Readout of each row (readouts.for_item), equal ones shared, so rows group by object."""
    cache: dict[tuple, Readout] = {}
    out = []
    for r in rows:
        ro = readouts.for_item(tok, spec, items[r.item], which)
        key = (ro.name, ro.max_n, tuple((k, tuple(v)) for k, v in ro.candidates.items()))
        out.append(cache.setdefault(key, ro))
    return out


# =====================================================================================================================
# Model passes: reads, readouts, KL, all through hooks.forward
# =====================================================================================================================


def _groups(objs: Sequence[Any]) -> list[list[int]]:
    """Indices grouped by object identity (None skipped), in first-seen order."""
    out: dict[int, list[int]] = {}
    for i, o in enumerate(objs):
        if o is not None:
            out.setdefault(id(o), []).append(i)
    return list(out.values())


def _edits(layer: int, fns: Sequence[EditFn | None], rows: Sequence[Row]) -> list[hooks.Edit]:
    """One Edit per distinct fn over the rows that use it, each from its row's read position on."""
    start = torch.tensor([r.read_at for r in rows])
    out = []
    for js in _groups(fns):
        fn = fns[js[0]]
        assert fn is not None
        out.append(hooks.Edit(layer, fn, rows=torch.tensor(js), start=start))
    return out


def _pad_id(tok: Any) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def _two_digit(ro: Readout) -> bool:
    return ro.max_n is not None and ro.max_n > 9


def _values(logits: torch.Tensor, ros: Sequence[Readout]) -> np.ndarray:
    """Readout value of each row from its next-token logits (two-digit answers are left nan for a second pass)."""
    p = logits.softmax(-1)
    out = np.full(len(ros), math.nan)
    for idx in _groups(ros):
        ro = ros[idx[0]]
        if _two_digit(ro):
            continue
        probs = np.stack([p[idx][:, sorted(set(ids))].sum(-1).double().numpy() for ids in ro.candidates.values()], -1)
        out[idx] = ro.value(probs)
    return out


def measure(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    *,
    ros: Sequence[Readout] | None = None,
    layer: int = 0,
    fn_of: Callable[[int], EditFn | None] | None = None,
    clean: torch.Tensor | None = None,
    read_layers: Sequence[int] = (),
    keep: bool = False,
    bs: int = 8,
) -> dict[str, Any]:
    """One pass over rows with edit fn_of(i) at `layer` (None: unsteered): readout values, KL(steered || clean) at the
    last position (with clean log-probs [n, V]), fp32 reads at each row's read position, and the log-probs (keep).
    Rows are batched in length order (less padding); every output is in the rows' own order."""
    n = len(rows)
    value = np.full(n, math.nan) if ros is not None else None
    kl = np.zeros(n) if clean is not None else None
    acts: dict[int, np.ndarray] = {}
    lp_all: torch.Tensor | None = None
    order = np.argsort([len(r.ids) for r in rows], kind="stable")
    for c in range(0, n, bs):
        at = order[c : c + bs]
        chunk = [rows[i] for i in at]
        ids, mask = hooks.pad_left([r.ids for r in chunk], _pad_id(tok))
        edits = _edits(layer, [fn_of(int(i)) for i in at], chunk) if fn_of else []
        read_pos = torch.tensor([[r.read_at] for r in chunk]) if read_layers else None
        out = hooks.forward(model, ids, mask, read_layers=read_layers, read_pos=read_pos, edits=edits)
        lp = out.logits.log_softmax(-1)
        if value is not None and ros is not None:
            value[at] = _values(out.logits, [ros[i] for i in at])
        if kl is not None and clean is not None:
            kl[at] = (lp.exp() * (lp - clean[torch.as_tensor(at)])).sum(-1).clamp_min(0).double().numpy()
        for layer_, a in out.acts.items():
            acts.setdefault(layer_, np.zeros((n, a.shape[-1]), np.float32))[at] = a[:, 0].numpy()
        if keep:
            lp_all = torch.empty((n, lp.shape[-1])) if lp_all is None else lp_all
            lp_all[torch.as_tensor(at)] = lp
    if value is not None and ros is not None:
        for idx in _groups([ro if _two_digit(ro) else None for ro in ros]):
            sub = [rows[i] for i in idx]

            def chunk_edits(local: torch.Tensor, idx: list[int] = idx, sub: list[Row] = sub) -> list[hooks.Edit]:
                fns = [fn_of(idx[j]) if fn_of else None for j in local.tolist()]
                return _edits(layer, fns, [sub[j] for j in local.tolist()])

            probs = readouts.next_probs(model, tok, [r.ids for r in sub], ros[idx[0]], edits=chunk_edits, bs=bs)
            value[idx] = ros[idx[0]].value(probs)
    return {"value": value, "kl": kl, "acts": acts, "lp": lp_all}


def self_test(model: Any, tok: Any, rows: Sequence[Row], layer: int) -> dict[str, Any]:
    """hooks.self_test on the first rows (identity edit bit-identical, injection read back); raises if it fails."""
    ids, mask = hooks.pad_left([r.ids for r in rows[:4]], _pad_id(tok))
    out = hooks.self_test(model, ids, mask, layer)
    if not out["passed"]:
        raise RuntimeError(f"hook self-test failed: {out}")
    return out


def harvest(
    model: Any, tok: Any, rows: Sequence[Row], layers: Sequence[int], ros: dict[str, list[Readout]], bs: int = 8
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    """fp32 block outputs at each row's read position ({layer: [n, d]}) and its unsteered readout values per name."""
    names = list(ros)
    first = measure(model, tok, rows, ros=ros[names[0]] if names else None, read_layers=layers, bs=bs)
    values = {names[0]: first["value"]} if names else {}
    for name in names[1:]:
        values[name] = measure(model, tok, rows, ros=ros[name], bs=bs)["value"]
    return first["acts"], values


# =====================================================================================================================
# Geometry by layer and the layer rule
# =====================================================================================================================


def dev_r2(acts: np.ndarray, levels: np.ndarray, items: np.ndarray, mask: np.ndarray, seed: int = 0) -> float:
    """Cross-validated R^2 of a linear (ridge) readout of the level VALUE from the rows in mask (folds by item)."""
    n_items = len(np.unique(items[mask]))
    if n_items < 2 or len(np.unique(levels[mask])) < 2:
        return math.nan
    return geometry.probe_scores(acts[mask], levels[mask], items[mask], n_folds=min(5, n_items), seed=seed, value=True)[
        1
    ]


def candidates(r2: dict[int, float], n: int) -> list[int]:
    """The n layers with the highest dev CV R^2, in layer order."""
    ranked = sorted((v, layer) for layer, v in r2.items() if np.isfinite(v))[::-1][:n]
    return sorted(layer for _, layer in ranked)


def layer_rule(r2: dict[int, float], efficacy: dict[int, float], frac: float = 0.9) -> dict[str, Any]:
    """Pre-registered rule: the earliest layer whose R^2 x line efficacy (both floored at 0) is within `frac` of the
    maximum. With no positive score, the layer of maximal R^2 (flagged)."""

    def pos(x: float | None) -> float:
        return float(x) if x is not None and x > 0 else 0.0  # nan and negatives count as 0

    score = {int(layer): pos(r2.get(layer)) * pos(efficacy.get(layer)) for layer in efficacy}
    best = max(score.values(), default=0.0)
    if best > 0:
        chosen, note = min(layer for layer, s in score.items() if s >= frac * best), "rule"
    else:
        chosen, note = max(efficacy, key=lambda layer: r2.get(layer, -math.inf)), "no positive efficacy: max R^2"
    return {"layer": int(chosen), "score": score, "r2": r2, "efficacy": efficacy, "frac": frac, "how": note}


def organisation(
    acts: np.ndarray,
    cov: dict[str, np.ndarray],
    items: np.ndarray,
    tests: dict,
    seed: int,
    n_null: int,
    min_items: int = 4,
) -> dict[str, Any]:
    """Organisation tests named in params: {"additive": [N_key, k_key]} -> additive_vs_remaining, {"coordinate":
    [e_key, K_key]} -> coordinate_r2, on the (a, b) cells with >= min_items items (split halves need two per cell)."""
    out: dict[str, Any] = {}
    fns: dict[str, Callable[..., dict[str, Any]]] = {
        "additive": geometry.additive_vs_remaining,
        "coordinate": geometry.coordinate_r2,
    }
    for name, fn in fns.items():
        if name not in tests:
            continue
        a, b = (cov[k] for k in tests[name])
        cell = np.array([f"{x}|{y}" for x, y in zip(a, b, strict=True)])
        counts = {c: len(set(items[cell == c])) for c in set(cell.tolist())}
        keep = np.array([counts[c] >= min_items for c in cell])
        if len({c for c in counts if counts[c] >= min_items}) < 3:
            out[name] = {"skipped": f"fewer than 3 cells with >= {min_items} items", "cells": len(counts)}
            continue
        args = (acts[keep], a[keep], b[keep], items[keep])
        res = fn(*args, n_null=n_null, seed=seed) if fn is geometry.additive_vs_remaining else fn(*args, seed=seed)
        out[name] = {
            **{k: v for k, v in res.items() if k != "null_gain"},
            "rows": int(keep.sum()),
            "cells_dropped": int(sum(v < min_items for v in counts.values())),
        }
    return json.loads(io.dumps(out))


def geometry_panel(results: dict[int, dict], layer: int | None, train_levels: Sequence[float]) -> dict[str, Any]:
    """pages.explorer geometry panel from geometry.analyse results per layer (INTERFACE_NOTES [geom])."""
    train = {float(x) for x in train_levels}
    return {
        "layer": layer,
        "layers": {
            str(k): {
                "levels": r["levels"],
                "train": [float(x) in train for x in r["levels"]],
                "centroids": r["centroids_pc"],
                "kappa": r["kappa_whitened"],
                "null": r["null"]["line_kappa"],
                "p": r["p"]["curve"],
            }
            for k, r in results.items()
        },
    }


def planted_line(acts: np.ndarray, levels: np.ndarray, *, spacing: str, seed: int) -> np.ndarray:
    """The same real activations with their level structure scrambled (rows permuted) plus a planted line code along a
    random direction, evenly ("even") or log ("log") spaced in level order, with the real centroids' between-level
    variance. A curvature test must call it a line."""
    if spacing not in ("even", "log"):
        raise ValueError(f"spacing must be 'even' or 'log', got {spacing!r}")
    rng = np.random.default_rng(seed)
    X = np.asarray(acts, float)[rng.permutation(len(acts))]
    lv, idx = np.unique(levels, return_inverse=True)
    pos = np.arange(len(lv), dtype=float) if spacing == "even" else np.log1p(np.arange(len(lv), dtype=float))
    g = (pos - pos.mean()) / pos.std()
    _, M, _ = geometry.level_centroids(acts, levels)
    amp = math.sqrt(float(((M - M.mean(0)) ** 2).sum(1).mean()))
    v = rng.standard_normal(X.shape[1])
    return X + amp * g[idx.ravel()][:, None] * (v / np.linalg.norm(v))[None, :]


# =====================================================================================================================
# Arms at target levels, patching, discreteness
# =====================================================================================================================


def fit_arms(
    acts: np.ndarray, levels: np.ndarray, off: np.ndarray | None, *, k_pca: int = 3, seed: int = 0
) -> steer.Fit:
    """steer.fit on TRAINING rows; `off` rows (the ACE "off" class, e.g. neutral prompts) set the reference, whose
    projection on the line direction is the affine arm's origin (steer.affine_coord)."""
    if off is None or len(off) == 0:
        return steer.fit(acts, levels, k_pca=k_pca, seed=seed)
    X = np.vstack([acts, off])
    q = np.concatenate([levels, np.full(len(off), math.nan)])
    ref = np.concatenate([np.zeros(len(acts), bool), np.ones(len(off), bool)])
    return steer.fit(X, q, k_pca=k_pca, ref_mask=ref, seed=seed)


def step(fit: steer.Fit, level: float) -> float:
    """Calibrated step s(level) along the line direction (steer.target's line arm, projected back)."""
    return float((steer.target(fit, "line", level) - fit.mean) @ fit.direction)


def target_values(table: dict, levels: np.ndarray, by: np.ndarray | None = None) -> np.ndarray:
    """Target behaviour (mean real readout) at each level: target_error of a zero readout (module docstring)."""
    return readouts.target_error(np.zeros(len(levels)), levels, table, by)


def behaviour(values: np.ndarray, levels: np.ndarray, by: np.ndarray | None, target: str = "behaviour") -> dict:
    """The table steered rows are scored against: readouts.behaviour_table of the real rows, or ("level") the level
    itself, for readouts whose value is the level (months: the circular mean month index; a plain mean of real
    readouts would wrap December into June)."""
    if target == "level":
        lv = sorted({float(x) for x in levels})
        return {"levels": lv, "mean": lv, "sd": [0.0] * len(lv), "n": [int(np.sum(levels == x)) for x in lv]}
    if target != "behaviour":
        raise ValueError(f"target must be 'behaviour' or 'level', got {target!r}")
    return readouts.behaviour_table(values, levels, by)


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


def steer_eval(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    neutral: Sequence[Row],
    targets: Sequence[float],
    arms: Sequence[str],
    lams: Sequence[float],
    mults: Sequence[float] = (),
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    prompt_rows: dict[float, list[Row]] | None = None,
    neutral_prompt_rows: dict[float, list[Row]] | None = None,
    seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:
    """Every arm x lambda x target level on the same rows through the same hook, layer and positions. Returns arrays
    over conditions C (arm, lam, target) and rows n: value [C, n], error [C, n], kl_task [C, n], kl_neutral [C, m]
    (m neutral rows), plus the rows' own level, template and id. "unsteered" is lam 0 at each target; the
    LAMBDA_ARMS are steer.arm_fn (line, curve, random: replacement toward a target point; affine: ACE projection of
    the u-coordinate); additive uses mults: alpha = mult x (s(target) - s(row level)) along the line direction
    (neutral rows: the rms of that)."""
    n = len(rows)
    clean = measure(model, tok, rows, ros=ros, keep=True, bs=bs)
    clean_n = measure(model, tok, neutral, keep=True, bs=bs)["lp"]
    src = np.array([r.level for r in rows])
    out: dict[str, list] = {
        "arm": [],
        "lam": [],
        "target": [],
        "value": [],
        "error": [],
        "kl_task": [],
        "kl_neutral": [],
    }

    def add(arm: str, lam: float, h: float, value: np.ndarray, kl_task: np.ndarray, kl_neutral: np.ndarray) -> None:
        err = readouts.target_error(value, np.full(n, h), table, by, period=period)
        for k, v in (
            ("arm", arm),
            ("lam", lam),
            ("target", h),
            ("value", value),
            ("error", err),
            ("kl_task", kl_task),
            ("kl_neutral", kl_neutral),
        ):
            out[k].append(v)

    def run(
        fn_of: Callable[[int], EditFn | None], neutral_fn: EditFn | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = measure(model, tok, rows, ros=ros, layer=layer, fn_of=fn_of, clean=clean["lp"], bs=bs)
        kn = measure(model, tok, neutral, layer=layer, fn_of=lambda i: neutral_fn, clean=clean_n, bs=bs)["kl"]
        return r["value"], r["kl"], kn

    zeros_n, zeros_m = np.zeros(n), np.zeros(len(neutral))
    for h in targets:
        add("unsteered", 0.0, h, clean["value"], zeros_n, zeros_m)
        for arm in arms:
            if arm in LAMBDA_ARMS:
                for lam in lams:
                    fn = steer.arm_fn(fit, arm, h, lam, rng=seed)
                    add(arm, lam, h, *run(lambda i, fn=fn: fn, fn))
            elif arm == "additive":
                shift = {q: step(fit, h) - step(fit, q) for q in set(src.tolist())}
                rms = math.sqrt(float(np.mean([shift[q] ** 2 for q in src.tolist()])))
                for m in mults:
                    fns = {q: steer.add_fn(fit.direction, m * s) for q, s in shift.items()}
                    add(arm, m, h, *run(lambda i, fns=fns: fns[src[i]], steer.add_fn(fit.direction, m * rms)))
            elif arm == "prompting" and prompt_rows is not None and h in prompt_rows:
                p = measure(model, tok, prompt_rows[h], ros=ros, clean=clean["lp"], bs=bs)
                kn = zeros_m
                if neutral_prompt_rows is not None and h in neutral_prompt_rows:
                    kn = measure(model, tok, neutral_prompt_rows[h], clean=clean_n, bs=bs)["kl"]
                add(arm, math.nan, h, p["value"], p["kl"], kn)
    res: dict[str, Any] = {k: np.array(v) for k, v in out.items()}
    res.update(
        level=src,
        template=np.array([r.template for r in rows]),
        row=np.array([r.id for r in rows]),
        value0=clean["value"],
        layer=layer,
    )
    if by is not None:
        res["by"] = np.asarray(by)
    return res


def patching(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    targets: Sequence[float],
    target_acts: dict[float, np.ndarray],
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    n_random: int = 3,
    seed: int = 0,
    n_boot: int = 10_000,
    bs: int = 8,
    clusters: np.ndarray | None = None,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """Off-line component patches against random subspaces of the same dimension, inside and outside the top activation
    PCs (steer.offline_fns, steer.random_subspace_fns). Sufficiency: rows at their own level get a target level's
    component (target_acts: real activations at that level); effect = unsteered error - patched error (positive =
    moved toward the target). Full patch: the whole state replaced by target_acts. Necessity: the off-line component
    mean-ablated; effect = error against the row's own level, after - before. CIs: bootstrap over `clusters` (default
    the rows' templates) within `strata`, small-G t check (mean_ci)."""
    src = np.array([r.level for r in rows])
    tmpl = np.array([r.template for r in rows]) if clusters is None else np.asarray(clusters)
    v0 = measure(model, tok, rows, ros=ros, bs=bs)["value"]

    def err(v: np.ndarray, lv: np.ndarray) -> np.ndarray:
        return readouts.target_error(v, lv, table, by, period=period)

    def run(fn: EditFn) -> np.ndarray:
        return measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i: fn, bs=bs)["value"]

    def randoms(t: np.ndarray, part: int, where: str) -> list[EditFn]:
        fns = []
        for s in range(n_random):
            try:
                fns.append(steer.random_subspace_fns(fit, t, seed + 1 + s, where=where)[part])
            except ValueError:  # no room for a random subspace there (tiny d)
                return []
        return fns

    def mean_of(fns: list[EditFn], lv: np.ndarray) -> np.ndarray:
        return np.mean([err(run(f), lv) for f in fns], 0) if fns else np.full(len(rows), math.nan)

    suff: dict[str, list[np.ndarray]] = {"full": [], "offline": [], "random_inside": [], "random_outside": []}
    for h in targets:
        lv = np.full(len(rows), h)
        e0 = err(v0, lv)
        t = target_acts[h]
        suff["full"].append(e0 - err(run(steer.replace_fn(t, 1.0)), lv))
        suff["offline"].append(e0 - err(run(steer.offline_fns(fit, t)[0]), lv))
        for where in ("inside", "outside"):
            suff[f"random_{where}"].append(e0 - mean_of(randoms(t, 0, where), lv))
    e_own = err(v0, src)
    nec = {"offline": err(run(steer.offline_fns(fit, fit.mean)[1]), src) - e_own}
    for where in ("inside", "outside"):
        nec[f"random_{where}"] = mean_of(randoms(fit.mean, 1, where), src) - e_own
    T = len(targets)
    st = None if strata is None else np.asarray(strata)
    out: dict[str, Any] = {"dim": int(len(fit.pca) - 1), "n_random": n_random, "sufficiency": {}, "necessity": {}}
    for kind, d, cl, sa in (
        ("sufficiency", {k: np.concatenate(v) for k, v in suff.items()}, np.tile(tmpl, T), None if st is None else np.tile(st, T)),
        ("necessity", nec, tmpl, st),
    ):  # fmt: skip
        for name, v in d.items():
            out[kind][name] = mean_ci(v, cl, strata=sa, n_boot=n_boot, seed=seed)
        for where in ("inside", "outside"):
            diff = d["offline"] - d[f"random_{where}"]
            if np.isfinite(diff).sum() >= 2:
                out[kind][f"offline_minus_random_{where}"] = mean_ci(diff, cl, strata=sa, n_boot=n_boot, seed=seed)
    diffs = [out["sufficiency"].get(f"offline_minus_random_{w}") for w in ("inside", "outside")]
    out["beyond_random"] = all(d is not None and d["lo"] > 0 for d in diffs)
    return out


def discreteness(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    acts: np.ndarray,
    per_step: int = 4,
    bs: int = 8,
) -> dict[str, Any]:
    """Spokes-style local sensitivity along the curve arm's path (the state at the read position replaced by the
    path point at t): total-variation distance of the next-token distribution between neighbouring t, per unit t,
    averaged over rows (run the model in fp32: bf16 rounding dominates finite differences), and the occupancy of
    real rows (`acts`) along the path (nearest path point in the fit's PCA coordinates)."""
    lv = fit.levels
    dt = float(np.min(np.diff(lv))) / per_step
    grid = np.arange(lv[0], lv[-1] + dt / 2, dt)
    pts = np.stack([steer.target(fit, "curve", t) for t in grid])
    prev, sens, readout = None, [], []
    for p in pts:
        fn = steer.replace_fn(p, 1.0)
        r = measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i, fn=fn: fn, keep=True, bs=bs)
        probs = r["lp"].exp()
        if prev is not None:
            sens.append(float(0.5 * (probs - prev).abs().sum(-1).mean()) / dt)
        prev = probs
        readout.append(float(np.nanmean(r["value"])))
    path = (pts - fit.mean) @ fit.pca.T
    coords = (np.asarray(acts, float) - fit.mean) @ fit.pca.T
    nearest = np.argmin(((coords[:, None, :] - path[None, :, :]) ** 2).sum(-1), 1)
    occupancy = np.bincount(nearest, minlength=len(grid))
    return {
        "t": ((grid[1:] + grid[:-1]) / 2).tolist(),
        "sensitivity": sens,
        "grid": grid.tolist(),
        "readout": readout,
        "bins": grid.tolist(),
        "occupancy": occupancy.tolist(),
        "n_rows": len(rows),
        "n_occupancy": len(coords),
        "dtype": str(next(model.parameters()).dtype),
    }


# =====================================================================================================================
# Analysis at KL budgets (CPU)
# =====================================================================================================================


def _kl_axis(res: dict[str, Any], c: int | np.integer, axis: str) -> float:
    return float(np.mean(res["kl_neutral"][c] if axis == "neutral" else res["kl_task"][c]))


def _bracket(kl: Sequence[float], budget: float) -> tuple[str, int, int, float]:
    """(status, lo, hi, w) for reading a lambda grid (its KL made monotone) at `budget`: "unreached" below the first
    lambda's KL (lo = hi = -1: the grid says nothing there, so nothing is read toward the unsteered point), "capped"
    past the last lambda's KL (the last point), else "interpolated" with weight w on point hi."""
    k = np.maximum.accumulate(np.asarray(kl, float))
    if budget < k[0]:
        return "unreached", -1, -1, math.nan
    j = int(np.searchsorted(k, budget))
    if j >= len(k):
        return "capped", len(k) - 1, len(k) - 1, 1.0
    if j == 0 or k[j] == budget:
        return "interpolated", j, j, 1.0
    return "interpolated", j - 1, j, float((budget - k[j - 1]) / (k[j] - k[j - 1]))


def _grid(res: dict[str, Any], arm: str, h: float) -> list[int]:
    """Conditions of a lambda arm at target h with lam > 0, by lam (lam 0 is the unsteered point, never read)."""
    at = (res["arm"] == arm) & (res["target"] == h) & (np.nan_to_num(res["lam"].astype(float)) > 0)
    return sorted(np.flatnonzero(at).tolist(), key=lambda c: float(res["lam"][c]))


def _units_of(res: dict[str, Any], T: int) -> dict[str, Any]:
    """Template, bootstrap cluster and stratum of each (target, row) pair: the rows' own, tiled over T targets."""
    cl = res.get("cluster", res["template"])
    return {
        "template": np.tile(res["template"], T),
        "cluster": np.tile(cl, T),
        "stratum": np.tile(res["stratum"], T) if "stratum" in res else None,
    }


def at_budget(res: dict[str, Any], arm: str, budget: float, axis: str = "neutral") -> dict[str, Any]:
    """Per (target, row) error and value of `arm` at KL = budget: each row's error interpolated linearly between the
    two lambdas (> 0) whose mean KL brackets the budget. Below the smallest lambda's KL a target is "unreached": nan,
    never interpolated toward the unsteered point (`unreached` lists those targets; comparisons give no verdict).
    Past the largest lambda's KL: the largest lambda ("capped"). Prompting has one point per target, used whatever
    its KL ("within" or "over" the budget); unsteered is lambda 0. `reached`: every target interpolated or within."""
    targets = sorted(set(res["target"].tolist()))
    n = len(res["template"])
    errs, vals, lam_at, status = [], [], {}, {}
    for h in targets:
        if arm in ("prompting", "unsteered"):
            cs = np.flatnonzero((res["target"] == h) & (res["arm"] == arm))
            if len(cs) == 0:
                return {}
            errs.append(res["error"][cs[0]])
            vals.append(res["value"][cs[0]])
            lam_at[h] = None if arm == "prompting" else 0.0
            status[h] = "within" if _kl_axis(res, cs[0], axis) <= budget else "over"
            continue
        cs = _grid(res, arm, h)
        if not cs:
            return {}
        st, lo, hi, w = _bracket([_kl_axis(res, c, axis) for c in cs], budget)
        status[h] = st
        if st == "unreached":
            errs.append(np.full(n, math.nan))
            vals.append(np.full(n, math.nan))
            lam_at[h] = None
            continue
        a, b = cs[lo], cs[hi]
        errs.append((1 - w) * res["error"][a] + w * res["error"][b])
        vals.append((1 - w) * res["value"][a] + w * res["value"][b])
        lam_at[h] = float((1 - w) * res["lam"][a] + w * res["lam"][b])
    return {
        "error": np.concatenate(errs),
        "value": np.concatenate(vals),
        "lam": lam_at,
        "status": status,
        "reached": all(s in ("interpolated", "within") for s in status.values()),
        "unreached": [h for h, s in status.items() if s == "unreached"],
        "target": np.repeat(targets, n),
        **_units_of(res, len(targets)),
    }


def compare(
    a: np.ndarray,
    b: np.ndarray,
    clusters: np.ndarray,
    sesoi: float,
    *,
    strata: np.ndarray | None = None,
    steerable: bool | None = None,
    n_boot: int,
    seed: int,
) -> dict:
    """stats.decide on diff = a - b per (target, row) pair: cluster bootstrap (clusters within strata), the small-G t
    check, bootstrap p-values for equivalence (TOST) and for "b better" (P(diff <= sesoi)), and the steerability gate
    (`steerable`: see steerability)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ok = np.isfinite(d)
    d, c = d[ok], np.asarray(clusters)[ok]
    st = None if strata is None else np.asarray(strata)[ok]
    if len(d) < 2:
        return {"verdict": "n/a", "n": len(d)}
    draws = stats.cluster_bootstrap(d, c, np.mean, n_boot, seed, strata=st)
    out = stats.decide(draws, sesoi, estimate=float(d.mean()), values=d, clusters=c, steerable=steerable)
    out.update(n=len(d), n_clusters=len(np.unique(c)))
    return out


def steerability(m: dict[str, dict], arms: Sequence[str], sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Gate for "line enough": per (target, row) pair, unsteered error minus the error of the better of `arms` (lower
    mean) at this budget; steerable iff its lower 95% bound (bootstrap, or the wider small-G t interval) exceeds the
    SESOI. Otherwise both arms sit near the unsteered point and their equivalence says nothing about lines and curves.
    No unsteered rows: not steerable."""
    if "unsteered" not in m or any(a not in m for a in arms):
        return {"steerable": False, "note": "no unsteered rows at this budget"}

    def mean_error(a: str) -> float:
        e = m[a]["error"]
        return float(np.nanmean(e)) if np.isfinite(e).any() else math.inf

    best = min(arms, key=mean_error)
    d = m["unsteered"]["error"] - m[best]["error"]
    ci = mean_ci(d, m[best]["cluster"], strata=m[best]["stratum"], level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "best": best, "sesoi": sesoi, "steerable": ci["lo"] is not None and ci["lo"] > sesoi}


def contrast_efficacy(
    res: dict[str, Any], arm: str, budget: float, table: dict, *, axis: str = "neutral", period: float | None = None
) -> dict[str, Any]:
    """Level-specific efficacy of `arm` at ONE lambda for every target (where its KL, averaged over targets, reaches
    `budget`): 1 - sum (e - e_row)^2 / sum (b - b_row)^2 over rows and targets, with b the target behaviour, e the
    signed error (readout - b, wrapped with a period) and _row the mean over targets within a row. Centring within a
    row removes whatever moves a row's readout alike for every target, above all the replacement form's shared pull
    toward the task mean, so this measures only whether different targets give readouts that differ as their target
    behaviours do: 1 = tracks them, 0 = no level-specific effect (or a 2x overshoot), < 0 = worse than none. nan when
    the budget is below the smallest lambda's KL ("unreached")."""
    targets = sorted(set(res["target"].tolist()))
    grids = [_grid(res, arm, h) for h in targets]
    lams = [float(res["lam"][c]) for c in grids[0]] if grids else []
    if len(targets) < 2 or not lams or any([float(res["lam"][c]) for c in g] != lams for g in grids):
        return {"efficacy": math.nan, "lam": None, "status": "n/a"}
    kl = [float(np.mean([_kl_axis(res, g[i], axis) for g in grids])) for i in range(len(lams))]
    st, lo, hi, w = _bracket(kl, budget)
    if st == "unreached":
        return {"efficacy": math.nan, "lam": None, "status": st, "kl": kl}
    A = np.stack([(1 - w) * res["value"][g[lo]] + w * res["value"][g[hi]] for g in grids])  # [targets, rows]
    B = np.stack([target_values(table, np.full(A.shape[1], h), res.get("by")) for h in targets])
    e = A - B
    if period is not None:
        e = (e + period / 2) % period - period / 2
    ok = np.isfinite(e).all(0) & np.isfinite(B).all(0)  # rows with every target read
    num = float(((e[:, ok] - e[:, ok].mean(0)) ** 2).sum())
    den = float(((B[:, ok] - B[:, ok].mean(0)) ** 2).sum())
    return {
        "efficacy": 1 - num / den if den > 0 else math.nan,
        "lam": float((1 - w) * lams[lo] + w * lams[hi]),
        "status": st,
        "kl": kl,
        "n_rows": int(ok.sum()),
    }


def worse_share(res: dict[str, Any], m: dict[str, Any], table: dict, period: float | None) -> dict[str, Any]:
    """Share of (target, row) pairs moved the WRONG way: the readout moved opposite to the direction from the unsteered
    value to the target behaviour (circular for months)."""
    T = len(set(res["target"].tolist()))
    v0 = np.tile(res["value0"], T)
    want = target_values(table, m["target"], np.tile(res["by"], T) if "by" in res else None) - v0
    moved = m["value"] - v0
    if period is not None:
        want = (want + period / 2) % period - period / 2
        moved = (moved + period / 2) % period - period / 2
    ok = np.isfinite(want) & np.isfinite(moved) & (np.abs(want) > 1e-9) & (np.abs(moved) > 1e-9)
    return rate_ci(int(np.sum((want * moved < 0) & ok)), int(ok.sum()))


def analyse_arms(
    res: dict[str, Any],
    *,
    budgets: dict[str, float],
    sesoi: float,
    table: dict,
    period: float | None = None,
    axis: str = "neutral",
    family: Sequence[tuple[str, str]] = (),
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Errors at each KL budget per arm, the paired decisions (line vs curve, affine vs curve, both behind the
    steerability gate; random, unsteered and prompting vs line as controls), the share moved the wrong way, and Holm
    across the confirmatory family [(comparison, budget name)]. A comparison with an arm below its lambda grid at the
    budget is "unreached" (no verdict, not in Holm)."""
    arms = [a for a in ARMS if a in set(res["arm"].tolist())]
    comparisons = {
        "line_vs_curve": ("line", "curve"),
        "affine_vs_curve": ("affine", "curve"),
        "random_vs_line": ("random", "line"),
        "unsteered_vs_line": ("unsteered", "line"),
        "prompting_vs_line": ("prompting", "line"),
        "additive_vs_line": ("additive", "line"),
    }
    out: dict[str, Any] = {"budgets": budgets, "sesoi": sesoi, "axis": axis, "by_budget": {}}
    for bname, b in budgets.items():
        m = {a: at_budget(res, a, b, axis) for a in arms}
        m = {a: v for a, v in m.items() if v}
        entry: dict[str, Any] = {"budget": b, "arms": {}, "comparisons": {}}
        for a, v in m.items():
            entry["arms"][a] = {
                "error": mean_ci(v["error"], v["cluster"], strata=v["stratum"], n_boot=n_boot, seed=seed),
                "reached": v["reached"],
                "status": v["status"],
                "lam": v["lam"],
                "moved_wrong_way": worse_share(res, v, table, period),
            }
        for name, (x, y) in comparisons.items():
            if x not in m or y not in m:
                continue
            below = sorted(set(m[x]["unreached"]) | set(m[y]["unreached"]))
            if below:
                entry["comparisons"][name] = {
                    "verdict": "unreached",
                    "unreached_targets": below,
                    "note": f"budget {b:.4g} nats is below the smallest lambda's KL at these targets: no verdict",
                }
                continue
            gate = steerability(m, (x, y), sesoi, n_boot=n_boot, seed=seed) if name in GATED else None
            entry["comparisons"][name] = compare(
                m[x]["error"],
                m[y]["error"],
                m[x]["cluster"],
                sesoi,
                strata=m[x]["stratum"],
                steerable=None if gate is None else gate["steerable"],
                n_boot=n_boot,
                seed=seed,
            )
            if gate is not None:
                entry["comparisons"][name]["steerability"] = gate
        out["by_budget"][bname] = entry
    fam = [(c, b) for c, b in family if "p_equiv" in out["by_budget"].get(b, {}).get("comparisons", {}).get(c, {})]
    if fam:
        cmp = [out["by_budget"][b]["comparisons"][c] for c, b in fam]
        eq, sup = stats.holm([x["p_equiv"] for x in cmp]), stats.holm([x["p_superior"] for x in cmp])
        out["holm"] = [
            {
                "comparison": c,
                "budget": b,
                "p_equiv_holm": float(e),
                "p_superior_holm": float(s),
                "line_enough": bool(e < 0.05) and x.get("steerable") is not False,
                "curve_better": bool(s < 0.025),
                "verdict": x["verdict"],
            }
            for (c, b), e, s, x in zip(fam, eq, sup, cmp, strict=True)
        ]
    return out


def frontier(res: dict[str, Any], axis: str = "neutral", n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Per arm and lambda: mean KL over targets and mean error over (target, row) pairs with a cluster CI."""
    out: dict[str, Any] = {}
    n = len(res["template"])
    u = _units_of(res, len(set(res["target"].tolist())))
    for arm in [a for a in ARMS if a in set(res["arm"].tolist())]:
        lams = sorted({float(x) for x in res["lam"][res["arm"] == arm]}, key=lambda x: (math.isnan(x), x))
        pts: dict[str, list] = {"lam": [], "kl": [], "error": [], "lo": [], "hi": []}
        for lam in lams:
            sel = (res["arm"] == arm) & ((res["lam"] == lam) | (np.isnan(res["lam"]) & math.isnan(lam)))
            cs = np.flatnonzero(sel)
            k = len(cs) * n
            e = mean_ci(
                np.concatenate([res["error"][c] for c in cs]),
                u["cluster"][:k],
                strata=None if u["stratum"] is None else u["stratum"][:k],
                n_boot=n_boot,
                seed=seed,
            )
            for key, v in (
                ("lam", lam),
                ("kl", float(np.mean([_kl_axis(res, c, axis) for c in cs]))),
                ("error", e["mean"]),
                ("lo", e["lo"]),
                ("hi", e["hi"]),
            ):
                pts[key].append(v)
        out[arm] = pts
    return out


# =====================================================================================================================
# Run files
# =====================================================================================================================


def save_rows(path: str | Path, rows: Sequence[Row]) -> Path:
    return io.write_jsonl(path, [asdict(r) for r in rows])


def load_rows(path: str | Path) -> list[Row]:
    return [Row(**r) for r in io.read_jsonl(path)]


def save_eval(path: str | Path, res: dict[str, Any]) -> Path:
    """steer_eval results as npz (strings as unicode arrays, no pickles)."""
    return io.save_npz(path, **{k: np.asarray(v) for k, v in res.items()})


def load_eval(path: str | Path) -> dict[str, Any]:
    res: dict[str, Any] = io.load_npz(path)
    res["layer"] = int(res["layer"])
    return res


# =====================================================================================================================
# Stages shared by exp01 and exp10-13
# =====================================================================================================================


def params_of(spec: Any, defaults: dict[str, Any], smoke: dict[str, Any]) -> dict[str, Any]:
    """defaults <- spec.params, then (smoke runs: spec.smoke or params.smoke) <- `smoke` <- params.smoke_params; dict
    values are merged one level deep, so a smoke override can shrink task_params without restating them."""

    def merge(a: dict, b: dict) -> dict:
        return {
            **a,
            **{k: {**a[k], **v} if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()},
        }

    p = merge(defaults, dict(spec.params))
    if spec.smoke or p.get("smoke"):
        p = {**merge(merge(p, smoke), p.get("smoke_params") or {}), "smoke": True}
    return p


def layer_list(layers: Any, n: int) -> list[int]:
    """'all', an explicit list, or {"n": k}: the layers at depth fractions 1/(k+1), ..., k/(k+1)."""
    if layers == "all":
        return list(range(n))
    if isinstance(layers, dict):
        k = int(layers["n"])
        return sorted({n * (i + 1) // (k + 1) for i in range(k)})
    out = [int(x) for x in layers]
    if any(not 0 <= x < n for x in out):
        raise ValueError(f"layers {out} outside 0..{n - 1}")
    return out


def task_items(task: str, task_params: dict[str, Any], where: dict[str, Any] | None, seed: int) -> list[Item]:
    """TASKS[task].build(task_params, seed), filtered by select(where); `paths` (a list) builds once per path."""
    mod = TASKS[task]
    tp = dict(task_params)
    paths = tp.pop("paths", None)
    items = [it for path in paths for it in mod.build({**tp, "path": path}, seed)] if paths else mod.build(tp, seed)
    return select(items, where)


def subsample(idx: np.ndarray, levels: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """At most about n of the indices, spread evenly over their levels (seeded), sorted."""
    idx = np.asarray(idx)
    if n is None or len(idx) <= n:
        return idx
    rng = np.random.default_rng(seed)
    lv = sorted(set(levels[idx].tolist()))
    per = max(1, math.ceil(n / len(lv)))
    return np.array(sorted(i for x in lv for i in rng.permutation(idx[levels[idx] == x])[:per]))


@dataclass
class Harvest:
    """Rows, their fp32 reads per layer, neutral reference reads, unsteered readout values and splits; `dropped` =
    item id -> marker reads dropped because their token runs past the read character (make_rows)."""

    rows: list[Row]
    neutral: list[Row]
    layers: list[int]
    acts: dict[int, np.ndarray]
    ref: dict[int, np.ndarray]
    values: dict[str, np.ndarray]
    split: dict[str, Any]
    dropped: dict[str, int] = field(default_factory=dict)

    def dropped_reads(self) -> dict[str, Any]:
        """{total, items, per_item} of the dropped misaligned reads, for summary.json."""
        return {"total": sum(self.dropped.values()), "items": len(self.dropped), "per_item": dict(self.dropped)}

    @property
    def levels(self) -> np.ndarray:
        return np.array([r.level for r in self.rows])

    @property
    def items(self) -> np.ndarray:
        return np.array([r.item for r in self.rows])

    @property
    def templates(self) -> np.ndarray:
        return np.array([r.template for r in self.rows])

    @property
    def ids(self) -> np.ndarray:
        return np.array([r.id for r in self.rows])

    def cov(self, key: str) -> np.ndarray:
        return np.array([r.cov.get(key, math.nan) for r in self.rows])

    def clusters(self, how: str) -> np.ndarray:
        """Resampling units for geometry: "item" (prompt), "template" (source chunk / template) or "row"."""
        return {"item": self.items, "template": self.templates, "row": self.ids}[how]

    def by(self, key: str | None) -> np.ndarray | None:
        return None if key is None else self.cov(key)

    def decision(self) -> list[int]:
        """Neutral rows read at their last token (KL rows and the ACE "off" class)."""
        return [i for i, r in enumerate(self.neutral) if r.read_at == -1]

    def off(self, layer: int) -> np.ndarray:
        return self.ref[layer][self.decision()]


@dataclass
class Ctx:
    """What every model stage needs: the model, its tokenizer and spec, the items by id, params and the seed."""

    model: Any
    tok: Any
    spec: models.ModelSpec
    items: dict[str, Item]
    p: dict[str, Any]
    seed: int


def build_harvest(ctx: Ctx, items: Sequence[Item]) -> Harvest:
    """Rows of the items (params read, level_key, level_bin, level_range, max_reads, per_level), splits, neutral rows,
    and one hooked pass reading params.layers (plus the readouts) on both."""
    p = ctx.p
    dropped: dict[str, int] = {}
    rows = make_rows(
        ctx.tok,
        ctx.spec,
        items,
        read=p["read"],
        level_key=p["level_key"],
        level_bin=p["level_bin"],
        level_range=p["level_range"],
        max_reads=p["max_reads"],
        seed=ctx.seed,
        dropped=dropped,
    )
    if dropped:
        get_logger("pipeline").info(
            f"dropped {sum(dropped.values())} reads in {len(dropped)} items: token runs past the read character"
        )
    rows = per_level(rows, p["per_level"], ctx.seed)
    split = splits(rows, **p["split"], seed=ctx.seed)
    nrows = neutral_rows(ctx.tok, ctx.spec, neutral_items(ctx.spec, p["n_neutral"]), p["neutral_positions"])
    layers = layer_list(p["layers"], models.n_layers(ctx.model))
    ros = {name: readouts_of(ctx.tok, ctx.spec, ctx.items, rows, name) for name in p["readouts"]}
    acts, values = harvest(ctx.model, ctx.tok, rows, layers, ros, p["bs"])
    ref, _ = harvest(ctx.model, ctx.tok, nrows, layers, {}, p["bs"])
    return Harvest(rows, nrows, layers, acts, ref, values, split, dropped)


def save_harvest(run_dir: Path, h: Harvest, items: Sequence[Item]) -> None:
    used = {r.item for r in h.rows}
    base.write_items(run_dir / "items.jsonl", [it for it in items if it.id in used])
    save_rows(run_dir / "rows.jsonl", h.rows)
    save_rows(run_dir / "neutral_rows.jsonl", h.neutral)
    for layer in h.layers:
        io.save_npz(run_dir / f"acts_L{layer:03d}.npz", acts=h.acts[layer], ref=h.ref[layer])
    masks = {k: v for k, v in h.split.items() if isinstance(v, np.ndarray)}
    io.save_npz(run_dir / "meta.npz", levels=h.levels, **masks, **{f"value_{k}": v for k, v in h.values.items()})
    io.write_json(
        run_dir / "harvest.json",
        {
            "layers": h.layers,
            "readouts": list(h.values),
            **{k: v for k, v in h.split.items() if not isinstance(v, np.ndarray)},
            "dropped_reads": h.dropped_reads(),
        },
    )


def load_harvest(run_dir: Path, layers: Sequence[int] | None = None) -> Harvest:
    info = io.read_json(run_dir / "harvest.json")
    meta = io.load_npz(run_dir / "meta.npz")
    use = list(info["layers"]) if layers is None else [int(x) for x in layers]
    files = {layer: io.load_npz(run_dir / f"acts_L{layer:03d}.npz") for layer in use}
    split = {k: meta[k].astype(bool) for k in ("train", "heldout", "extrap", "dev", "test")}
    split.update({k: v for k, v in info.items() if k in ("train_levels", "heldout_levels", "extrap_level")})
    return Harvest(
        rows=load_rows(run_dir / "rows.jsonl"),
        neutral=load_rows(run_dir / "neutral_rows.jsonl"),
        layers=use,
        acts={k: f["acts"] for k, f in files.items()},
        ref={k: f["ref"] for k, f in files.items()},
        values={k[6:]: v for k, v in meta.items() if k.startswith("value_")},
        split=split,
        dropped=info.get("dropped_reads", {}).get("per_item", {}),
    )


def sweep(
    h: Harvest, layers: Sequence[int], p: dict[str, Any], seed: int, *, n_null: int, n_boot: int
) -> tuple[dict[int, dict], dict[int, float]]:
    """geometry.analyse per layer (clusters: params cluster_by "item" | "template" | "row"; reference: neutral reads
    when params.whiten) and the dev-split CV R^2 on training levels per layer."""
    lv = h.levels
    cl = h.clusters(p["cluster_by"])
    nz = None if not p["nuisance"] else np.stack([h.cov(k) for k in p["nuisance"]], 1)
    mask = h.split["dev"] & h.split["train"]
    geo, r2 = {}, {}
    for layer in layers:
        ref = h.ref[layer] if p["whiten"] else None
        geo[layer] = geometry.analyse(
            h.acts[layer], lv, cl, nuisance=nz, reference=ref, seed=seed, n_null=n_null, n_boot=n_boot
        )
        r2[layer] = dev_r2(h.acts[layer], lv, h.items, mask, seed)
    return geo, r2


def _eval_rows(ctx: Ctx, h: Harvest, mask: np.ndarray, n: int | None, seed: int) -> tuple[np.ndarray, list[Row], list]:
    idx = subsample(np.flatnonzero(mask), h.levels, n, seed)
    rows = [h.rows[i] for i in idx]
    return idx, rows, readouts_of(ctx.tok, ctx.spec, ctx.items, rows, ctx.p["readout"])


def table_of(ctx: Ctx, h: Harvest) -> dict:
    """The target behaviour table from every harvested (real, unsteered) row."""
    return behaviour(h.values[ctx.p["readout"]], h.levels, h.by(ctx.p["behaviour_by"]), ctx.p["target"])


def units(ctx: Ctx, rows: Sequence[Row]) -> dict[str, np.ndarray]:
    """Bootstrap units of rows from their items: "cluster" (params.cluster) and, with params.strata, "stratum"; each
    names an Item field ("template", "id", "meta.base", ...). A missing field raises (it would pool every row)."""

    def field_of(key: str) -> np.ndarray:
        vals = [_field(ctx.items[r.item], key) for r in rows]
        if any(v is None for v in vals):
            raise ValueError(
                f"params cluster/strata {key!r}: missing on some items (e.g. {rows[vals.index(None)].item})"
            )
        return np.array([str(v) for v in vals])

    out = {"cluster": field_of(ctx.p["cluster"])}
    if ctx.p["strata"]:
        out["stratum"] = field_of(ctx.p["strata"])
    return out


def _fit(ctx: Ctx, h: Harvest, layer: int, mask: np.ndarray) -> steer.Fit:
    """fit_arms on the rows in mask, after checking they are training-level rows and none is held out."""
    s = h.split
    steer.leakage_check(
        h.ids[mask], h.ids[s["heldout"] | s["extrap"]], fit_levels=h.levels[mask], train_levels=s["train_levels"]
    )
    return fit_arms(h.acts[layer][mask], h.levels[mask], h.off(layer), k_pca=ctx.p["k_pca"], seed=ctx.seed)


def pick(ctx: Ctx, h: Harvest, r2: dict[int, float], layers: Sequence[int] | None = None) -> dict[str, Any]:
    """Layer pick on DEV items only: per layer, fit on dev training rows, steer dev rows to training levels with the
    line arm; efficacy = contrast_efficacy at params.pick_kl (KL axis params.kl_axis): how far readouts differ across
    targets as the target behaviours do, with the pull every target shares removed; then layer_rule(R^2, efficacy).
    The plain error reduction 1 - error_line / error_unsteered is reported too. Held-out levels and test items are
    never touched."""
    p = ctx.p
    dev_train = h.split["dev"] & h.split["train"]
    idx, rows, ros = _eval_rows(ctx, h, dev_train, p["n_pick"], ctx.seed)
    table = table_of(ctx, h)
    by = h.by(p["behaviour_by"])
    neutral = [h.neutral[i] for i in h.decision()]
    u = units(ctx, rows)
    per: dict[int, dict[str, Any]] = {}
    for layer in h.layers if layers is None else layers:
        fit = _fit(ctx, h, layer, dev_train)
        res = steer_eval(
            ctx.model,
            ctx.tok,
            layer=layer,
            fit=fit,
            rows=rows,
            ros=ros,
            neutral=neutral,
            targets=h.split["train_levels"],
            arms=["line"],
            lams=p["lams"],
            table=table,
            by=None if by is None else by[idx],
            period=p["period"],
            seed=ctx.seed,
            bs=p["bs"],
        )
        res.update(u)
        line, zero = at_budget(res, "line", p["pick_kl"], p["kl_axis"]), at_budget(res, "unsteered", 0.0)
        eff = contrast_efficacy(res, "line", p["pick_kl"], table, axis=p["kl_axis"], period=p["period"])
        e_line = mean_ci(line["error"], line["cluster"], strata=line["stratum"], n_boot=p["n_boot"], seed=ctx.seed)
        e_zero = mean_ci(zero["error"], zero["cluster"], strata=zero["stratum"], n_boot=p["n_boot"], seed=ctx.seed)
        reduction = math.nan
        if e_line["mean"] is not None and e_zero["mean"]:
            reduction = 1 - e_line["mean"] / e_zero["mean"]
        per[layer] = {
            "efficacy": eff["efficacy"],
            "efficacy_lam": eff["lam"],
            "efficacy_status": eff["status"],
            "error_reduction": reduction,
            "status": line["status"],
            "error_line": e_line,
            "error_unsteered": e_zero,
        }
    rule = layer_rule({k: r2[k] for k in per}, {k: v["efficacy"] for k, v in per.items()}, p["rule_frac"])
    return {
        "rule": rule,
        "per_layer": per,
        "n_rows": len(rows),
        "targets": h.split["train_levels"],
        "pick_kl": p["pick_kl"],
    }


def prompt_arm_rows(
    ctx: Ctx, h: Harvest, rows: Sequence[Row], targets: Sequence[float], task: str
) -> tuple[dict[float, list[Row]], dict[float, list[Row]]]:
    """Prompting-arm rows aligned with `rows` (the task's prompt_arm(item, target)), and neutral rows carrying the
    same added words, per integer target; empty when the task has no prompting arm or the rows are not whole prompts."""
    mod = TASKS.get(task)
    if mod is None or not hasattr(mod, "prompt_arm") or any(r.read not in ("decision", "question") for r in rows):
        return {}, {}
    nitems = {it.id: it for it in neutral_items(ctx.spec)}
    decision = [h.neutral[i] for i in h.decision()]
    arm, arm_n = {}, {}
    for t in targets:
        if not float(t).is_integer():
            continue
        items = [mod.prompt_arm(ctx.items[r.item], int(t)) for r in rows]
        arm[t] = [
            Row(
                f"{r.id}+arm{int(t)}",
                r.item,
                r.template,
                r.read,
                r.level,
                chat.encode(ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, a)),
                -1,
                r.cov,
            )
            for r, a in zip(rows, items, strict=True)
        ]
        pre, suf = insertion(ctx.items[rows[0].item], items[0])
        arm_n[t] = [
            Row(
                f"{r.id}+arm{int(t)}",
                r.item,
                r.template,
                r.read,
                r.level,
                chat.encode(
                    ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, with_insertion(nitems[r.item], pre, suf))
                ),
                -1,
            )
            for r in decision
        ]
    return arm, arm_n


def confirm(ctx: Ctx, h: Harvest, layer: int, task: str) -> dict[str, Any]:
    """The six arms (+ additive) at the frozen layer on TEST rows at training levels, steered to every held-out level
    and the extrapolation level; fit on training-level rows (params.fit_on "all" | "dev"), leakage-checked; then
    off-line patching against random subspaces at the held-out levels."""
    p = ctx.p
    s = h.split
    fit_mask = s["train"] & (s["dev"] if p["fit_on"] == "dev" else np.ones(len(h.rows), bool))
    fit = _fit(ctx, h, layer, fit_mask)
    idx, rows, ros = _eval_rows(ctx, h, s["test"] & s["train"], p["n_eval"], ctx.seed)
    u = units(ctx, rows)
    held = list(s["heldout_levels"])
    targets = held + ([s["extrap_level"]] if s["extrap_level"] is not None else [])
    table = table_of(ctx, h)
    by = h.by(p["behaviour_by"])
    by_rows = None if by is None else by[idx]
    neutral = [h.neutral[i] for i in h.decision()]
    arm, arm_n = prompt_arm_rows(ctx, h, rows, targets, task) if "prompting" in p["arms"] else ({}, {})
    res = steer_eval(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fit,
        rows=rows,
        ros=ros,
        neutral=neutral,
        targets=targets,
        arms=p["arms"],
        lams=p["lams"],
        mults=p["mults"],
        table=table,
        by=by_rows,
        period=p["period"],
        prompt_rows=arm,
        neutral_prompt_rows=arm_n,
        seed=ctx.seed,
        bs=p["bs"],
    )
    res.update(u)
    pidx = np.array(spread(rows, p["n_patch"], ctx.seed), dtype=int)
    tacts = {t: h.acts[layer][h.levels == t].mean(0) for t in held}
    pat = patching(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fit,
        rows=[rows[i] for i in pidx],
        ros=[ros[i] for i in pidx],
        targets=held,
        target_acts=tacts,
        table=table,
        by=None if by_rows is None else by_rows[pidx],
        period=p["period"],
        n_random=p["n_random"],
        seed=ctx.seed,
        n_boot=p["n_boot"],
        bs=p["bs"],
        clusters=u["cluster"][pidx],
        strata=u["stratum"][pidx] if "stratum" in u else None,
    )
    kl_p = res["kl_neutral"][res["arm"] == "prompting"]
    anchor = (
        mean_ci(kl_p.ravel(), np.tile([r.template for r in neutral], len(kl_p)), n_boot=p["n_boot"], seed=ctx.seed)
        if len(kl_p)
        else None
    )
    return {
        "res": res,
        "fit": fit,
        "rows": rows,
        "ros": ros,
        "idx": idx,
        "table": table,
        "patching": pat,
        "patch_idx": pidx,
        "units": u,
        "anchor_kl": anchor,
        "targets": targets,
        "heldout_levels": held,
        "extrap_level": s["extrap_level"],
        "n_fit": int(fit_mask.sum()),
    }


def subset(res: dict[str, Any], targets: Sequence[float]) -> dict[str, Any]:
    """steer_eval results restricted to some target levels (interpolation and extrapolation are never pooled)."""
    keep = np.isin(res["target"], np.asarray(targets, float))
    return {**res, **{k: res[k][keep] for k in ("arm", "lam", "target", "value", "error", "kl_task", "kl_neutral")}}


def examples(tok: Any, rows: Sequence[Row], split: str) -> list[dict[str, Any]]:
    """pages example rows: the decoded prompt with its read token highlighted."""
    out = []
    for r in rows:
        p = len(r.ids) + r.read_at
        start, end = len(tok.decode(r.ids[:p])), len(tok.decode(r.ids[: p + 1]))
        out.append(
            {
                "id": r.id,
                "level": r.level,
                "split": split,
                "prompt": tok.decode(r.ids),
                "highlights": [[start, end, r.read]],
                "template": r.template,
            }
        )
    return out


def sesoi_of(spec: Any) -> float:
    """SESOI in readout units: {points: X} -> X / 100 (rates), {levels: x} -> x (counts)."""
    if "points" in spec.sesoi:
        return float(spec.sesoi["points"]) / 100
    if "levels" in spec.sesoi:
        return float(spec.sesoi["levels"])
    raise ValueError(f"sesoi needs 'points' or 'levels', got {dict(spec.sesoi)}")


def budgets_of(kl_budgets: Sequence[float], anchor: dict | None) -> dict[str, float]:
    """Named KL budgets: the spec's fixed ones and "anchor" (the prompting arm's mean KL on neutral prompts)."""
    out = {f"kl_{b:g}": float(b) for b in kl_budgets}
    if anchor and anchor.get("mean") is not None:
        out["anchor"] = float(anchor["mean"])
    return out


def primary(budgets: dict[str, float], name: str) -> str:
    """The primary budget's name, else the first fixed one (no prompting arm: no anchor)."""
    return name if name in budgets else next(iter(budgets))


def explorer_data(
    *,
    meta: dict[str, Any],
    examples: list[dict],
    geometry_panel: dict | None,
    res: dict[str, Any],
    analysis: dict[str, Any],
    budget: str,
    table: dict,
    patch: dict | None,
    disc: dict | None,
    decision: dict[str, Any],
    axis: str = "neutral",
) -> dict[str, Any]:
    """pages.explorer data with the panels of docs/SPEC.md (examples, geometry, frontier, items, patching,
    discreteness: none if `disc` is None or recorded an error, decision); the per-item panel plots the achieved
    readout against the target behaviour."""
    T = len(set(res["target"].tolist()))
    by = np.tile(res["by"], T) if "by" in res else None
    items = {}
    for arm in analysis["by_budget"][budget]["arms"]:
        m = at_budget(res, arm, analysis["budgets"][budget], axis)
        items[arm] = {"target": target_values(table, m["target"], by), "achieved": m["value"]}
    bars = []
    for kind in ("sufficiency", "necessity"):
        for name, d in (patch or {}).get(kind, {}).items():
            if not name.startswith("offline_minus") and d.get("mean") is not None:
                bars.append({"name": f"{kind}: {name}", "value": d["mean"], "lo": d["lo"], "hi": d["hi"]})
    data = {
        "meta": meta,
        "examples": examples,
        "geometry": geometry_panel,
        "frontier": {
            "budgets": list(analysis["budgets"].values()),
            "y": "error to target behaviour",
            "arms": frontier(res, axis),
        },
        "items": {"y": "achieved readout (x: target behaviour of real items at the target level)", "arms": items},
        "patching": {
            "y": "sufficiency: error reduction; necessity: error increase",
            "bars": bars,
            "note": "A subspace patch counts only beyond random subspaces of the same dimension, inside "
            "and outside the top activation PCs (Makelov et al.: dormant parallel pathways).",
        },
        "discreteness": None
        if disc is None or "error" in disc
        else {k: disc[k] for k in ("t", "sensitivity", "bins", "occupancy")},
        "decision": decision,
    }
    return json.loads(io.dumps(data))


def q95(xs: Sequence[float | None]) -> float | None:
    """95th percentile of null draws (JSON nulls are nan draws)."""
    v = np.array([math.nan if x is None else x for x in xs], float)
    return float(np.nanquantile(v, 0.95)) if np.isfinite(v).any() else None


def kappa_figure(geo: dict[int, dict], r2: dict[int, float], *, subtitle: str, note: str) -> Any:
    """kappa (whitened) by layer against the line-null's 95th percentile, with the dev CV R^2 (exploratory sweep)."""
    layers = sorted(geo)
    fig = plotting.frame(
        "Where is the level code curved, and where is it readable?",
        x="layer",
        y="kappa (whitened) / dev CV R^2",
        subtitle=subtitle,
        note=note,
    )
    fig.add_scatter(x=layers, y=[geo[k]["kappa_whitened"] for k in layers], name="kappa", mode="lines+markers")
    fig.add_scatter(
        x=layers,
        y=[q95(geo[k]["null"]["line_kappa"]) for k in layers],
        name="line-null 95th pct",
        mode="lines",
        line={"color": plotting.GREY, "dash": "dot"},
    )
    fig.add_scatter(x=layers, y=[r2.get(k) for k in layers], name="dev CV R^2", mode="lines+markers")
    return fig


def frontier_figure(fr: dict[str, dict], budgets: dict[str, float], *, axis: str, subtitle: str, note: str) -> Any:
    """Error to the target behaviour against KL, one line per arm, dashed verticals at the KL budgets."""
    fig = plotting.frame(
        "At matched damage, which arm gets closest to the held-out level's behaviour?",
        x=f"KL(steered || unsteered) on {axis} prompts, nats",
        y="error to target behaviour",
        subtitle=subtitle,
        note=note,
    )
    for arm, d in fr.items():
        fig.add_scatter(x=d["kl"], y=d["error"], name=arm, mode="lines+markers", **plotting.arm_style(arm))
    for b in budgets.values():
        fig.add_vline(x=b, line={"color": plotting.GREY, "dash": "dash", "width": 1})
    return fig


def spread(rows: Sequence[Row], n: int, seed: int) -> list[int]:
    """About n row indices spread over the rows' levels (seeded): patching and discreteness subsets."""
    return subsample(np.arange(len(rows)), np.array([r.level for r in rows]), n, seed).tolist()
