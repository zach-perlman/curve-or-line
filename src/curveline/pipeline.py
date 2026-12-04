"""Stages shared by exp01 and exp10-13 (params, harvest, geometry sweep, layer pick, confirm); the steps live in
curveline.prompts (items -> rows), passes (model passes), analysis (CPU) and report (notes, pages, figures).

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
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from curveline import chat, geometry, io, models, readouts, steer
from curveline.analysis import (
    PARTS,
    at_budget,
    behaviour,
    best_part,
    contrast_efficacy,
    dev_r2,
    fit_arms,
    layer_rule,
    margin,
    mean_ci,
    superiority_rows,
)
from curveline.passes import harvest, patching, persistence, steer_eval
from curveline.prompts import (
    Row,
    cluster_ids,
    insertion,
    item_field,
    levels_of,
    load_rows,
    make_rows,
    neutral_items,
    neutral_rows,
    per_level,
    readouts_of,
    save_rows,
    select,
    splits,
    with_insertion,
)
from curveline.run import get_logger
from curveline.tasks import abc, base, budget, confidence, length, linepos, lists, months, qa, refusal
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


# Parameters of every stage (job specs override them in `params`; params_of merges).
DEFAULTS: dict[str, Any] = {
    # items and rows (exp10, exp01)
    "task": None,
    "task_params": {},
    "where": {},
    "levels_from": None,  # {run, key, bins}: levels = bins of a per-item measured value (exp07/exp08 per_item.jsonl)
    "nuisance_ladder": 0,  # k > 0: every item in k behaviour-neutral prompt variants, level = variant (the floor)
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
    "arms": [
        "prompting",
        "random",
        "line_point",
        "affine",
        "curve",
        "curve_point",
        "chord",
        "snap",
        "oracle",
        "curve_shuffled",
        "additive",
    ],
    "random_dirs": 10,  # the random arm's directions; analysis uses their median
    "calib_rows": 16,  # rows (of the KL axis) on which each random direction's lambdas are calibrated to the budgets
    "prompt_rungs": None,  # natural-variation rungs: {target bin: ladder rung} of the prompting arm (else the target)
    "size_kl": None,  # pick: KL budget of the dev sizing and the snap choice (None: the spec's largest budget)
    "qa_items": 100,  # held-out QA rows for the capability-damage metric (tasks/qa.py); 0: none
    "persistence": {"rows": 16, "lam": 0.5, "offsets": [4, 8]},  # u / off-line part of an edit left at L+4, L+8
    "lams": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    "mults": [0.25, 0.5, 1.0, 1.5, 2.0, 3.0],
    "kl_axis": "neutral",
    "pick_kl": 0.05,
    "rule_frac": 0.9,
    "n_pick": 100,
    "n_eval": 300,
    "n_patch": 100,
    "n_random": 3,
    "patch_floor": None,  # beyond_random needs offline - random lower bounds above this; None: half the SESOI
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
    "family": [["affine_vs_curve", "anchor"]],  # Holm over the primary comparison(s) only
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
    "random_dirs": 2,
    "qa_items": 4,
    "persistence": {"rows": 2, "lam": 0.5, "offsets": [1]},
    "discreteness": {"rows": 2, "per_step": 1},
    "n_examples": 2,
    "n_boot": 200,
    "n_neutral": 16,
    "bs": 16,
}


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


def patch_floor(p: dict[str, Any], sesoi: float) -> float:
    """params.patch_floor, or half the SESOI (readout units) when it is None."""
    return float(p["patch_floor"]) if p["patch_floor"] is not None else sesoi / 2


def save_eval(path: str | Path, res: dict[str, Any]) -> Path:
    """steer_eval results as npz (strings as unicode arrays, no pickles)."""
    return io.save_npz(path, **{k: np.asarray(v) for k, v in res.items()})


def load_eval(path: str | Path) -> dict[str, Any]:
    res: dict[str, Any] = io.load_npz(path)
    res["layer"] = int(res["layer"])
    return res


def check_keys(params: dict[str, Any], known: Any, where: str = "params") -> None:
    """Refuse keys the script does not read: a misspelt pre-registered param would otherwise fall back silently."""
    unknown = sorted(set(params) - set(known) - {"smoke", "smoke_params"})
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; known: {sorted(known)}")


def params_of(spec: Any, defaults: dict[str, Any], smoke: dict[str, Any]) -> dict[str, Any]:
    """defaults <- spec.params, then (smoke runs: spec.smoke or params.smoke) <- `smoke` <- params.smoke_params; dict
    values are merged one level deep, so a smoke override can shrink task_params without restating them. Keys that
    are not in `defaults` raise (check_keys)."""
    check_keys(spec.params, defaults)
    check_keys(spec.params.get("smoke_params") or {}, defaults, "params.smoke_params")

    def merge(a: dict, b: dict) -> dict:
        return {
            **a,
            **{k: {**a[k], **v} if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()},
        }

    p = merge(defaults, dict(spec.params))
    if spec.smoke or p.get("smoke"):
        p = {**merge(merge(p, smoke), p.get("smoke_params") or {}), "smoke": True}
    return p


def measured_levels(items: Sequence[Item], cfg: dict[str, Any], smoke: bool = False) -> list[Item]:
    """Items under one fixed prompt binned by a value measured on them (decision 4 Dec: natural variation): cfg = {run:
    a gate run (dir or glob) with per_item.jsonl, key: the column (exp07 "agreement", exp08 "refusal_rate"), bins:
    edges}; level "measured" = the bin index (edges[0] <= v < edges[1] is 0, ...; the last bin is closed),
    "measured_value" the value. Items without a finite measurement are dropped."""
    run = resolve_run(cfg["run"], smoke=smoke)
    vals = {r["id"]: r.get(cfg["key"]) for r in io.read_jsonl(run / "per_item.jsonl")}
    edges = np.asarray(cfg["bins"], float)
    out = []
    for it in items:
        v = vals.get(it.id)
        if v is None or not math.isfinite(v) or not edges[0] <= v <= edges[-1]:
            continue
        b = min(int(np.searchsorted(edges, v, side="right")) - 1, len(edges) - 2)
        levels = {**it.levels, "measured": float(b), "measured_value": float(v)}
        out.append(replace(it, levels=levels, level_key="measured", meta={**it.meta, "measured_from": str(run)}))
    return out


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
    """TASKS[task].build(task_params, seed), filtered by select(where); `paths` as a LIST (linepos books) builds once
    per path; as a dict (confidence, refusal: source -> file) it is the task's own param."""
    mod = TASKS[task]
    tp = dict(task_params)
    paths = tp.pop("paths") if isinstance(tp.get("paths"), list) else None
    items = [it for path in paths for it in mod.build({**tp, "path": path}, seed)] if paths else mod.build(tp, seed)
    return select(items, where)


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
        return levels_of(self.rows)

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
    rows = [rows[i] for i in per_level(levels_of(rows), p["per_level"], ctx.seed)]
    split = splits(rows, **p["split"], seed=ctx.seed, units=cluster_ids(ctx.items, rows, p["split"]["dev_by"]))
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
    h: Harvest,
    layers: Sequence[int],
    p: dict[str, Any],
    seed: int,
    *,
    clusters: np.ndarray,
    n_null: int,
    n_boot: int,
) -> tuple[dict[int, dict], dict[int, float]]:
    """geometry.analyse per layer (reference: neutral reads when params.whiten) and the dev-split CV R^2 on training
    levels per layer; `clusters` (cluster_ids of params.cluster_by) are the resampling unit of both, probe folds
    included, so renderings of one problem never sit on both sides of a split."""
    lv = h.levels
    nz = None if not p["nuisance"] else np.stack([h.cov(k) for k in p["nuisance"]], 1)
    mask = h.split["dev"] & h.split["train"]
    geo, r2 = {}, {}
    for layer in layers:
        ref = h.ref[layer] if p["whiten"] else None
        geo[layer] = geometry.analyse(
            h.acts[layer], lv, clusters, nuisance=nz, reference=ref, seed=seed, n_null=n_null, n_boot=n_boot
        )
        r2[layer] = dev_r2(h.acts[layer], lv, clusters, mask, seed)
    return geo, r2


def _eval_rows(ctx: Ctx, h: Harvest, mask: np.ndarray, n: int | None, seed: int) -> tuple[np.ndarray, list[Row], list]:
    idx = np.flatnonzero(mask)
    idx = idx[per_level(h.levels[idx], n, seed, total=True)]
    rows = [h.rows[i] for i in idx]
    return idx, rows, readouts_of(ctx.tok, ctx.spec, ctx.items, rows, ctx.p["readout"])


def table_of(ctx: Ctx, h: Harvest) -> dict:
    """The target behaviour table from every harvested (real, unsteered) row."""
    return behaviour(h.values[ctx.p["readout"]], h.levels, h.by(ctx.p["behaviour_by"]), ctx.p["target"])


def units(ctx: Ctx, rows: Sequence[Row]) -> dict[str, np.ndarray]:
    """Bootstrap units of rows from their items: "cluster" (params.cluster) and, with params.strata, "stratum"; each
    names an Item field (item_field)."""
    out = {"cluster": item_field(ctx.items, rows, ctx.p["cluster"])}
    if ctx.p["strata"]:
        out["stratum"] = item_field(ctx.items, rows, ctx.p["strata"])
    return out


def _fit(ctx: Ctx, h: Harvest, layer: int, mask: np.ndarray) -> steer.Fit:
    """fit_arms on the rows in mask, after checking they are training-level rows and none is held out."""
    s = h.split
    steer.leakage_check(
        h.ids[mask], h.ids[s["heldout"] | s["extrap"]], fit_levels=h.levels[mask], train_levels=s["train_levels"]
    )
    return fit_arms(h.acts[layer][mask], h.levels[mask], h.off(layer), k_pca=ctx.p["k_pca"], seed=ctx.seed)


def dev_eval(ctx: Ctx, h: Harvest, layer: int, arms: Sequence[str], targets: Sequence[float]) -> dict[str, Any]:
    """steer_eval of `arms` toward `targets` on DEV training-level rows (params.n_pick of them), with the arms fitted
    on those rows, plus their bootstrap units."""
    p = ctx.p
    dev_train = h.split["dev"] & h.split["train"]
    idx, rows, ros = _eval_rows(ctx, h, dev_train, p["n_pick"], ctx.seed)
    by = h.by(p["behaviour_by"])
    res = steer_eval(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=_fit(ctx, h, layer, dev_train),
        rows=rows,
        ros=ros,
        neutral=[h.neutral[i] for i in h.decision()],
        targets=targets,
        arms=arms,
        lams=p["lams"],
        table=table_of(ctx, h),
        by=None if by is None else by[idx],
        period=p["period"],
        seed=ctx.seed,
        bs=p["bs"],
    )
    res.update(units(ctx, rows))
    return res


def pick(
    ctx: Ctx, h: Harvest, r2: dict[int, float], layers: Sequence[int] | None = None, *, margin_factor: float = 0.5
) -> dict[str, Any]:
    """Layer pick on DEV items only: per layer, fit on dev training rows, steer dev rows to training levels with the
    headline line (the affine arm); efficacy = contrast_efficacy at params.pick_kl (KL axis params.kl_axis): how far
    readouts differ across targets as the target behaviours do, with the pull every target shares removed; then
    layer_rule(R^2, efficacy). The plain error reduction 1 - error / error_unsteered is reported too. Also freezes the
    comparison margin (analysis.margin on the unsteered dev training rows, `margin_factor` x the mean
    neighbouring-level gap). Held-out levels and test items are never touched."""
    p = ctx.p
    dev_train = h.split["dev"] & h.split["train"]
    table = table_of(ctx, h)
    per: dict[int, dict[str, Any]] = {}
    n_rows = 0
    for layer in h.layers if layers is None else layers:
        res = dev_eval(ctx, h, layer, ["affine"], h.split["train_levels"])
        n_rows = len(res["row"])
        line, zero = at_budget(res, "affine", p["pick_kl"], p["kl_axis"]), at_budget(res, "unsteered", 0.0)
        eff = contrast_efficacy(res, "affine", p["pick_kl"], table, axis=p["kl_axis"], period=p["period"])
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
            "error_affine": e_line,
            "error_unsteered": e_zero,
        }
    rule = layer_rule({k: r2[k] for k in per}, {k: v["efficacy"] for k, v in per.items()}, p["rule_frac"])
    return {
        "rule": rule,
        "per_layer": per,
        "margin": margin(
            h.values[p["readout"]][dev_train], h.levels[dev_train], h.split["train_levels"], margin_factor, p["target"]
        ),
        "n_rows": n_rows,
        "targets": h.split["train_levels"],
        "pick_kl": p["pick_kl"],
    }


def size_confirm(ctx: Ctx, h: Harvest, layer: int, *, kl: float, margin_value: float) -> dict[str, Any]:
    """The confirm's pre-registered size (round 4): the headline difference (affine - curve error) and its per-row SD
    on DEV training-level rows toward training levels at KL `kl`; n_eval = rows for 80% power to show that difference
    exceeds the margin (analysis.superiority_rows, for a row averaged over the confirm's held-out targets), floored at
    params.n_eval and capped at every test row at training levels; the cap when the dev difference is not above the
    margin (or a budget is unreached)."""
    res = dev_eval(ctx, h, layer, ["affine", "curve"], h.split["train_levels"])
    a, c = (at_budget(res, arm, kl, ctx.p["kl_axis"]) for arm in ("affine", "curve"))
    d = (a["error"] - c["error"]).reshape(len(h.split["train_levels"]), -1)
    out = superiority_rows(d, margin_value, len(h.split["heldout_levels"]))
    cap, floor = int((h.split["test"] & h.split["train"]).sum()), int(ctx.p["n_eval"])
    n = cap if out["rows"] is None else min(cap, max(floor, out["rows"]))
    return {**out, "kl": kl, "n_eval": n, "cap": cap, "floor": floor}


def choose_snap(ctx: Ctx, h: Harvest, layer: int, *, kl: float) -> dict[str, str]:
    """Snap's neighbour per confirm target (held-out and extrapolation levels), chosen on DEV rows (round 4): the part
    (snap_lo / snap_hi) with the lower mean error at KL `kl` (analysis.best_part). The one use of held-out levels in
    the pick: as snap's targets on dev rows, scored against their real behaviour; no fit and no layer choice sees
    them, and the test rows the confirm scores never enter."""
    s = h.split
    targets = list(s["heldout_levels"]) + ([s["extrap_level"]] if s["extrap_level"] is not None else [])
    res = dev_eval(ctx, h, layer, ["snap"], targets)
    part = best_part({x: at_budget(res, x, kl, ctx.p["kl_axis"]) for x in PARTS["snap"]})
    return {f"{t:g}": a for t, a in part["chosen"].items()}


def prompt_arm_rows(
    ctx: Ctx, h: Harvest, rows: Sequence[Row], targets: Sequence[float], task: str
) -> tuple[dict[float, list[Row]], dict[float, list[Row]]]:
    """Prompting-arm rows aligned with `rows` (the task's prompt_arm(item, target), or with params.prompt_rungs the
    ladder rung mapped to the target bin), and neutral rows carrying the same added words, per integer target; empty
    when the task has no prompting arm or the rows are not whole prompts. A ladder rung rewrites the prompt rather
    than adding words, so it gets no neutral rows (no anchor budget)."""
    mod = TASKS.get(task)
    if mod is None or not hasattr(mod, "prompt_arm") or any(r.read not in ("decision", "question") for r in rows):
        return {}, {}
    nitems = {it.id: it for it in neutral_items(ctx.spec)}
    decision = [h.neutral[i] for i in h.decision()]
    rungs = None if ctx.p["prompt_rungs"] is None else {str(k): v for k, v in ctx.p["prompt_rungs"].items()}
    arm, arm_n = {}, {}
    for t in targets:
        if not float(t).is_integer() or (rungs is not None and str(int(t)) not in rungs):
            continue
        items = [mod.prompt_arm(ctx.items[r.item], int(t) if rungs is None else rungs[str(int(t))]) for r in rows]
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
        if rungs is not None:
            continue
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


def qa_rows(ctx: Ctx, n: int) -> tuple[list[Row], list[set[int]]]:
    """The first n held-out QA prompts (tasks/qa.py) as rows read at their last token, and each one's answer's first
    token ids (with or without a leading space): chat items for chat models, "Question: ...\nAnswer:" for base ones."""
    items = qa.build({"n": n})
    if ctx.spec.base:
        items = [
            Item(id=it.id, task="qa", template=it.template, text=f"Question: {it.msgs[0]['content']}\nAnswer:",
                 levels=it.levels, level_key="qa", read=["decision"], gold=it.gold)
            for it in items
        ]  # fmt: skip
    gold = [set(readouts.first_ids(ctx.tok, {"a": [it.gold["answer"]]}, strict=False)["a"]) for it in items]
    return make_rows(ctx.tok, ctx.spec, items, read="decision"), gold


def extra_arms(ctx: Ctx, h: Harvest, fit: steer.Fit, layer: int, mask: np.ndarray, targets: Sequence[float]) -> dict:
    """The headline's bounds that are not fits of the training rows, in the curve's projection form (target, lam) ->
    edit: "oracle" moves the PCA-span coordinates to those of the TRUE centroid of every harvested row at the target
    level (a ceiling; those rows are never fitted on), "curve_shuffled" is the curve arm of a fit on the training rows
    with their levels shuffled (seeded; its own span and spline: a negative control)."""
    lv = h.levels[mask].copy()
    np.random.default_rng(ctx.seed + 99).shuffle(lv)
    shuf = fit_arms(h.acts[layer][mask], lv, h.off(layer), k_pca=ctx.p["k_pca"], seed=ctx.seed)
    true = {t: h.acts[layer][h.levels == t].mean(0) for t in targets}
    return {
        "oracle": lambda t, lam: steer.span_fn(fit.pca, true[t], lam),
        "curve_shuffled": lambda t, lam: steer.arm_fn(shuf, "curve", t, lam),
    }


def confirm(
    ctx: Ctx,
    h: Harvest,
    layer: int,
    task: str,
    *,
    floor: float,
    budgets: Sequence[float] = (),
    snap: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Every arm (params.arms) at the frozen layer on TEST rows at training levels, steered to every held-out level
    and the extrapolation level; fit on training-level rows (params.fit_on "all" | "dev"), leakage-checked (the oracle
    arm's true centroids are its only use of held-out rows); the random directions calibrated to `budgets` (the
    spec's KL budgets) and the anchor; snap toward the neighbour `snap` names per target (choose_snap: "level" ->
    part; None: both parts); QA accuracy beside the KL (params.qa_items); then off-line patching against
    random subspaces at the held-out levels (beyond_random above `floor`) and the persistence of the line_point,
    affine, curve and curve_point edits (params.persistence). anchor_kl: the prompting arm's KL on neutral prompts at
    the held-out targets only (None without neutral rows for it)."""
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
    qa, gold = qa_rows(ctx, p["qa_items"]) if p["qa_items"] else ([], [])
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
        extra=extra_arms(ctx, h, fit, layer, fit_mask, targets),
        snap=None if snap is None else {float(k): v for k, v in snap.items()},
        random_dirs=p["random_dirs"],
        budgets=budgets,
        anchor_targets=held,
        calib_rows=p["calib_rows"],
        axis=p["kl_axis"],
        qa=qa,
        qa_gold=gold,
        seed=ctx.seed,
        bs=p["bs"],
    )
    res.update(u)
    pe = p["persistence"]
    lasting = None
    if pe and pe["rows"]:
        prow = [rows[i] for i in per_level(levels_of(rows), pe["rows"], ctx.seed, total=True)]
        fns = {a: steer.arm_fn(fit, a, held[0], pe["lam"])
               for a in ("line_point", "affine", "curve", "curve_point") if a in p["arms"]}  # fmt: skip
        lasting = persistence(ctx.model, ctx.tok, layer=layer, n_layers=models.n_layers(ctx.model), fit=fit,
                              rows=prow, fns=fns, offsets=pe["offsets"], bs=p["bs"])  # fmt: skip
        lasting.update(lam=pe["lam"], target=held[0])
    pidx = per_level(levels_of(rows), p["n_patch"], ctx.seed, total=True)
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
        floor=floor,
        n_random=p["n_random"],
        seed=ctx.seed,
        n_boot=p["n_boot"],
        bs=p["bs"],
        clusters=u["cluster"][pidx],
        strata=u["stratum"][pidx] if "stratum" in u else None,
    )
    kl_p = res["kl_neutral"][(res["arm"] == "prompting") & np.isin(res["target"], held)]
    anchor = (
        mean_ci(kl_p.ravel(), np.tile([r.template for r in neutral], len(kl_p)), n_boot=p["n_boot"], seed=ctx.seed)
        if np.isfinite(kl_p).any()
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
        "persistence": lasting,
        "patch_idx": pidx,
        "units": u,
        "anchor_kl": anchor,
        "targets": targets,
        "heldout_levels": held,
        "extrap_level": s["extrap_level"],
        "n_fit": int(fit_mask.sum()),
    }
