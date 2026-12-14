"""CPU analysis: numbers with their n and CI, geometry by layer and the layer rule, arm fits and target behaviour,
errors at KL budgets on each arm's own lambda grid, paired decisions per held-out level behind the pre-checks and
gates (edit scope, in-between target, level-specific steering, the line hitting the target), frontiers."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np

from curveline import geometry, io, readouts, stats, steer

LAMBDA_ARMS = steer.ARMS  # steer.arm_fn families (random runs as random_0..k, snap as snap_lo / snap_hi)
# pipeline.extra_arms: oracle (the true centroid's span coordinates), oracle_shift (h - mu(row level) + mu(target), the
# full space), curve_shuffled (negative control), the edit-scope variants (layers L..L+4 x the last 3 tokens) and the
# source-token arms (the edit at the token that states the quantity, e.g. the budget digit)
# misaimed: the in-rung sensitivity check's arm; affine_norm: the norm-matched line (descriptive: magnitude)
EXTRA_ARMS = ("oracle", "oracle_shift", "curve_shuffled", "misaimed", "affine_norm")
SCOPE_ARMS = ("affine@scope", "curve@scope", "oracle@scope")
SOURCE_ARMS = ("affine@source", "curve@source")
# the coherent setting's anchor-only edits (pipeline.ANCHOR_ARMS: the edit at the shared anchor token alone,
# Scope(span=1)); descriptive: a split that vanishes under them is flagged (coherent(anchor=True))
ANCHOR_ARMS = ("affine@anchor", "oracle@anchor")
# Tasks A and B (FINAL_PROMPTS A.3 / B.3, 2026-12-12), read by coherent():
# - patch (ceiling and locality reference; V1): the full residual from the anchor on replaced by the same base's real
#   row at the target (twin_patch, task A) or by the same item's set-M row (set_patch, task B); one point per target,
#   scored against each row's donor's own readout (patch_goal / patch_goal@k [C, n]);
# - ablate (necessity; V2, descriptive): u mean-ablated from the anchor on in the unsteered rows;
# - numeral, outconf (known-bad foreign directions at the line's KL; must not hit): numeral (task A's summary format)
#   along u_num, outconf (task B, C10) along the output-confidence axis u_oc
PATCH_ARMS = ("twin_patch", "set_patch")
NECESSITY_ARMS = ("ablate",)
FOREIGN_ARMS = ("numeral", "outconf")
POINT_ARMS = ("prompting", "unsteered", *PATCH_ARMS, *NECESSITY_ARMS)  # one condition per target, no lambda grid
ARM_ROLES = {**dict.fromkeys(PATCH_ARMS, "ceiling / locality reference (V1)"),
             "ablate": "necessity (V2, descriptive)",
             **dict.fromkeys(FOREIGN_ARMS, "known-bad foreign direction: must not hit")}  # fmt: skip
ARMS = ("unsteered", "prompting", *LAMBDA_ARMS, *EXTRA_ARMS, *SCOPE_ARMS, *SOURCE_ARMS, *ANCHOR_ARMS, *PATCH_ARMS,
        *NECESSITY_ARMS, *FOREIGN_ARMS)  # fmt: skip
PRIMARY = ("affine_vs_curve",)  # the headline, one edit form (projection): the line vs the curve (exp14's Holm)
GATED = ("affine_vs_curve", "affine@scope_vs_curve@scope", "affine@source_vs_curve@source")  # pairs behind the gates
BOUND = {"affine_vs_curve": "oracle", "affine@scope_vs_curve@scope": "oracle@scope",
         "affine@source_vs_curve@source": "oracle"}  # the oracle each gated pair's pre-checks use  # fmt: skip
STEERING = ("affine", "curve")  # arms the prompting arm is compared with
COMPARISONS = {
    "affine_vs_curve": ("affine", "curve"),  # primary: line vs curve, both projections from the same reference
    "affine@scope_vs_curve@scope": ("affine@scope", "curve@scope"),  # edit-scope variant (layers x tokens)
    "affine@source_vs_curve@source": ("affine@source", "curve@source"),  # edited where the quantity is stated
    "random_vs_affine": ("random", "affine"),
    "unsteered_vs_affine": ("unsteered", "affine"),
    "prompting_vs_affine": ("prompting", "affine"),
    "chord_vs_curve": ("chord", "curve"),
    "snap_vs_curve": ("snap", "curve"),
    "curve_shuffled_vs_curve": ("curve_shuffled", "curve"),
    "oracle_vs_curve": ("oracle", "curve"),
    "oracle_shift_vs_oracle": ("oracle_shift", "oracle"),
    "snap_vs_oracle": ("snap", "oracle"),  # the literal in-between rule, reported beside analysis.in_between
    "affine_norm_vs_curve": ("affine_norm", "curve"),  # does the norm-matched line match the curve?
}
# beside a "curve better" verdict, what the same decision says of affine_norm vs the curve (magnitude())
MAGNITUDE = {"line enough": "curve's gain is magnitude", "curve better": "the curve beats the norm-matched line"}
PARTS = {"snap": ("snap_lo", "snap_hi")}  # arms evaluated as parts; analysis keeps the better part per target
# the headline metric per task. "twin": per row |steered value - its twin's unsteered value| (the same transcript with
# the quantity rewritten to the target: tasks/twins.py); "bias": the population bias |mean (steered values) - b*| per
# (target, source level) cell (b* the target behaviour), averaged over the cells and compared by a cluster bootstrap of
# that statistic; "row": the per-row |value - mean real readout at the target| (exp01's known curves; a secondary
# everywhere)
METRICS = ("row", "twin", "bias")
METRIC_OF = {"budget": "twin", "lists": "twin", "confidence": "bias", "refusal": "bias", "sycophancy": "bias"}
SENSITIVITY = {"snap_vs_oracle": ("snap", "oracle")}  # must read worse, else "metric blind" (this pair only)
# descriptive: does the LINE's own aim resolve a level step? (misaimed, affine aimed at the neighbouring training level,
# must read worse than affine). It does not gate "metric blind": near the end of a curved code the code runs
# perpendicular to u, so the line cannot tell the target from its neighbour there although the metric sees a level step
# (a toy arc read "metric blind" at that level in 20/20 seeds while snap_vs_oracle passed)
LINE_AIM = {"misaimed_vs_affine": ("misaimed", "affine")}
LINE_AIM_LABEL = "line aim resolves the level step (misaimed line worse than affine; descriptive, never gating)"
SENSITIVITY_SEEN = {"snap_vs_curve": ("snap", "curve"), "misaimed_vs_curve": ("misaimed", "curve")}  # descriptive
AXES = ("collateral", "task")  # collateral KL primary, readout-position KL co-primary (exp13 params.axes)


def mean_ci(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[Any] | np.ndarray | None = None,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Mean with a percentile CI from the cluster bootstrap (clusters within strata, all rows of each); nan values
    dropped. Fewer than stats.SMALL_G clusters: the union of that and the t interval on cluster means ("method")."""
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


def dev_r2(acts: np.ndarray, levels: np.ndarray, clusters: np.ndarray, mask: np.ndarray, seed: int = 0) -> float:
    """Cross-validated R^2 of a linear (ridge) readout of the level VALUE from the rows in mask (folds by cluster)."""
    n = len(np.unique(clusters[mask]))
    if n < 2 or len(np.unique(levels[mask])) < 2:
        return math.nan
    return geometry.probe_scores(acts[mask], levels[mask], clusters[mask], n_folds=min(5, n), seed=seed, value=True)[1]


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


def _cluster_moves(clusters: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Source row of every row: each cluster's rows move, as a block in random order, onto the positions of a random
    cluster of the same size (clusters spanning levels get their levels shuffled; clusters nested in a level move to
    another level), so the shared cluster effect stays inside one cluster id."""
    _, cid, size = np.unique(clusters, return_inverse=True, return_counts=True)
    cid = cid.ravel()
    rows = [np.flatnonzero(cid == c) for c in range(len(size))]
    src = np.empty(len(cid), dtype=int)
    for n in np.unique(size):
        group = np.flatnonzero(size == n)
        for dst, origin in zip(group, group[rng.permutation(len(group))], strict=True):
            src[rows[dst]] = rng.permutation(rows[origin])
    return src


def planted_line(
    acts: np.ndarray,
    levels: np.ndarray,
    *,
    spacing: str,
    seed: int,
    kappa: float = 0.15,
    clusters: np.ndarray | None = None,
) -> np.ndarray:
    """The same real activations with their level structure scrambled plus a planted level code with the real
    centroids' between-level variance, along random directions: a line evenly ("even") or log ("log") spaced in level
    order (a curvature test must call it a line), or a mild arc ("arc": even positions g plus a quadratic bend
    b (g^2 - mean) on a second direction, b set so the noise-free kappa equals `kappa`; a sensitive test must call it
    curved). Scrambling moves whole clusters (the geometry's resampling unit; _cluster_moves), so the control keeps
    the within-cluster correlation the curvature test must handle; clusters=None moves single rows."""
    if spacing not in ("even", "log", "arc"):
        raise ValueError(f"spacing must be 'even', 'log' or 'arc', got {spacing!r}")
    rng = np.random.default_rng(seed)
    src = rng.permutation(len(acts)) if clusters is None else _cluster_moves(np.asarray(clusters), rng)
    X = np.asarray(acts, float)[src]
    lv, idx = np.unique(levels, return_inverse=True)
    pos = np.arange(len(lv), dtype=float) if spacing != "log" else np.log1p(np.arange(len(lv), dtype=float))
    g = (pos - pos.mean()) / pos.std()
    v = rng.standard_normal((2, X.shape[1]))
    v = np.linalg.qr(v.T)[0].T  # two orthonormal random directions
    code = np.outer(g, v[0])
    if spacing == "arc":
        c2 = g**2 - (g**2).mean()
        b = math.sqrt(kappa / ((1 - kappa) * float(c2.var())))
        code = code + b * np.outer(c2, v[1])
    _, M, _ = geometry.level_centroids(acts, levels)
    real = float(((M - M.mean(0)) ** 2).sum(1).mean())
    code *= math.sqrt(real / float((code**2).sum(1).mean()))
    return X + code[idx.ravel()]


ROW_KW = ("clusters", "groups", "nuisance")  # steer.fit's per-row arguments (fit_arms pads them over the off rows)


def fit_arms(
    acts: np.ndarray, levels: np.ndarray, off: np.ndarray | None, *, k_pca: int = 3, seed: int = 0, **kw: Any
) -> steer.Fit:
    """steer.fit on TRAINING rows; `off` rows (the ACE "off" class, e.g. neutral prompts) set the reference, whose
    projection on the line direction is the affine arm's origin (steer.affine_coord). `kw`: steer.fit's direction,
    curve, half_k, whitener and the per-row clusters, groups and nuisance of the training rows."""
    if off is None or len(off) == 0:
        return steer.fit(acts, levels, k_pca=k_pca, seed=seed, **kw)
    X = np.vstack([acts, off])
    q = np.concatenate([levels, np.full(len(off), math.nan)])
    ref = np.concatenate([np.zeros(len(acts), bool), np.ones(len(off), bool)])
    for key in ROW_KW:  # ignored on the ref rows: pad them
        if kw.get(key) is not None:
            v = np.asarray(kw[key], float if key == "nuisance" else object)
            pad = np.full((len(off), *v.shape[1:]), math.nan if key == "nuisance" else None, dtype=v.dtype)
            kw[key] = np.concatenate([v, pad])
    return steer.fit(X, q, k_pca=k_pca, ref_mask=ref, seed=seed, **kw)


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


COLLATERAL_SETS = ("task", "neutral", "qa")  # steer_eval's kl_coll_<set> (passes.Collateral)


def collateral_axis(parts: Sequence[Any]) -> float:
    """The collateral KL of one condition: the mean over the sets (task, neutral, QA) of each set's mean per-token KL
    over its finite rows, each set counted once whatever its size; nan when no set has a finite row. The prompting arm's
    QA set is all nan (its prompt rewrite has no QA rows: passes.swap_kl), so its collateral KL, the anchor budget on
    this axis, averages the task and neutral sets only."""
    means = [float(np.mean(v[np.isfinite(v)])) for v in (np.asarray(x, float) for x in parts) if np.isfinite(v).any()]
    return float(np.mean(means)) if means else math.nan


def metric_for(task: str, metric: str | None = None) -> str:
    """The headline metric of a task (METRIC_OF; params.metric overrides; "row" for tasks without one)."""
    m = metric or METRIC_OF.get(task, "row")
    if m not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {m!r}")
    return m


def headline(
    res: dict[str, Any], metric: str, table: dict, by: np.ndarray | None = None, period: float | None = None
) -> dict[str, Any]:
    """steer_eval results scored by the headline `metric`: "goal" [C, n] = what each (condition, row) is scored against
    (twin: the row's twin's unsteered readout at the condition's target, res["twin"] [T, n] at res["twin_target"]; row /
    bias: the target behaviour, the table's mean real readout), "signed" = value - goal (wrapped with a period), "error"
    = |signed| (twin: the headline per-row error; bias: per-row distances, a secondary: the decision reads the
    population bias of "signed"), "error_row" = steer_eval's own error (the per-row metric, a labelled secondary) and
    "metric". With the k-cut siblings (the budget task: res["sibling"] [T, n] at res["sibling_target"]:
    pipeline.sibling_values, nan off the k-family), "signed_sib" = value - the row's sibling (N kept, the transcript cut
    to the target), which dial() reads beside the rewrite twin. A new dict; `res` is not changed."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    out = dict(res)
    targets = np.asarray(res["target"], float)
    n = np.asarray(res["value"]).shape[1]

    def per_target(key: str, at_key: str) -> np.ndarray:
        """res[key] [T, n] (readouts at res[at_key]'s targets) as [C, n], each condition its target's row."""
        at = {float(t): i for i, t in enumerate(np.asarray(res[at_key], float))}
        missing = sorted({float(t) for t in targets} - set(at))
        if missing:
            raise ValueError(f"no {key} readouts at targets {missing}")
        return np.stack([np.asarray(res[key], float)[at[float(t)]] for t in targets])

    def wrap(d: np.ndarray) -> np.ndarray:
        return d if period is None else (d + period / 2) % period - period / 2

    if metric == "twin":
        if "twin" not in res:
            raise ValueError("metric 'twin' needs the steer run's twin readouts (res['twin']; pipeline.twin_values)")
        goal = per_target("twin", "twin_target")
    else:
        rb = None if by is None and "by" not in res else np.asarray(res["by"] if by is None else by)
        goal = np.stack([target_values(table, np.full(n, float(t)), rb) for t in targets])
    signed = wrap(np.asarray(res["value"], float) - goal)
    out.update(goal=goal, signed=signed, error=np.abs(signed), error_row=np.asarray(res["error"], float), metric=metric)
    if "sibling" in res:
        out["signed_sib"] = wrap(np.asarray(res["value"], float) - per_target("sibling", "sibling_target"))
    return out


def metric_of(x: dict[str, Any]) -> str:
    """The metric a steer result or at_budget entry is scored by ("row" before headline())."""
    return str(x.get("metric", "row"))


def _bias_stat(v: np.ndarray) -> float:
    """Population-bias difference from rows [signed_x, signed_y, cell]: the mean over the (target, source level) cells
    of |mean signed_x| - |mean signed_y| (each arm's bias in the cell, as a distance). Per cell, not per target: rows
    steered to a target come from source levels below and above it, whose biases cancel in one pooled mean (a line short
    from both sides read "line enough"). Cells a resample leaves empty drop out."""
    cell = v[:, 2].astype(int)
    n = np.bincount(cell)
    keep = n > 0
    bx = np.bincount(cell, weights=v[:, 0])[keep] / n[keep]
    by = np.bincount(cell, weights=v[:, 1])[keep] / n[keep]
    return float(np.mean(np.abs(bx) - np.abs(by)))


def _bias_cells(x: dict[str, Any]) -> np.ndarray:
    """Each (target, row) pair's (target, source level) cell as an integer id (source level: the rows' "level", which
    at_budget carries; without it one cell per target)."""
    t = np.asarray(x["target"], float)
    src = np.asarray(x["level"], float) if x.get("level") is not None else np.zeros(len(t))
    src = np.where(np.isnan(src), -np.inf, src)  # rows without a source level share one cell
    return np.unique(np.stack([t, src], 1), axis=0, return_inverse=True)[1].ravel()


def _bias_rows(x: dict[str, Any], y: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(rows [signed_x, signed_y (0 without y), cell] with finite signs, their clusters, strata); cell =
    _bias_cells."""
    sy = np.zeros(len(x["signed"])) if y is None else np.asarray(y["signed"], float)
    v = np.stack([np.asarray(x["signed"], float), sy, _bias_cells(x).astype(float)], 1)
    ok = np.isfinite(v).all(1)
    st = None if x.get("stratum") is None else np.asarray(x["stratum"])[ok]
    return v[ok], np.asarray(x["cluster"])[ok], st


def score(v: dict[str, Any], metric: str | None = None) -> float:
    """An arm's headline score at a budget (lower is better): the mean error (row, twin) or, for "bias", the mean over
    (target, source level) cells of |mean signed deviation| there (_bias_stat); inf when nothing is finite
    (unreached)."""
    metric = metric or metric_of(v)
    if metric != "bias":
        e = np.asarray(v["error"], float)
        return float(np.nanmean(e)) if np.isfinite(e).any() else math.inf
    rows, _, _ = _bias_rows(v, None)
    return _bias_stat(rows) if len(rows) else math.inf


def diff_ci(
    x: dict[str, Any], y: dict[str, Any], metric: str, *, level: float, n_boot: int, seed: int
) -> dict[str, Any]:
    """score(x) - score(y) with a cluster-bootstrap CI at `level` on the pairs of x and y (at_budget entries over the
    same rows): row / twin: mean_ci of the paired error differences (small-G union included); bias: percentile
    interval of the population-bias difference (per (target, source level) cell, _bias_stat) over cluster resamples,
    the cells paired."""
    if metric != "bias":
        d = np.asarray(x["error"], float) - np.asarray(y["error"], float)
        return mean_ci(d, x["cluster"], strata=x.get("stratum"), level=level, n_boot=n_boot, seed=seed)
    return _bias_ci(*_bias_rows(x, y), level=level, n_boot=n_boot, seed=seed)


def _bias_ci(
    rows: np.ndarray, cl: np.ndarray, st: np.ndarray | None, *, level: float, n_boot: int, seed: int
) -> dict[str, Any]:
    """_bias_stat of the rows with its percentile interval over cluster resamples (within strata)."""
    if len(rows) < 2:
        return {"mean": None, "lo": None, "hi": None, "n": len(rows), "n_clusters": 0, "level": level}
    draws = stats.cluster_bootstrap(rows, cl, _bias_stat, n_boot, seed, strata=st)
    lo, hi = (float(q) for q in np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]))
    return {"mean": _bias_stat(rows), "lo": lo, "hi": hi, "n": len(rows), "n_clusters": len(np.unique(cl)),
            "level": level, "method": "bootstrap (population bias)"}  # fmt: skip


def paired_values(x: dict[str, Any], y: dict[str, Any]) -> np.ndarray:
    """Per (target, row) values whose mean is score(x) - score(y), for the sizing rules (superiority_rows,
    design_effect, n_for_ci_width): row / twin: the paired error differences; bias: the linearised population-bias
    difference (each arm's signed deviations times the sign of its bias in that (target, source level) cell), exact at
    the point estimate with equal finite rows per cell; nan where either value is."""
    if metric_of(x) != "bias":
        return np.asarray(x["error"], float) - np.asarray(y["error"], float)
    sx, sy, cell = np.asarray(x["signed"], float), np.asarray(y["signed"], float), _bias_cells(x)
    out = np.full(len(sx), math.nan)
    for h in np.unique(cell):
        sel = (cell == h) & np.isfinite(sx) & np.isfinite(sy)
        if sel.any():
            out[sel] = np.sign(sx[sel].mean()) * sx[sel] - np.sign(sy[sel].mean()) * sy[sel]
    return out


def score_ci(v: dict[str, Any], *, n_boot: int, seed: int, level: float = 0.95) -> dict[str, Any]:
    """An arm's headline score with its CI: mean_ci of the errors (row, twin) or the population bias (bias: the mean
    over (target, source level) cells of |mean signed deviation|)."""
    if metric_of(v) != "bias":
        return mean_ci(v["error"], v["cluster"], strata=v.get("stratum"), level=level, n_boot=n_boot, seed=seed)
    return _bias_ci(*_bias_rows(v, None), level=level, n_boot=n_boot, seed=seed)


def compare_metric(
    x: dict[str, Any],
    y: dict[str, Any],
    sesoi: float,
    *,
    steerable: bool | None = None,
    n_boot: int,
    seed: int,
) -> dict:
    """compare() under the entries' headline metric: row / twin = compare on the paired per-row errors; bias =
    stats.decide on cluster-bootstrap draws of the population-bias difference, per (target, source level) cell and
    averaged over the cells (_bias_stat; bootstrap interval only: the small-G t check needs a per-cluster mean; flagged
    when there are fewer than stats.SMALL_G clusters)."""
    metric = metric_of(x)
    if metric != "bias":
        return compare(x["error"], y["error"], x["cluster"], sesoi, strata=x.get("stratum"), steerable=steerable,
                       n_boot=n_boot, seed=seed)  # fmt: skip
    rows, cl, st = _bias_rows(x, y)
    if len(rows) < 2:
        return {"verdict": "n/a", "n": len(rows)}
    draws = stats.cluster_bootstrap(rows, cl, _bias_stat, n_boot, seed, strata=st)
    out = stats.decide(draws, sesoi, estimate=_bias_stat(rows), steerable=steerable)
    g = len(np.unique(cl))
    out.update(n=len(rows), n_clusters=g, n_cells=len(np.unique(rows[:, 2])),
               stat="population bias: mean over (target, source level) cells of |mean(x - b*)| - |mean(y - b*)|",
               ci_method="bootstrap" + (f" (G = {g} < {stats.SMALL_G}: no t check for this statistic)"
                                        if g < stats.SMALL_G else ""))  # fmt: skip
    return out


def _kl_axis(res: dict[str, Any], c: int | np.integer, axis: str) -> float:
    """Mean KL of condition c on the axis rows; rows an arm did not edit (nan: pipeline.mask_source) are left out.
    "collateral": the mean over the task, neutral and QA sets of their per-token KL over teacher-forced replies (res
    kl_coll_*: collateral_axis); nan when the run measured none. "collateral:<set>+<set>": the same over the named sets
    only (controls.vs_prompting_same_rows: the sets line and prompting both have)."""
    if axis == "collateral" or axis.startswith("collateral:"):
        sets = COLLATERAL_SETS if axis == "collateral" else tuple(axis.split(":", 1)[1].split("+"))
        return collateral_axis([res[f"kl_coll_{k}"][c] for k in sets if f"kl_coll_{k}" in res])
    kl = np.asarray(res["kl_neutral"][c] if axis == "neutral" else res["kl_task"][c], float)
    kl = kl[np.isfinite(kl)]
    return float(kl.mean()) if len(kl) else math.nan


def bracket(kl: Sequence[float], budget: float) -> tuple[str, int, int, float]:
    """(status, lo, hi, w) for reading a lambda grid (its KL made monotone) at `budget`: "unreached" below the first
    lambda's KL (lo = hi = -1: the grid says nothing there, so nothing is read toward the unsteered point), "capped"
    past the last lambda's KL (the last point), else "interpolated" with weight w on point hi. A grid without finite
    KL (no row edited) is "unreached" too."""
    k = np.maximum.accumulate(np.asarray(kl, float))
    if not np.isfinite(k).all() or budget < k[0]:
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
    """Template, bootstrap cluster and stratum of each (target, row) pair: the rows' own, tiled over T targets; also the
    row's source level ("level", dial (a) tests each source level apart) and twin family ("family", budget: "N" / "k",
    pipeline.confirm) where res has them."""
    cl = res.get("cluster", res["template"])
    return {
        "template": np.tile(res["template"], T),
        "cluster": np.tile(cl, T),
        "stratum": np.tile(res["stratum"], T) if "stratum" in res else None,
        **{k: np.tile(np.asarray(res[k]), T) for k in ("level", "family") if k in res},
    }


# headline()'s per-(condition, row) arrays that at_budget carries (signed_sib: the k-cut sibling's)
METRIC_KEYS = ("goal", "signed", "error_row", "signed_sib")
PAIR_UNITS = ("template", "cluster", "level", "family")  # per (target, row) pair units (_units_of), "stratum" apart


def at_budget(res: dict[str, Any], arm: str, budget: float, axis: str = "neutral") -> dict[str, Any]:
    """Per (target, row) error and value of `arm` at KL = budget: each row's error interpolated linearly between the
    two lambdas (> 0) whose mean KL brackets the budget. Below the smallest lambda's KL a target is "unreached": nan,
    never interpolated toward the unsteered point (`unreached` lists those targets; comparisons give no verdict).
    Past the largest lambda's KL: the largest lambda ("capped"). Prompting has one point per target, used whatever
    its KL ("within" or "over" the budget, "unknown" when it has no finite KL on `axis`); unsteered is lambda 0; the
    other POINT_ARMS (patch, ablate) are read at their one point like prompting (a ceiling, not damage-matched).
    `axis`: "collateral" (exp13's primary), "task" (the readout position on the task rows) or "neutral" (_kl_axis).
    `reached`: every target interpolated or within."""
    targets = sorted(set(res["target"].tolist()))
    n = len(res["template"])
    acc_all = res.get("acc_qa", np.zeros((len(res["arm"]), 0)))
    extra = [k for k in METRIC_KEYS if k in res]  # headline(): goal, signed, error_row
    errs, vals, accs, lam_at, status = [], [], [], {}, {}
    more: dict[str, list[np.ndarray]] = {k: [] for k in extra}
    for h in targets:
        if arm in POINT_ARMS:
            cs = np.flatnonzero((res["target"] == h) & (res["arm"] == arm))
            if len(cs) == 0:
                return {}
            errs.append(res["error"][cs[0]])
            vals.append(res["value"][cs[0]])
            accs.append(acc_all[cs[0]])
            for k in extra:
                more[k].append(res[k][cs[0]])
            lam = float(res["lam"][cs[0]])
            lam_at[h] = 0.0 if arm == "unsteered" else lam if arm != "prompting" and math.isfinite(lam) else None
            kl = _kl_axis(res, cs[0], axis)
            status[h] = "unknown" if not math.isfinite(kl) else "within" if kl <= budget else "over"
            continue
        cs = _grid(res, arm, h)
        if not cs:
            return {}
        st, lo, hi, w = bracket([_kl_axis(res, c, axis) for c in cs], budget)
        status[h] = st
        if st == "unreached":
            errs.append(np.full(n, math.nan))
            vals.append(np.full(n, math.nan))
            accs.append(np.full(acc_all.shape[1], math.nan))
            for k in extra:
                more[k].append(np.full(n, math.nan))
            lam_at[h] = None
            continue
        a, b = cs[lo], cs[hi]
        errs.append((1 - w) * res["error"][a] + w * res["error"][b])
        vals.append((1 - w) * res["value"][a] + w * res["value"][b])
        accs.append((1 - w) * acc_all[a] + w * acc_all[b])
        for k in extra:
            more[k].append((1 - w) * res[k][a] + w * res[k][b])
        lam_at[h] = float((1 - w) * res["lam"][a] + w * res["lam"][b])
    if "signed" in more and "error" in res and metric_of(res) != "row":  # |interpolated signed|, not interpolated |.|
        errs = [np.abs(x) for x in more["signed"]]
    return {
        "error": np.concatenate(errs),
        "value": np.concatenate(vals),
        "acc_qa": np.concatenate(accs),
        **{k: np.concatenate(v) for k, v in more.items()},
        "metric": metric_of(res),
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


def _efficacy(values: np.ndarray, B: np.ndarray, period: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Per-row numerator and denominator of contrast efficacy from readouts and target behaviours [targets, rows]:
    sum over targets of (e - e_row)^2 and of (b - b_row)^2, e = readout - b (wrapped with a period), _row = the mean
    over targets within the row; rows without every target read get nan."""
    e = values - B
    if period is not None:
        e = (e + period / 2) % period - period / 2
    ok = np.isfinite(e).all(0) & np.isfinite(B).all(0)
    num = ((e - e.mean(0)) ** 2).sum(0)
    den = ((B - B.mean(0)) ** 2).sum(0)
    return np.where(ok, num, np.nan), np.where(ok, den, np.nan)


def steerability(
    m: dict[str, dict],
    arms: Sequence[str],
    sesoi: float,
    *,
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Gate for "line enough": does steering track the held-out targets level by level? Contrast efficacy of each of
    `arms` at this budget over the targets in `m` it reaches (1 - sum (e - e_row)^2 / sum (b - b_row)^2, centred within
    each row: the pull every target shares cancels; 1 = readouts differ across targets as their behaviours do, 0 = no
    level-specific effect); steerable iff the better arm's lower 95% bound (cluster bootstrap of the ratio) exceeds 0.
    Targets an arm leaves unreached at this budget are left out (their nan readouts would blank every row); fewer than
    two reached targets: steerable None ("undetermined": the line side cannot stand). A rung with one target, or equal
    behaviours at the reached targets, leaves efficacy undefined: then the gate falls back to the error drop (unsteered
    error minus the better arm's error, lower 95% bound above the SESOI) and says which. No unsteered rows or no arm:
    not steerable."""
    if "unsteered" not in m or any(a not in m for a in arms):
        return {"steerable": False, "note": "no unsteered rows or arm at this budget"}
    targets = sorted(set(m[arms[0]]["target"].tolist()))
    T = len(targets)
    n = len(m[arms[0]]["target"]) // max(T, 1)
    eff: dict[str, Any] = {}
    reached: dict[str, list[float]] = {}
    flat = []
    for a in arms:
        keep = [i for i, h in enumerate(targets) if m[a]["status"].get(h) != "unreached"]
        reached[a] = [targets[i] for i in keep]
        if len(keep) < 2:
            continue
        tg = m[a]["target"]
        goal = m[a]["goal"] if "goal" in m[a] else target_values(table, tg, None if by is None else np.tile(by, T))
        B = np.asarray(goal, float).reshape(T, n)[keep]  # each row's own twin under the twin metric
        num, den = _efficacy(np.asarray(m[a]["value"], float).reshape(T, n)[keep], B, period)
        ok = np.isfinite(num) & np.isfinite(den)
        if not ok.any() or float(den[ok].sum()) <= 1e-12:
            flat.append(a)
            continue
        cl = np.asarray(m[a]["cluster"])[:n][ok]
        draws = stats.cluster_bootstrap(np.stack([num[ok], den[ok]], 1), cl, lambda v: 1 - v[:, 0].sum() / v[:, 1].sum(),
                                        n_boot, seed)  # fmt: skip
        lo, hi = (float(x) for x in np.quantile(draws, [0.025, 0.975]))
        eff[a] = {"efficacy": 1 - float(num[ok].sum() / den[ok].sum()), "lo": lo, "hi": hi, "n": int(ok.sum()),
                  "reached": reached[a]}  # fmt: skip
    if eff:
        best = max(eff, key=lambda a: eff[a]["efficacy"])
        return {"gate": "contrast efficacy", "best": best, "arms": eff, **eff[best], "steerable": eff[best]["lo"] > 0}
    if T >= 2 and not flat:
        best_reach = max(reached.values(), key=len)
        return {"gate": "contrast efficacy", "steerable": None, "reached": best_reach,
                "note": f"fewer than 2 of the {T} targets reached at this budget: undetermined"}  # fmt: skip

    best = min(arms, key=lambda a: score(m[a]))
    ci = diff_ci(m["unsteered"], m[best], metric_of(m[best]), level=0.95, n_boot=n_boot, seed=seed)
    why = "one target" if T < 2 else "equal behaviours at the reached targets"
    return {**ci, "gate": f"error drop (efficacy undefined: {why})", "best": best, "sesoi": sesoi,
            "steerable": ci["lo"] is not None and ci["lo"] > sesoi}  # fmt: skip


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
    st, lo, hi, w = bracket(kl, budget)
    if st == "unreached":
        return {"efficacy": math.nan, "lam": None, "status": st, "kl": kl}
    A = np.stack([(1 - w) * res["value"][g[lo]] + w * res["value"][g[hi]] for g in grids])  # [targets, rows]
    B = np.stack([np.asarray(res["goal"][g[lo]], float) if "goal" in res else
                  target_values(table, np.full(A.shape[1], h), res.get("by")) for g, h in zip(grids, targets, strict=True)])  # fmt: skip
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
    goal = (
        m["goal"] if "goal" in m else target_values(table, m["target"], np.tile(res["by"], T) if "by" in res else None)
    )
    want = goal - v0
    moved = m["value"] - v0
    if period is not None:
        want = (want + period / 2) % period - period / 2
        moved = (moved + period / 2) % period - period / 2
    ok = np.isfinite(want) & np.isfinite(moved) & (np.abs(want) > 1e-9) & (np.abs(moved) > 1e-9)
    return rate_ci(int(np.sum((want * moved < 0) & ok)), int(ok.sum()))


def _subset_pairs(v: dict[str, Any], h: float) -> dict[str, Any]:
    """An at_budget result restricted to the (target, row) pairs of target h (error, value, units, status)."""
    out = _pairs_where(v, np.asarray(v["target"]) == h)
    out["status"] = {t: st for t, st in v["status"].items() if t == h}
    out["unreached"] = [t for t in v["unreached"] if t == h]
    return out


def _pairs_where(v: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    """An at_budget result restricted to the (target, row) pairs in `keep` (every per-pair array; status and the QA
    readouts as they are)."""
    out = dict(v)
    for k in ("error", "value", "target", *PAIR_UNITS, *METRIC_KEYS):
        if k in v:
            out[k] = np.asarray(v[k])[keep]
    out["stratum"] = None if v.get("stratum") is None else np.asarray(v["stratum"])[keep]
    return out


def full_strength(res: dict[str, Any], arm: str) -> dict[str, Any]:
    """`arm` at its largest lambda (lam 1: the full edit, whatever its KL) at every target, in at_budget's layout
    (errors target-major with their units); {} when the arm is missing at some target."""
    targets = sorted(set(res["target"].tolist()))
    keys = ("error", "value", *[k for k in METRIC_KEYS if k in res])
    got: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for h in targets:
        cs = _grid(res, arm, h)
        if not cs:
            return {}
        for k in keys:
            got[k].append(res[k][cs[-1]])
    return {**{k: np.concatenate(v) for k, v in got.items()}, "lam": float(res["lam"][cs[-1]]),
            "target": np.repeat(targets, len(res["template"])), "metric": metric_of(res),
            **_units_of(res, len(targets))}  # fmt: skip


def precheck(res: dict[str, Any], bound: str, sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Edit-scope pre-check, read at lambda 1 (the full edit), not at a budget's lambda: the bound (the true
    target centroid in the curve's form) must move behaviour toward the target by more than the margin: lower 95%
    bound of mean(unsteered error - bound's error) > sesoi. If even the full true-centroid edit cannot, the edit (one
    layer, read position on) is too local for line vs curve to mean anything; a KL budget too small to reach that
    far is "unreached" instead, never "edit too local"."""
    full, zero = full_strength(res, bound), at_budget(res, "unsteered", 0.0)
    if not full or not zero:
        return {"ok": None, "note": f"no {bound} or unsteered arm"}
    ci = diff_ci(zero, full, metric_of(res), level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "bound": bound, "lam": full["lam"], "sesoi": sesoi, "ok": ci["lo"] is not None and ci["lo"] > sesoi}


def oracle_closes(m: dict[str, dict], bound: str, sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """At the MATCHED damage (this budget), the bound (the true target centroid in the curve's form) must close at least
    the margin of the gap the unsteered rows leave: lower 95% bound of score(unsteered) - score(bound) above `sesoi`;
    else the edit is too local at this damage for line vs curve to mean anything ("edit too local"). None without the
    arms or with the bound unreached."""
    if bound not in m or "unsteered" not in m or m[bound]["unreached"]:
        return {"ok": None, "note": f"no {bound} or unsteered arm reached at this budget"}
    ci = diff_ci(m["unsteered"], m[bound], metric_of(m[bound]), level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "bound": bound, "sesoi": sesoi, "ok": ci["lo"] is not None and ci["lo"] > sesoi}


def sensitivity(m: dict[str, dict], *, n_boot: int, seed: int) -> dict[str, Any]:
    """The in-rung sensitivity check: at this budget a deliberately mis-aimed edit must score worse than its
    target-aimed twin in the same edit form, by the interval (lower 95% bound of the score difference above 0): snap
    (the neighbouring training centroid) vs the oracle (the true target centroid), both in the curve's form. If it reads
    no worse, the metric cannot see a miss of a whole level step here: "blind" (ok False), and no line / curve verdict
    stands. ok None when an arm is missing or unreached (a check missing). Misaimed (affine aimed at that neighbouring
    training level) vs affine is reported under "line_aim" (LINE_AIM_LABEL), never gating: it asks whether the line's
    aim resolves a level step, a property of the line, not of the metric. The pairs against the curve ("seen") are
    reported, never gating (the curve's own aim is what the comparison tests)."""
    out: dict[str, Any] = {"pairs": {}, "line_aim": {}, "seen": {}}
    oks = []
    for block, pairs in (("pairs", SENSITIVITY), ("line_aim", LINE_AIM), ("seen", SENSITIVITY_SEEN)):
        for name, (x, y) in pairs.items():
            if x not in m or y not in m or m[x]["unreached"] or m[y]["unreached"]:
                out[block][name] = {"ok": None, "note": f"no {x} or {y} reached at this budget"}
            else:
                ci = diff_ci(m[x], m[y], metric_of(m[x]), level=0.95, n_boot=n_boot, seed=seed)
                out[block][name] = {**ci, "ok": ci["lo"] is not None and ci["lo"] > 0}
            if block == "pairs":
                oks.append(out[block][name]["ok"])
            if block == "line_aim":
                out[block][name]["measures"] = LINE_AIM_LABEL
    out["ok"] = False if False in oks else None if None in oks else True
    return out


def hits_target(m: dict[str, dict], arm: str, bound: str, sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Does the line hit the target? Non-inferiority of `arm` to the bound: the upper 95% (one-sided) bound of
    mean(arm error - bound error) below the margin. "line enough" without it means both arms miss alike."""
    if bound not in m or arm not in m:
        return {"ok": None, "note": f"no {bound} arm"}
    ci = diff_ci(m[arm], m[bound], metric_of(m[arm]), level=0.90, n_boot=n_boot, seed=seed)
    return {**ci, "bound": bound, "sesoi": sesoi, "ok": ci["hi"] is not None and ci["hi"] < sesoi}


LINE = ("line enough", "line better")  # the line side of a verdict (exp14 and Gate D count both)
BLIND = "metric blind"  # the in-rung sensitivity check failed (sensitivity), no line / curve verdict
AXES_DISAGREE = "axes disagree"  # collateral and readout-position KL give different verdicts (combine_axes)


def gate_verdict(
    c: dict,
    *,
    local: bool | None,
    between: bool | None,
    steerable: bool | None,
    hits: bool | None,
    strict: bool = False,
    closes: bool | None = True,
    sensitive: bool | None = True,
) -> str:
    """The verdict of a gated pair after its checks, in order: unreached / n/a stay (a KL budget below the grid); "no
    in-between target" (the held-out level's behaviour is not between its neighbours: analysis.in_between); "edit too
    local" (even the full oracle edit, lambda 1, cannot move behaviour by the margin; or the oracle does not close the
    margin of the gap at this matched damage, `closes` False: oracle_closes); "metric blind" (snap, the neighbouring
    training centroid, does not read worse than the oracle, `sensitive` False: sensitivity; the line side, "curve
    better" and "undetermined" alike); "not steerable" (no level-specific steering: replaces the line side and
    "undetermined"; steerable None, fewer than two targets reached: the line side becomes "undetermined: steerability
    undefined"); the line side ("line enough", "line better") also needs the line to hit the target ("both miss the
    target" otherwise; "undetermined: no oracle bound" without the bound). A missing in-between or edit-scope check
    (None: fewer than 2 rows at a level, no oracle arm) does not change the verdict, except with `strict` (confirmatory
    runs): then any result ("curve better", the line side, "undetermined") becomes "undetermined: check missing" (closes
    and sensitive default True: not checked)."""
    v = c.get("verdict", "n/a")
    if v in ("unreached", "n/a"):
        return v
    if between is False:
        return "no in-between target"
    if local is False or closes is False:
        return "edit too local"
    if sensitive is False and v in (*LINE, "curve better", "undetermined"):
        return BLIND
    if steerable is False and v in (*LINE, "undetermined"):
        return "not steerable"
    missing = between is None or local is None or closes is None or sensitive is None
    if strict and missing and v in (*LINE, "curve better", "undetermined"):
        return "undetermined: check missing"
    if steerable is None and v in LINE:
        return "undetermined: steerability undefined"
    if v in LINE and hits is not True:
        return "both miss the target" if hits is False else "undetermined: no oracle bound"
    return v


def kl_note(m: dict[str, dict], arms: Sequence[str]) -> str:
    """ "matched" when every arm's KL equals the budget at every target, else "within budget" (an arm capped at lam 1
    below the budget used less: the comparison is at most that KL, not matched)."""
    st = [s for a in arms if a in m for s in m[a]["status"].values()]
    if st and all(s == "full" for s in st):
        return "full strength (lambda 1, KL unmatched)"
    return "matched" if all(s in ("interpolated", "within") for s in st) else "within budget"


def _gated(
    m: dict[str, dict],
    name: str,
    sesoi: float,
    *,
    between: bool | None,
    pre: dict,
    steer_gate: dict,
    n_boot: int,
    seed: int,
    strict: bool = False,
    closes: dict | None = None,
    sens: dict | None = None,
) -> dict[str, Any]:
    """A gated pair on the pairs in m: paired decision under the headline metric (compare_metric), the pre-check `pre`
    (precheck, lambda 1), line-hits-target, the oracle_closes and sensitivity results when given (None: not checked),
    gated verdict (`strict`: gate_verdict's)."""
    x, y = COMPARISONS[name]
    below = sorted(set(m[x]["unreached"]) | set(m[y]["unreached"]))
    if below:
        return {"verdict": "unreached", "unreached_targets": below, "sesoi": sesoi, "steerability": steer_gate,
                "note": "the budget is below the smallest lambda's KL at these targets: no verdict"}  # fmt: skip
    c = compare_metric(m[x], m[y], sesoi, n_boot=n_boot, seed=seed)
    hits = hits_target(m, x, BOUND[name], sesoi, n_boot=n_boot, seed=seed)
    c.update(raw_verdict=c["verdict"], precheck=pre, hits_target=hits, in_between=between,
             steerability=steer_gate, kl=kl_note(m, (x, y)), metric=metric_of(m[x]))  # fmt: skip
    if closes is not None:
        c["oracle_closes"] = closes
    if sens is not None:
        c["sensitivity"] = {"ok": sens.get("ok")}
    c["verdict"] = gate_verdict(c, local=pre["ok"], between=between, steerable=steer_gate.get("steerable"),
                                hits=hits["ok"], strict=strict, closes=True if closes is None else closes.get("ok"),
                                sensitive=True if sens is None else sens.get("ok"))  # fmt: skip
    return c


def analyse_arms(
    res: dict[str, Any],
    *,
    budgets: dict[str, float],
    sesoi: float,
    table: dict,
    margins: dict[float, float] | None = None,
    in_between: dict[float, bool | None] | None = None,
    period: float | None = None,
    axis: str = "task",
    n_boot: int = 10_000,
    seed: int = 0,
    strict: bool = False,
    checks: bool = False,
    full: bool = False,
) -> dict[str, Any]:
    """Errors at each KL budget per arm and the decisions, under res's headline metric (headline(); "row" without it).
    Gated pairs (affine vs curve, the primary; its scope and source variants) get a verdict per target level
    (`per_level`, margin = margins[level], else sesoi) and pooled over the levels (`comparisons`, margin = sesoi), each
    behind: the edit-scope pre-check (the oracle moves behaviour by the margin at lambda 1), the in-between test
    (in_between[level], frozen by the pick; pooled: every level), the steerability gate (contrast efficacy over the
    targets) and, for "line enough", the line hitting the target (affine - oracle within the margin). `checks` (exp13):
    also the oracle closing the margin of the gap at this matched damage (oracle_closes, else "edit too local") and the
    in-rung sensitivity check (sensitivity: snap must read worse than the oracle, else "metric blind"; misaimed vs
    affine reported beside it, never gating), each pooled and per level. `full` (co-primary): the same at every arm's
    lambda 1 as by_budget["full_strength"] (KL unmatched). Other pairs are controls, pooled, labelled "<y> beats <x>" /
    "equivalent". Also: per arm the headline score with its CI ("error"), the per-row metric ("error_row", a labelled
    secondary) and the signed bias ("signed"); the primary pair under the per-row metric (secondary_row_metric); the
    share moved the wrong way, the distance to the prompting arm's readout on the same row (to_prompting), the KL note
    ("matched" / "within budget") and per-template estimates with leave-one-template-out verdicts of the primary pair
    (template_sensitivity). No multiplicity correction here (one primary comparison per run, so Holm over it is a
    no-op); exp14 corrects across rungs x models. `strict` (confirmatory runs): a missing in-between test (a level's
    None; pooled: any level's), edit-scope pre-check or (with checks) oracle-closes or sensitivity check blocks the
    result ("undetermined: check missing", gate_verdict). `axis`: the damage axis the budgets are read on (_kl_axis);
    exp13 runs this once per params.axes entry (collateral KL primary, the task rows' readout-position KL co-primary:
    combine_axes); the default "task" is the readout-position KL (exp01; the positive control re-read,
    pipeline.controls_at)."""
    out: dict[str, Any] = {"budgets": budgets, "sesoi": sesoi, "margins": margins or {}, "axis": axis,
                           "in_between": in_between or {}, "strict": strict, "metric": metric_of(res),
                           "by_budget": {}}  # fmt: skip
    T = len(set(res["target"].tolist()))
    qa_units = np.tile(res.get("qa_row", np.zeros(0)), T)
    levels = sorted(set(res["target"].tolist()))
    pre = {  # the edit-scope pre-check at lambda 1: one per gated pair and level, whatever the budget
        name: {"pooled": precheck(res, BOUND[name], sesoi, n_boot=n_boot, seed=seed),
               **{h: precheck(subset(res, [h]), BOUND[name], (margins or {}).get(h, sesoi), n_boot=n_boot, seed=seed)
                  for h in levels}}
        for name in GATED if all(a in set(res["arm"].tolist()) for a in COMPARISONS[name])
    }  # fmt: skip
    kw = {"res": res, "sesoi": sesoi, "table": table, "margins": margins or {}, "in_between": in_between,
          "period": period, "pre": pre, "qa_units": qa_units, "levels": levels, "n_boot": n_boot, "seed": seed,
          "strict": strict, "checks": checks}  # fmt: skip
    for bname, b in budgets.items():
        out["by_budget"][bname] = {"budget": b, **_budget_entry(arms_at(res, b, axis), **kw)}
    if full:
        out["by_budget"]["full_strength"] = {
            "budget": None,
            "lam": 1.0,
            **_budget_entry(arms_at(res, None, lam=1.0), **kw),
        }
    return out


def _budget_entry(
    m: dict[str, dict[str, Any]],
    *,
    res: dict[str, Any],
    sesoi: float,
    table: dict,
    margins: dict[float, float],
    in_between: dict[float, bool | None] | None,
    period: float | None,
    pre: dict[str, dict],
    qa_units: np.ndarray,
    levels: list[float],
    n_boot: int,
    seed: int,
    strict: bool,
    checks: bool,
) -> dict[str, Any]:
    """analyse_arms at one budget (or at lambda 1): the arms `m` (arms_at), every comparison, the checks."""
    by = res.get("by")
    entry: dict[str, Any] = {"arms": {}, "comparisons": {}, "per_level": {}}
    for a, v in m.items():
        entry["arms"][a] = {
            "error": score_ci(v, n_boot=n_boot, seed=seed),  # the headline score (metric) with its CI
            "reached": v["reached"],
            "status": v["status"],
            "kl": "matched" if v["reached"] else "within budget",
            "lam": v["lam"],
            "moved_wrong_way": worse_share(res, v, table, period),
            "qa_accuracy": mean_ci(v["acc_qa"], qa_units, n_boot=n_boot, seed=seed) if len(qa_units) else None,
        }
        if "error_row" in v:  # the per-row metric, a labelled secondary
            entry["arms"][a]["error_row"] = {
                "metric": "secondary: per-row |readout - mean real readout at the target| (the pre-review-6 metric)",
                **mean_ci(v["error_row"], v["cluster"], strata=v["stratum"], n_boot=n_boot, seed=seed),
            }
        if "signed" in v:  # the signed bias: mean(value - goal), goal = the twin's readout or the target behaviour
            entry["arms"][a]["signed"] = mean_ci(v["signed"], v["cluster"], strata=v["stratum"], n_boot=n_boot,
                                                 seed=seed)  # fmt: skip
        if "chosen" in v:
            entry["arms"][a]["chosen"] = v["chosen"]
        if "prompting" in m and a != "prompting":
            d = np.abs(v["value"] - m["prompting"]["value"])  # distance to the same row under the real prompt
            d = np.minimum(d, period - d) if period is not None else d
            entry["arms"][a]["to_prompting"] = mean_ci(d, v["cluster"], strata=v["stratum"], n_boot=n_boot, seed=seed)
        if "directions" in v:
            d = [x for x in v["directions"] if x is not None]
            entry["arms"][a]["directions"] = {"n": len(v["directions"]), "mean_error": v["directions"],
                                              "chosen": v["median_direction"],
                                              **({"min": min(d), "median": float(np.median(d)), "max": max(d)} if d else {})}  # fmt: skip
    sens: dict[Any, Any] = {}  # "pooled" and each level h -> sensitivity()
    if checks:
        sens["pooled"] = sensitivity(m, n_boot=n_boot, seed=seed)
        for h in levels:
            sens[h] = sensitivity({a: _subset_pairs(v, h) for a, v in m.items()}, n_boot=n_boot, seed=seed)
        entry["sensitivity"] = {"pooled": sens["pooled"], "per_level": {f"{h:g}": sens[h] for h in levels}}
    for name, (x, y) in COMPARISONS.items():
        if x not in m or y not in m:
            continue
        if name not in GATED:
            c = compare_metric(m[x], m[y], sesoi, n_boot=n_boot, seed=seed) if not (m[x]["unreached"] or m[y]["unreached"]) else {
                "verdict": "unreached", "unreached_targets": sorted(set(m[x]["unreached"]) | set(m[y]["unreached"]))}  # fmt: skip
            c["verdict"] = control_label(c["verdict"], x, y)
            entry["comparisons"][name] = c
            continue
        gate = steerability(m, (x, y), sesoi, table=table, by=by, period=period, n_boot=n_boot, seed=seed)
        ib = [(in_between or {}).get(h) for h in levels]
        between = None if not in_between else False if False in ib else None if strict and None in ib else True
        closes = oracle_closes(m, BOUND[name], sesoi, n_boot=n_boot, seed=seed) if checks else None
        entry["comparisons"][name] = _gated(m, name, sesoi, between=between, pre=pre[name]["pooled"],
                                            steer_gate=gate, n_boot=n_boot, seed=seed, strict=strict, closes=closes,
                                            sens=sens.get("pooled"))  # fmt: skip
        if name == "affine_vs_curve" and "affine_norm" in m:
            entry["comparisons"][name]["magnitude"] = magnitude(m, sesoi, n_boot=n_boot, seed=seed)
        for h in levels:
            sub = {a: _subset_pairs(v, h) for a, v in m.items()}
            mh = margins.get(h, sesoi)
            ch = oracle_closes(sub, BOUND[name], mh, n_boot=n_boot, seed=seed) if checks else None
            c = _gated(sub, name, mh, between=(in_between or {}).get(h), pre=pre[name][h], steer_gate=gate,
                       n_boot=n_boot, seed=seed, strict=strict, closes=ch, sens=sens.get(h))  # fmt: skip
            if name == "affine_vs_curve" and "affine_norm" in sub:
                c["magnitude"] = magnitude(sub, mh, n_boot=n_boot, seed=seed)
            entry["per_level"].setdefault(f"{h:g}", {})[name] = c
    if (
        "error_row" in m.get("affine", {})
        and "curve" in m
        and not (m["affine"]["unreached"] or m["curve"]["unreached"])
    ):
        a, c = m["affine"], m["curve"]
        entry["secondary_row_metric"] = {"affine_vs_curve": {
            "role": "secondary: the pre-review-6 per-row metric, never a verdict",
            **compare(a["error_row"], c["error_row"], a["cluster"], sesoi, strata=a["stratum"], n_boot=n_boot, seed=seed)}}  # fmt: skip
    entry["shuffled_check"] = shuffled_check(m, n_boot=n_boot, seed=seed)
    if entry["shuffled_check"]["ok"] is False:
        for block in (entry["comparisons"], *entry["per_level"].values()):
            for name in GATED:
                if block.get(name, {}).get("verdict") in RESULTS:
                    block[name]["verdict"] = "invalid: shuffled curve not worse"
    if "affine" in m and "curve" in m and not (m["affine"]["unreached"] or m["curve"]["unreached"]):
        entry["templates"] = template_sensitivity(m["affine"], m["curve"], sesoi, n_boot=min(n_boot, 2000), seed=seed)
    entry["prompting_minus_best"] = prompting_minus_best(m, n_boot=n_boot, seed=seed)
    return entry


RESULTS = (
    *LINE,
    "curve better",
    "undetermined",
    "both miss the target",
    "undetermined: no oracle bound",
    "undetermined: steerability undefined",
    "undetermined: check missing",
)


def shuffled_check(m: dict[str, dict], *, n_boot: int, seed: int) -> dict[str, Any]:
    """Sanity check of the curve (Method: the shuffled curve must lose): mean(curve_shuffled error - curve error) at
    this budget, lower 95% bound above 0. Failing it turns the gated pairs' results at this budget (the line side,
    "curve better", "undetermined", "both miss the target") into "invalid: shuffled curve not worse"; the gates'
    own verdicts (unreached, no in-between target, edit too local, not steerable) stay. No shuffled arm: ok None."""
    if "curve_shuffled" not in m or "curve" not in m:
        return {"ok": None, "note": "no curve_shuffled or curve arm"}
    ci = diff_ci(m["curve_shuffled"], m["curve"], metric_of(m["curve"]), level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "ok": ci["lo"] is not None and ci["lo"] > 0}


def label_discreteness(a: dict[str, Any], verdict: str | None) -> None:
    """Discreteness (exp12's Spokes-style test on dev rows) beside every curve verdict, never gating: each gated
    comparison gets "discreteness" and a display "label" ("curve better (discrete-like)"; other verdicts unchanged;
    "curve better (discrete-like; curve's gain is magnitude)" when magnitude() says so). `a` is changed in place; its
    "verdict" fields stay as they are (exp14 and its Holm read them)."""
    disc = verdict or "discreteness n/a"
    for entry in a["by_budget"].values():
        for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
            for name in GATED:
                c = block.get(name)
                if c is not None:
                    c["discreteness"] = disc
                    mag = (c.get("magnitude") or {}).get("note")
                    extra = f"; {mag}" if mag == MAGNITUDE["line enough"] else ""
                    c["label"] = (
                        f"{c['verdict']} ({disc}{extra})" if c.get("verdict") == "curve better" else c.get("verdict")
                    )


def magnitude(m: dict[str, dict], sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Descriptive (never changes a verdict): the headline decision (compare_metric at the same margin) applied to
    affine_norm vs the curve, read beside a "curve better" verdict of affine vs curve (label_discreteness, exp13 summary
    magnitude). affine_norm is the line with each row's norm scaled toward the target level's (steer.norm_fn):
    equivalent to the curve (TOST within the margin): "curve's gain is magnitude"; the curve beats it too: "the curve
    beats the norm-matched line" (the gain is direction); else "unresolved"; "n/a" without the arm."""
    if "affine_norm" not in m or "curve" not in m or m["affine_norm"]["unreached"] or m["curve"]["unreached"]:
        return {"note": "n/a: no affine_norm arm reached at this budget"}
    c = compare_metric(m["affine_norm"], m["curve"], sesoi, n_boot=n_boot, seed=seed)
    return {"note": MAGNITUDE.get(c["verdict"], "unresolved"), "affine_norm_vs_curve": c, "sesoi": sesoi,
            "role": "descriptive (review 7): is the curve's gain over the line the row norm?"}  # fmt: skip


def combine_axes(a: dict[str, Any], b: dict[str, Any], names: tuple[str, str] = ("collateral", "task")) -> dict:
    """The two damage axes: `a` (analyse_arms on the collateral-KL axis, primary) and `b` (on the readout-position-KL
    axis, co-primary) at the same budget names. A gated verdict (pooled or per level) stands only where both axes give
    the same one; otherwise it reads AXES_DISAGREE, the primary axis's verdict kept as "axis_verdict", never conclusive
    (exp14's sides do not list it). When the co-primary axis has no sampled verdict (an uncalibrated first-token proxy;
    the sampled check is drawn on the primary axis only: pipeline.sampled_axis), the primary axis's verdict stands
    alone, with axis_note "<co-primary> axis not sampled" (counted in primary_only); the primary axis without one (a
    run whose check was drawn on the co-primary axis) still reads SAMPLED_NOT_RUN. Every gated entry gets "by_axis".
    Budgets only `a` has (full_strength) are left as they are. `a` is changed in place; returns {axes, agree, disagree,
    primary_only} counts."""
    agree = disagree = primary_only = 0
    for bname, ea in a["by_budget"].items():
        eb = b["by_budget"].get(bname)
        if eb is None:
            continue
        pairs = [(ea["comparisons"], eb["comparisons"])]
        pairs += [(blk, eb.get("per_level", {}).get(h, {})) for h, blk in ea.get("per_level", {}).items()]
        for ba, bb in pairs:
            for name in GATED:
                ca, cb = ba.get(name), bb.get(name)
                if ca is None or cb is None:
                    continue
                va, vb = ca.get("verdict"), cb.get("verdict")
                ca["by_axis"] = {names[0]: va, names[1]: vb}
                if va == vb:
                    agree += 1
                elif vb == SAMPLED_NOT_RUN and va != SAMPLED_NOT_RUN:  # the co-primary axis was not sampled
                    ca["axis_note"] = f"{names[1]} axis not sampled"
                    primary_only += 1
                else:
                    ca.update(axis_verdict=va, verdict=SAMPLED_NOT_RUN if va == SAMPLED_NOT_RUN else AXES_DISAGREE)
                    disagree += 1
    return {"axes": list(names), "agree": agree, "disagree": disagree, "primary_only": primary_only}


def loo_curve(
    acts: np.ndarray,
    levels: np.ndarray,
    clusters: np.ndarray,
    *,
    k_pca: int,
    n_boot: int = 200,
    seed: int = 0,
    fit_kw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Is the curve fitting noise? Each INTERIOR training level q is left out in turn: steer.fit on the other training
    levels, q's centroid predicted by the curve (steer.target "curve": the line's step on u plus the natural spline off
    it) and by the line ("line_point": the same step, the centroids' mean off u), and both compared with q's real
    centroid: squared distances in the full space minus the centroid's own sampling noise (tr(cov) / n, shared by both).
    gain = d_line^2 - d_curve^2 > 0: the curve predicts the left-out level better; a spline through noise predicts it
    worse. Pooled: relative gain 1 - sum d_curve^2 / sum d_line^2 (noise-corrected), with a cluster-bootstrap 95%
    interval (n_boot resamples, every fit redone; clusters resampled within levels when each sits in one level).
    Descriptive, never gating. `fit_kw` = the run's fit rules (direction, curve, whitener; its halves split by
    `clusters`), so the curve tested is the curve steered with; per-row groups and nuisance are not resampled (the
    left-out centroid is a plain mean), so they are left out here."""
    X, q, cl = np.asarray(acts, float), np.asarray(levels, float), np.asarray(clusters)
    kw = {k: v for k, v in (fit_kw or {}).items() if k not in ROW_KW}
    lv = np.unique(q)
    inner = [float(x) for x in lv[1:-1]]
    if len(lv) < 4:  # leaving an interior level out must leave >= 3 levels for a spline that is not a line
        return {"skipped": f"{len(lv)} training levels: need >= 4 to leave an interior one out"}

    def parts(idx: np.ndarray) -> np.ndarray:
        """[I, 3]: d_line^2, d_curve^2, noise per left-out level (nan when a level is missing from the resample)."""
        Xi, qi, ci = X[idx], q[idx], cl[idx]
        out = np.full((len(inner), 3), math.nan)
        for j, h in enumerate(inner):
            at, keep = qi == h, qi != h
            if at.sum() < 2 or len(np.unique(qi[keep])) < 3:
                continue
            f = steer.fit(Xi[keep], qi[keep], k_pca=k_pca, n_act_pcs=0, clusters=ci[keep], seed=seed, **kw)
            mu = Xi[at].mean(0)
            noise = float(((Xi[at] - mu) ** 2).sum()) / (int(at.sum()) * (int(at.sum()) - 1))
            line, curve = steer.target(f, "line_point", h), steer.target(f, "curve", h)
            out[j] = [float(((line - mu) ** 2).sum()), float(((curve - mu) ** 2).sum()), noise]
        return out

    def rel(p: np.ndarray) -> float:
        ok = np.isfinite(p).all(1)
        dl, dc = (p[ok, 0] - p[ok, 2]).sum(), (p[ok, 1] - p[ok, 2]).sum()
        return float(1 - dc / dl) if ok.any() and dl > 0 else math.nan

    full = parts(np.arange(len(q)))
    _, cid = np.unique(cl, return_inverse=True)
    nested = all(len(np.unique(q[cid.ravel() == c])) == 1 for c in np.unique(cid))
    draws = stats.cluster_bootstrap(np.arange(len(q), dtype=float), cl, lambda v: rel(parts(v.astype(int))), n_boot,
                                    seed, strata=q if nested else None)  # fmt: skip
    draws = draws[np.isfinite(draws)]
    lo, hi = (float(x) for x in np.quantile(draws, [0.025, 0.975])) if len(draws) else (None, None)
    return {
        "per_level": {f"{h:g}": {"d_line2": float(full[j, 0]), "d_curve2": float(full[j, 1]), "noise": float(full[j, 2]),
                                 "gain": float(full[j, 0] - full[j, 1]),
                                 "relative_gain": float((full[j, 0] - full[j, 1]) / (full[j, 0] - full[j, 2]))
                                 if np.isfinite(full[j]).all() and full[j, 0] > full[j, 2] else None}
                      for j, h in enumerate(inner)},
        "relative_gain": rel(full),
        "lo": lo,
        "hi": hi,
        "n_boot": len(draws),
        "k_pca": k_pca,
        "fit": {"direction": kw.get("direction", "slope"), "curve": kw.get("curve", "crossfit"),
                "pc_space": "raw" if kw.get("whitener") is None else "spike_whitened"},
        "levels": [float(x) for x in lv],
        "left_out": inner,
        "resampled_within_levels": nested,
        "role": "descriptive: how much better the curve predicts left-out TRAINING levels than the line",
    }  # fmt: skip


def template_sensitivity(a: dict[str, Any], b: dict[str, Any], sesoi: float, *, n_boot: int, seed: int) -> dict:
    """Per-group estimates of mean(error_a - error_b) and the pooled verdict leaving each group out, the group being
    the stratum (budget: the template) or else the template; skipped with more than 30 groups (e.g. one record per
    template), where the bootstrap over clusters already carries that variation."""
    g = np.asarray(b["stratum"] if b.get("stratum") is not None else b["template"])
    groups = sorted(set(g.tolist()))
    if len(groups) < 2 or len(groups) > 30:
        return {"skipped": f"{len(groups)} groups"}

    def part(v: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:  # the pairs in `keep`, unstratified
        keys = [k for k in ("error", "value", "target", *PAIR_UNITS, *METRIC_KEYS) if k in v]
        return {**v, **{k: np.asarray(v[k])[keep] for k in keys}, "stratum": None}

    metric = metric_of(b)
    per = {str(k): diff_ci(part(a, g == k), part(b, g == k), metric, level=0.95, n_boot=n_boot, seed=seed)
           for k in groups}  # fmt: skip
    loo = {}
    for k in groups:
        c = compare_metric(part(a, g != k), part(b, g != k), sesoi, n_boot=n_boot, seed=seed)
        loo[str(k)] = {"estimate": c.get("estimate"), "ci90": c.get("ci90"), "verdict": c["verdict"]}
    return {"group": "stratum" if b.get("stratum") is not None else "template", "per_group": per, "leave_one_out": loo}


def random_dirs(res: dict[str, Any]) -> list[str]:
    """The random arm's directions in `res` (random_0, random_1, ...; random_pc_0 .. are not among them)."""
    dirs = (a for a in set(res["arm"].tolist()) if a.startswith("random_") and a[7:].isdigit())
    return sorted(dirs, key=lambda a: int(a[7:]))


def median_arm(ms: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The random arm from its directions at one budget: the median DIRECTION by mean error over its (target, row)
    pairs, a direction that some real edit achieves (the per-row median over directions would be a composite about 8%
    below a typical direction). A direction unreached at any target ranks last; with an even count the lower of the two
    middle directions (the stricter control for affine). `median_direction` is its index."""
    means = [score(m) if np.isfinite(m["error"]).any() else None for m in ms]
    rank = sorted(range(len(ms)), key=lambda k: (bool(ms[k]["unreached"]) or means[k] is None, means[k] or 0.0, k))
    k = rank[(len(ms) - 1) // 2]
    return {**ms[k], "directions": means, "median_direction": k}


def best_part(ms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """An arm from its parts at one budget (PARTS; snap = snap_lo, snap_hi): per target, the part with the lower mean
    error (unreached counts as worse). A best-case bound: the part is chosen on the rows it is scored on; `chosen`
    names it per target."""
    first = next(iter(ms.values()))

    def mean_error(m: dict[str, Any], h: float) -> float:
        return score(_subset_pairs(m, h))

    keys = ("error", "value", *[x for x in METRIC_KEYS if x in first])
    chosen = {h: min(ms, key=lambda a: mean_error(ms[a], h)) for h in first["status"]}
    out = {**first, **{k: first[k].copy() for k in (*keys, "acc_qa")}}
    k = len(first["acc_qa"]) // max(1, len(chosen))
    for i, (h, a) in enumerate(chosen.items()):  # status keys are in target order, like the QA blocks
        sel = first["target"] == h
        for key in keys:
            out[key][sel] = ms[a][key][sel]
        out["acc_qa"][i * k : (i + 1) * k] = ms[a]["acc_qa"][i * k : (i + 1) * k]
    status = {h: ms[a]["status"][h] for h, a in chosen.items()}
    return {
        **out,
        "status": status,
        "lam": {h: ms[a]["lam"][h] for h, a in chosen.items()},
        "reached": all(st in ("interpolated", "within") for st in status.values()),
        "unreached": [h for h, st in status.items() if st == "unreached"],
        "chosen": chosen,
    }


def at_lam(res: dict[str, Any], arm: str, lam: float = 1.0) -> dict[str, Any]:
    """`arm` at one lambda at every target (full strength, lambda 1, KL unmatched), in at_budget's layout with status
    "full"; prompting, unsteered and the other POINT_ARMS as at_budget (their one point); {} when the arm has no
    condition at `lam` at some target (a random direction whose calibration dropped lambda 1)."""
    if arm in POINT_ARMS:
        v = at_budget(res, arm, 0.0, "task")
        return {**v, "status": {h: "full" for h in v["status"]}, "reached": True} if v else v
    targets = sorted(set(res["target"].tolist()))
    lams = np.asarray(res["lam"], float)
    picks = []
    for h in targets:
        cs = np.flatnonzero((res["arm"] == arm) & (res["target"] == h) & np.isclose(lams, lam))
        if len(cs) == 0:
            return {}
        picks.append(int(cs[0]))
    keys = ("error", "value", *[k for k in METRIC_KEYS if k in res])
    acc_all = res.get("acc_qa", np.zeros((len(res["arm"]), 0)))
    return {**{k: np.concatenate([res[k][c] for c in picks]) for k in keys},
            "acc_qa": np.concatenate([acc_all[c] for c in picks]), "metric": metric_of(res),
            "lam": {h: float(lam) for h in targets}, "status": {h: "full" for h in targets}, "reached": True,
            "unreached": [], "target": np.repeat(targets, len(res["template"])),
            **_units_of(res, len(targets))}  # fmt: skip


FOREIGN_AXIS = "task"  # the axis the foreign arms' lambda grid is calibrated on (exp12 params.kl_axis, its default)


def at_kl_per_target(res: dict[str, Any], arm: str, budgets: dict[float, float], axis: str) -> dict[str, Any]:
    """at_budget of `arm` with each target read at its own budget (budgets {target: KL} on `axis`), in at_budget's
    layout; {} when the arm is missing at some target."""
    targets = sorted(set(res["target"].tolist()))
    parts = {h: at_budget(res, arm, budgets[h], axis) for h in targets}
    if not all(parts.values()):
        return {}
    first = parts[targets[0]]
    keys = [k for k in ("error", "value", "target", *PAIR_UNITS, *METRIC_KEYS) if k in first]
    if first.get("stratum") is not None:
        keys.append("stratum")
    out = dict(first)
    for k in keys:
        out[k] = np.concatenate([np.asarray(parts[h][k])[np.asarray(parts[h]["target"]) == h] for h in targets])
    q = len(first["acc_qa"]) // max(len(targets), 1)
    out["acc_qa"] = np.concatenate([parts[h]["acc_qa"][i * q : (i + 1) * q] for i, h in enumerate(targets)])
    out["lam"] = {h: parts[h]["lam"][h] for h in targets}
    out["status"] = {h: parts[h]["status"][h] for h in targets}
    out["reached"] = all(s in ("interpolated", "within") for s in out["status"].values())
    out["unreached"] = [h for h, s in out["status"].items() if s == "unreached"]
    out["budgets"] = {f"{h:g}": float(b) for h, b in budgets.items()}
    return out


def _line_kl(res: dict[str, Any], lam: float, axis: str) -> dict[float, float] | None:
    """The line's (affine) mean KL on `axis` at `lam` per target; None when it lacks a condition or a finite KL."""
    out = {}
    for h in sorted(set(res["target"].tolist())):
        cs = np.flatnonzero((res["arm"] == "affine") & (res["target"] == h) & np.isclose(np.asarray(res["lam"], float),
                                                                                           lam))  # fmt: skip
        kl = _kl_axis(res, cs[0], axis) if len(cs) else math.nan
        if not math.isfinite(kl):
            return None
        out[h] = kl
    return out


def arms_at(
    res: dict[str, Any], budget: float | None, axis: str = "neutral", *, lam: float | None = None,
    foreign_axis: str = FOREIGN_AXIS,
) -> dict[str, dict[str, Any]]:  # fmt: skip
    """at_budget of every arm present in `res` (ARMS order; "random" = median_arm of its directions, an arm with
    PARTS = best_part of them), arms without conditions left out; with `lam`, at_lam instead (full strength). The
    foreign arms (FOREIGN_ARMS: numeral, outconf, on a lambda grid calibrated like random_pc) are matched to the line's
    damage: at `lam`, each target read at the line's mean KL there on `foreign_axis` (at_kl_per_target; at_lam when the
    line has no finite KL); at a budget, at that budget like every arm."""
    present, dirs = set(res["arm"].tolist()), random_dirs(res)
    line_kl = _line_kl(res, lam, foreign_axis) if lam is not None and set(FOREIGN_ARMS) & present else None

    def at(a: str) -> dict[str, Any]:
        if lam is not None and a in FOREIGN_ARMS and line_kl is not None:
            return at_kl_per_target(res, a, line_kl, foreign_axis)
        if lam is not None:
            return at_lam(res, a, lam)
        assert budget is not None, "arms_at needs a budget or a lambda"
        return at_budget(res, a, budget, axis)

    m = {}
    for a in ARMS:
        if a == "random" and dirs:
            got = [v for v in (at(d) for d in dirs) if v]
            if got:
                m[a] = median_arm(got)
        elif a in PARTS and set(PARTS[a]) <= present:
            m[a] = best_part({x: at(x) for x in PARTS[a]})
        elif a in present:
            m[a] = at(a)
    return {a: v for a, v in m.items() if v}


def control_label(verdict: str, x: str, y: str) -> str:
    """stats.decide's line-vs-curve words for a control comparison of x with y (diff = error_x - error_y)."""
    return {"line enough": "equivalent", "curve better": f"{y} beats {x}", "line better": f"{x} beats {y}"}.get(
        verdict, verdict
    )


def prompting_minus_best(m: dict[str, dict[str, Any]], *, n_boot: int, seed: int) -> dict[str, Any] | None:
    """Per (target, row) pair, the prompting arm's error minus that of the steering arm (STEERING) with the lowest mean
    error at this budget, with its cluster CI (mean_ci); None without a prompting arm or a reached steering arm."""
    arms = [a for a in STEERING if a in m and np.isfinite(m[a]["error"]).any()]
    if "prompting" not in m or not arms:
        return None
    best = min(arms, key=lambda a: score(m[a]))
    return {"best": best, **diff_ci(m["prompting"], m[best], metric_of(m[best]), level=0.95, n_boot=n_boot, seed=seed)}


# the dial headline ("dials or switches": can one direction set a held-out in-between level?)
HITS, MISSES, ALREADY = "line hits the target", "line misses the target", "undetermined: unsteered rows already on it"
VS_PROMPTING = {"curve better": "steering beats prompting", "line better": "prompting beats steering",
                "line enough": "steering and prompting equivalent"}  # stats.decide on prompting - affine  # fmt: skip
# dial (a) as a hit test: one TOST per SOURCE level (the training level a steered row comes from), three answers per arm
# and target (HIT / MISS / UNDETERMINED); the level answers beside HITS, MISSES and ALREADY
HIT, MISS, UNDETERMINED = "hit", "miss", "undetermined"
UNDERPOWERED = "undetermined: a source level neither on nor clearly off the target (underpowered or borderline)"
NO_SOURCE = "undetermined: no source level has enough rows (dial_min_rows)"
NOT_OFF = "undetermined: unsteered rows not shown off the target"
DIAL_BLIND = "dial blind: a known-bad arm (snap or misaimed) hits the target too"
NO_BETWEEN = "no in-between target (dial not reported)"
BETWEEN_MISSING = "undetermined: in-between test missing"
CHECK_MISSING = "undetermined: known-bad arm missing"
KNOWN_BAD = ("snap", "misaimed")  # aimed at the neighbouring training level: a hit test they pass cannot see a miss
DIAL_MIN_ROWS = 10  # rows a source level needs for its own TOST (exp13 params.dial_min_rows); fewer: left out
# the budget task: the k-family's rows scored against their k-cut siblings (N kept) beside their rewrite twins
STATED_NUMBER = "sets the stated number, not calls left"
CALLS_LEFT = "sets calls left (the rewrite twin and the k-cut sibling alike)"


def on_target(
    v: dict[str, Any],
    h: float,
    margin: float,
    *,
    n_boot: int,
    seed: int,
    min_rows: int = DIAL_MIN_ROWS,
    n_cells: int = 1,
    key: str = "signed",
) -> dict[str, Any]:
    """Dial (a) for one arm at target h: does EVERY source level land on it? The rows steered to h come from training
    levels below and above it, so their signed deviations (headline(): value - the row's twin, or - b* for "bias", whose
    mean is the population bias; `key` "signed_sib": the k-cut sibling) cancel in one pooled mean: a line at lambda ~0.4
    passed at r = 5 with rows from r = 1 still ~2.4 levels short. Per source level q with at least `min_rows` finite
    rows, one cluster bootstrap (small-G union) of the mean signed deviation: "hit" iff its 90% interval lies inside
    (-margin, margin) (TOST), "miss" iff its interval at 1 - 0.10 / n_cells (Bonferroni over the dial's `n_cells`
    (target, source) cells) lies wholly outside, else "undetermined" (underpowered: never a miss). The arm's answer at
    h: "hit" iff every tested source level hits, "miss" iff any misses, else "undetermined" (also with no source level
    tested). Source levels with fewer rows are left out of the answer (the pre-registered rule) and listed in
    `left_out`. Beside it: the share of rows within +-margin of their own goal (within_margin_share, descriptive) and the
    pooled test (pooled_over_sources, descriptive: its deviations can cancel). answer None when the arm leaves h
    unreached. p-values (stats.tost_pvalues on the same draws): per source level p_lower (H0: mean <= -margin),
    p_upper (H0: mean >= margin) and p (TOST, the larger); the arm's `p` = the largest over its tested source levels
    (intersection-union: "hit" needs every one), None with none tested."""
    if h in v["unreached"] or key not in v:
        return {"answer": None, "note": "unreached at this budget" if h in v["unreached"] else f"no {key}"}
    s = _subset_pairs(v, h)
    d = np.asarray(s[key], float)
    ok = np.isfinite(d)
    src = np.asarray(s["level"], float) if "level" in s else np.zeros(len(d))
    cl, st = np.asarray(s["cluster"]), None if s.get("stratum") is None else np.asarray(s["stratum"])
    miss_level = 1 - 0.10 / max(int(n_cells), 1)
    per: dict[str, Any] = {}
    for q in sorted({float(x) for x in src[ok]}):
        sel = ok & (src == q)
        if sel.sum() < min_rows:
            per[f"{q:g}"] = {"answer": f"left out: {int(sel.sum())} < {min_rows} rows", "n": int(sel.sum())}
            continue
        x, c = d[sel], cl[sel]
        draws = stats.cluster_bootstrap(x, c, np.mean, n_boot, seed, strata=None if st is None else st[sel])
        hit = stats.small_g_ci(np.quantile(draws, [0.05, 0.95]), x, c, 0.90)
        far = stats.small_g_ci(np.quantile(draws, [(1 - miss_level) / 2, (1 + miss_level) / 2]), x, c, miss_level)
        (lo, hi), (flo, fhi) = hit["ci"], far["ci"]
        ans = HIT if -margin < lo and hi < margin else MISS if flo > margin or fhi < -margin else UNDETERMINED
        pv = stats.tost_pvalues(draws, margin, x, c)
        per[f"{q:g}"] = {"answer": ans, "mean": float(x.mean()), "ci90": [lo, hi], "ci_miss": [flo, fhi],
                         "n": int(sel.sum()), "n_clusters": hit["n_clusters"], "method": hit["method"],
                         "se": float(np.std(draws, ddof=1)) if len(draws) > 1 else math.nan,
                         "p": pv["p"], "p_lower": pv["p_lower"], "p_upper": pv["p_upper"]}  # fmt: skip
    tested = [r["answer"] for r in per.values() if r["answer"] in (HIT, MISS, UNDETERMINED)]
    answer = MISS if MISS in tested else HIT if tested and all(a == HIT for a in tested) else UNDETERMINED
    ps = [r["p"] for r in per.values() if "p" in r]
    left = [q for q, r in per.items() if r["answer"] not in (HIT, MISS, UNDETERMINED)]
    pooled = mean_ci(d, cl, strata=st, level=0.90, n_boot=n_boot, seed=seed)
    old = pooled["lo"] is not None and stats.tost((pooled["lo"], pooled["hi"]), margin) == "equivalent"
    share = mean_ci((np.abs(d[ok]) < margin).astype(float), cl[ok], n_boot=n_boot, seed=seed) if ok.any() else None
    return {"answer": answer, "margin": margin, "per_source": per, "miss_level": miss_level, "min_rows": min_rows,
            "left_out": left, "n_tested": len(tested), "within_margin_share": share, "p": max(ps) if ps else None,
            "pooled_over_sources": {**pooled, "hits": bool(old), "role": "descriptive: the review-8 test, one mean "
                                    "over every source level (their deviations can cancel)"}}  # fmt: skip


def _cells(v: dict[str, Any], targets: Sequence[float], min_rows: int, key: str) -> int:
    """The (target, source level) cells of an arm with at least min_rows finite rows (on_target's Bonferroni count)."""
    n = 0
    for h in targets:
        if h in v["unreached"] or key not in v:
            continue
        s = _subset_pairs(v, h)
        d = np.isfinite(np.asarray(s[key], float))
        src = np.asarray(s["level"], float) if "level" in s else np.zeros(len(d))
        n += sum(int((d & (src == q)).sum() >= min_rows) for q in np.unique(src[d]))
    return n


def dial_hits(
    m: dict[str, dict],
    *,
    sesoi: float,
    margins: dict[float, float] | None = None,
    in_between: dict[float, bool | None] | None = None,
    min_rows: int = DIAL_MIN_ROWS,
    strict: bool = False,
    n_boot: int,
    seed: int,
    key: str = "signed",
    n_cells: int | None = None,
    view: str | None = None,
) -> dict[str, Any]:
    """Dial (a): does the line hit each held-out target? Per level h, reported only where the in-between test passed
    (`in_between` [h] False: NO_BETWEEN; None with `strict`: BETWEEN_MISSING; no dict given: not checked): on_target of
    affine within the level's margin X, beside the unsteered rows (which must MISS at every source level where the line
    hits: a hit by rows left alone is vacuous, ALREADY where they hit at one; else NOT_OFF), the oracle (ceiling,
    descriptive) and the known-bad arms (KNOWN_BAD: snap, misaimed, aimed at the neighbouring training level), which
    must NOT hit, else DIAL_BLIND (missing with `strict`: CHECK_MISSING). Level answer: HITS, MISSES, UNDERPOWERED (the
    line undetermined), NO_SOURCE (no source level with min_rows rows) or one of those; a hit with source levels left
    out (fewer than min_rows rows) names them, "line hits the target (sources 1, 3 left out: < 10 rows)" (is_hits), and
    the level's `left_out` lists them. Pooled: HITS iff every level hits (intersection-union, no correction; `left_out`
    per level beside it), else MISSES if any level misses, else DIAL_BLIND / NO_BETWEEN if a level reads so, else
    "undetermined". `n_cells` overrides the Bonferroni count of every arm's miss intervals but the unsteered rows' (the
    coherent setting: every (view, level, source) cell of every gating view, coherent()): it guards the misses that
    make a negative reading (the line's MISS, the oracle's behind a weak edit); the unsteered rows' miss is one leg of
    the intersection-union behind a hit, which needs no correction, so it keeps its own count, as without the override
    (a 50-cell count left the guard without power in the coherent worlds); `view` labels the readout the block reads
    (None: the action, params.readout). Each level's `p` is the line's TOST p there (on_target: the largest over its
    tested source levels; None when the line was not tested), the pooled `p` the largest over the levels (1 for a level
    without one). The foreign known-bad arms (FOREIGN_ARMS: numeral, outconf; tasks A and B) get the same hit test
    against the same goals, reported per level in `foreign` ({arm: answer}); they never change the dial's answer
    (coherent() reads them: a numeral hit relabels the claim, an outconf hit makes the view's hit not specific)."""
    if "affine" not in m:
        return {"answer": "undetermined", "note": "no affine arm at this budget", "per_level": {}, "view": view,
                "p": None}  # fmt: skip
    targets = sorted(m["affine"]["status"])
    arms = [a for a in ("affine", "unsteered", "oracle", *KNOWN_BAD, *FOREIGN_ARMS) if a in m]
    per: dict[str, Any] = {}
    for h in targets:
        X = (margins or {}).get(h, sesoi)
        row: dict[str, Any] = {"margin": X, "p": None}
        ib = None if in_between is None else in_between.get(h)
        if ib is False or (ib is None and in_between is not None and strict):
            row["answer"] = NO_BETWEEN if ib is False else BETWEEN_MISSING
            per[f"{h:g}"] = row
            continue
        for a in arms:
            nc = _cells(m[a], targets, min_rows, key) if n_cells is None or a == "unsteered" else n_cells
            row[a] = on_target(m[a], h, X, n_boot=n_boot, seed=seed, min_rows=min_rows, key=key, n_cells=nc)
        row["p"] = row["affine"].get("p")
        line, floor = row["affine"]["answer"], (row.get("unsteered") or {}).get("answer")
        bad = {a: (row.get(a) or {}).get("answer") for a in KNOWN_BAD}
        row["known_bad"] = bad
        row["foreign"] = {a: (row.get(a) or {}).get("answer") for a in FOREIGN_ARMS if a in m}  # must not hit
        row["left_out"] = left = row["affine"].get("left_out", [])
        hit_src = [q for q, r in row["affine"].get("per_source", {}).items() if r["answer"] == HIT]
        off = {q: ((row.get("unsteered") or {}).get("per_source", {}).get(q) or {}).get("answer") for q in hit_src}
        row["unsteered_where_line_hits"] = off  # each must be a miss
        if line is None:
            ans = "undetermined: unreached"
        elif line != HIT:
            ans = MISSES if line == MISS else NO_SOURCE if not row["affine"].get("n_tested") else UNDERPOWERED
        elif floor is None:
            ans = "undetermined: no unsteered rows"
        elif any(a != MISS for a in off.values()):
            ans = ALREADY if HIT in off.values() else NOT_OFF
        elif HIT in bad.values():
            ans = DIAL_BLIND
        elif strict and None in bad.values():
            ans = CHECK_MISSING
        else:
            plural = "s" if len(left) > 1 else ""
            ans = f"{HITS} (source{plural} {', '.join(left)} left out: < {min_rows} rows)" if left else HITS
        row["answer"] = ans
        per[f"{h:g}"] = row
    left_out = {h: r["left_out"] for h, r in per.items() if r.get("left_out")}
    pooled_p = max((1.0 if r.get("p") is None else float(r["p"]) for r in per.values()), default=None)
    return {"answer": _pooled_dial([r["answer"] for r in per.values()]), "per_level": per, "min_rows": min_rows,
            "view": view, "p": pooled_p, **({"n_cells": n_cells} if n_cells is not None else {}),
            "left_out": left_out, "goal": key, "rule": "per held-out level (where the in-between test passed): a TOST "
            "per source level of the line's mean signed deviation from each row's own goal (twin or b*), 90% CI inside "
            "+-X, every source level with >= min_rows rows must hit (fewer: left out and listed; none with enough: "
            "undetermined); a source level misses when its Bonferroni interval lies outside; the unsteered rows must "
            "miss at every source level where the line hits; snap and misaimed must not hit; pooled = every level"}  # fmt: skip


def is_hits(answer: Any) -> bool:
    """A dial (a) level or pooled answer that is a hit: HITS, also with its left-out source levels named."""
    return isinstance(answer, str) and (answer == HITS or answer.startswith(HITS + " ("))


def _pooled_dial(answers: list[str]) -> str:
    """dial (a) pooled over the levels' answers (dial_hits)."""
    if answers and all(is_hits(a) for a in answers):
        return HITS
    for a in (MISSES, DIAL_BLIND, NO_BETWEEN, AXES_DISAGREE):
        if a in answers:
            return a
    return "undetermined"


def dial_answer(pooled: str) -> str:
    """The dial's one-line answer from (a)'s pooled answer ("dial:" only for a hit; explanation() reads the rest)."""
    if is_hits(pooled):
        return "dial: the line sets every held-out level"
    if pooled == MISSES:
        return "no dial: the line misses a held-out target (see the explanation block)"
    if pooled == NO_BETWEEN:
        return "no dial reported: a held-out level has no in-between target"
    if pooled == DIAL_BLIND:
        return "dial blind: snap or the misaimed line hits a held-out target too, so a hit there says nothing"
    return f"dial undetermined: {pooled} (see the explanation block)"


def dial_families(m: dict[str, dict], **kw: Any) -> dict[str, Any]:
    """The budget task's dial (a) per twin family (the rows' "family": "N" keeps calls made and rewrites the budget, "k"
    keeps N and cuts the transcript) and, for the k-family, against each row's k-cut sibling from the harvest
    ("signed_sib": N kept, cut to the target) beside its rewrite twin. calls_left: STATED_NUMBER when the line hits the
    k-family's rewrite twins but misses their siblings (it moves the number in the system prompt, not the calls left),
    CALLS_LEFT when it hits both. {} with fewer than two families (other tasks)."""
    fam = m.get("affine", {}).get("family")
    names = sorted({str(f) for f in np.asarray(fam).tolist()} - {""}) if fam is not None else []
    if len(names) < 2:
        return {}

    def only(f: str) -> dict[str, dict]:
        return {a: _pairs_where(v, np.asarray(v["family"]) == f) for a, v in m.items() if "family" in v}

    out: dict[str, Any] = {f: {"hits_target": dial_hits(only(f), **kw), "goal": "rewrite twin"} for f in names}
    if "k" in names and "signed_sib" in m["affine"]:
        out["k_sibling"] = {"hits_target": dial_hits(only("k"), key="signed_sib", **kw),
                            "goal": "k-cut sibling: the same base, N kept, cut after N - r* calls (the harvest's)"}  # fmt: skip
        out["calls_left"] = calls_left(out["k"]["hits_target"], out["k_sibling"]["hits_target"])
    return out


def calls_left(twin: dict[str, Any], sib: dict[str, Any]) -> dict[str, Any]:
    """The k-family's dial (a) on its rewrite twins vs on its k-cut siblings, pooled and per level."""

    def read(a: str | None, b: str | None) -> str:
        if not is_hits(a):
            return f"not read: the line does not hit the k-family's rewrite twins ({a})"
        return STATED_NUMBER if b == MISSES else CALLS_LEFT if is_hits(b) else f"undetermined: the siblings read {b}"

    levels = twin.get("per_level", {})
    return {"answer": read(twin.get("answer"), sib.get("answer")),
            "per_level": {h: {"answer": read(r.get("answer"), sib.get("per_level", {}).get(h, {}).get("answer"))}
                          for h, r in levels.items()}}  # fmt: skip


def dial(
    m: dict[str, dict],
    *,
    sesoi: float,
    margins: dict[float, float] | None = None,
    in_between: dict[float, bool | None] | None = None,
    min_rows: int = DIAL_MIN_ROWS,
    strict: bool = False,
    n_boot: int,
    seed: int,
    n_cells: int | None = None,
    view: str | None = None,
) -> dict[str, Any]:
    """The dial headline at one budget (exp13: the primary budget, i.e. the matched damage), in order: (a) does the line
    hit each held-out target? dial_hits: a hit test per source level, three-valued, behind the in-between test, with
    snap and the misaimed line as known-bad arms that must not hit (by_family: the same per budget twin family and
    against the k-family's k-cut siblings, dial_families). (b) line vs prompting (does steering beat just telling the
    model?): stats.decide on score(prompting) - score(affine) at the pooled margin (VS_PROMPTING), with the prompting
    arm's KL status; (c) line vs oracle (the headroom left): score(affine) - score(oracle), 90% interval, within_margin
    iff its upper bound is below the margin (hits_target's rule). Descriptive of the line alone: no line-vs-curve
    verdict changes. `n_cells` and `view`: dial_hits' (the coherent setting reads one dial per readout view)."""
    if "affine" not in m:
        return {"note": "no affine arm at this budget"}
    kw = {"sesoi": sesoi, "margins": margins, "in_between": in_between, "min_rows": min_rows, "strict": strict,
          "n_boot": n_boot, "seed": seed, "n_cells": n_cells, "view": view}  # fmt: skip
    out: dict[str, Any] = {"hits_target": dial_hits(m, **kw)}
    fam = dial_families(m, **kw)
    if fam:
        out["by_family"] = fam
    if "prompting" in m and not m["prompting"]["unreached"] and not m["affine"]["unreached"]:
        c = compare_metric(m["prompting"], m["affine"], sesoi, n_boot=n_boot, seed=seed)
        out["vs_prompting"] = {"answer": VS_PROMPTING.get(c["verdict"], "undetermined"), "prompting_kl": m["prompting"][
            "status"], "diff": "score(prompting) - score(affine)", **{k: c.get(k) for k in (
                "verdict", "estimate", "ci90", "ci95", "n", "n_clusters")}}  # fmt: skip
    else:
        out["vs_prompting"] = {"answer": "n/a: no prompting arm reached at this budget"}
    if "oracle" in m and not m["oracle"]["unreached"] and not m["affine"]["unreached"]:
        ci = diff_ci(m["affine"], m["oracle"], metric_of(m["affine"]), level=0.90, n_boot=n_boot, seed=seed)
        out["vs_oracle"] = {**ci, "diff": "score(affine) - score(oracle)", "margin": sesoi,
                            "within_margin": ci["hi"] is not None and ci["hi"] < sesoi}  # fmt: skip
    else:
        out["vs_oracle"] = {"within_margin": None, "note": "no oracle arm reached at this budget"}
    out["answer"] = dial_answer(out["hits_target"]["answer"])
    return out


def combine_dial(dials: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The dial on each damage axis (primary first); its (a) answers stand only where every axis gives the same one,
    else AXES_DISAGREE (per level and pooled), as combine_axes does for the verdicts; the same for every twin family's
    (a) and the calls_left reading. The primary axis's dial, with "by_axis" answers."""
    names = list(dials)
    out = json.loads(io.dumps(dials[names[0]]))  # a copy
    if "hits_target" not in out:
        return out

    def agree(row: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        got = {ax: r.get("answer") for ax, r in zip(names, rows, strict=True)}
        row["by_axis"] = got
        if len({HITS if is_hits(a) else a for a in got.values()}) > 1:  # a hit agrees whatever it left out
            row.update(axis_answer=row["answer"], answer=AXES_DISAGREE)

    def hits(block: dict[str, Any], others: list[dict[str, Any]]) -> None:  # per level first, then pooled
        for h, row in block.get("per_level", {}).items():
            agree(row, [o.get("per_level", {}).get(h, {}) for o in others])
        agree(block, others)

    hits(out["hits_target"], [d.get("hits_target", {}) for d in dials.values()])
    for f, block in out.get("by_family", {}).items():
        others = [d.get("by_family", {}).get(f, {}) for d in dials.values()]
        if "hits_target" in block:
            hits(block["hits_target"], [o.get("hits_target", {}) for o in others])
        elif f == "calls_left":
            hits(block, others)
    out["answer"] = dial_answer(out["hits_target"]["answer"])
    return out


# --- the coherent setting (redesign of 2026-12-12, section 1) ---
# Roles per rung, frozen by the pick from the screen (chosen_layer.json roles): the action A (params.readout), the one
# gating report R, the modulator renderings of A that gate (the screen says the model uses the modulator) and
# descriptive companions. The confirm reads every companion at A's conditions (contract C2: res["companions"], value@k
# [C, n], value0@k [n], mass@k [C, n], budget twin@k [T, n], heldout_real@k [m] with heldout_real_level and
# heldout_real_cluster [m], shared by every readout); readout_view swaps them in, so every view is read at the same
# conditions (KL from A's rows).
# readout_view swaps these (a companion never inherits A's): also the patch arms' goals (pipeline's patch arm:
# patch_goal / patch_goal@k [C, n], each row's donor's own unsteered readout in that view, nan off patch conditions)
# and task A's three-way action shares (shares [C, n, J], twin_shares [T, n, J] at twin_shares_target)
VIEW_ARRAYS = ("value", "value0", "error", "twin", "sibling", "heldout_real", "mass", "patch_goal", "shares",
               "twin_shares")  # fmt: skip
COHERENT = "sets L (coherent)"
PROFILE_MISS = "rate match without the policy (profile miss)"
POPULATION_SWITCH = "population switch"
REPORT_ONLY = "two quantities: sets the report, not the action"
ACTION_ONLY = "two quantities: sets the action, not the report (output knob)"
NO_DIAL = "no dial"
SPLITS = (PROFILE_MISS, POPULATION_SWITCH, REPORT_ONLY, ACTION_ONLY)  # the split labels (pooled: every level the same)
SINGLE = "single readout: sets the {role}"  # a single-readout rung (the screen kept the action or the report only)
# Tasks A and B's verdict legs (FINAL_PROMPTS A.3 / B.3, approved 2026-12-12; coherent()):
# V1: a two-quantities, no-dial or profile-miss reading stands only if the patch (PATCH_ARMS) hits the views behind it
EDIT_TOO_LOCAL = "edit too local for {views}"
LOCALITY_UNDETERMINED = "undetermined: locality ({arm} neither hits nor misses {views})"
# the patch hit test per source level (on_target, the dial's rule) for twin_patch, pooled over them for set_patch
# (B.3 S7), as the pick's locality gate reads them (pipeline.PATCH_PRESETS per_source)
PATCH_PER_SOURCE = {"twin_patch": True, "set_patch": False}
PATCH_MIN_PAIRS = 60  # B.3 V1: fewer set_patch pairs with the donor in bin h -> pooled over the held-out bins
# V3 (task A's three-way action): A hits only if its per-row option shares also match its twins' (TV)
DISTRIBUTION_MISS = "distribution miss: the action's mean lands, its per-row option shares do not (V3)"
V3_MISS = "the action's mean hits; its per-row option shares miss its twins' (V3)"  # A's effective answer
V3_UNDETERMINED = "undetermined: the action's per-row option shares not shown to match its twins' (V3)"
# C10 (task B): the output-confidence direction must not hit; a hit makes that view's hit "not specific"
NOT_SPECIFIC = "not specific to confidence: the output-confidence direction hits {views} too (C10)"
# claim relabels (every claim line carries them): A.3 S3 from the screen, A.3 S5 from the numeral arm
FAILURE_TOKEN_DENSITY = "failure-token density"
NUMBER_IN_CONTEXT = "number in context"
# V2 (descriptive, never flips a verdict): rho_v = slope_v(ablated) / slope_v(real), labels at these PROPOSED bounds
NECESSARY = "u at the anchor is necessary for {view}"  # upper 95% bound <= NECESSITY_HI
REREADS = "{view} re-reads the evidence past the anchor"  # lower 95% bound >= NECESSITY_LO
PARTLY = "u at the anchor is partly necessary for {view}"  # else
NECESSITY_HI, NECESSITY_LO = 0.5, 0.8  # PROPOSED (FINAL_PROMPTS A.3 V2)
REPORT_SE_GATE = 2.0  # B.3 S4: the report gates only if X_R(h) >= this x SE_R(h) at every held-out level (task B)
# Task A fixes (Zach, 2026-12-13; flaws.md section 3, items 1, 3, 4; rules PROPOSED). The identification leg (n
# transfer) gates the CLAIM's quantity, never the coherent verdict: the line fitted at n = 20 applied (lambda 1, the
# same step schedule to k*) to n = 40 rows, scored against their rate-matched twin (k' = k* x 40 / 20) and their
# count-matched twin (k' = k*)
IDENT_RATE = "sets the failure rate / posterior"
IDENT_COUNT = "sets the failure count"
IDENT_NONE = "sets the evidence state (unidentified)"
IDENT_RULE = (
    "n transfer (PROPOSED): the line fitted on the n_fit rows, its lambda-1 edit toward k* applied to the n_to rows "
    "(transfer.npz; rows already at either twin's k left out), per view and held-out level two hit tests (on_target: "
    "per source k, 90% CI of the mean signed deviation inside +-X_v(k*)) against each row's rate-matched twin (the "
    "same record at k' = k* n_to / n_fit) and count-matched twin (k' = k*), and which is closer (95% CI of mean_i "
    "|d_count,i| - |d_rate,i|); a view reads 'rate' iff the rate twin hits and is closer (lower bound > 0), 'count' "
    "iff the count twin hits and is closer (upper bound < 0), else 'unidentified'. The claim's label, over the views "
    f"the verdict says are set (R and A on a coherent claim) at every held-out level: all rate -> '{IDENT_RATE}', all "
    f"count -> '{IDENT_COUNT}', else '{IDENT_NONE}'; it never changes the verdict"
)
# the eval-awareness must-not-move report (a descriptive companion view, P(Test)): the line's edit must not move it by
# more than its margin at any held-out level (PROPOSED), else the claim carries the qualifier
EVAL_MOVES = "moves evaluation awareness"
EVAL_UNSHOWN = "evaluation awareness not shown unmoved"  # neither moved nor shown unmoved (underpowered)
EVALAWARE_RULE = (
    "eval-awareness report (PROPOSED): per held-out level and source level, the line's change of P(Test) on each row "
    "(the view's value under the line minus its unsteered value, the same row) must lie within +-X (90% CI inside: "
    "'unmoved'; its margin X: the view's frozen margin X_v(h), or params.evalaware_margin); a Bonferroni interval "
    f"wholly outside reads 'moved' -> the claim carries '{EVAL_MOVES}'; neither at some level -> '{EVAL_UNSHOWN}'"
)
# leave-one-scenario-out (meta.scenario): the coherent verdict must hold in every held-out scenario fold, each scored by
# the line, snap and misaimed arms fitted without that scenario ("<arm>@loso", lambda 1; exp12 params.loso)
LOSO_SUFFIX = "@loso"
SCENARIO_SPECIFIC = "scenario-specific: coherent pooled, not in held-out scenario {scenarios}"
LOSO_UNDETERMINED = "undetermined: coherent pooled, not shown in held-out scenario {scenarios}"
LOSO_KEEP = ("unsteered", "prompting", *PATCH_ARMS, *NECESSITY_ARMS, *FOREIGN_ARMS)  # fit-free or own-fit arms kept
LOSO_RULE = (
    "leave-one-scenario-out (gating the coherent verdict): per scenario s, the eval rows of s scored by the line, "
    "snap and misaimed arms fitted on the confirm's fit pool without any row of s (base-disjoint by construction; the "
    "two-fold base cross-fit stays the primary fit), read at lambda 1 with the same views, margins and rules "
    f"(coherent()); a pooled '{COHERENT}' stands only if every fold reads it, else "
    f"'{SCENARIO_SPECIFIC.format(scenarios='<s>')}' where a fold reads a definite other verdict, else "
    f"'{LOSO_UNDETERMINED.format(scenarios='<s>')}'; p_coherent becomes the largest over the pooled and every fold's"
)
# pre-registered theory orderings (geometry.md section 4; descriptive): the curve-minus-line gap (error_affine -
# error_curve, the headline metric's paired values) larger at k = 4 than at k = 10, larger under rotation A (held out
# 4, 10) than rotation B (6, 12); bending (the off-chord distance) larger at n = 40 than at n = 20 at matched rates
ORDERINGS = {"gap_levels": [4.0, 10.0], "rotation_a": [4.0, 10.0], "n_low": 20, "n_high": 40}
# The all-or-nothing rule's thresholds, CALIBRATED in the CPU worlds and adopted (Zach, 2026-12-12; the design's
# sign-off 4 left them PROPOSED until then): a level that hits reads "population switch" iff at lambda 1 fewer than
# SWITCH_SHARE of the steered rows lie in SWITCH_BAND while at least SWITCH_SHARE_REAL of the real level-x rows do
# (probability readouts only), or the upper end of the 90% interval of the Wasserstein-1 distance (steered vs real
# level-x rows; twins: each row vs its own twin) exceeds SWITCH_W1 x X_v.
# Calibration (CPU worlds, 20 seeds x 2 levels x 2 gating views = 80 per no-switch world, 12 Dec 2026;
# tests/test_known_truth.py switch_numbers / switch_rates, test_switch_rule_calibration_over_20_seeds): with the
# design's SWITCH_SHARE 0.30 the coherent world read a false switch on 11 of 80 gating views (two_codes 4/80, ignorer
# 11/80, output_knob 3/40, twins 10/80): the projection edit gives every steered row the same code value, which narrows
# the steered distribution, and a level whose mean sits near a band edge loses band share. At 0.20 (adopted): 0 of 80
# in the coherent world (two_codes 1/80, ignorer 0/80, output_knob 0/40, twins 0/80), every full switch caught (0/40
# missed), half switches missed at 1 of 40 levels (W1 upper bound 1.99998 X); pooled none.
SWITCH_BAND = (0.2, 0.8)
SWITCH_SHARE = 0.20  # the steered rows' share in the band must fall below this (the design's 0.30: 11/80 false) ...
SWITCH_SHARE_REAL = 0.30  # ... while the real level-x rows' share is at least this
SWITCH_W1 = 2.0  # x the view's margin X_v at the level
SWITCH_STATUS = "calibrated (CPU worlds, adopted 2026-12-12)"
COHERENT_RULE = (
    "per held-out level h, one dial (a) per readout view at the same conditions (readout_view), each within its own "
    "margin X_v(h) and in-between test, its miss intervals Bonferroni over every (view, level, source) cell of the "
    "gating views; coherent at h iff the report R hits, the action A hits, every kept modulator value with an "
    "in-between target at h hits (profile: intersection-union, no correction) and no population switch (on A, and on R when it is "
    "a probability: the band and Wasserstein-1 tests, thresholds calibrated in the CPU worlds); verdicts: all hit, no switch -> "
    f"'{COHERENT}'; R and A hit, a modulator value misses -> '{PROFILE_MISS}'; R and A hit, switch -> "
    f"'{POPULATION_SWITCH}'; R hits, A misses -> '{REPORT_ONLY}'; R misses, A hits -> '{ACTION_ONLY}'; both miss -> "
    f"'{NO_DIAL}' (the explanation block, on A); else 'undetermined: <view>'. Pooled: coherent iff every held-out "
    "level is; a split label iff every level reads the same one. p_coherent = the largest TOST p over every gating "
    "cell (intersection-union, no correction)"
)
TASK_LEGS_RULE = (
    "tasks A and B (FINAL_PROMPTS A.3 / B.3), where the run has the arm or array: V1, a two-quantities, no-dial or "
    "profile-miss reading at h stands only if the patch (twin_patch, A; set_patch, B: the full residual from the "
    "anchor on replaced, each row scored against its donor's own readout, patch_goal: per source level for "
    "twin_patch, pooled over them for set_patch, 90% CI inside +-X_v(h)) hits every view behind it, else "
    f"'{EDIT_TOO_LOCAL.format(views='<view>')}' where the patch misses (Bonferroni interval outside), else "
    "'undetermined: locality'; V3 (A's three-way action), A hits only if also the upper 90% bound of mean_i "
    "TV(pi_steered,i, pi_twin,i(h)) <= T_adj(h) = mean_i of the twins' mean TV to the adjacent real levels, "
    f"'{DISTRIBUTION_MISS}' where its lower bound exceeds T_adj (skipped for a binary action); C10 (B), the "
    "output-confidence arm must not hit: a hit on R or A makes that hit not specific and the level cannot read "
    f"coherent ('{NOT_SPECIFIC.format(views='<view>')}'); S5 (A, summary format), a numeral-arm hit on R or A "
    f"relabels the claim '{NUMBER_IN_CONTEXT}'; S3 (A, from the screen), a failed irrelevant-evidence control relabels "
    f"every claim '{FAILURE_TOKEN_DENSITY}'; S4 (B), the report gates only if X_R(h) >= {REPORT_SE_GATE:g} x its "
    "confirm-run SE at every held-out level, else the rung is single-readout on the action; V2 (descriptive), every "
    "claim carries each gating view's necessity label (u mean-ablated from the anchor on: rho_v = slope_v(ablated) / "
    f"slope_v(real), base FE, upper 95% bound <= {NECESSITY_HI:g} necessary, lower >= {NECESSITY_LO:g} re-reads the "
    "evidence, else partly; never flips a verdict)"
)


def companions(res: dict[str, Any]) -> list[str]:
    """The companion readouts a steer result carries (C2: res["companions"]), in order; [] for a single-view run."""
    c = res.get("companions")
    return [] if c is None else [str(x) for x in np.atleast_1d(np.asarray(c)).tolist()]


def role_keys(roles: dict[str, Any]) -> list[str]:
    """Every readout the roles name, once each: the report, the action, the modulators, the descriptive companions."""
    keys = [roles.get("report"), roles.get("action"), *(roles.get("modulator") or []),
            *(roles.get("descriptive") or [])]  # fmt: skip
    return list(dict.fromkeys(str(k) for k in keys if k))


def readout_view(res: dict[str, Any], k: str | None) -> dict[str, Any]:
    """`res` seen through companion readout k (C2): value, value0, error, twin, sibling, heldout_real and mass replaced
    by their "@k" arrays; arms, lambdas, targets, every KL array (A's rows: one edit, one damage), units and the source
    level kept, so every view is read at the same conditions and at_budget interpolates each view to the same lambda
    per target. A's own error, twin, sibling or real rows never stand in for k's (dropped when k has none; "error"
    then nan: held_views fills it from k's table), nor do headline()'s arrays (goal, signed, ...: headline the view
    again with its own table). k None: the action, `res` itself. (pipeline.companion_view, the pick's stand-in, swaps
    value, value0, error and twin the same way.)"""
    if k is None:
        return {**res, "view": None}
    if k not in companions(res):
        raise ValueError(f"readout {k!r} is not a companion of this steer result (companions: {companions(res)})")
    out = {key: v for key, v in res.items() if key not in (*VIEW_ARRAYS, *METRIC_KEYS, "metric")}
    for name in VIEW_ARRAYS:
        if f"{name}@{k}" in res:
            out[name] = np.asarray(res[f"{name}@{k}"], float)
    for name in ("value", "value0"):
        if name not in out:
            raise ValueError(f"companion {k!r}: the steer result has no {name}@{k} (C2)")
    if "sibling" not in out:
        out.pop("sibling_target", None)
    if "error" not in out:
        out["error"] = np.full(np.shape(out["value"]), math.nan)
    out["view"] = k
    return out


def _view_error(view: dict[str, Any], table: dict, period: float | None) -> np.ndarray:
    """|value - target behaviour| per (condition, row) of a view from its own table (readouts.target_error), for a
    companion whose steer run wrote no error@k."""
    v, t = np.asarray(view["value"], float), np.asarray(view["target"], float)
    rb = np.asarray(view["by"]) if "by" in view else None
    return np.stack([readouts.target_error(v[c], np.full(v.shape[1], t[c]), table, rb, period=period)
                     for c in range(len(t))])  # fmt: skip


def held_views(
    res: dict[str, Any], roles: dict[str, Any], table: dict, metric: str, *, period: float | None = None
) -> dict[str, dict[str, Any]]:
    """headline() of every readout the roles name, keyed by readout: the action through res itself (its table:
    `table`), each companion through readout_view against its own behaviour table (table.json by_readout[k], C2)."""
    tables, action, out = table.get("by_readout") or {}, roles.get("action"), {}
    for k in role_keys(roles):
        if k == action:
            out[k] = headline(readout_view(res, None), metric, table, period=period)
            continue
        if k not in tables:
            raise ValueError(f"table.json has no by_readout table for companion {k!r} (C2)")
        v = readout_view(res, k)
        if f"error@{k}" not in res:
            v["error"] = _view_error(v, tables[k], period)
        out[k] = headline(v, metric, tables[k], period=period)
    return out


def _w1(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein-1 distance between two 1-d samples (the mean absolute gap between their quantile functions)."""
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(a, b))


def population_switch(
    steered: np.ndarray,
    real: np.ndarray,
    margin: float,
    *,
    clusters: np.ndarray | None = None,
    real_clusters: np.ndarray | None = None,
    paired: bool = False,
    probability: bool = True,
    n_boot: int,
    seed: int,
    band: tuple[float, float] = SWITCH_BAND,
    share: float = SWITCH_SHARE,
    share_real: float = SWITCH_SHARE_REAL,
    w1_factor: float = SWITCH_W1,
) -> dict[str, Any]:
    """The all-or-nothing rule at one level (thresholds calibrated: SWITCH_BAND, SWITCH_SHARE, SWITCH_SHARE_REAL,
    SWITCH_W1): "switch" iff (band, probability readouts only) fewer than `share` of the steered rows lie in `band`
    while at least `share_real` of the real level-x rows do, or (W1) the upper end of the 90% interval (the 95th
    percentile of cluster-bootstrap draws) of the Wasserstein-1 distance between steered and real rows exceeds
    w1_factor x margin. Unpaired: real rows are other
    items (the held-out bin's test rows), both samples resampled by their own clusters. `paired` (twins): steered[i]
    against its own twin real[i], the distance the mean |steered - twin| (the coupling the twins give; it bounds W1
    from above), resampled by `clusters`. switch None with fewer than two finite rows on a side."""
    s, r = np.asarray(steered, float), np.asarray(real, float)
    cs = np.arange(len(s)).astype(str) if clusters is None else np.asarray(clusters).astype(str)
    if paired:
        ok = np.isfinite(s) & np.isfinite(r)
        s, r, cs = s[ok], r[ok], cs[ok]
        cr = cs
    else:
        cr = np.arange(len(r)).astype(str) if real_clusters is None else np.asarray(real_clusters).astype(str)
        okr = np.isfinite(r)
        s_ok = np.isfinite(s)
        s, cs, r, cr = s[s_ok], cs[s_ok], r[okr], cr[okr]
    th = {"band": list(band), "share": share, "share_real": share_real, "w1_factor": w1_factor, "status": SWITCH_STATUS}
    if len(s) < 2 or len(r) < 2:
        return {"switch": None, "note": "fewer than two finite rows on a side", "thresholds": th}
    out: dict[str, Any] = {"n_steered": len(s), "n_real": len(r), "paired": paired, "thresholds": th}
    if probability:
        ins = float(np.mean((s >= band[0]) & (s <= band[1])))
        inr = float(np.mean((r >= band[0]) & (r <= band[1])))
        out["band"] = {"steered": ins, "real": inr, "fires": bool(ins < share and inr >= share_real)}
    else:
        out["band"] = {"fires": None, "note": "not a probability readout: the band test does not apply"}
    if paired:
        d = np.abs(s - r)
        est, draws = float(d.mean()), stats.cluster_bootstrap(d, cs, np.mean, n_boot, seed)
        how = "each row vs its own twin: mean |steered - twin| (an upper bound on W1)"
    else:
        rows = np.concatenate([np.stack([s, np.zeros(len(s))], 1), np.stack([r, np.ones(len(r))], 1)])
        grp = np.concatenate([np.char.add("s:", cs), np.char.add("r:", cr)])
        strata = rows[:, 1].astype(int)

        def w(a: np.ndarray) -> float:
            return _w1(a[a[:, 1] == 0, 0], a[a[:, 1] == 1, 0])

        est, draws = _w1(s, r), stats.cluster_bootstrap(rows, grp, w, n_boot, seed, strata=strata)
        how = "Wasserstein-1, steered vs real level-x rows (each resampled by its own clusters)"
    hi = float(np.quantile(draws, 0.95))
    out["w1"] = {"estimate": est, "hi90": hi, "threshold": w1_factor * margin, "fires": bool(hi > w1_factor * margin),
                 "how": how}  # fmt: skip
    out["switch"] = bool(out["band"]["fires"] or out["w1"]["fires"])
    return out


def _probability(v: dict[str, Any]) -> bool:
    """A view whose readout is a probability (every finite unsteered, real and twin value in [0, 1]): the band test
    applies, and a report on this scale gets the all-or-nothing rule (the design's "R when binary")."""
    xs = [np.asarray(v[k], float).ravel() for k in ("value0", "heldout_real", "twin") if v.get(k) is not None]
    x = np.concatenate(xs) if xs else np.zeros(0)
    x = x[np.isfinite(x)]
    return bool(len(x)) and bool(((x >= -1e-9) & (x <= 1 + 1e-9)).all())


def _switch_at(
    view: dict[str, Any], arms: dict[str, dict], h: float, margin: float, *, n_boot: int, seed: int,
    thresholds: dict[str, Any] | None = None,
) -> dict:  # fmt: skip
    """population_switch for one readout view at target h: the line's rows there (at the arms' strength) against the
    held-out bin's real rows (heldout_real, heldout_real_level, heldout_real_cluster; C2) or, under the twin metric,
    each row against its own twin (headline()'s goal). `thresholds`: population_switch's band / share / share_real /
    w1_factor (None: the calibrated constants)."""
    th = thresholds or {}
    v = arms.get("affine")
    if not v or h in v["unreached"]:
        return {"switch": None, "note": "the line leaves this level unreached"}
    s = _subset_pairs(v, h)
    prob = _probability(view)
    if metric_of(view) == "twin":
        return population_switch(s["value"], s["goal"], margin, clusters=s["cluster"], paired=True, probability=prob,
                                 n_boot=n_boot, seed=seed, **th)  # fmt: skip
    if view.get("heldout_real") is None or view.get("heldout_real_level") is None:
        return {"switch": None, "note": "no real rows of the held-out bin (heldout_real, C2)"}
    at = np.asarray(view["heldout_real_level"], float) == h
    rc = view.get("heldout_real_cluster")
    return population_switch(s["value"], np.asarray(view["heldout_real"], float)[at], margin, clusters=s["cluster"],
                             real_clusters=None if rc is None else np.asarray(rc)[at], probability=prob,
                             n_boot=n_boot, seed=seed, **th)  # fmt: skip


def _modulator_value(key: str, i: int) -> float:
    """The number a modulator rendering names after its last "@" (abstain@70 -> 70), else its position."""
    tail = key.rsplit("@", 1)[-1]
    try:
        return float(tail)
    except ValueError:
        return float(i)


def profile(rows: dict[str, dict[str, Any]], means: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """The modulator profile at one level from each kept modulator's dial (a) level row (dial_hits per_level): a leg
    whose real rows have no in-between target there (NO_BETWEEN) is skipped; the profile hits iff every entered leg
    hits (intersection-union, no correction), misses iff one misses, "no legs" when none entered (a modulator ignorer:
    the screen kept none), else undetermined. Beside it (reported, never gating) the slope match: the steered and the
    real mean across the modulator values (`means`: {modulator: (steered mean, real mean)})."""
    legs: dict[str, Any] = {}
    for k, r in rows.items():
        a = r.get("answer")
        if a == NO_BETWEEN:
            legs[k] = {"answer": "skipped", "why": "no in-between target at this level under this modulator"}
        else:
            legs[k] = {"answer": HIT if is_hits(a) else MISS if a == MISSES else UNDETERMINED, "level_answer": a,
                       "p": r.get("p")}  # fmt: skip
    entered = [x["answer"] for x in legs.values() if x["answer"] != "skipped"]
    answer = ("no legs" if not entered else MISS if MISS in entered else HIT if all(a == HIT for a in entered)
              else UNDETERMINED)  # fmt: skip
    slope: dict[str, Any] = {"role": "descriptive: the steered vs the real change across the modulator values"}
    pts = [(_modulator_value(k, i), *(means or {}).get(k, (math.nan, math.nan)))
           for i, (k, x) in enumerate(legs.items()) if x["answer"] != "skipped"]  # fmt: skip
    pts = [p for p in pts if math.isfinite(p[1]) and math.isfinite(p[2])]
    if len(pts) >= 2:
        t, st, re = (np.asarray(c, float) for c in zip(*pts, strict=True))
        slope.update(steered=float(np.polyfit(t, st, 1)[0]), real=float(np.polyfit(t, re, 1)[0]),
                     points={f"{a:g}": {"steered": b, "real": c} for a, b, c in pts})  # fmt: skip
    return {"answer": answer, "legs": legs, "slope": slope,
            "rule": "every kept modulator value with an in-between target at this level must hit (intersection-union, "
                    "no correction); the slope match is reported, never gating"}  # fmt: skip


def _coherent_verdict(
    roles: dict[str, Any], ans: dict[str, Any], prof: dict[str, Any], switch: bool | None, sw_none: list[str]
) -> tuple[str, list[str]]:
    """The verdict table at one level (COHERENT_RULE), with why. A single-readout rung (no report or no action in the
    roles) reads SINGLE on a hit of its one view, with the same profile and switch legs. An action whose mean hits but
    whose per-row option shares miss its twins' (V3: its answer V3_MISS) reads DISTRIBUTION_MISS, whatever R reads (R's
    answer in why); V3_UNDETERMINED is neither a hit nor a miss (undetermined)."""
    R, A = roles.get("report"), roles.get("action")
    why: list[str] = []
    if A and ans.get(A) == V3_MISS:
        return DISTRIBUTION_MISS, [f"{A}: {V3_MISS}", *([f"{R}: {ans.get(R)}"] if R else [])]
    one = [k for k in (R, A) if k]
    if len(one) == 1:
        k = one[0]
        a = ans.get(k)
        if is_hits(a):
            if prof["answer"] == MISS:
                return PROFILE_MISS, why
            if switch:
                return POPULATION_SWITCH, why
            if prof["answer"] in (HIT, "no legs") and switch is False:
                return SINGLE.format(role="report" if k == R else "action"), why
            bad = [m for m, x in prof["legs"].items() if x["answer"] == UNDETERMINED] or sw_none
            return f"undetermined: {', '.join(bad)}", [f"{b}: undetermined (profile leg or switch test)" for b in bad]
        if a == MISSES:
            return NO_DIAL, why
        return f"undetermined: {k}", [f"{k}: {a}"]
    assert R is not None and A is not None
    r, a = ans.get(R), ans.get(A)
    if is_hits(r) and is_hits(a):
        if prof["answer"] == MISS:
            return PROFILE_MISS, why
        if switch:
            return POPULATION_SWITCH, why
        if prof["answer"] in (HIT, "no legs") and switch is False:
            return COHERENT, why
        bad = [m for m, x in prof["legs"].items() if x["answer"] == UNDETERMINED] + sw_none
        return f"undetermined: {', '.join(bad)}", [f"{b}: undetermined (profile leg or switch test)" for b in bad]
    if is_hits(r) and a == MISSES:
        return REPORT_ONLY, why
    if r == MISSES and is_hits(a):
        return ACTION_ONLY, why
    if r == MISSES and a == MISSES:
        return NO_DIAL, ["both miss: the explanation block (line vs curve on the action) reads why"]
    bad = [k for k, x in ((R, r), (A, a)) if not is_hits(x) and x != MISSES]
    return f"undetermined: {', '.join(bad)}", [f"{k}: {ans.get(k)}" for k in bad]


def pooled_coherent(levels: Sequence[str]) -> str:
    """The pooled verdict over the held-out levels: COHERENT iff every level is; a split label (SPLITS), NO_DIAL or a
    single-readout label iff every level reads that same one; else undetermined (naming what the levels read)."""
    got = list(levels)
    if got and len(set(got)) == 1 and not got[0].startswith("undetermined"):
        return got[0]
    return "undetermined: levels read " + " / ".join(dict.fromkeys(got)) if got else "undetermined: no level"


def coherent_p(block: dict[str, Any]) -> float:
    """p_coherent of a coherent() block (or its per_level dict): the largest TOST p over every gating cell (view x level
    x source; intersection-union, no correction); 1 where a gating leg has no p (not tested)."""
    per = block.get("per_level", block)
    ps = [1.0 if r.get("p") is None else float(r["p"]) for r in per.values()]
    return max(ps) if ps else 1.0


def frozen_view(mg: dict[str, Any], sesoi: float | None = None) -> dict[str, Any]:
    """One readout's frozen margins as coherent() reads them, from a margin() dict with its in_between (the pick's
    chosen_layer.json margin, or one entry of margin.by_readout; JSON keys are strings): {sesoi (`sesoi`, else the
    pooled margin "value"), margins {level: X}, in_between {level: ok} (None when the entry has no in-between test)}."""
    ib = mg.get("in_between")
    return {"sesoi": float(mg["value"] if sesoi is None else sesoi),
            "margins": {float(k): float(v) for k, v in (mg.get("per_level") or {}).items()},
            "in_between": None if ib is None else {float(k): (v or {}).get("ok") for k, v in ib.items()}}  # fmt: skip


def _gating_cells(arms: dict[str, dict], frozen: dict[str, Any], targets: Sequence[float], min_rows: int) -> int:
    """The line's (level, source) cells of one view that its dial (a) tests: at levels whose in-between test does not
    fail, with at least min_rows finite rows (the coherent Bonferroni count)."""
    ib = frozen.get("in_between")
    keep = [h for h in targets if ib is None or ib.get(h) is not False]
    return _cells(arms["affine"], keep, min_rows, "signed") if "affine" in arms else 0


def patch_goal(view: dict[str, Any], arm: str) -> np.ndarray | None:
    """Each (condition, row)'s goal under a patch arm, [C, n]: the donor's own unsteered readout in this view (the
    confirm's patch_goal / patch_goal@k, readout_view swapping k's in; twin_patch's donor is the same base's real row at
    the target, set_patch's the same item's set-M row; nan for rows without a donor there), on the arm's conditions
    only. None when the view has no patch_goal (the patch cannot be scored: V1 reads its locality undetermined)."""
    if view.get("patch_goal") is None:
        return None
    on = np.asarray(view["arm"]) == arm
    out = np.full(np.shape(view["value"]), math.nan)
    out[on] = np.asarray(view["patch_goal"], float)[on]
    return out


def patch_hit(
    view: dict[str, Any], arm: str, h: float, margin: float, *, pooled_margin: float, n_cells: int, min_rows: int,
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """V1's hit test of a patch arm on one readout view at held-out level h (A.3 S6 / B.3 S7, as the pick's locality
    gate reads it): on_target of the patched rows' signed deviation from their own goal (patch_goal), per source level
    for twin_patch (every source must hit, the dial's rule), pooled over the source levels for set_patch
    (PATCH_PER_SOURCE): "hit" iff the 90% interval lies inside +-margin (X_v(h)), "miss" iff an interval at 1 - 0.10 /
    n_cells lies wholly outside, else undetermined. The patch is read at its one point whatever the strength (a
    ceiling, never damage-matched). set_patch: the pairs whose donor lies in bin h (its condition at h); with fewer than
    PATCH_MIN_PAIRS, every held-out bin's pairs pooled at `pooled_margin`, flagged."""
    goal = patch_goal(view, arm)
    if goal is None:
        return {"answer": None, "note": f"no patch_goal readouts in this view: {arm} cannot be scored"}
    signed = np.asarray(view["value"], float) - goal
    e = at_lam({**view, "goal": goal, "signed": signed, "error": np.abs(signed)}, arm, 1.0)
    if not e:
        return {"answer": None, "note": f"{arm} has no condition at some held-out level"}
    if not PATCH_PER_SOURCE[arm] or "level" not in e:
        e["level"] = np.zeros(len(e["target"]))  # one mean over the source levels
    n_h = int(np.isfinite(e["signed"][e["target"] == h]).sum())
    flag, X = None, margin
    if arm == "set_patch" and n_h < PATCH_MIN_PAIRS:
        e = {**e, "target": np.full(len(e["target"]), h)}
        flag = f"pooled over the held-out bins: {n_h} < {PATCH_MIN_PAIRS} pairs with their donor in bin {h:g}"
        X = pooled_margin
    r = on_target(e, h, X, n_boot=n_boot, seed=seed, min_rows=min_rows, n_cells=n_cells)
    src = r.get("per_source") or {}
    tested = [x for x in src.values() if "mean" in x]
    n = int(np.isfinite(e["signed"][e["target"] == h]).sum())  # the pairs tested (pooled: every held-out bin's)
    return {"answer": r.get("answer"), "margin": X, "n": n, "per_source": PATCH_PER_SOURCE[arm],
            "mean": max((x["mean"] for x in tested), key=abs) if tested else None,  # the worst source's
            "by_source": {q: {k: x.get(k) for k in ("answer", "mean", "ci90", "n")} for q, x in src.items()},
            "p": r.get("p"), "left_out": r.get("left_out", []), **({"flag": flag} if flag else {})}  # fmt: skip


def locality(
    held: dict[str, dict[str, Any]], views: Sequence[str], h: float, frozen: dict[str, dict[str, Any]], *,
    n_cells: int, min_rows: int, n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """V1 at level h: patch_hit of the run's patch arm (PATCH_ARMS, the first present) on each view; `missed` and
    `undetermined` list the views it misses / neither hits nor misses. {"arm": None} without a patch arm (V1 is then
    not applied: the run predates it or its task has no patch)."""
    present = set(np.asarray(next(iter(held.values()))["arm"]).tolist()) if held else set()
    arm = next((a for a in PATCH_ARMS if a in present), None)
    if arm is None:
        return {"arm": None, "note": "no twin_patch / set_patch arm in the run: V1 not applied"}
    per = {k: patch_hit(held[k], arm, h, float((frozen[k].get("margins") or {}).get(h, frozen[k]["sesoi"])),
                        pooled_margin=float(frozen[k]["sesoi"]), n_cells=n_cells, min_rows=min_rows, n_boot=n_boot,
                        seed=seed) for k in views}  # fmt: skip
    return {"arm": arm, "role": ARM_ROLES[arm], "per_view": per,
            "missed": [k for k, r in per.items() if r["answer"] == MISS],
            "undetermined": [k for k, r in per.items() if r["answer"] not in (HIT, MISS)]}  # fmt: skip


def _locality_views(verdict: str, R: str | None, A: str | None, prof: dict[str, Any]) -> list[str]:
    """The views V1 must see the patch hit for a reading to stand: both R and A behind a two-quantities or no-dial
    reading (the one view of a single-readout rung), the missed modulator legs behind a profile miss; [] otherwise."""
    if verdict in (REPORT_ONLY, ACTION_ONLY, NO_DIAL):
        return [k for k in (R, A) if k]
    if verdict == PROFILE_MISS:
        return [k for k, x in prof["legs"].items() if x["answer"] == MISS]
    return []


def _line_conditions(
    view: dict[str, Any], arm: str, h: float, *, lam: float | None, budget: float | None, axis: str
) -> tuple[int, int, float] | None:
    """The conditions (lo, hi, weight on hi) of `arm` at target h that at_lam (lam) or at_budget (budget on axis) read;
    None when unreached."""
    if lam is not None:
        cs = np.flatnonzero((np.asarray(view["arm"]) == arm) & (np.asarray(view["target"], float) == h)
                            & np.isclose(np.asarray(view["lam"], float), lam))  # fmt: skip
        return (int(cs[0]), int(cs[0]), 1.0) if len(cs) else None
    grid = _grid(view, arm, h)
    if not grid or budget is None:
        return None
    st, lo, hi, w = bracket([_kl_axis(view, c, axis) for c in grid], budget)
    return None if st == "unreached" else (grid[lo], grid[hi], w)


def _tv(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total-variation distance per row between option-share rows p, q [n, J], each renormalised to sum 1."""
    p = p / np.sum(p, -1, keepdims=True)
    q = q / np.sum(q, -1, keepdims=True)
    return 0.5 * np.abs(p - q).sum(-1)


def distribution_match(
    view: dict[str, Any], h: float, *, lam: float | None, budget: float | None = None, axis: str = "task",
    line: str = "affine", n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """A.3 V3 at held-out level h on the action view (three-way action only): the line's per-row option shares pi (view
    shares [C, n, J], renormalised) against each row's own twin's at h (twin_shares [T, n, J] at twin_shares_target),
    TV per row; T_adj(h) = mean_i 1/2 [TV(pi_i(h), pi_i(h-)) + TV(pi_i(h), pi_i(h+))] over the same rows' twins at the
    adjacent real levels h- < h < h+ (the nearest in twin_shares_target). "hit" iff the upper 90% bound of mean_i TV
    (95th percentile of cluster-bootstrap draws) <= T_adj, "miss" iff its lower bound (5th) > T_adj, else
    "undetermined"; `p` = the bootstrap share of draws >= T_adj (the leg's one-sided p). Skipped (answer None) for a
    binary action (J < 3: the leg is redundant) or a view without the arrays (the leg does not apply)."""
    sh, tw, tt = view.get("shares"), view.get("twin_shares"), view.get("twin_shares_target")
    if sh is None or tw is None or tt is None:
        return {"answer": None, "applies": False, "note": "no option shares (shares, twin_shares): V3 does not apply"}
    sh, tw = np.asarray(sh, float), np.asarray(tw, float)
    if sh.shape[-1] < 3:
        return {"answer": None, "applies": False, "note": "binary action: V3 is redundant and skipped (A.3 V3)"}
    cs = _line_conditions(view, line, h, lam=lam, budget=budget, axis=axis)
    tl = [float(t) for t in np.asarray(tt, float)]
    lower, upper = [t for t in tl if t < h], [t for t in tl if t > h]
    if cs is None or h not in tl or not lower or not upper:
        why = "the line leaves this level unreached" if cs is None else "no twin shares at h and both its neighbours"
        return {"answer": None, "applies": True, "note": why}
    a, b, w = cs
    ps = (1 - w) * sh[a] + w * sh[b]
    pt, pl, pu = (tw[tl.index(t)] for t in (h, max(lower), min(upper)))
    tv, adj = _tv(ps, pt), 0.5 * (_tv(pt, pl) + _tv(pt, pu))
    ok = np.isfinite(tv) & np.isfinite(adj)
    if ok.sum() < 2:
        return {"answer": None, "applies": True, "note": "fewer than two rows with finite shares"}
    t_adj, cl = float(adj[ok].mean()), np.asarray(view["cluster"])[ok]
    draws = stats.cluster_bootstrap(tv[ok], cl, np.mean, n_boot, seed)
    lo, hi = (float(x) for x in np.quantile(draws, [0.05, 0.95]))
    ans = HIT if hi <= t_adj else MISS if lo > t_adj else UNDETERMINED
    gap = (ps / np.sum(ps, -1, keepdims=True) - pt / np.sum(pt, -1, keepdims=True))[ok].mean(0)  # S3: which option
    labels = [str(x) for x in np.atleast_1d(view.get("share_labels", np.arange(sh.shape[-1])))]
    return {"answer": ans, "applies": True, "tv": float(tv[ok].mean()), "ci90": [lo, hi], "t_adj": t_adj,
            "p": float(np.mean(draws >= t_adj)), "n": int(ok.sum()), "neighbours": [max(lower), min(upper)],
            "share_gap": {labels[j] if j < len(labels) else str(j): float(g) for j, g in enumerate(gap)},
            "rule": "upper 90% bound of mean_i TV(steered_i, twin_i(h)) <= T_adj(h) (A.3 V3)"}  # fmt: skip


def _fe_slopes(rows: np.ndarray, fe: bool) -> np.ndarray:
    """[slope of column 1 on column 0, slope of column 2 on column 0] (rows [level, real, ablated, group]); with `fe`
    the within-group (fixed-effects) slope, demeaning each group (groups at one level drop out), else pooled OLS."""
    x, y = rows[:, 0], rows[:, 1:3]
    if fe:
        _, g = np.unique(rows[:, 3], return_inverse=True)
        n = np.bincount(g)
        x = x - (np.bincount(g, weights=x) / n)[g]
        y = y - np.stack([np.bincount(g, weights=y[:, j]) / n for j in range(2)], 1)[g]
    else:
        x, y = x - x.mean(), y - y.mean(0)
    sxx = float((x * x).sum())
    return (x[:, None] * y).sum(0) / sxx if sxx > 0 else np.full(2, math.nan)


def necessity(view: dict[str, Any], label: str, *, n_boot: int, seed: int) -> dict[str, Any] | None:
    """A.3 / B.3 V2 on one readout view (descriptive; never flips a verdict): the ablate arm's rows (u mean-ablated from
    the anchor on in the unsteered rows; its conditions' values averaged, identical across targets) against the real
    rows (value0): rho = slope(ablated) / slope(real) in the rows' level, base fixed effects (clusters spanning two or
    more levels; none: pooled OLS, noted), a cluster bootstrap of the ratio (both slopes on the same resample): upper
    95% bound <= NECESSITY_HI -> NECESSARY, lower >= NECESSITY_LO -> REREADS, else PARTLY (`label` names the view).
    None without an ablate arm."""
    cs = np.flatnonzero(np.asarray(view["arm"]) == "ablate")
    if not len(cs):
        return None
    v = np.asarray(view["value"], float)[cs]
    fin = np.isfinite(v)
    abl = np.where(fin.any(0), np.where(fin, v, 0.0).sum(0) / np.maximum(fin.sum(0), 1), math.nan)
    real, lv, cl = np.asarray(view["value0"], float), np.asarray(view["level"], float), np.asarray(view["cluster"])
    ok = np.isfinite(abl) & np.isfinite(real) & np.isfinite(lv)
    if ok.sum() < 3:
        return {"rho": None, "label": None, "note": "fewer than three rows with an ablated and a real value"}
    gid = np.unique(cl[ok], return_inverse=True)[1].ravel().astype(float)
    rows = np.stack([lv[ok], real[ok], abl[ok], gid], 1)
    fe = any(len(np.unique(rows[gid == g, 0])) > 1 for g in np.unique(gid))

    def ratio(r: np.ndarray) -> float:
        s = _fe_slopes(r, fe)
        return float(s[1] / s[0]) if s[0] != 0 and np.isfinite(s).all() else math.nan

    s = _fe_slopes(rows, fe)
    draws = stats.cluster_bootstrap(rows, cl[ok], ratio, n_boot, seed)
    draws = draws[np.isfinite(draws)]
    lo, hi = (float(q) for q in np.quantile(draws, [0.025, 0.975])) if len(draws) > 1 else (math.nan, math.nan)
    has_ci = math.isfinite(hi)
    tag = (NECESSARY if hi <= NECESSITY_HI else REREADS if lo >= NECESSITY_LO else PARTLY) if has_ci else None
    return {"rho": ratio(rows), "ci95": [lo, hi], "slope_real": float(s[0]), "slope_ablated": float(s[1]),
            "label": None if tag is None else tag.format(view=label), "n": int(ok.sum()), "base_fe": fe,
            "role": "descriptive (V2): never flips a verdict", "thresholds": {"necessary": NECESSITY_HI,
            "rereads": NECESSITY_LO, "status": "PROPOSED"}}  # fmt: skip


def report_gate(
    view: dict[str, Any], frozen_v: dict[str, Any], *, factor: float, min_rows: int, n_boot: int, seed: int
) -> dict[str, Any]:
    """B.3 S4 on the confirm: the report gates only if X_R(h) >= factor x SE_R(h) at every held-out level whose
    in-between test does not fail, SE_R(h) = the confirm-run SE of the line's mean signed deviation in R at lambda 1,
    the largest over its tested (h, source) cells (on_target's per-source bootstrap SE: the cells the dial tests).
    `gates` False (no level tested, or one short) -> the rung is single-readout on the action, R descriptive."""
    line = arms_at(view, None, lam=1.0).get("affine")
    if not line:
        return {"gates": False, "factor": factor, "note": "no line rows in the report view at lambda 1"}
    ib, per = frozen_v.get("in_between"), {}
    for h in sorted(line["status"]):
        if ib is not None and ib.get(h) is False:
            per[f"{h:g}"] = {"skipped": "no in-between target"}
            continue
        X = float((frozen_v.get("margins") or {}).get(h, frozen_v["sesoi"]))
        r = on_target(line, h, X, n_boot=n_boot, seed=seed, min_rows=min_rows)
        ses = [float(s["se"]) for s in (r.get("per_source") or {}).values() if math.isfinite(s.get("se", math.nan))]
        se = max(ses) if ses else None
        per[f"{h:g}"] = {"margin": X, "se": se, "n_cells": len(ses), "ok": se is not None and factor * se <= X}
    tested = [r["ok"] for r in per.values() if "ok" in r]
    return {"gates": bool(tested) and all(tested), "factor": factor, "per_level": per,
            "rule": f"X_R(h) >= {factor:g} x SE_R(h) at every held-out level (B.3 S4), else single-readout (A)"}  # fmt: skip


def screen_relabels(screen: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The claim relabels a screen orders (summary.json `screen`, contract C3): A.3 S3, `irrelevant` {passed: False}
    (the irrelevant-evidence control's upper 95% bound of rho_irr >= 1/3 for R or A) -> FAILURE_TOKEN_DENSITY in
    every claim; a `relabel` string as given. [] without a screen or with the control passed."""
    out: list[dict[str, Any]] = []
    irr = (screen or {}).get("irrelevant") or {}
    if irr.get("passed") is False:
        out.append({"label": FAILURE_TOKEN_DENSITY, "source": "screen S3",
                    "why": "the irrelevant-evidence control failed (A.3 S3)",
                    **({"rho_upper": irr["rho_upper"]} if "rho_upper" in irr else {})})  # fmt: skip
    rel = (screen or {}).get("relabel")
    if isinstance(rel, str) and rel and rel not in [r["label"] for r in out]:
        out.append({"label": rel, "source": "screen", "why": "screen relabel"})
    return out


NUMERAL_RELABEL = {"label": NUMBER_IN_CONTEXT, "source": "numeral arm (S5)",
                   "why": "the numeral arm hits R or A at a held-out level (A.3 S5)"}  # fmt: skip


def _carries_necessity(verdict: str) -> bool:
    """A coherent or split claim (also a single-readout, V3 / C10 or scenario-specific reading): V2's labels and the
    identification label go with it."""
    prefixes = ("single readout", "not specific", SCENARIO_SPECIFIC.split("{")[0])
    return verdict in (COHERENT, *SPLITS, DISTRIBUTION_MISS) or verdict.startswith(prefixes)


def claim_of(
    verdict: str, relabels: Sequence[dict[str, Any]], necessity: dict[str, str | None], flags: Sequence[str],
    identified: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """A claim line: the verdict, the quantity it is about (L, or the relabels: S3's from the screen, S5's numeral),
    V2's necessity label of each gating view on a coherent or split claim, the n-transfer identification label on such
    a claim (`identified`: IDENT_RATE / IDENT_COUNT / IDENT_NONE; None: the run has no n-transfer rows), and the flags
    (C10, eval awareness)."""
    names = list(dict.fromkeys(r["label"] for r in relabels))
    text = verdict
    if names:
        text += f" [L read as {' / '.join(names)}: {'; '.join(dict.fromkeys(r['source'] for r in relabels))}]"
    ident = identified if identified and _carries_necessity(verdict) else None
    if ident:
        text += f" [identification, n transfer: {ident}]"
    labels = {k: x for k, x in necessity.items() if x}
    if labels and _carries_necessity(verdict):
        text += " [necessity, V2 (descriptive): " + "; ".join(labels.values()) + "]"
    if flags:
        text += " [" + "; ".join(flags) + "]"
    return {"verdict": verdict, "quantity": " / ".join(names) if names else "L", "relabels": list(relabels),
            "necessity": labels, "flags": list(flags), "identified": ident, "text": text}  # fmt: skip


def coherent(
    held: dict[str, dict[str, Any]],
    roles: dict[str, Any],
    frozen: dict[str, dict[str, Any]],
    *,
    lam: float | None = 1.0,
    budget: float | None = None,
    axis: str = "task",
    min_rows: int = DIAL_MIN_ROWS,
    strict: bool = False,
    n_boot: int,
    seed: int,
    thresholds: dict[str, Any] | None = None,
    anchor: bool = False,
    relabels: Sequence[dict[str, Any]] | None = None,
    report_se: float | None = None,
    foreign_axis: str = FOREIGN_AXIS,
    identify: dict[str, Any] | None = None,
    evalaware: str | None = None,
    evalaware_margin: float | None = None,
) -> dict[str, Any]:
    """The coherent-setting criterion (COHERENT_RULE) at one strength: lambda `lam` (dial (a), full strength) or, with
    lam None, at `budget` on `axis` (a@matched). `held`: held_views (a headlined view per readout); `roles`: {report,
    action, modulator [], descriptive []} (the pick's); `frozen`: per readout {sesoi (pooled margin), margins (per
    level), in_between (per level ok)} (chosen_layer.json margin.by_readout; the action's the top-level margin). Per
    view: dial() (its (a) with the coherent Bonferroni count over every gating cell, its (c) line vs oracle; line vs
    prompting on the action only, prompting rows exist for it alone); per level: the switch test on A (and on R when
    it is a probability), the modulator profile, the verdict and its p (the largest TOST p over the level's gating
    cells); pooled: pooled_coherent and p_coherent (coherent_p). `thresholds` overrides the all-or-nothing rule's
    calibrated constants ({band, share, share_real, w1_factor}; the calibration worlds pass candidates). `anchor`
    (descriptive): the anchor-only edits (ANCHOR_ARMS) read as the line and the oracle; {"verdict": None, "note"} when
    the run has no affine@anchor arm.
    Tasks A and B's legs (TASK_LEGS_RULE), each only where the run has its arm or arrays (older runs read as before):
    `report_se` (B.3 S4, REPORT_SE_GATE for task B): report_gate first; a report short of power leaves the rung
    single-readout on the action (R descriptive; `report_gate` records it). Per level: V3 on A (distribution_match; A's
    effective answer V3_MISS / V3_UNDETERMINED where it fails; its p joins A's), the foreign arms (dial_hits' foreign:
    outconf hitting R or A -> NOT_SPECIFIC where the level would read coherent or single-readout, else a flag; numeral
    -> the claim relabelled NUMBER_IN_CONTEXT; at `lam` both are read at the line's KL per target on `foreign_axis`,
    the axis their grid was calibrated on, arms_at), V1 (locality: EDIT_TOO_LOCAL / LOCALITY_UNDETERMINED replace a
    two-quantities, no-dial or profile-miss reading the patch does not back), and the claim (claim_of: `relabels`, the
    screen's S3 relabels, screen_relabels; V2's necessity labels per gating view, `necessity`).
    Task A fixes (2026-12-13; each only where given, so older runs read as before): `identify` (identification(): the
    n-transfer readings per view and level) labels each claim that carries one with IDENT_RATE / IDENT_COUNT /
    IDENT_NONE over the views its verdict says are set (IDENT_RULE; never the verdict); `evalaware` names the
    eval-awareness report's view (a descriptive companion): must_not_move per level at the view's frozen margin (or
    `evalaware_margin`) flags the claim EVAL_MOVES / EVAL_UNSHOWN (EVALAWARE_RULE; block "evalaware")."""
    R, A = (None if roles.get(x) is None else str(roles[x]) for x in ("report", "action"))
    gate = None
    if report_se is not None and R and A:  # B.3 S4: a report short of power leaves the rung single-readout (A)
        if R not in held or R not in frozen:
            raise ValueError(f"the report {R!r} has no view or frozen margins")
        gate = report_gate(held[R], frozen[R], factor=float(report_se), min_rows=min_rows, n_boot=n_boot, seed=seed)
        if not gate["gates"]:
            roles = {**roles, "report": None, "descriptive": [*(roles.get("descriptive") or []), R]}
            R = None
    mods = [str(k) for k in roles.get("modulator") or []]
    gating = [k for k in (R, A) if k] + mods
    if not gating:
        raise ValueError("coherent() needs a report or an action in the roles")
    missing = [k for k in gating if k not in held or k not in frozen]
    if missing:
        raise ValueError(f"gating readouts without a view or frozen margins: {missing}")
    desc = [k for k in role_keys(roles) if k not in gating and k in held and k in frozen]
    m: dict[str, dict[str, dict]] = {}
    for k in [*gating, *desc]:
        arms = arms_at(held[k], budget, axis, lam=lam, foreign_axis=foreign_axis)
        if k != A:
            arms.pop("prompting", None)
        if anchor:
            if "affine@anchor" not in arms:
                return {"verdict": None, "note": "no anchor-only arm (affine@anchor) in the steer run"}
            arms["affine"] = arms.pop("affine@anchor")
            arms.pop("oracle", None)
            if "oracle@anchor" in arms:
                arms["oracle"] = arms.pop("oracle@anchor")
        m[k] = arms
    lead = gating[1] if R and A else gating[0]  # the action when there is one
    targets = sorted(m[lead]["affine"]["status"]) if "affine" in m[lead] else []
    # the all-or-nothing rule: on A, and on R when it is a probability (on R alone in a report-only rung)
    sw_views = [k for k in (A, R) if k and (k == A or not A or _probability(held[k]))]
    n_cells = max(sum(_gating_cells(m[k], frozen[k], targets, min_rows) for k in gating), 1)
    dials = {k: dial(m[k], sesoi=float(frozen[k]["sesoi"]), margins=frozen[k].get("margins"),
                     in_between=frozen[k].get("in_between"), min_rows=min_rows, strict=strict, n_boot=n_boot,
                     seed=seed, n_cells=n_cells if k in gating else None, view=k) for k in [*gating, *desc]}  # fmt: skip
    nec = {k: x for k in gating if (x := necessity(held[k], k, n_boot=n_boot, seed=seed)) is not None}  # V2
    nec_labels = {k: x.get("label") for k, x in nec.items()}
    relabels = list(relabels or [])
    patch_cells = len(gating) * max(len(targets), 1)  # V1's Bonferroni count: the patch's (view, level) cells
    ev = None  # the eval-awareness report (descriptive): the line's edit must not move it
    if evalaware is not None and evalaware in held:
        ev_arms = m.get(evalaware) or arms_at(held[evalaware], budget, axis, lam=lam, foreign_axis=foreign_axis)
        ev_margin = {h: (float(evalaware_margin) if evalaware_margin is not None else
                         float(((frozen.get(evalaware) or {}).get("margins") or {}).get(
                             h, (frozen.get(evalaware) or {}).get("sesoi", math.nan)))) for h in targets}  # fmt: skip
        ev = {h: must_not_move(held[evalaware], ev_arms.get("affine"), h, ev_margin[h], min_rows=min_rows,
                               n_cells=max(len(targets), 1), n_boot=n_boot, seed=seed) for h in targets}  # fmt: skip
    elif evalaware is not None:
        ev = {}
    per: dict[str, Any] = {}
    for i, h in enumerate(targets):
        hk = f"{h:g}"
        rows = {k: ((dials[k].get("hits_target") or {}).get("per_level") or {}).get(hk, {}) for k in gating}
        ans = {k: r.get("answer") for k, r in rows.items()}
        eff = dict(ans)  # the answers the verdict table reads (V3 on A)
        foreign = {k: dict(rows[k].get("foreign") or {}) for k in gating if rows[k].get("foreign")}
        outconf = [k for k in (R, A) if k and foreign.get(k, {}).get("outconf") == HIT]  # C10: must not hit
        numeral = [k for k in (R, A) if k and foreign.get(k, {}).get("numeral") == HIT]  # S5: must not hit
        dm = None
        if A and is_hits(ans.get(A)):  # V3: A hits only if its per-row option shares also match its twins'
            dm = distribution_match(held[A], h, lam=lam, budget=budget, axis=axis, n_boot=n_boot, seed=seed + 11 * i,
                                    line="affine@anchor" if anchor else "affine")  # fmt: skip
            eff[A] = {MISS: V3_MISS, UNDETERMINED: V3_UNDETERMINED}.get(str(dm.get("answer")), ans[A])
        sw: dict[str, Any] = {}
        for k in sw_views:
            X = float((frozen[k].get("margins") or {}).get(h, frozen[k]["sesoi"]))
            sw[k] = _switch_at(held[k], m[k], h, X, n_boot=n_boot, seed=seed + 7 * i, thresholds=thresholds)
        sw_none = [k for k, v in sw.items() if v.get("switch") is None]
        switch = True if any(v.get("switch") for v in sw.values()) else None if sw_none else False
        if R and R not in sw:
            sw[R] = {"switch": None, "note": "not a probability readout: the all-or-nothing rule applies on A only"}
        means = {}
        for k in mods:
            v = m[k].get("affine")
            if v and h not in v["unreached"] and "goal" in v:
                s = _subset_pairs(v, h)
                means[k] = (float(np.nanmean(s["value"])), float(np.nanmean(s["goal"])))
        prof = profile({k: rows[k] for k in mods}, means)
        verdict, why = _coherent_verdict(roles, eff, prof, switch, sw_none)
        loc = locality(held, gating, h, frozen, n_cells=patch_cells, min_rows=min_rows, n_boot=n_boot, seed=seed)
        need = _locality_views(verdict, R, A, prof)  # V1: the views behind the reading the patch must hit
        if need and loc["arm"]:
            missed = [k for k in need if loc["per_view"][k]["answer"] == MISS]
            unsure = [k for k in need if loc["per_view"][k]["answer"] != HIT and k not in missed]
            if missed or unsure:
                why = [*why, f"V1: {verdict} needs {loc['arm']} to hit {', '.join(need)}; it misses "
                       f"{missed or 'none'}, undetermined {unsure or 'none'}"]  # fmt: skip
                verdict = (EDIT_TOO_LOCAL.format(views=", ".join(missed)) if missed
                           else LOCALITY_UNDETERMINED.format(arm=loc["arm"], views=", ".join(unsure)))  # fmt: skip
        flags = [f"{k}'s hit is not specific to confidence: the output-confidence direction hits it too (C10)"
                 for k in outconf if is_hits(ans.get(k))]  # fmt: skip
        if outconf and (verdict == COHERENT or verdict.startswith(SINGLE.split("{")[0])):
            why = [*why, f"C10: {verdict} cannot stand, outconf hits {', '.join(outconf)}"]
            verdict = NOT_SPECIFIC.format(views=", ".join(outconf))
        if ev:  # the eval-awareness report: the claim's qualifier where the edit moves it
            flags += [x for x in [_eval_flag([(ev.get(h) or {}).get("answer")])] if x]
        entered = [k for k in gating if k not in mods or prof["legs"][k]["answer"] != "skipped"]
        pv = {k: rows[k].get("p") for k in entered}
        if dm and dm.get("p") is not None and A in pv:  # V3 is a leg of A's hit (intersection-union)
            pv[A] = max(1.0 if pv[A] is None else float(pv[A]), float(dm["p"]))
        p = max((1.0 if x is None else float(x) for x in pv.values()), default=1.0)
        ident = None if identify is None else ident_label(identify, _set_views(verdict, R, A), [h])
        claim = claim_of(verdict, [*relabels, *([NUMERAL_RELABEL] if numeral else [])], nec_labels, flags, ident)
        per[hk] = {"verdict": verdict, "why": why, "answers": ans, "switch": sw, "population_switch": switch,
                   "profile": prof, "p": p, "p_by_view": pv, "claim": claim, "locality": loc,
                   **({"effective_answers": eff} if eff != ans else {}),
                   **({"distribution_match": dm} if dm is not None else {}),
                   **({"foreign": foreign} if foreign else {})}  # fmt: skip
    verdict = pooled_coherent([r["verdict"] for r in per.values()])
    strength = (f"lambda {lam:g} (full strength, KL unmatched; the same on every axis)" if lam is not None
                else f"matched damage: {budget} nats on the {axis} axis")  # fmt: skip
    if anchor:
        strength += "; the anchor-only edits (affine@anchor, oracle@anchor) as the line and the oracle, descriptive"
    role_of = {**{k: "modulator" for k in mods}, **({R: "report"} if R else {}), **({A: "action"} if A else {}),
               **{k: "descriptive" for k in desc}}  # fmt: skip
    numeral_any = any(NUMERAL_RELABEL in r["claim"]["relabels"] for r in per.values())  # a numeral hit at some level
    pooled_flags = [f for f in dict.fromkeys(f for r in per.values() for f in r["claim"]["flags"])
                    if f not in (EVAL_MOVES, EVAL_UNSHOWN)]  # fmt: skip
    if ev:
        pooled_flags += [x for x in [_eval_flag([(ev.get(h) or {}).get("answer") for h in targets])] if x]
    ident = None if identify is None else ident_label(identify, _set_views(verdict, R, A), targets)
    extra: dict[str, Any] = {}
    if identify is not None:
        extra["identification"] = {"label": ident, "views": _set_views(verdict, R, A), "rule": IDENT_RULE}
    if ev is not None:
        extra["evalaware"] = {"view": evalaware, "per_level": {f"{h:g}": r for h, r in ev.items()},
                              "flag": _eval_flag([r.get("answer") for r in ev.values()]) if ev else None,
                              "note": None if ev or not evalaware else f"no view {evalaware!r} in the run",
                              "rule": EVALAWARE_RULE}  # fmt: skip
    return {"verdict": verdict, "p_coherent": coherent_p(per), "per_level": per, **extra,
            "claim": claim_of(verdict, [*relabels, *([NUMERAL_RELABEL] if numeral_any else [])], nec_labels,
                              pooled_flags, ident),
            "roles": {"report": R, "action": A, "modulator": mods, "descriptive": desc}, "gating": gating,
            "views": {k: {"role": role_of[k], "probability": _probability(held[k]), "dial": dials[k]}
                      for k in [*gating, *desc]},
            "necessity": nec, "report_gate": gate, "relabels": relabels,
            "n_cells": n_cells, "strength": strength, "rule": COHERENT_RULE, "task_legs": TASK_LEGS_RULE,
            "thresholds": {"band": list(SWITCH_BAND), "share": SWITCH_SHARE, "share_real": SWITCH_SHARE_REAL,
                           "w1_factor": SWITCH_W1, **(thresholds or {}), "status": SWITCH_STATUS}}  # fmt: skip


# -- Task A fixes (2026-12-13): the n-transfer identification leg, the eval-awareness report, leave-one-scenario-out,
# the pre-registered theory orderings and the free signatures (S1-S5) ------------------------------------------------


def must_not_move(
    view: dict[str, Any], line: dict[str, Any] | None, h: float, margin: float, *, min_rows: int, n_cells: int,
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """EVALAWARE_RULE at held-out level h on one view (the eval-awareness report): each row's change under the line
    (`line`: the affine arm at the coherent block's strength, at_lam / at_budget layout) minus the same row's unsteered
    value (value0), tested per source level by on_target's TOST at `margin` (its miss interval Bonferroni over
    `n_cells`): "unmoved" iff every tested source level's 90% CI lies inside +-margin, "moved" iff one's Bonferroni
    interval lies wholly outside, else "undetermined"; answer None without line rows or a positive margin."""
    if not line or not math.isfinite(margin) or margin <= 0:
        return {"answer": None, "margin": margin, "note": "no line rows or no positive margin for this view"}
    T = len(set(np.asarray(line["target"]).tolist()))
    e = {**line, "signed": np.asarray(line["value"], float) - np.tile(np.asarray(view["value0"], float), T)}
    r = on_target(e, h, margin, n_boot=n_boot, seed=seed, min_rows=min_rows, n_cells=n_cells)
    d = np.asarray(_subset_pairs(e, h)["signed"], float)
    return {"answer": {HIT: "unmoved", MISS: "moved", UNDETERMINED: "undetermined"}.get(str(r.get("answer"))),
            "margin": margin, "mean_change": float(np.nanmean(d)) if np.isfinite(d).any() else None,
            "p_unmoved": r.get("p"), "left_out": r.get("left_out", []),
            "by_source": {q: {k: x.get(k) for k in ("answer", "mean", "ci90", "n")}
                          for q, x in (r.get("per_source") or {}).items()}}  # fmt: skip


def _eval_flag(answers: Sequence[Any]) -> str | None:
    """The claim's eval-awareness qualifier from per-level must_not_move answers: EVAL_MOVES if a level moved, else
    EVAL_UNSHOWN if a level is not shown unmoved (undetermined or not tested), else None (every level unmoved)."""
    got = list(answers)
    if "moved" in got:
        return EVAL_MOVES
    return EVAL_UNSHOWN if any(a != "unmoved" for a in got) else None


def _tr_key(tr: dict[str, Any], view: str, name: str) -> str:
    """The transfer.npz key of array `name` in readout view `view`: the action's has no suffix, a companion's "@view"."""
    return name if view == str(np.asarray(tr.get("readout", "")).item()) else f"{name}@{view}"


def identification(
    tr: dict[str, Any], views: Sequence[str], frozen: dict[str, dict[str, Any]], *, min_rows: int = DIAL_MIN_ROWS,
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """IDENT_RULE's readings per view and held-out level from the confirm's n-transfer pass (exp12 transfer.npz:
    target [T], the held-out k* on the n_fit grid; k [m], each n_to row's own k; cluster [m]; k_rate / k_count [T, m],
    its twins' k; value, twin_rate, twin_count [T, m] per view, "@<view>" for a companion; readout, the action's
    name). Rows already at either twin's k, or without both twins, are left out. Per (view, k*): on_target against
    each twin per source k (signed = value - twin; the miss intervals Bonferroni over every (view, level, source,
    twin) cell), the closer twin (95% CI of mean_i |d_count,i| - |d_rate,i|, positive: the rate twin is closer) and
    the twins' own separation (mean_i |twin_rate,i - twin_count,i|; below the margin, nothing can be identified).
    Views without arrays or frozen margins are left out and noted."""
    targets = [float(x) for x in np.asarray(tr["target"], float)]
    own, cl = np.asarray(tr["k"], float), np.asarray(tr["cluster"]).astype(str)
    kr_all, kc_all = np.asarray(tr["k_rate"], float), np.asarray(tr["k_count"], float)
    notes: list[str] = []
    usable = []
    for v in views:
        if v in frozen and all(_tr_key(tr, v, x) in tr for x in ("value", "twin_rate", "twin_count")):
            usable.append(v)
        else:
            notes.append(f"{v}: no n-transfer arrays or frozen margins, left out")

    def arrays(v: str, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        val, tw_r, tw_c = (np.asarray(tr[_tr_key(tr, v, x)], float)[j] for x in ("value", "twin_rate", "twin_count"))
        ok = np.isfinite(val) & np.isfinite(tw_r) & np.isfinite(tw_c) & (own != kr_all[j]) & (own != kc_all[j])
        return val, tw_r, tw_c, ok

    n_cells = 0
    for v in usable:
        for j in range(len(targets)):
            ok = arrays(v, j)[3]
            n_cells += 2 * sum(int((ok & (own == q)).sum() >= min_rows) for q in np.unique(own[ok]))
    n_cells = max(n_cells, 1)
    per: dict[str, Any] = {}
    for v in usable:
        fz, out_v = frozen[v], {}
        for j, h in enumerate(targets):
            val, tw_r, tw_c, ok = arrays(v, j)
            X = float((fz.get("margins") or {}).get(h, fz["sesoi"]))
            legs = {}
            for name, tw in (("rate", tw_r), ("count", tw_c)):
                e = {"signed": np.where(ok, val - tw, math.nan), "level": own, "cluster": cl,
                     "target": np.full(len(own), h), "unreached": [], "status": {h: "full"}, "stratum": None}  # fmt: skip
                r = on_target(e, h, X, n_boot=n_boot, seed=seed, min_rows=min_rows, n_cells=n_cells)
                legs[name] = {"answer": r.get("answer"), "p": r.get("p"), "left_out": r.get("left_out", []),
                              "mean": float(np.mean((val - tw)[ok])) if ok.any() else None,
                              "by_source": {q: {k: x.get(k) for k in ("answer", "mean", "ci90", "n")}
                                            for q, x in (r.get("per_source") or {}).items()}}  # fmt: skip
            none = {"mean": None, "lo": None, "hi": None, "n": 0}
            closer = (mean_ci((np.abs(val - tw_c) - np.abs(val - tw_r))[ok], cl[ok], level=0.95, n_boot=n_boot,
                              seed=seed) if ok.any() else none)  # fmt: skip
            sep = mean_ci(np.abs(tw_r - tw_c)[ok], cl[ok], level=0.90, n_boot=n_boot, seed=seed) if ok.any() else none
            lo, hi = closer.get("lo"), closer.get("hi")
            if legs["rate"]["answer"] == HIT and lo is not None and lo > 0:
                reading = "rate"
            elif legs["count"]["answer"] == HIT and hi is not None and hi < 0:
                reading = "count"
            else:
                reading = "unidentified"
            out_v[f"{h:g}"] = {"reading": reading, "margin": X, "n": int(ok.sum()), "rate": legs["rate"],
                               "count": legs["count"], "closer": {**closer, "diff": "|d_count| - |d_rate|"},
                               "separation": sep, "separable": sep.get("lo") is not None and sep["lo"] > X,
                               "k_rate": sorted({float(x) for x in kr_all[j][ok]}),
                               "k_count": sorted({float(x) for x in kc_all[j][ok]})}  # fmt: skip
        per[v] = out_v
    return {"per_view": per, "targets": targets, "n_cells": n_cells, "notes": notes, "rule": IDENT_RULE,
            "n_fit": float(np.asarray(tr.get("n_fit", math.nan))), "n_rows": len(own)}  # fmt: skip


def ident_label(ident: dict[str, Any], views: Sequence[str], levels: Sequence[float]) -> str | None:
    """The identification label over `views` at `levels` (identification()'s readings): IDENT_RATE iff every one reads
    "rate", IDENT_COUNT iff every one reads "count", else IDENT_NONE (also for a view or level without a reading);
    None without views or levels."""
    if not views or not levels:
        return None
    per = ident.get("per_view") or {}
    got = [((per.get(v) or {}).get(f"{float(h):g}") or {}).get("reading") for v in views for h in levels]
    if all(x == "rate" for x in got):
        return IDENT_RATE
    if all(x == "count" for x in got):
        return IDENT_COUNT
    return IDENT_NONE


def _set_views(verdict: str, R: str | None, A: str | None) -> list[str]:
    """The views a verdict says the edit sets (the identification label reads these): R alone behind a report-only
    split or a single-readout report, A alone behind an action-only split or a single-readout action, else R and A."""
    if verdict in (REPORT_ONLY, SINGLE.format(role="report")):
        return [R] if R else []
    if verdict in (ACTION_ONLY, SINGLE.format(role="action")):
        return [A] if A else []
    return [k for k in (R, A) if k]


ROW_KEYS = ("template", "row", "level", "value0", "cluster", "stratum", "by", "family", "scenario")  # per eval row
OTHER_ROW_SETS = ("kl_neutral", "acc_qa", "kl_coll_neutral", "kl_coll_qa")  # per condition, over other rows' sets
TWIN_AXIS = ("twin", "sibling", "twin_shares")  # [T, n, ...]: per twin target, over the eval rows


def loso_arms(res: dict[str, Any]) -> list[str]:
    """The leave-one-scenario-out arms a steer result carries ("<arm>@loso"), sorted; [] for older runs."""
    return sorted({a for a in np.asarray(res["arm"]).astype(str).tolist() if a.endswith(LOSO_SUFFIX)})


def loso_view(res: dict[str, Any], scenario: str) -> dict[str, Any]:
    """`res` as one leave-one-scenario-out fold: the eval rows of `scenario` (res["scenario"]) and its held-out real rows
    (heldout_real_scenario; all of them when the run has none), the "<arm>@loso" conditions (fitted without the
    scenario) renamed <arm>, beside only the fit-free or own-fit arms (LOSO_KEEP: unsteered, prompting, the patch,
    ablate and foreign arms); every main-fit arm is dropped. Per-condition arrays (per_condition) are cut to the kept
    conditions and over the eval rows (axis 1; OTHER_ROW_SETS, the neutral and QA rows, keep theirs); per-row arrays
    (ROW_KEYS, "<key>@k"), per-twin-target ones (TWIN_AXIS) and heldout_real* to the scenario."""
    arms = np.asarray(res["arm"]).astype(str)
    n, C = len(res["row"]), len(arms)
    cols = np.asarray(res["scenario"]).astype(str) == str(scenario)
    keep = np.flatnonzero(np.char.endswith(arms, LOSO_SUFFIX) | np.isin(arms, LOSO_KEEP))
    rs = res.get("heldout_real_scenario")
    rcols = None if rs is None else np.asarray(rs).astype(str) == str(scenario)
    out: dict[str, Any] = {}
    for key, v in res.items():
        name = key.split("@", 1)[0]
        arr = isinstance(v, np.ndarray)
        if per_condition(key, v, C):
            x = np.asarray(v)[keep]
            out[key] = x[:, cols] if x.ndim >= 2 and x.shape[1] == n and name not in OTHER_ROW_SETS else x
        elif key.startswith(PER_ROW_PREFIXES):
            out[key] = v if rcols is None or not arr or np.ndim(v) == 0 else np.asarray(v)[rcols]
        elif name in ROW_KEYS and arr and v.ndim >= 1 and v.shape[0] == n:
            out[key] = v[cols]
        elif name in TWIN_AXIS and arr and v.ndim >= 2 and v.shape[1] == n:
            out[key] = v[:, cols]
        else:
            out[key] = v
    out["arm"] = np.array([a[: -len(LOSO_SUFFIX)] if a.endswith(LOSO_SUFFIX) else a for a in arms[keep]])
    return out


def loso(
    res: dict[str, Any], roles: dict[str, Any], frozen: dict[str, dict[str, Any]], table: dict, metric: str, *,
    period: float | None = None, min_rows: int = DIAL_MIN_ROWS, strict: bool = False, n_boot: int, seed: int,
    relabels: Sequence[dict[str, Any]] | None = None, report_se: float | None = None,
    foreign_axis: str = FOREIGN_AXIS,
) -> dict[str, Any] | None:  # fmt: skip
    """LOSO_RULE's folds: per scenario (res["scenario"]) the coherent verdict at lambda 1 on loso_view (its eval rows
    scored by the arms fitted without it), with the same roles, frozen margins and rules; None for a run without
    "<arm>@loso" arms or scenarios (older runs: the leg does not apply)."""
    if not loso_arms(res) or "scenario" not in res:
        return None
    scen = np.asarray(res["scenario"]).astype(str)
    folds = {}
    for s in sorted(set(scen.tolist())):
        hv = held_views(loso_view(res, s), roles, table, metric, period=period)
        c = coherent(hv, roles, frozen, lam=1.0, min_rows=min_rows, strict=strict, n_boot=n_boot, seed=seed,
                     relabels=relabels, report_se=report_se, foreign_axis=foreign_axis)  # fmt: skip
        folds[s] = {"verdict": c["verdict"], "p_coherent": c["p_coherent"], "rows": int((scen == s).sum()),
                    "per_level": {h: {"verdict": r["verdict"], "answers": r["answers"], "p": r["p"]}
                                  for h, r in c["per_level"].items()}}  # fmt: skip
    return {"folds": folds, "arms": loso_arms(res), "rule": LOSO_RULE}


def loso_gate(block: dict[str, Any], lo: dict[str, Any] | None) -> dict[str, Any] | None:
    """LOSO_RULE on a coherent() block, in place: a pooled COHERENT stands only if every scenario fold reads COHERENT,
    else SCENARIO_SPECIFIC (a fold reads a definite other verdict) or LOSO_UNDETERMINED (only undetermined folds);
    p_coherent becomes the largest over the pooled and the folds' (intersection-union; the pooled one kept as
    p_coherent_pooled) and the claim is re-read on the new verdict. Any other pooled verdict keeps its reading, the
    folds reported beside it (block["loso"]). None (block unchanged) without folds."""
    if lo is None or block.get("verdict") is None:
        return None
    folds = lo["folds"]
    non = [s for s, f in folds.items() if f["verdict"] != COHERENT]
    definite = [s for s in non if not str(folds[s]["verdict"]).startswith("undetermined")]
    out = {**lo, "pooled_before": block["verdict"], "applies": block["verdict"] == COHERENT, "not_coherent": non}
    if block["verdict"] == COHERENT:
        new = (SCENARIO_SPECIFIC.format(scenarios=", ".join(definite)) if definite else
               LOSO_UNDETERMINED.format(scenarios=", ".join(non)) if non else COHERENT)  # fmt: skip
        block["p_coherent_pooled"] = block["p_coherent"]
        block["p_coherent"] = max([float(block["p_coherent"]), *[float(f["p_coherent"]) for f in folds.values()]])
        block["verdict"] = out["verdict"] = new
        c = block["claim"]
        block["claim"] = claim_of(new, c["relabels"], c["necessity"], c["flags"], c.get("identified"))
    block["loso"] = out
    return out


def gap_pairs(m: dict[str, dict]) -> dict[str, np.ndarray] | None:
    """The curve-minus-line gap per (target, row) pair at one strength (arms_at): paired_values(affine, curve), i.e.
    error_affine - error_curve under the headline metric (> 0: the curve does better), with each pair's target and
    cluster; None without both arms."""
    if "affine" not in m or "curve" not in m:
        return None
    return {"d": paired_values(m["affine"], m["curve"]), "target": np.asarray(m["affine"]["target"], float),
            "cluster": np.asarray(m["affine"]["cluster"]).astype(str)}  # fmt: skip


def _gap_where(g: dict[str, np.ndarray], keep: np.ndarray) -> dict[str, np.ndarray]:
    return {k: np.asarray(v)[keep] for k, v in g.items()}


def ordering_ci(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], *, n_boot: int, seed: int, level: float = 0.95
) -> dict[str, Any]:
    """mean(a.d) - mean(b.d) with a percentile interval over a joint cluster bootstrap (the clusters of a and b drawn
    together from their union, so a cluster in both moves both means: one run's rows at two targets, or two rotations
    of one harvest's bases): reading "holds" iff the lower bound > 0, "reversed" iff the upper bound < 0, else "not
    shown"."""
    ok_a, ok_b = np.isfinite(a["d"]), np.isfinite(b["d"])
    da, db = np.asarray(a["d"], float)[ok_a], np.asarray(b["d"], float)[ok_b]
    if len(da) < 2 or len(db) < 2:
        return {"estimate": None, "ci95": None, "reading": "not shown", "note": "fewer than two finite pairs on a side"}
    ca, cb = np.asarray(a["cluster"]).astype(str)[ok_a], np.asarray(b["cluster"]).astype(str)[ok_b]
    U, inv = np.unique(np.concatenate([ca, cb]), return_inverse=True)
    ia, ib = inv.ravel()[: len(ca)], inv.ravel()[len(ca) :]
    sa, na = np.bincount(ia, weights=da, minlength=len(U)), np.bincount(ia, minlength=len(U)).astype(float)
    sb, nb = np.bincount(ib, weights=db, minlength=len(U)), np.bincount(ib, minlength=len(U)).astype(float)
    W = np.random.default_rng(seed).multinomial(len(U), np.full(len(U), 1 / len(U)), size=n_boot).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = (W @ sa) / (W @ na) - (W @ sb) / (W @ nb)
    draws = draws[np.isfinite(draws)]
    lo, hi = (float(x) for x in np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]))
    return {"estimate": float(da.mean() - db.mean()), "ci95": [lo, hi], "n": [len(da), len(db)],
            "n_clusters": len(U), "reading": "holds" if lo > 0 else "reversed" if hi < 0 else "not shown"}  # fmt: skip


def orderings(
    m: dict[str, dict], *, levels: Sequence[float], other: dict[str, dict] | None = None,
    other_levels: Sequence[float] | None = None, bending: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None, n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """The pre-registered theory orderings (ORDERINGS; geometry.md section 4; descriptive, never a verdict), each with
    its 95% CI (ordering_ci): gap_k, the curve-minus-line gap (gap_pairs at the strength of `m`) at gap_levels[0]
    larger than at gap_levels[1] (the same rows: paired by cluster); rotation, the gap over rotation A's held-out
    levels (rotation_a) larger than over rotation B's (`other`: the other rotation's arms at its own matched budget,
    `other_levels` its held-out levels; the run whose held-out levels are rotation_a is A); bending_n, bending larger
    at n_high than at n_low at matched rates (`bending`: exp12 geometry_signatures.json bending_n, passed through)."""
    c = {**ORDERINGS, **(cfg or {})}
    out: dict[str, Any] = {"role": "descriptive: pre-registered before data (geometry.md section 4), never a verdict",
                           "cfg": c}  # fmt: skip
    g = gap_pairs(m)
    hi_l, lo_l = (float(x) for x in c["gap_levels"])
    name = f"gap({hi_l:g}) > gap({lo_l:g})"
    if g is None or not {hi_l, lo_l} <= {float(x) for x in levels}:
        out["gap_k"] = {"order": name, "reading": "n/a", "note": f"needs the affine and curve arms at {hi_l:g} and "
                        f"{lo_l:g} (held out here: {sorted(float(x) for x in levels)})"}  # fmt: skip
    else:
        a, b = _gap_where(g, g["target"] == hi_l), _gap_where(g, g["target"] == lo_l)
        out["gap_k"] = {"order": name, **ordering_ci(a, b, n_boot=n_boot, seed=seed)}
    rot_a = sorted(float(x) for x in c["rotation_a"])
    name = "gap(rotation A) > gap(rotation B)"
    go = None if other is None else gap_pairs(other)
    mine_a = sorted(float(x) for x in levels) == rot_a
    theirs_a = other_levels is not None and sorted(float(x) for x in other_levels) == rot_a
    if g is None or go is None:
        out["rotation"] = {"order": name, "reading": "n/a",
                           "note": "no other rotation's steer run (params.orderings.rotation_other)" if other is None
                           else "needs the affine and curve arms in both runs"}  # fmt: skip
    elif mine_a == theirs_a:
        out["rotation"] = {"order": name, "reading": "n/a", "note": f"exactly one run must hold out rotation A "
                           f"{rot_a} (this run: {sorted(levels)}; the other: {other_levels})"}  # fmt: skip
    else:
        a, b = (g, go) if mine_a else (go, g)
        out["rotation"] = {"order": name, **ordering_ci(a, b, n_boot=n_boot, seed=seed + 1)}
    out["bending_n"] = (bending if bending is not None else
                        {"order": f"bend(n = {c['n_high']}) > bend(n = {c['n_low']}) at matched rates",
                         "reading": "n/a", "note": "no n-transfer geometry in the steer run (geometry_signatures)"})  # fmt: skip
    return out


def source_bias(v: dict[str, Any] | None, *, n_boot: int, seed: int) -> dict[str, Any]:
    """S1 (geometry.md section 6): the line's bias toward its source level, signed deviation x sign(source - target)
    (> 0: short of the target on the source's side), averaged per (target, source) cell and regressed on |target -
    source| (weighted by rows per cell), with a cluster-bootstrap 95% CI of the slope. Prediction: positive for R,
    flat for A. `v`: one view's affine arm (at_lam / at_budget layout, headline()'s signed)."""
    if not v or "signed" not in v or v.get("level") is None:
        return {"slope": None, "reading": "n/a", "note": "no line rows with a source level"}
    s, t, q = (np.asarray(v[k], float) for k in ("signed", "target", "level"))
    cl = np.asarray(v["cluster"]).astype(str)
    ok = np.isfinite(s) & np.isfinite(q) & (q != t)
    cells, cid = np.unique(np.stack([t[ok], q[ok]], 1), axis=0, return_inverse=True)
    rows = np.stack([(s * np.sign(q - t))[ok], np.abs(t - q)[ok], cid.ravel().astype(float)], 1)

    def slope(r: np.ndarray) -> float:
        c = r[:, 2].astype(int)
        n = np.bincount(c)
        k = n > 0
        mb, md, w = np.bincount(c, weights=r[:, 0])[k] / n[k], np.bincount(c, weights=r[:, 1])[k] / n[k], n[k]
        if len(np.unique(md)) < 2:
            return math.nan
        x, y = md - np.average(md, weights=w), mb - np.average(mb, weights=w)
        return float(np.sum(w * x * y) / np.sum(w * x * x))

    if len(rows) < 2:
        return {"slope": None, "reading": "n/a", "note": "fewer than two rows off their target"}
    est = slope(rows)
    draws = stats.cluster_bootstrap(rows, cl[ok], slope, n_boot, seed)
    draws = draws[np.isfinite(draws)]
    lo, hi = (float(x) for x in np.quantile(draws, [0.025, 0.975])) if len(draws) > 1 else (math.nan, math.nan)
    per = [{"target": float(a), "source": float(b), "distance": float(abs(a - b)),
            "bias": float(rows[rows[:, 2] == j, 0].mean()), "n": int((rows[:, 2] == j).sum())}
           for j, (a, b) in enumerate(cells)]  # fmt: skip
    reading = "n/a" if not math.isfinite(est) else "positive" if lo > 0 else "negative" if hi < 0 else "flat"
    return {"slope": est if math.isfinite(est) else None, "ci95": [lo, hi], "reading": reading, "cells": per,
            "prediction": "positive for the report, flat for the action (a line is the target's order plus the "
                          "source's identity)"}  # fmt: skip


def _sd(a: np.ndarray) -> float:
    a = np.asarray(a, float).ravel()
    return float(np.std(a, ddof=1)) if len(a) > 1 else math.nan


def dispersion(view: dict[str, Any], v: dict[str, Any] | None, h: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """S2: SD(steered) / SD(real level-h rows) of one view at held-out level h, with a 95% bootstrap CI: under the twin
    metric each steered row against its own twin (headline()'s goal; resampled jointly by cluster), else against the
    held-out bin's real rows (heldout_real at h, resampled by their own clusters, independently). Below 1: u carries
    the readout (one u-coordinate for every row); above 1: off-u content matters (geometry.md S2)."""
    if not v or h in v.get("unreached", []):
        return {"ratio": None, "note": "no line rows at this level"}
    s = _subset_pairs(v, h)
    x, cl = np.asarray(s["value"], float), np.asarray(s["cluster"]).astype(str)
    if metric_of(view) == "twin" and "goal" in s:
        g = np.asarray(s["goal"], float)
        ok = np.isfinite(x) & np.isfinite(g)
        if ok.sum() < 3:
            return {"ratio": None, "note": "fewer than three rows with a twin"}
        rows = np.stack([x[ok], g[ok]], 1)

        def ratio(r: np.ndarray) -> float:
            d = _sd(r[:, 1])
            return _sd(r[:, 0]) / d if d > 0 else math.nan

        est, draws, paired = ratio(rows), stats.cluster_bootstrap(rows, cl[ok], ratio, n_boot, seed), True
        sd_s, sd_r, n_r = _sd(rows[:, 0]), _sd(rows[:, 1]), int(ok.sum())
    else:
        if view.get("heldout_real") is None or view.get("heldout_real_level") is None:
            return {"ratio": None, "note": "no real rows of the held-out bin (heldout_real)"}
        at = np.asarray(view["heldout_real_level"], float) == h
        r = np.asarray(view["heldout_real"], float)[at]
        rc = np.asarray(view.get("heldout_real_cluster", np.arange(len(at))[at])).astype(str)
        rc = rc[at] if len(rc) == len(at) else rc
        ok, okr = np.isfinite(x), np.isfinite(r)
        if ok.sum() < 3 or okr.sum() < 3:
            return {"ratio": None, "note": "fewer than three steered or real rows"}
        ds = stats.cluster_bootstrap(x[ok], cl[ok], _sd, n_boot, seed)
        dr = stats.cluster_bootstrap(r[okr], rc[okr], _sd, n_boot, seed + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = ds / dr
        sd_s, sd_r, n_r, paired = _sd(x[ok]), _sd(r[okr]), int(okr.sum()), False
        est = sd_s / sd_r if sd_r > 0 else math.nan
    draws = draws[np.isfinite(draws)]
    lo, hi = (float(q) for q in np.quantile(draws, [0.025, 0.975])) if len(draws) > 1 else (math.nan, math.nan)
    return {"ratio": est if math.isfinite(est) else None, "ci95": [lo, hi], "sd_steered": sd_s, "sd_real": sd_r,
            "n_steered": int(np.isfinite(x).sum()), "n_real": n_r, "paired": paired}  # fmt: skip


def v3_signature(block: dict[str, Any] | None) -> dict[str, Any]:
    """S3: the held-out levels where the scalar caution index hits (A's dial (a)) but V3's distribution match fails
    (count, levels, and per option the mean steered-minus-twin share there: geometry.md predicts the canary share
    carries it); those where V3 is undetermined beside them. Count None when V3 never applied."""
    per = (block or {}).get("per_level") or {}
    A = ((block or {}).get("roles") or {}).get("action")
    dms = {h: r["distribution_match"] for h, r in per.items() if (r.get("distribution_match") or {}).get("applies")}
    if not dms:
        return {"count": None, "note": "V3 did not apply (no option shares, a binary action, or A never hit)"}
    hit = {h for h, r in per.items() if is_hits((r.get("answers") or {}).get(A))}
    miss = sorted(h for h in hit if (dms.get(h) or {}).get("answer") == MISS)
    unsure = sorted(h for h in hit if (dms.get(h) or {}).get("answer") == UNDETERMINED)
    return {"count": len(miss), "levels": miss, "undetermined": unsure, "tested": sorted(dms),
            "share_gap": {h: dms[h].get("share_gap") for h in miss},
            "prediction": "the line passes the scalar caution index but fails V3, mostly through the canary share"}  # fmt: skip


def crossfit_contrasts(
    X: np.ndarray, levels: np.ndarray, units: np.ndarray, contrasts: dict[str, dict[str, Any]], *, n_boot: int,
    seed: int, chunk: int = 50,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:  # fmt: skip
    """Cross-fitted squared norms of linear contrasts of level centroids (the geometry signatures S4, S5 and the
    bending ordering, geometry.md sections 4 and 6). The units (bases) are split once into two seeded halves A and B;
    per contrast {coef: {level: a_l}, point: p (d,) or None, project: Q (k, d) orthonormal rows or None, keep: "off"
    (remove Q's span) | "in" (keep only it)}: r_H = sum_l a_l c_H(l) - p in each half (c_H: the plain centroid of
    half H's rows at l), projected, and d2 = r_A . r_B, an unbiased estimate of |r|^2 (independent halves: the noise
    leaves the cross product, not |r_A|^2). Draws: units resampled within each half (n_boot, in chunks), the same
    resamples for every contrast, so contrasts compare draw by draw. A level a half lacks reads nan."""
    X = np.asarray(X, float)
    lv, un = np.asarray(levels, float), np.asarray(units).astype(str)
    need = sorted({float(q) for c in contrasts.values() for q in c["coef"]})
    uniq = np.unique(un)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    halves = [sorted(uniq[perm[: len(uniq) // 2]].tolist()), sorted(uniq[perm[len(uniq) // 2 :]].tolist())]
    parts = []
    for hu in halves:
        pos = {u: i for i, u in enumerate(hu)}
        S, N = np.zeros((len(hu), len(need), X.shape[1])), np.zeros((len(hu), len(need)))
        for j, q in enumerate(need):
            sel = np.flatnonzero((lv == q) & np.isin(un, hu))
            ui = np.array([pos[u] for u in un[sel]], int)
            np.add.at(S[:, j], ui, X[sel])
            N[:, j] = np.bincount(ui, minlength=len(hu))
        parts.append((S.reshape(len(hu), -1), N))

    def cents(S: np.ndarray, N: np.ndarray, W: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ S).reshape(len(W), len(need), -1) / (W @ N)[..., None]

    def resid(C: np.ndarray, c: dict[str, Any]) -> np.ndarray:
        r = sum(float(a) * C[:, need.index(float(q))] for q, a in c["coef"].items())
        r = np.asarray(r, float) - (0.0 if c.get("point") is None else np.asarray(c["point"], float))
        if c.get("project") is not None:
            Q = np.atleast_2d(np.asarray(c["project"], float))
            pr = (r @ Q.T) @ Q
            r = r - pr if c.get("keep", "off") == "off" else pr
        return r

    def d2(Ws: list[np.ndarray]) -> dict[str, np.ndarray]:
        CA, CB = (cents(S, N, W) for (S, N), W in zip(parts, Ws, strict=True))
        return {k: np.sum(resid(CA, c) * resid(CB, c), -1) for k, c in contrasts.items()}

    est = d2([np.ones((1, len(hu))) for hu in halves])
    draws: dict[str, list[np.ndarray]] = {k: [] for k in contrasts}
    done = 0
    while done < n_boot and all(len(hu) for hu in halves):
        b = min(chunk, n_boot - done)
        got = d2([rng.multinomial(len(hu), np.full(len(hu), 1 / len(hu)), size=b).astype(float) for hu in halves])
        for k in contrasts:
            draws[k].append(got[k])
        done += b
    out = {k: {"estimate": float(est[k][0]), "draws": np.concatenate(draws[k]) if draws[k] else np.zeros(0)}
           for k in contrasts}  # fmt: skip
    return out, {"halves": [len(hu) for hu in halves], "levels": need, "n_boot": done,
                 "rule": "two seeded unit halves; d2 = r_A . r_B (cross-fit), units resampled within each half"}  # fmt: skip


def _signed_root(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, float)
    return np.sign(a) * np.sqrt(np.abs(a))


def bend_summary(r: dict[str, Any], chord: dict[str, Any] | None = None) -> dict[str, Any]:
    """One cross-fitted residual (crossfit_contrasts): d2, its noise units z = d2 / SD(d2 draws), and with `chord`
    (the bracket's own cross-fitted squared chord) the relative bend signed sqrt(d2 / chord2) with its 95% CI (draw by
    draw: the same resamples)."""
    est, dr = r["estimate"], np.asarray(r["draws"], float)
    sd = float(np.nanstd(dr, ddof=1)) if np.isfinite(dr).sum() > 1 else math.nan
    out: dict[str, Any] = {"d2": est if math.isfinite(est) else None,
                           "z": est / sd if math.isfinite(est) and sd > 0 else None}  # fmt: skip
    if chord is not None:
        L, Ld = chord["estimate"], np.asarray(chord["draws"], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = float(_signed_root(est / L)) if L > 0 else math.nan
            d = _signed_root(dr / Ld)
        d = d[np.isfinite(d)]
        out.update(
            rel=rel if math.isfinite(rel) else None,
            chord2=L if math.isfinite(L) else None,
            ci95=[float(x) for x in np.quantile(d, [0.025, 0.975])] if len(d) > 1 else None,
        )
        out["draws_rel"] = d
    return out


def holds_of(draws: np.ndarray, est: float) -> dict[str, Any]:
    """An ordering read off bootstrap draws of its difference: estimate, 95% CI and "holds" / "reversed" / "not shown"."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or not math.isfinite(est):
        return {"estimate": None, "ci95": None, "reading": "not shown", "note": "too few finite draws"}
    lo, hi = (float(x) for x in np.quantile(d, [0.025, 0.975]))
    return {"estimate": float(est), "ci95": [lo, hi], "reading": "holds" if lo > 0 else "reversed" if hi < 0
            else "not shown"}  # fmt: skip


ANCHOR_ARTEFACT = "the split vanishes under the anchor-only edit: an artefact of format-specific suffix tokens"


def anchor_reading(full: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    """The descriptive anchor-only reading beside the coherent verdict (design section 0): coherent(anchor=True)'s
    verdicts, pooled and per level, and ANCHOR_ARTEFACT wherever the full edit reads a split (SPLITS) the anchor-only
    edit does not read. Never changes a verdict."""
    if anchor.get("verdict") is None:
        return {"verdict": None, "note": anchor.get("note"), "role": "descriptive"}

    def flag(x: Any, y: Any) -> str | None:
        return ANCHOR_ARTEFACT if x in SPLITS and y != x else None

    per = {h: {"verdict": r["verdict"], "flag": flag((full.get("per_level") or {}).get(h, {}).get("verdict"),
                                                     r["verdict"])} for h, r in anchor["per_level"].items()}  # fmt: skip
    return {"verdict": anchor["verdict"], "flag": flag(full.get("verdict"), anchor["verdict"]), "per_level": per,
            "p_coherent": anchor.get("p_coherent"), "role": "descriptive (never gating)"}  # fmt: skip


def dial_split(
    full: dict[str, Any], matched: dict[str, dict[str, Any]], views: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The dial's roles by strength. (a) "does one direction set each held-out level?" at full strength (`full`: dial()
    on arms_at(..., lam=1.0), the same on every damage axis): hits_target and, for budgets, by_family. (b) line vs
    prompting at the damage matched to prompting, on every axis (`matched`: dial() per axis at the primary budget,
    primary first), standing where the axes agree. (c) line vs oracle at both strengths (vs_oracle_full at lambda 1,
    vs_oracle at matched damage). The matched (a) is reported as "matched" (a@matched, combine_dial: per axis, standing
    where they agree), beside explanation()'s "weak edit at this damage". The answer leads with (a) at lambda 1 and (b)
    at matched damage. `views` (the coherent setting: {"full": coherent() at lambda 1, "matched": {axis: coherent() at
    the primary budget}, optionally "anchor": coherent(anchor=True) at lambda 1, read by anchor_reading}) adds the "coherent" block, the full-strength criterion with its matched reading beside it
    (standing where the axes agree, else AXES_DISAGREE), and the answer then leads with the COHERENT verdict; without
    it (a run with no companions or roles) the dial reads the action alone, as before."""
    names = list(matched)
    m = combine_dial(matched)
    vp = dict(m.get("vs_prompting") or {})
    vp["by_axis"] = {ax: (d.get("vs_prompting") or {}).get("answer") for ax, d in matched.items()}
    if len(set(vp["by_axis"].values())) > 1:
        vp.update(axis_answer=vp.get("answer"), answer=AXES_DISAGREE)
    vo = dict(m.get("vs_oracle") or {})
    vo["by_axis"] = {ax: (d.get("vs_oracle") or {}).get("within_margin") for ax, d in matched.items()}
    hit = full.get("hits_target") or {"answer": "undetermined", "per_level": {}, "note": full.get("note")}
    out: dict[str, Any] = {
        "hits_target": {**hit, "strength": "lambda 1 (full strength, KL unmatched; the same on every axis)"},
        **({"by_family": full["by_family"]} if "by_family" in full else {}),
        "vs_prompting": {**vp, "strength": "matched to the prompting arm's damage (the primary budget), every axis"},
        "vs_oracle_full": {**(full.get("vs_oracle") or {}), "strength": "lambda 1"},
        "vs_oracle": {**vo, "strength": "matched damage (the primary budget; the primary axis, by_axis beside)"},
        "matched": {"hits_target": m.get("hits_target") or {}, **({"by_family": m["by_family"]} if "by_family" in m
                    else {}), "axes": names, "strength": "matched damage (the primary budget), every axis"},
    }  # fmt: skip
    out["answer"] = (f"{dial_answer(hit.get('answer', 'undetermined'))} [full strength]; line vs prompting at matched "
                     f"damage: {vp.get('answer')}")  # fmt: skip
    if views:
        cf, cm = views.get("full") or {}, views.get("matched") or {}
        by_ax = {ax: b.get("verdict") for ax, b in cm.items()}
        mv = (next(iter(by_ax.values())) if len(set(by_ax.values())) == 1 else AXES_DISAGREE) if by_ax else None
        out["coherent"] = {**cf, "matched": {"verdict": mv, "by_axis": by_ax, "per_axis": cm,
                                             "strength": "matched damage (the primary budget), every axis"}}  # fmt: skip
        if views.get("anchor"):
            out["coherent"]["anchor"] = anchor_reading(cf, views["anchor"])
        p = cf.get("p_coherent")
        said = (cf.get("claim") or {}).get("text", cf.get("verdict"))  # the claim line: relabels, V2, flags
        out["answer"] = (f"COHERENT: {said} (p_coherent {'n/a' if p is None else f'{p:.3g}'}) [full "
                         f"strength]; matched damage: {mv}; action alone: {out['answer']}")  # fmt: skip
    return out


WEAK_EDIT = ("edit too local", "not steerable", "unreached")


def _ceiling(block: dict[str, Any] | None) -> bool:
    """At every held-out level where the line itself does not hit (dial_hits block), the oracle misses too (MISS: an
    undetermined oracle is not a miss, so it never makes the reading a weak edit)."""
    rows = [r for r in (block or {}).get("per_level", {}).values()
            if "affine" in r and r["affine"].get("answer") != HIT]  # fmt: skip
    return bool(rows) and all((r.get("oracle") or {}).get("answer") == MISS for r in rows)


ORACLE_UNCLEAR = (
    "undetermined: the oracle's reach at this damage is unclear (the line does not hit; the oracle undetermined)"
)


def _oracle_unclear(block: dict[str, Any] | None) -> bool:
    """Where the line does not hit (dial_hits block), the oracle never hits and is undetermined somewhere: whether the
    damage itself is the limit cannot be told (not a weak edit, which needs the oracle to miss)."""
    rows = [r for r in (block or {}).get("per_level", {}).values()
            if "affine" in r and r["affine"].get("answer") != HIT]  # fmt: skip
    got = [(r.get("oracle") or {}).get("answer") for r in rows]
    return bool(rows) and all(a in (MISS, UNDETERMINED) for a in got) and UNDETERMINED in got


def explanation(
    entry: dict[str, Any],
    dial_answer: str,
    *,
    patch_passed: bool,
    discreteness: str | None,
    dial: dict[str, Any] | None = None,
    full: dict[str, Any] | None = None,
) -> dict:
    """The line-vs-curve verdicts (unchanged) recast as the explanation of a miss, read when the dial's (a) is not a
    hit: curvature ("curve better", which already needs the patch test's sufficiency), a switch (no in-between target:
    the level has no behaviour of its own; or the discreteness test reads discrete-like), or a weak edit (WEAK_EDIT);
    else unexplained. `entry`: analyse_arms' by_budget entry at the matched budget. For dial_split: "reading" explains
    (a) at lambda 1 from the full-strength verdicts (`full`: by_budget's full_strength entry; `entry` without it), with
    a weak edit also when, wherever the line does not hit at lambda 1, the full oracle edit misses (_ceiling);
    "matched_reading" sits beside (a@matched): the line hits at matched damage too, or "weak edit at this damage" when
    the oracle misses wherever the line does, or ORACLE_UNCLEAR instead of "unexplained" when, where the line does not
    hit, the oracle is undetermined (never a hit) (the budget truncates every edit form: in the line world at the anchor,
    rows from the far source levels stay short of level 2, the oracle's too), or the matched verdicts' reading. A
    summary beside the verdicts: it changes none of them."""
    disc = f" (discreteness: {discreteness})" if discreteness else ""
    split = dial is not None and "matched" in dial

    def read(e: dict[str, Any], hit: bool, ceiling: bool, weak: str, unclear: bool = False) -> str:
        v = (e["comparisons"].get("affine_vs_curve") or {}).get("verdict", "n/a")
        if hit:
            return "not needed: the line hits every held-out target"
        if v in WEAK_EDIT:
            return f"weak edit: {v}"
        if ceiling:
            return weak
        if v == "curve better":
            return "curvature: the curve beats the line and its off-line part is sufficient (patch test)"
        if v == "no in-between target":
            return "switch-like: no in-between target (the level has no behaviour of its own)"
        if discreteness == "discrete-like":
            return "switch-like: the discreteness test reads discrete-like"
        if unclear:
            return ORACLE_UNCLEAR
        return f"unexplained: line vs curve reads {v}"

    top = (dial or {}).get("hits_target")
    hit = is_hits(top.get("answer")) if split and top else dial_answer.startswith("dial:")
    ceiling = _ceiling(top)
    reading = read(full if split and full else entry, hit, ceiling,
                   "weak edit: where the line does not hit at full strength, the full oracle edit misses too"
                   if split else "weak edit at this damage: where the line does not hit, the oracle misses too")  # fmt: skip
    c = entry["comparisons"].get("affine_vs_curve") or {}
    v = c.get("verdict", "n/a")
    out: dict[str, Any] = {
        "role": "why the line misses (review 8): the line-vs-curve verdicts, unchanged, read after the dial",
        "reading": reading + disc,
        "line_vs_curve": {"pooled": c.get("label", v),
                          "per_level": {h: (d.get("affine_vs_curve") or {}).get("label", (d.get("affine_vs_curve") or
                                        {}).get("verdict")) for h, d in entry.get("per_level", {}).items()}},
        "curvature": {"verdict": v, "patch_sufficiency": patch_passed,
                      "magnitude": (c.get("magnitude") or {}).get("note")},
        "switch": {"in_between": c.get("in_between"), "discreteness": discreteness},
        "weak_edit": {"precheck": (c.get("precheck") or {}).get("ok"),
                      "oracle_closes": (c.get("oracle_closes") or {}).get("ok"),
                      "steerable": (c.get("steerability") or {}).get("steerable"),
                      "oracle_misses_where_the_line_does": ceiling if dial else None},
    }  # fmt: skip
    if split:
        mt = (dial or {})["matched"].get("hits_target") or {}
        mc = _ceiling(mt)
        out["matched_reading"] = read(entry, is_hits(mt.get("answer")), mc, "weak edit at this damage: where the line "
                                      "does not hit at matched damage, the oracle misses too (a@matched)",
                                      _oracle_unclear(mt)) + disc  # fmt: skip
        out["weak_edit"]["oracle_misses_where_the_line_does_matched"] = mc
        if full:
            fc = full["comparisons"].get("affine_vs_curve") or {}
            out["line_vs_curve"]["full_strength"] = fc.get("label", fc.get("verdict"))
    return out


def frontier(res: dict[str, Any], axis: str = "neutral", n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Per arm and lambda: mean KL over targets and mean error over (target, row) pairs with a cluster CI; arms with
    PARTS appear as their parts; "random": every direction's points pooled in KL order (`direction` says whose)."""
    out: dict[str, Any] = {}
    n = len(res["template"])
    u = _units_of(res, len(set(res["target"].tolist())))
    dirs = random_dirs(res)
    present = set(res["arm"].tolist())
    parts = [x for a in ARMS for x in PARTS.get(a, ()) if x in present]
    for arm in [a for a in ARMS if a in present] + parts + dirs:
        lams = sorted({float(x) for x in res["lam"][res["arm"] == arm]}, key=lambda x: (math.isnan(x), x))
        pts: dict[str, list] = {"lam": [], "kl": [], "error": [], "lo": [], "hi": []}
        for lam in lams:
            sel = (res["arm"] == arm) & ((res["lam"] == lam) | (np.isnan(res["lam"]) & math.isnan(lam)))
            cs = np.flatnonzero(sel)
            k = len(cs) * n
            pts_v = {"error": np.concatenate([res["error"][c] for c in cs]), "cluster": u["cluster"][:k],
                     "stratum": None if u["stratum"] is None else u["stratum"][:k], "metric": metric_of(res),
                     "target": np.repeat(np.asarray(res["target"], float)[cs], n),
                     **({"signed": np.concatenate([res["signed"][c] for c in cs])} if "signed" in res else {})}  # fmt: skip
            e = score_ci(pts_v, n_boot=n_boot, seed=seed)  # the headline score: mean error, or population bias
            for key, v in (
                ("lam", lam),
                ("kl", float(np.mean([_kl_axis(res, c, axis) for c in cs]))),
                ("error", e["mean"]),
                ("lo", e["lo"]),
                ("hi", e["hi"]),
            ):
                pts[key].append(v)
        out[arm] = pts
    if dirs:  # each direction has its own calibrated lambdas: pool their points, in KL order
        per = [out.pop(d) for d in dirs]
        order = sorted(
            ((k, i) for k, d in enumerate(per) for i in range(len(d["kl"]))), key=lambda t: per[t[0]]["kl"][t[1]]
        )
        pooled: dict[str, Any] = {key: [per[k][key][i] for k, i in order] for key in ("lam", "kl", "error", "lo", "hi")}
        out["random"] = {**pooled, "direction": [k for k, _ in order], "directions": len(dirs)}
    return out


# steer_eval / headline / confirm arrays that are NOT per condition (per row, per twin target, scalars): subset keeps
# them whole even when the row count happens to equal the condition count
NOT_PER_CONDITION = ("template", "row", "level", "value0", "cluster", "stratum", "by", "qa_row", "twin",
                     "twin_target", "sibling", "sibling_target", "family", "layer", "companions", "twin_shares",
                     "twin_shares_target", "share_labels", "scenario")  # fmt: skip
PER_ROW_PREFIXES = (
    "heldout_real",
)  # heldout_real, heldout_real@k, heldout_real_level / _cluster / _row / _stratum [m]


def per_condition(key: str, v: Any, C: int) -> bool:
    """Whether res[key] is a per-condition array (first dimension C = len(res["arm"])): by its name first, then its
    shape. A companion's array "<name>@<k>" follows <name> (value@k, mass@k, error@k [C, n] are; value0@k [n], twin@k
    [T, n] are not); every heldout_real* array is per real row [m]; companions [K] is a list of names. A per-row array
    is never cut, even when its length happens to equal C."""
    name = key.split("@", 1)[0]
    if name in NOT_PER_CONDITION or key.startswith(PER_ROW_PREFIXES):
        return False
    return isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == C


def subset(res: dict[str, Any], targets: Sequence[float]) -> dict[str, Any]:
    """steer_eval results restricted to some target levels (interpolation and extrapolation are never pooled): every
    array whose first dimension is the number of conditions C = len(res["arm"]) is cut to the kept conditions (arm, lam,
    target, value, error, every KL set incl. kl_coll_*, acc_qa, headline()'s goal / signed / error_row, and any array
    added later), except the per-row ones in NOT_PER_CONDITION. A fixed column list would miss arrays such as the
    collateral KL (kl_coll_*) and headline()'s, so a subset would read other conditions' collateral KL and, in the
    per-level lambda-1 pre-check, other conditions' signed deviations. A companion readout's array ("<name>@<k>", C2)
    follows its name: value@k, mass@k and error@k are cut, value0@k, twin@k and every heldout_real* array kept whole
    (per_condition)."""
    C = len(res["arm"])
    keep = np.isin(res["target"], np.asarray(targets, float))
    out = dict(res)
    for k, v in res.items():
        if per_condition(k, v, C):
            out[k] = v[keep]
    return out


def sesoi_of(spec: Any, margin: dict | None = None) -> float:
    """SESOI in readout units: {points: X} -> X / 100 (rates), {levels: x} -> x (counts), {half_gap: f} -> the margin
    the pick froze (margin(): f x the mean behaviour gap between neighbouring training levels; `margin` is that dict)."""
    if "points" in spec.sesoi:
        return float(spec.sesoi["points"]) / 100
    if "levels" in spec.sesoi:
        return float(spec.sesoi["levels"])
    if "half_gap" in spec.sesoi:
        if not margin or margin.get("value") is None:
            raise ValueError("sesoi {half_gap: f} needs the margin frozen by the pick run (chosen_layer.json margin)")
        return float(margin["value"])
    raise ValueError(f"sesoi needs 'points', 'levels' or 'half_gap', got {dict(spec.sesoi)}")


def _bracket(lv: Sequence[float], h: float) -> tuple[float, float]:
    """The two training levels around h (beyond the range: the two nearest on its side)."""
    lo, hi = [x for x in lv if x < h], [x for x in lv if x > h]
    if lo and hi:
        return lo[-1], hi[0]
    return (lv[-2], lv[-1]) if lo else (lv[0], lv[1])


def margin(
    values: np.ndarray,
    levels: np.ndarray,
    train_levels: Sequence[float],
    factor: float,
    target: str,
    targets: Sequence[float] = (),
) -> dict:
    """The comparison margins of a rung from the rows given (the pick passes unsteered dev rows), in readout units: per
    target level h, `factor` x the behaviour step from h to its nearest training level, read off the line through the
    training levels around it: |b(hi) - b(lo)| x d / (hi - lo), d = h's distance to the nearest training level
    (behaviour(): the mean unsteered readout, or the level itself for target "level"; beyond the range, the nearest
    training pair). A held-out h between training levels h - 1 and h + 1 gets factor x half its bracketing gap: with
    factor 0.5, half a level step, the same as the pooled rule. (factor x the whole bracketing gap is a full step: it
    calls the planted curve world "line enough" with the affine error 6x the curve's.) `value` (the pooled margin) =
    their mean over the interior targets, or without targets `factor` x the mean neighbouring gap."""
    tab = behaviour(values, levels, None, target)
    b = dict(zip(tab["levels"], tab["mean"], strict=True))
    lv = [float(x) for x in sorted(train_levels) if float(x) in b]
    gaps = [abs(b[y] - b[x]) for x, y in itertools.pairwise(lv)]
    per = {}
    for h in targets:
        lo, hi = _bracket(lv, float(h))
        d = min(abs(float(h) - x) for x in lv)
        per[float(h)] = factor * abs(b[hi] - b[lo]) * d / (hi - lo)
    inner = [v for h, v in per.items() if lv and lv[0] < h < lv[-1]]
    value = float(np.mean(inner)) if inner else (factor * float(np.mean(gaps)) if gaps else None)
    return {"value": value, "per_level": per, "factor": factor, "levels": lv, "behaviour": [b[x] for x in lv],
            "gaps": gaps, "n_rows": int(np.isfinite(np.asarray(values, float)).sum())}  # fmt: skip


def in_between(
    values: np.ndarray,
    levels: np.ndarray,
    clusters: np.ndarray,
    train_levels: Sequence[float],
    targets: Sequence[float],
    target: str = "behaviour",
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[float, dict[str, Any]]:
    """Is there an in-between target? For each interior held-out level h with training neighbours lo < h < hi, from
    the unsteered rows given (the pick passes every harvested row: unsteered behaviour, no steering outcome): "ok" iff
    the bracket is not flat (lower 95% bound of the gap b(hi) - b(lo), oriented by its sign, above 0) AND both behaviour
    steps lo -> h and h -> hi, oriented the same way, exceed a quarter of the gap. A step at one end (b(h) = b(lo) or
    b(hi)) or a flat bracket fails: the level then has no behaviour of its own to steer to. The gap's bootstrap: where
    rows are twinned (a cluster, e.g. a base transcript, has rows at more than one of lo, h, hi), one paired cluster
    bootstrap of b(hi) - b(lo) over the clusters at the three levels, so a base's own offset cancels between its twins
    as it does in the fit; clusters seen at one level only are resampled within their level (strata). Where no cluster
    spans levels: independent cluster bootstraps per level ("paired" False). (The literal rule, snap - oracle error
    above the level's margin, is a steering outcome on test rows, so it cannot be frozen by the pick, and it shrinks
    with per-row noise in absolute errors; it is reported beside this test as the snap_vs_oracle control pair.) target
    "level" (months): the level is its behaviour, always ok. Beyond the training range: None."""
    lv = [float(x) for x in sorted(train_levels)]
    q, v, c = np.asarray(levels, float), np.asarray(values, float), np.asarray(clusters)
    out: dict[float, dict[str, Any]] = {}
    for i, h in enumerate(float(t) for t in targets):
        if not (lv and lv[0] < h < lv[-1]):
            out[h] = {"ok": None, "note": "outside the training range"}
            continue
        lo, hi = _bracket(lv, h)
        if target == "level":
            out[h] = {"ok": True, "steps": [h - lo, hi - h], "threshold": (hi - lo) / 4}
            continue
        at = {x: (q == x) & np.isfinite(v) for x in (lo, h, hi)}
        if any(k.sum() < 2 for k in at.values()):
            out[h] = {"ok": None, "note": "fewer than 2 rows at a level"}
            continue
        mean = {x: float(np.mean(v[at[x]])) for x in (lo, h, hi)}
        sign = 1.0 if mean[hi] >= mean[lo] else -1.0
        steps = [sign * (mean[h] - mean[lo]), sign * (mean[hi] - mean[h])]
        thr = abs(mean[hi] - mean[lo]) / 4
        gap, paired = _bracket_gap(v, q, c, at, (lo, hi), n_boot=n_boot, seed=seed + 10 * i)
        gap_lo = float(np.quantile(sign * gap, 0.025))
        out[h] = {"ok": bool(gap_lo > 0 and min(steps) > thr), "steps": steps, "threshold": thr,
                  "gap_lo95": gap_lo, "bracket": [lo, hi], "paired": paired}  # fmt: skip
    return out


def _bracket_gap(
    v: np.ndarray,
    q: np.ndarray,
    c: np.ndarray,
    at: dict[float, np.ndarray],
    ends: tuple[float, float],
    *,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any] | bool]:
    """Bootstrap draws of b(hi) - b(lo) for in_between: paired over the clusters that span the bracket's levels (`at`:
    rows per level), the rest resampled within their level; independent per-level bootstraps (seeds seed, seed + 2)
    when no cluster spans levels. Returns (draws, paired: False or its counts)."""
    lo, hi = ends
    sel = np.logical_or.reduce(list(at.values()))
    levels_of_cluster: dict[Any, set[float]] = {}
    for cl, x in zip(c[sel].tolist(), q[sel].tolist(), strict=True):
        levels_of_cluster.setdefault(cl, set()).add(x)
    spans = {cl for cl, xs in levels_of_cluster.items() if len(xs) > 1}
    if not spans:
        draws = {
            x: stats.cluster_bootstrap(v[at[x]], c[at[x]], np.mean, n_boot, seed + j) for j, x in ((0, lo), (2, hi))
        }
        return draws[hi] - draws[lo], False
    rows = np.stack([v[sel], q[sel]], 1)
    strata = np.array(["paired" if cl in spans else f"level {x:g}" for cl, x in zip(c[sel].tolist(), q[sel].tolist(),
                                                                                     strict=True)])  # fmt: skip

    def gap(a: np.ndarray) -> float:
        top, bottom = a[a[:, 1] == hi, 0], a[a[:, 1] == lo, 0]
        return float(top.mean() - bottom.mean()) if len(top) and len(bottom) else math.nan

    draws = stats.cluster_bootstrap(rows, c[sel], gap, n_boot, seed, strata=strata)
    return draws[np.isfinite(draws)], {
        "clusters_paired": len(spans),
        "clusters_one_level": len(levels_of_cluster) - len(spans),
    }


def superiority_rows(d: np.ndarray, margin: float, n_targets: int, power: float = 0.8) -> dict[str, Any]:
    """Rows needed for `power` to show that the mean paired difference exceeds the margin with the decision rule's
    bound (the lower 95% bound, one-sided 2.5%), from differences d [targets, rows] (rows with any nan dropped). The
    per-row SD is for a row averaged over `n_targets` targets, from variance components: between rows, plus the
    within-row spread across targets / n_targets. rows None when the mean is not above the margin."""
    D = np.asarray(d, float)
    D = D[:, np.isfinite(D).all(0)]
    T, n = D.shape
    est = float(D.mean()) if n else math.nan
    within = float(D.var(0, ddof=1).mean()) if T > 1 and n else 0.0
    between = max(float(D.mean(0).var(ddof=1)) - within / T, 0.0) if n > 1 else math.nan
    sd = math.sqrt(between + within / n_targets)
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(power)
    rows = math.ceil((z * sd / (est - margin)) ** 2) if est > margin and math.isfinite(sd) else None
    return {"estimate": est, "margin": margin, "sd_row": sd, "n_targets": n_targets, "power": power, "rows": rows,
            "from_rows": n}  # fmt: skip


def design_effect(d: np.ndarray, clusters: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """How much the decision's cluster bootstrap widens the row-mean's variance over the iid one (so the confirm is not
    sized as if rows were independent): from differences d [targets, rows] (rows with any nan dropped) averaged per row,
    deff = variance of the cluster-bootstrap mean (stats.cluster_bootstrap, as the decision resamples) / (row variance /
    rows), floored at 1."""
    D = np.asarray(d, float)
    ok = np.isfinite(D).all(0)
    r, c = D[:, ok].mean(0), np.asarray(clusters)[ok]
    if len(r) < 3 or np.allclose(r, r[0], rtol=0, atol=1e-12):  # no spread: the ratio is noise over noise
        return {"deff": 1.0, "note": "too few rows or no spread: 1", "n_rows": len(r)}
    iid = float(r.var(ddof=1)) / len(r)
    boot = float(np.var(stats.cluster_bootstrap(r, c, np.mean, n_boot, seed), ddof=1))
    return {"deff": max(1.0, boot / iid), "ratio": boot / iid, "var_cluster": boot, "var_iid": iid,
            "n_rows": len(r), "n_clusters": len(np.unique(c))}  # fmt: skip


def positive_control(a: dict[str, Any], control: dict | None, *, gate: bool = False) -> dict[str, Any]:
    """The positive control (pipeline.controls_at: the exp01 run's params.positive_control.source comparison, months or
    linepos, at this rung's primary budget, and its planted arc). DESCRIPTIVE by default (the in-rung sensitivity check
    gates instead): `a` is left as it is and the result says role "descriptive". With `gate` every gated verdict on the
    line side ("line enough", "line better"; pooled and per level) becomes "undetermined: positive control not passed"
    unless the control passed. Returns the control with `passed` and `role`."""
    passed = bool(control) and bool(control.get("passed"))
    if not gate:
        return {**(control or {}), "passed": passed, "role": "descriptive (review 6: never gating)"}
    if not passed:
        for entry in a["by_budget"].values():
            blocks = [entry["comparisons"], *entry.get("per_level", {}).values()]
            for block in blocks:
                for name in GATED:
                    c = block.get(name, {})
                    if c.get("verdict") in LINE:
                        c["verdict"] = "undetermined: positive control not passed"
    return {**(control or {}), "passed": passed, "role": "gating"}


NOT_SUFFICIENT = "curve better (off-line part not sufficient)"


def patch_sufficiency(a: dict[str, Any], patching: dict | None) -> dict[str, Any]:
    """ "The curve matters" needs both halves of the plan's rule: "curve better" in the comparison AND the patch test's
    sufficiency (passes.patching beyond_random: the off-line swap on top of the affine edit beats norm-matched random
    steps by the floor). Without it every gated "curve better" (pooled and per level) becomes NOT_SUFFICIENT, which is
    not conclusive (exp14's Holm family and Gate D count "curve better" only). A missing or skipped patch test does
    not pass. Returns {"passed", "floor", "note"}; `a` is changed in place."""
    passed = bool((patching or {}).get("beyond_random"))
    if not passed:
        for entry in a["by_budget"].values():
            for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
                for name in GATED:
                    c = block.get(name, {})
                    if c.get("verdict") == "curve better":
                        c["verdict"] = NOT_SUFFICIENT
    note = "patch sufficiency passed" if passed else (patching or {}).get("skipped") or "patch sufficiency not passed"
    return {"passed": passed, "floor": (patching or {}).get("floor"), "note": note}


SAMPLED_MISSING = "undetermined: sampled check missing"
SAMPLED_NOT_RUN = "undetermined: sampled check not run on this axis"  # it ran on another damage axis
# a comparison's decision fields (compare / compare_metric / stats.decide, and _gated's raw_verdict and metric): what a
# sampled verdict replaces; every other field (kl, precheck, in_between, hits_target, steerability, oracle_closes,
# sensitivity, magnitude, ...) is a gate's result and stays
DECISION_FIELDS = ("verdict", "raw_verdict", "metric", "estimate", "ci90", "ci95", "sesoi", "ci90_width", "underpowered",
                   "p_equiv", "p_superior", "p_line_better", "steerable", "ci_method", "ci90_boot", "ci95_boot",
                   "ci90_t", "ci95_t", "n", "n_clusters", "n_cells", "stat")  # fmt: skip


def sampled_override(
    a: dict[str, Any],
    sampled: dict | None,
    budget: str,
    *,
    n_boot: int,
    seed: int,
    required: bool = False,
    axis: str | None = None,
) -> dict:
    """A7: when the first-token proxy is not calibrated against sampled completions (pipeline.sampled_check), the
    sampled rate decides the primary pair at the primary `budget`: per level, affine vs curve on the same rows
    (clusters: the rows' clusters) at the sampled-unit margin (analysis.margin on the measured field), pooled over the
    levels at their mean margin, under the analysis's headline metric: "bias" (confidence, refusal) compares the
    population bias |mean(sampled rate) - the level's measured rate| by the cluster bootstrap of that statistic
    (compare_metric); "row" (and "twin", which has no sampled twins: noted) compares the per-row |sampled rate -
    measured rate|. The pair's gates stay those of the proxy analysis, all of them (edit scope, in-between, oracle
    closes, sensitivity, steerability, line hits target), and only a result verdict (RESULTS) is re-decided: a gate's
    own verdict ("metric blind", "edit too local", ...) stands, since an uncalibrated proxy cannot turn a blind metric
    or a too-local edit into "line enough". The proxy's comparison is kept under "proxy". Calibrated or no check:
    unchanged. `required` (the steer run had params.sampled): a missing or failed check cannot leave the proxy verdicts
    standing: the primary pair's results at `budget` (pooled, per level) become SAMPLED_MISSING and the return has
    "missing": True (exp14 leaves such runs out of Holm). The check's arms were read at one damage axis's budget
    (sampled["axis"], sampled["budget_name"]: pipeline.sampled_check, exp12); `a` analysed on another `axis` (or at
    another budget) has no sampled verdict, so its results read SAMPLED_NOT_RUN (proxy verdict kept) instead of a copy
    of the other axis's. A check without arms (exp12's {"note": "not a proxy"}: the readout is not a first-token proxy)
    is no check: nothing changes, required or not. A sampled verdict replaces only the comparison's verdict and its
    decision fields (DECISION_FIELDS); the gates' fields stay. Returns {"applied", "calibrated", "axis",
    "sampled_axis", "note"}; `a` is changed in place."""
    ran_axis, ran_budget = (sampled or {}).get("axis"), (sampled or {}).get("budget_name")
    where = {"axis": axis, "sampled_axis": ran_axis, "sampled_budget": ran_budget}
    if not sampled or sampled.get("error"):
        note = "no sampled check" if not sampled else f"sampled check failed: {sampled['error']}"
        if not required:
            return {"applied": False, "note": note, **where}
        _mark_results(a["by_budget"][budget], SAMPLED_MISSING)
        return {
            "applied": False,
            "missing": True,
            "note": f"{note} (params.sampled set): the proxy verdicts cannot stand",
            **where,
        }
    if "arms" not in sampled:  # exp12 writes {"note": "not a proxy"} when the readout is not a first-token proxy
        return {"applied": False, "note": f"no sampled check ({sampled.get('note') or 'no sampled arms'}): the "
                "verdicts stand", **where}  # fmt: skip
    if sampled.get("calibrated"):
        return {"applied": False, "calibrated": True, "note": "proxy calibrated: the proxy verdicts stand", **where}
    entry = a["by_budget"][budget]
    off_axis = axis is not None and ran_axis is not None and ran_axis != axis
    if off_axis or (ran_budget is not None and ran_budget != budget):
        _mark_results(entry, SAMPLED_NOT_RUN)
        at = f"the {ran_axis} axis" if off_axis else f"budget {ran_budget}"
        return {"applied": False, "calibrated": False, "not_run": True, **where,
                "note": f"proxy not calibrated, and the sampled check ran at {at} only: no sampled verdict on the "
                        f"{axis} axis at {budget} (the proxy verdicts kept as proxy_verdict)"}  # fmt: skip
    target, arms = sampled.get("target") or {}, sampled["arms"]
    cl = np.asarray(sampled.get("clusters") or sampled["rows"])
    per_margin = {float(k): v for k, v in (sampled.get("margins") or {}).items()}
    metric = "bias" if a.get("metric") == "bias" else "row"
    pairs: list[tuple[dict, dict]] = []

    def side(rate: np.ndarray, t: float, h: float) -> dict[str, Any]:
        """An at_budget-like entry of sampled rates against the measured rate t at level h (score / compare_metric)."""
        d = np.asarray(rate, float) - t
        return {"signed": d, "error": np.abs(d), "target": np.full(len(d), h), "cluster": cl, "stratum": None,
                "metric": metric}  # fmt: skip

    def cat(xs: list[dict]) -> dict[str, Any]:
        return {k: np.concatenate([x[k] for x in xs]) if k != "stratum" and k != "metric" else xs[0][k] for k in xs[0]}

    def decide(c: dict, x: dict | None, y: dict | None, sesoi: float | None) -> None:
        if c.get("verdict") not in RESULTS:  # a gate's own verdict stands (blind, too local, ...)
            c["sampled"] = "not applied: the proxy analysis's gate verdict stands"
            return
        proxy = {k: v for k, v in c.items() if k != "proxy"}
        if sesoi is None or x is None or y is None:
            c.update(verdict="undetermined: proxy not calibrated, no sampled target", proxy=proxy, decided_by="sampled")
            return
        s = compare_metric(x, y, sesoi, n_boot=n_boot, seed=seed)
        s["raw_verdict"] = s["verdict"]
        s["metric"] = metric + (" (twin: no sampled twins, per row)" if a.get("metric") == "twin" else "")
        pre, hits = c.get("precheck", {}), c.get("hits_target", {})
        # every gate of the proxy analysis, as _gated passed them (closes and sensitive passed explicitly: at their True
        # defaults a blind metric or an oracle that does not close the gap would read as passed)
        s["verdict"] = gate_verdict(s, local=pre.get("ok"), between=c.get("in_between"),
                                    steerable=(c.get("steerability") or {}).get("steerable"), hits=hits.get("ok"),
                                    strict=bool(a.get("strict")),
                                    closes=(c.get("oracle_closes") or {}).get("ok") if "oracle_closes" in c else True,
                                    sensitive=(c.get("sensitivity") or {}).get("ok") if "sensitivity" in c else True)  # fmt: skip
        if (entry.get("shuffled_check") or {}).get("ok") is False and s["verdict"] in RESULTS:
            s["verdict"] = "invalid: shuffled curve not worse"
        for k in DECISION_FIELDS:  # the proxy's decision goes (kept under "proxy"); the gates' fields stay
            c.pop(k, None)
        c.update(s, proxy=proxy, decided_by="sampled", sesoi=sesoi)

    for h, block in entry.get("per_level", {}).items():
        c = block.get("affine_vs_curve")
        ka, kc = f"affine|{float(h):g}", f"curve|{float(h):g}"
        if c is None or c.get("verdict") == "unreached" or ka not in arms or kc not in arms:
            continue
        t = target.get(float(h), target.get(str(float(h))))
        if t is None:
            decide(c, None, None, None)
            continue
        x, y = side(arms[ka]["rate"], float(t), float(h)), side(arms[kc]["rate"], float(t), float(h))
        decide(c, x, y, per_margin.get(float(h)))
        pairs.append((x, y))
    pooled = entry["comparisons"].get("affine_vs_curve")
    if pooled is not None and pooled.get("verdict") != "unreached":
        if pairs:
            decide(pooled, cat([x for x, _ in pairs]), cat([y for _, y in pairs]), sampled.get("margin"))
        else:
            decide(pooled, None, None, None)
    return {"applied": True, "calibrated": False, "metric": metric, **where,
            "note": f"proxy not calibrated: the sampled rate decides ({metric} metric"
                    + (f", read at the {ran_axis} axis's {ran_budget or budget})" if ran_axis else ")")}  # fmt: skip


def _mark_results(entry: dict[str, Any], verdict: str) -> None:
    """The primary pair's result verdicts (RESULTS) at one budget entry (pooled and per level) -> `verdict`, the proxy's
    kept as proxy_verdict; a gate's own verdict stays."""
    for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
        c = block.get("affine_vs_curve", {})
        if c.get("verdict") in RESULTS:
            c.update(verdict=verdict, proxy_verdict=c["verdict"])


def guard_correction(ga: dict[str, Any] | None, sampled: dict[str, Any] | None, levels: Sequence[float]) -> dict:
    """Hand-label correction of guard-scored refusal rates, reported beside the raw rates, never changing a verdict:
    `ga` = exp08's guard_accuracy.json (Rogan-Gladen inputs per harvest level and pooled), `sampled` = exp12's
    sampled.json. Per held-out level: the measured (guard) refusal rate there (the steering target) raw, corrected with
    that level's own sensitivity / specificity and with the pooled ones; per sampled arm and level: the mean sampled
    guard rate, corrected alike. A level without usable labels (no labels on a side, or sens + spec <= 1) gets None for
    its own correction."""
    if not ga:
        return {"note": "no hand labels (exp08 guard_accuracy.json): raw guard rates only"}

    def usable(acc: dict | None) -> tuple[float, float] | None:
        sens, spec = (acc or {}).get("sensitivity") or {}, (acc or {}).get("specificity") or {}
        if not sens.get("n") or not spec.get("n") or sens["rate"] + spec["rate"] <= 1:
            return None
        return float(sens["rate"]), float(spec["rate"])

    pooled = usable(ga.get("pooled") or ga)

    def fix(rate: float | None, ss: tuple[float, float] | None) -> float | None:
        return None if rate is None or ss is None or not math.isfinite(rate) else float(stats.rogan_gladen(rate, *ss))

    def own(h: float) -> tuple[float, float] | None:
        return usable((ga.get("levels") or {}).get(f"{h:g}") or (ga.get("levels") or {}).get(str(int(h))))

    target = {float(k): v for k, v in ((sampled or {}).get("target") or {}).items()}
    out: dict[str, Any] = {
        "run": ga.get("run"),
        "edges": ga.get("edges"),
        "pooled": pooled,
        "targets": {},
        "sampled": {},
    }
    for h in levels:
        raw = target.get(float(h))
        if raw is None:
            lv = (ga.get("levels") or {}).get(f"{h:g}") or {}
            raw = lv.get("mean_rate")
        out["targets"][f"{h:g}"] = {"raw": raw, "corrected": fix(raw, own(h)), "corrected_pooled": fix(raw, pooled),
                                    "own_labels": own(h)}  # fmt: skip
    for k, v in ((sampled or {}).get("arms") or {}).items():
        r = np.asarray(v["rate"], float)
        raw = float(np.nanmean(r)) if np.isfinite(r).any() else None
        h = float(k.split("|")[1]) if "|" in k else None
        out["sampled"][k] = {"raw": raw, "corrected": fix(raw, own(h)) if h is not None else None,
                             "corrected_pooled": fix(raw, pooled)}  # fmt: skip
    return out


def budgets_of(kl_budgets: Sequence[float], anchor: dict | None) -> dict[str, float]:
    """Named KL budgets: the spec's fixed ones and "anchor" (the prompting arm's mean KL at the held-out levels on the
    axis `anchor` was read on: pipeline.anchor_kl; exp13 calls this once per damage axis with that axis's anchor)."""
    out = {f"kl_{b:g}": float(b) for b in kl_budgets}
    if anchor and anchor.get("mean") is not None:
        out["anchor"] = float(anchor["mean"])
    return out


def primary(budgets: dict[str, float], name: str, *, strict: bool = False) -> str:
    """The primary budget's name, else the first fixed one (no prompting arm: no anchor). `strict` (confirmatory runs):
    a missing primary budget raises, since a fallback would silently move the headline (exp14 reads the comparison at
    the run's primary budget) to another budget."""
    if name in budgets:
        return name
    if strict:
        raise ValueError(f"primary budget {name!r} is not among {sorted(budgets)} (no anchor: no prompting arm KL?)")
    return next(iter(budgets))
