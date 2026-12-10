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
EXTRA_ARMS = ("oracle", "oracle_shift", "curve_shuffled")
SCOPE_ARMS = ("affine@scope", "curve@scope", "oracle@scope")
SOURCE_ARMS = ("affine@source", "curve@source")
ARMS = ("unsteered", "prompting", *LAMBDA_ARMS, *EXTRA_ARMS, *SCOPE_ARMS, *SOURCE_ARMS)
PRIMARY = ("affine_vs_curve",)  # the headline, one edit form (projection): the line vs the curve; Holm over these only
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
    "snap_vs_oracle": ("snap", "oracle"),  # A4's literal in-between rule, reported beside analysis.in_between
}
PARTS = {"snap": ("snap_lo", "snap_hi")}  # arms evaluated as parts; analysis keeps the better part per target


def mean_ci(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence[Any] | np.ndarray | None = None,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Mean with a percentile CI from the cluster bootstrap (clusters within strata, all rows of each; review 6); nan
    values dropped. Fewer than stats.SMALL_G clusters: the union of that and the t interval on cluster means ("method")."""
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
    the within-cluster correlation the curvature test must handle (review 5); clusters=None moves single rows."""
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


def _kl_axis(res: dict[str, Any], c: int | np.integer, axis: str) -> float:
    """Mean KL of condition c on the axis rows; rows an arm did not edit (nan: pipeline.mask_source) are left out."""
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
    its KL ("within" or "over" the budget, "unknown" without neutral rows for its prompt); unsteered is lambda 0.
    `reached`: every target interpolated or within."""
    targets = sorted(set(res["target"].tolist()))
    n = len(res["template"])
    acc_all = res.get("acc_qa", np.zeros((len(res["arm"]), 0)))
    errs, vals, accs, lam_at, status = [], [], [], {}, {}
    for h in targets:
        if arm in ("prompting", "unsteered"):
            cs = np.flatnonzero((res["target"] == h) & (res["arm"] == arm))
            if len(cs) == 0:
                return {}
            errs.append(res["error"][cs[0]])
            vals.append(res["value"][cs[0]])
            accs.append(acc_all[cs[0]])
            lam_at[h] = None if arm == "prompting" else 0.0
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
            lam_at[h] = None
            continue
        a, b = cs[lo], cs[hi]
        errs.append((1 - w) * res["error"][a] + w * res["error"][b])
        vals.append((1 - w) * res["value"][a] + w * res["value"][b])
        accs.append((1 - w) * acc_all[a] + w * acc_all[b])
        lam_at[h] = float((1 - w) * res["lam"][a] + w * res["lam"][b])
    return {
        "error": np.concatenate(errs),
        "value": np.concatenate(vals),
        "acc_qa": np.concatenate(accs),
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
    `arms` at this budget over the targets in `m` it reaches (1 - sum (e - e_row)^2 / sum (b - b_row)^2, centred
    within each row: the pull every target shares cancels; 1 = readouts differ across targets as their behaviours do,
    0 = no level-specific effect); steerable iff the better arm's lower 95% bound (cluster bootstrap of the ratio)
    exceeds 0. Targets an arm leaves unreached at this budget are left out (review 5: their nan readouts used to blank
    every row); fewer than two reached targets: steerable None ("undetermined": the line side cannot stand). A rung
    with one target, or equal behaviours at the reached targets, leaves efficacy undefined: then the gate falls back
    to the error drop (unsteered error minus the better arm's error, lower 95% bound above the SESOI) and says which.
    No unsteered rows or no arm: not steerable."""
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
        B = target_values(table, tg, None if by is None else np.tile(by, T)).reshape(T, n)[keep]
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

    def mean_error(a: str) -> float:
        e = m[a]["error"]
        return float(np.nanmean(e)) if np.isfinite(e).any() else math.inf

    best = min(arms, key=mean_error)
    d = m["unsteered"]["error"] - m[best]["error"]
    ci = mean_ci(d, m[best]["cluster"], strata=m[best]["stratum"], level=0.95, n_boot=n_boot, seed=seed)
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


def _subset_pairs(v: dict[str, Any], h: float) -> dict[str, Any]:
    """An at_budget result restricted to the (target, row) pairs of target h (error, value, units, status)."""
    keep = np.asarray(v["target"]) == h
    out = dict(v)
    for k in ("error", "value", "target", "template", "cluster"):
        out[k] = np.asarray(v[k])[keep]
    out["stratum"] = None if v.get("stratum") is None else np.asarray(v["stratum"])[keep]
    out["status"] = {t: st for t, st in v["status"].items() if t == h}
    out["unreached"] = [t for t in v["unreached"] if t == h]
    return out


def full_strength(res: dict[str, Any], arm: str) -> dict[str, Any]:
    """`arm` at its largest lambda (lam 1: the full edit, whatever its KL) at every target, in at_budget's layout
    (errors target-major with their units); {} when the arm is missing at some target."""
    targets = sorted(set(res["target"].tolist()))
    errs = []
    for h in targets:
        cs = _grid(res, arm, h)
        if not cs:
            return {}
        errs.append(res["error"][cs[-1]])
    return {"error": np.concatenate(errs), "lam": float(res["lam"][cs[-1]]), **_units_of(res, len(targets))}


def precheck(res: dict[str, Any], bound: str, sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Edit-scope pre-check (B2), read at lambda 1 (the full edit), not at a budget's lambda: the bound (the true
    target centroid in the curve's form) must move behaviour toward the target by more than the margin: lower 95%
    bound of mean(unsteered error - bound's error) > sesoi. If even the full true-centroid edit cannot, the edit (one
    layer, read position on) is too local for line vs curve to mean anything; a KL budget too small to reach that
    far is "unreached" instead, never "edit too local"."""
    full, zero = full_strength(res, bound), at_budget(res, "unsteered", 0.0)
    if not full or not zero:
        return {"ok": None, "note": f"no {bound} or unsteered arm"}
    d = zero["error"] - full["error"]
    ci = mean_ci(d, full["cluster"], strata=full["stratum"], level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "bound": bound, "lam": full["lam"], "sesoi": sesoi, "ok": ci["lo"] is not None and ci["lo"] > sesoi}


def hits_target(m: dict[str, dict], arm: str, bound: str, sesoi: float, *, n_boot: int, seed: int) -> dict[str, Any]:
    """Does the line hit the target (A5)? Non-inferiority of `arm` to the bound: the upper 95% (one-sided) bound of
    mean(arm error - bound error) below the margin. "line enough" without it means both arms miss alike."""
    if bound not in m or arm not in m:
        return {"ok": None, "note": f"no {bound} arm"}
    d = m[arm]["error"] - m[bound]["error"]
    ci = mean_ci(d, m[arm]["cluster"], strata=m[arm]["stratum"], level=0.90, n_boot=n_boot, seed=seed)
    return {**ci, "bound": bound, "sesoi": sesoi, "ok": ci["hi"] is not None and ci["hi"] < sesoi}


LINE = ("line enough", "line better")  # the line side of a verdict (exp14 and Gate D count both)


def gate_verdict(
    c: dict,
    *,
    local: bool | None,
    between: bool | None,
    steerable: bool | None,
    hits: bool | None,
    strict: bool = False,
) -> str:
    """The verdict of a gated pair after its checks, in order: unreached / n/a stay (a KL budget below the grid);
    "no in-between target" (the held-out level's behaviour is not between its neighbours: analysis.in_between);
    "edit too local" (even the full oracle edit, lambda 1, cannot move behaviour by the margin); "not steerable" (no
    level-specific steering: replaces the line side and "undetermined"; steerable None, fewer than two targets reached:
    the line side becomes "undetermined: steerability undefined"); the line side ("line enough", "line better")
    also needs the line to hit the target ("both miss the target" otherwise; "undetermined: no oracle bound" without
    the bound). A missing in-between or edit-scope check (None: fewer than 2 rows at a level, no oracle arm) does not
    change the verdict, except with `strict` (confirmatory runs, review 5): then any result ("curve better", the line
    side, "undetermined") becomes "undetermined: check missing"."""
    v = c.get("verdict", "n/a")
    if v in ("unreached", "n/a"):
        return v
    if between is False:
        return "no in-between target"
    if local is False:
        return "edit too local"
    if steerable is False and v in (*LINE, "undetermined"):
        return "not steerable"
    if strict and (between is None or local is None) and v in (*LINE, "curve better", "undetermined"):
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
) -> dict[str, Any]:
    """A gated pair on the pairs in m: paired decision (stats.decide), the pre-check `pre` (precheck, lambda 1),
    line-hits-target, gated verdict (`strict`: gate_verdict's)."""
    x, y = COMPARISONS[name]
    below = sorted(set(m[x]["unreached"]) | set(m[y]["unreached"]))
    if below:
        return {"verdict": "unreached", "unreached_targets": below, "sesoi": sesoi, "steerability": steer_gate,
                "note": "the budget is below the smallest lambda's KL at these targets: no verdict"}  # fmt: skip
    c = compare(m[x]["error"], m[y]["error"], m[x]["cluster"], sesoi, strata=m[x]["stratum"], n_boot=n_boot, seed=seed)
    hits = hits_target(m, x, BOUND[name], sesoi, n_boot=n_boot, seed=seed)
    c.update(raw_verdict=c["verdict"], precheck=pre, hits_target=hits, in_between=between,
             steerability=steer_gate, kl=kl_note(m, (x, y)))  # fmt: skip
    c["verdict"] = gate_verdict(c, local=pre["ok"], between=between, steerable=steer_gate.get("steerable"),
                                hits=hits["ok"], strict=strict)  # fmt: skip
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
    family: Sequence[tuple[str, str]] = (),
    n_boot: int = 10_000,
    seed: int = 0,
    strict: bool = False,
) -> dict[str, Any]:
    """Errors at each KL budget per arm and the decisions. Gated pairs (affine vs curve, the primary; its scope and
    source variants) get a verdict per target level (`per_level`, margin = margins[level], else sesoi) and pooled over
    the levels (`comparisons`, margin = sesoi), each behind: the edit-scope pre-check (the oracle moves behaviour by
    the margin), the in-between test (in_between[level], frozen by the pick; pooled: every level), the steerability
    gate (contrast efficacy over the targets) and, for "line enough", the line hitting the target (affine - oracle
    within the margin). Other pairs are controls, pooled, labelled "<y> beats <x>" / "equivalent". Also: the share
    moved the wrong way, the distance to the prompting arm's readout on the same row (to_prompting), the KL note
    ("matched" / "within budget"), Holm across the family [(comparison, budget name)] on the pooled pairs, and
    per-template estimates with leave-one-template-out verdicts of the primary pair (template_sensitivity). `strict`
    (confirmatory runs): a missing in-between test (a level's None; pooled: any level's) or edit-scope pre-check
    blocks the result ("undetermined: check missing", gate_verdict)."""
    out: dict[str, Any] = {"budgets": budgets, "sesoi": sesoi, "margins": margins or {}, "axis": axis,
                           "in_between": in_between or {}, "strict": strict, "by_budget": {}}  # fmt: skip
    T = len(set(res["target"].tolist()))
    qa_units = np.tile(res.get("qa_row", np.zeros(0)), T)
    by = res.get("by")
    levels = sorted(set(res["target"].tolist()))
    pre = {  # the edit-scope pre-check at lambda 1: one per gated pair and level, whatever the budget
        name: {"pooled": precheck(res, BOUND[name], sesoi, n_boot=n_boot, seed=seed),
               **{h: precheck(subset(res, [h]), BOUND[name], (margins or {}).get(h, sesoi), n_boot=n_boot, seed=seed)
                  for h in levels}}
        for name in GATED if all(a in set(res["arm"].tolist()) for a in COMPARISONS[name])
    }  # fmt: skip
    for bname, b in budgets.items():
        m = arms_at(res, b, axis)
        entry: dict[str, Any] = {"budget": b, "arms": {}, "comparisons": {}, "per_level": {}}
        for a, v in m.items():
            entry["arms"][a] = {
                "error": mean_ci(v["error"], v["cluster"], strata=v["stratum"], n_boot=n_boot, seed=seed),
                "reached": v["reached"],
                "status": v["status"],
                "kl": "matched" if v["reached"] else "within budget",
                "lam": v["lam"],
                "moved_wrong_way": worse_share(res, v, table, period),
                "qa_accuracy": mean_ci(v["acc_qa"], qa_units, n_boot=n_boot, seed=seed) if len(qa_units) else None,
            }
            if "chosen" in v:
                entry["arms"][a]["chosen"] = v["chosen"]
            if "prompting" in m and a != "prompting":
                d = np.abs(v["value"] - m["prompting"]["value"])  # distance to the same row under the real prompt
                d = np.minimum(d, period - d) if period is not None else d
                entry["arms"][a]["to_prompting"] = mean_ci(
                    d, v["cluster"], strata=v["stratum"], n_boot=n_boot, seed=seed
                )
            if "directions" in v:
                d = [x for x in v["directions"] if x is not None]
                entry["arms"][a]["directions"] = {"n": len(v["directions"]), "mean_error": v["directions"],
                                                  "chosen": v["median_direction"],
                                                  **({"min": min(d), "median": float(np.median(d)), "max": max(d)} if d else {})}  # fmt: skip
        for name, (x, y) in COMPARISONS.items():
            if x not in m or y not in m:
                continue
            if name not in GATED:
                c = compare(m[x]["error"], m[y]["error"], m[x]["cluster"], sesoi, strata=m[x]["stratum"],
                            n_boot=n_boot, seed=seed) if not (m[x]["unreached"] or m[y]["unreached"]) else {
                    "verdict": "unreached", "unreached_targets": sorted(set(m[x]["unreached"]) | set(m[y]["unreached"]))}  # fmt: skip
                c["verdict"] = control_label(c["verdict"], x, y)
                entry["comparisons"][name] = c
                continue
            gate = steerability(m, (x, y), sesoi, table=table, by=by, period=period, n_boot=n_boot, seed=seed)
            ib = [(in_between or {}).get(h) for h in levels]
            between = None if not in_between else False if False in ib else None if strict and None in ib else True
            entry["comparisons"][name] = _gated(m, name, sesoi, between=between, pre=pre[name]["pooled"],
                                                steer_gate=gate, n_boot=n_boot, seed=seed, strict=strict)  # fmt: skip
            for h in levels:
                sub = {a: _subset_pairs(v, h) for a, v in m.items()}
                mh = (margins or {}).get(h, sesoi)
                c = _gated(sub, name, mh, between=(in_between or {}).get(h), pre=pre[name][h], steer_gate=gate,
                           n_boot=n_boot, seed=seed, strict=strict)  # fmt: skip
                entry["per_level"].setdefault(f"{h:g}", {})[name] = c
        entry["shuffled_check"] = shuffled_check(m, n_boot=n_boot, seed=seed)
        if entry["shuffled_check"]["ok"] is False:
            for block in (entry["comparisons"], *entry["per_level"].values()):
                for name in GATED:
                    if block.get(name, {}).get("verdict") in RESULTS:
                        block[name]["verdict"] = "invalid: shuffled curve not worse"
        if "affine" in m and "curve" in m and not (m["affine"]["unreached"] or m["curve"]["unreached"]):
            entry["templates"] = template_sensitivity(m["affine"], m["curve"], sesoi, n_boot=min(n_boot, 2000),
                                                      seed=seed)  # fmt: skip
        entry["prompting_minus_best"] = prompting_minus_best(m, n_boot=n_boot, seed=seed)
        out["by_budget"][bname] = entry
    fam = [(c, b) for c, b in family if "p_equiv" in out["by_budget"].get(b, {}).get("comparisons", {}).get(c, {})]
    if fam:
        cmp = [out["by_budget"][b]["comparisons"][c] for c, b in fam]
        eq, sup = stats.holm([x["p_equiv"] for x in cmp]), stats.holm([x["p_superior"] for x in cmp])
        lb = stats.holm([x["p_line_better"] for x in cmp])
        out["holm"] = [
            {
                "comparison": c,
                "budget": b,
                "p_equiv_holm": float(e),
                "p_superior_holm": float(s),
                "p_line_better_holm": float(q),
                "line_enough": bool(e < 0.05) and x["verdict"] == "line enough",
                "line_better": bool(q < 0.025) and x["verdict"] == "line better",
                "curve_better": bool(s < 0.025) and x["verdict"] == "curve better",
                "verdict": x["verdict"],
            }
            for (c, b), e, s, q, x in zip(fam, eq, sup, lb, cmp, strict=True)
        ]
    return out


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
    d = m["curve_shuffled"]["error"] - m["curve"]["error"]
    ci = mean_ci(d, m["curve"]["cluster"], strata=m["curve"]["stratum"], level=0.95, n_boot=n_boot, seed=seed)
    return {**ci, "ok": ci["lo"] is not None and ci["lo"] > 0}


def label_discreteness(a: dict[str, Any], verdict: str | None) -> None:
    """Discreteness (exp12's Spokes-style test on dev rows) beside every curve verdict, never gating: each gated
    comparison gets "discreteness" and a display "label" ("curve better (discrete-like)"; other verdicts unchanged).
    `a` is changed in place; its "verdict" fields stay as they are (exp14 and Holm read them)."""
    disc = verdict or "discreteness n/a"
    for entry in a["by_budget"].values():
        for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
            for name in GATED:
                c = block.get(name)
                if c is not None:
                    c["discreteness"] = disc
                    c["label"] = f"{c['verdict']} ({disc})" if c.get("verdict") == "curve better" else c.get("verdict")


def template_sensitivity(a: dict[str, Any], b: dict[str, Any], sesoi: float, *, n_boot: int, seed: int) -> dict:
    """Per-group estimates of mean(error_a - error_b) and the pooled verdict leaving each group out, the group being
    the stratum (budget: the template) or else the template; skipped with more than 30 groups (e.g. one record per
    template), where the bootstrap over clusters already carries that variation."""
    g = np.asarray(b["stratum"] if b.get("stratum") is not None else b["template"])
    groups = sorted(set(g.tolist()))
    if len(groups) < 2 or len(groups) > 30:
        return {"skipped": f"{len(groups)} groups"}
    d = np.asarray(a["error"], float) - np.asarray(b["error"], float)
    cl = np.asarray(b["cluster"])
    per = {str(k): mean_ci(d[g == k], cl[g == k], n_boot=n_boot, seed=seed) for k in groups}
    loo = {}
    for k in groups:
        keep = g != k
        c = compare(d[keep], np.zeros(int(keep.sum())), cl[keep], sesoi, n_boot=n_boot, seed=seed)
        loo[str(k)] = {"estimate": c.get("estimate"), "ci90": c.get("ci90"), "verdict": c["verdict"]}
    return {"group": "stratum" if b.get("stratum") is not None else "template", "per_group": per, "leave_one_out": loo}


def random_dirs(res: dict[str, Any]) -> list[str]:
    """The random arm's directions in `res` (random_0, random_1, ...)."""
    return sorted((a for a in set(res["arm"].tolist()) if a.startswith("random_")), key=lambda a: int(a[7:]))


def median_arm(ms: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The random arm from its directions at one budget: the median DIRECTION by mean error over its (target, row)
    pairs, a direction that some real edit achieves (review 5: the per-row median over directions was a composite
    about 8% below a typical direction). A direction unreached at any target ranks last; with an even count the lower
    of the two middle directions (the stricter control for affine). `median_direction` is its index."""
    means = [float(np.nanmean(m["error"])) if np.isfinite(m["error"]).any() else None for m in ms]
    rank = sorted(range(len(ms)), key=lambda k: (bool(ms[k]["unreached"]) or means[k] is None, means[k] or 0.0, k))
    k = rank[(len(ms) - 1) // 2]
    return {**ms[k], "directions": means, "median_direction": k}


def best_part(ms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """An arm from its parts at one budget (PARTS; snap = snap_lo, snap_hi): per target, the part with the lower mean
    error (unreached counts as worse). A best-case bound: the part is chosen on the rows it is scored on; `chosen`
    names it per target."""
    first = next(iter(ms.values()))

    def mean_error(m: dict[str, Any], h: float) -> float:
        e = m["error"][m["target"] == h]
        return float(np.nanmean(e)) if np.isfinite(e).any() else math.inf

    chosen = {h: min(ms, key=lambda a: mean_error(ms[a], h)) for h in first["status"]}
    out = {**first, **{k: first[k].copy() for k in ("error", "value", "acc_qa")}}
    k = len(first["acc_qa"]) // max(1, len(chosen))
    for i, (h, a) in enumerate(chosen.items()):  # status keys are in target order, like the QA blocks
        sel = first["target"] == h
        out["error"][sel], out["value"][sel] = ms[a]["error"][sel], ms[a]["value"][sel]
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


def arms_at(res: dict[str, Any], budget: float, axis: str = "neutral") -> dict[str, dict[str, Any]]:
    """at_budget of every arm present in `res` (ARMS order; "random" = median_arm of its directions, an arm with
    PARTS = best_part of them), arms without conditions left out."""
    present, dirs = set(res["arm"].tolist()), random_dirs(res)
    m = {}
    for a in ARMS:
        if a == "random" and dirs:
            m[a] = median_arm([at_budget(res, d, budget, axis) for d in dirs])
        elif a in PARTS and set(PARTS[a]) <= present:
            m[a] = best_part({x: at_budget(res, x, budget, axis) for x in PARTS[a]})
        elif a in present:
            m[a] = at_budget(res, a, budget, axis)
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
    best = min(arms, key=lambda a: float(np.nanmean(m[a]["error"])))
    d = m["prompting"]["error"] - m[best]["error"]
    return {"best": best, **mean_ci(d, m[best]["cluster"], strata=m[best]["stratum"], n_boot=n_boot, seed=seed)}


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
    if dirs:  # each direction has its own calibrated lambdas: pool their points, in KL order
        per = [out.pop(d) for d in dirs]
        order = sorted(
            ((k, i) for k, d in enumerate(per) for i in range(len(d["kl"]))), key=lambda t: per[t[0]]["kl"][t[1]]
        )
        pooled: dict[str, Any] = {key: [per[k][key][i] for k, i in order] for key in ("lam", "kl", "error", "lo", "hi")}
        out["random"] = {**pooled, "direction": [k for k, _ in order], "directions": len(dirs)}
    return out


def subset(res: dict[str, Any], targets: Sequence[float]) -> dict[str, Any]:
    """steer_eval results restricted to some target levels (interpolation and extrapolation are never pooled)."""
    keep = np.isin(res["target"], np.asarray(targets, float))
    cols = ("arm", "lam", "target", "value", "error", "kl_task", "kl_neutral", "acc_qa")
    return {**res, **{k: res[k][keep] for k in cols if k in res}}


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
    """The comparison margins of a rung from the rows given (the pick passes unsteered dev rows), in readout units:
    per target level h, `factor` x the behaviour step from h to its nearest training level, read off the line through
    the training levels around it: |b(hi) - b(lo)| x d / (hi - lo), d = h's distance to the nearest training level
    (behaviour(): the mean unsteered readout, or the level itself for target "level"; beyond the range, the nearest
    training pair). A held-out h between training levels h - 1 and h + 1 gets factor x half its bracketing gap: with
    factor 0.5, half a level step, as the pooled rule always was. (factor x the whole bracketing gap is a full step:
    it called the planted curve world "line enough" with the affine error 6x the curve's.) `value` (the pooled
    margin) = their mean over the interior targets, or without targets `factor` x the mean neighbouring gap."""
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
    """Is there an in-between target (A4)? For each interior held-out level h with training neighbours lo < h < hi,
    from the unsteered rows given (the pick passes every harvested row: unsteered behaviour, no steering outcome):
    "ok" iff the bracket is not flat (lower 95% bound of the gap b(hi) - b(lo), oriented by its sign, above 0;
    independent cluster bootstraps per level) AND both behaviour steps lo -> h and h -> hi, oriented the same way,
    exceed a quarter of the gap. A step at one end (b(h) = b(lo) or b(hi)) or a flat bracket fails: the level then
    has no behaviour of its own to steer to. (The literal rule, snap - oracle error above the level's margin, is a
    steering outcome on test rows, so it cannot be frozen by the pick, and it shrinks with per-row noise in absolute
    errors; it is reported beside this test as the snap_vs_oracle control pair.) target "level" (months): the level
    is its behaviour, always ok. Beyond the training range: None."""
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
        draws = {}
        for j, x in enumerate((lo, h, hi)):
            k = (q == x) & np.isfinite(v)
            if k.sum() < 2:
                break
            draws[x] = stats.cluster_bootstrap(v[k], c[k], np.mean, n_boot, seed + 10 * i + j)
        if len(draws) < 3:
            out[h] = {"ok": None, "note": "fewer than 2 rows at a level"}
            continue
        mean = {x: float(np.mean(v[(q == x) & np.isfinite(v)])) for x in (lo, h, hi)}
        sign = 1.0 if mean[hi] >= mean[lo] else -1.0
        steps = [sign * (mean[h] - mean[lo]), sign * (mean[hi] - mean[h])]
        thr = abs(mean[hi] - mean[lo]) / 4
        gap_lo = float(np.quantile(sign * (draws[hi] - draws[lo]), 0.025))
        out[h] = {"ok": bool(gap_lo > 0 and min(steps) > thr), "steps": steps, "threshold": thr,
                  "gap_lo95": gap_lo, "bracket": [lo, hi]}  # fmt: skip
    return out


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
    """How much the decision's cluster bootstrap widens the row-mean's variance over the iid one (review 5: the confirm
    was sized as if rows were independent): from differences d [targets, rows] (rows with any nan dropped) averaged
    per row, deff = variance of the cluster-bootstrap mean (stats.cluster_bootstrap, as the decision resamples) /
    (row variance / rows), floored at 1."""
    D = np.asarray(d, float)
    ok = np.isfinite(D).all(0)
    r, c = D[:, ok].mean(0), np.asarray(clusters)[ok]
    if len(r) < 3 or np.allclose(r, r[0], rtol=0, atol=1e-12):  # no spread: the ratio is noise over noise
        return {"deff": 1.0, "note": "too few rows or no spread: 1", "n_rows": len(r)}
    iid = float(r.var(ddof=1)) / len(r)
    boot = float(np.var(stats.cluster_bootstrap(r, c, np.mean, n_boot, seed), ddof=1))
    return {"deff": max(1.0, boot / iid), "ratio": boot / iid, "var_cluster": boot, "var_iid": iid,
            "n_rows": len(r), "n_clusters": len(np.unique(c))}  # fmt: skip


def positive_control(a: dict[str, Any], control: dict | None) -> dict[str, Any]:
    """Downgrade every gated verdict on the line side ("line enough", "line better"; pooled and per level; Holm's
    line_enough / line_better) to "undetermined: positive control not passed" unless `control` (pipeline.controls_at:
    the exp01 run's params.positive_control.source comparison (months or linepos) at this rung's primary budget, and
    its planted arc) passed. Returns the
    control with `passed`; `a` is changed in place."""
    passed = bool(control) and bool(control.get("passed"))
    if not passed:
        for entry in a["by_budget"].values():
            blocks = [entry["comparisons"], *entry.get("per_level", {}).values()]
            for block in blocks:
                for name in GATED:
                    c = block.get(name, {})
                    if c.get("verdict") in LINE:
                        c["verdict"] = "undetermined: positive control not passed"
        for h in a.get("holm", []):
            h["line_enough"] = h["line_better"] = False
    return {**(control or {}), "passed": passed}


NOT_SUFFICIENT = "curve better (off-line part not sufficient)"


def patch_sufficiency(a: dict[str, Any], patching: dict | None) -> dict[str, Any]:
    """ "The curve matters" needs both halves of the plan's rule: "curve better" in the comparison AND the patch test's
    sufficiency (passes.patching beyond_random: the off-line swap on top of the affine edit beats norm-matched random
    steps by the floor). Without it every gated "curve better" (pooled and per level) becomes NOT_SUFFICIENT, which is
    not conclusive (exp14's Holm family and Gate D count "curve better" only), and Holm's curve_better is False. A
    missing or skipped patch test does not pass. Returns {"passed", "floor", "note"}; `a` is changed in place."""
    passed = bool((patching or {}).get("beyond_random"))
    if not passed:
        for entry in a["by_budget"].values():
            for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
                for name in GATED:
                    c = block.get(name, {})
                    if c.get("verdict") == "curve better":
                        c["verdict"] = NOT_SUFFICIENT
        for h in a.get("holm", []):
            if h["verdict"] == "curve better":
                h.update(verdict=NOT_SUFFICIENT, curve_better=False)
    note = "patch sufficiency passed" if passed else (patching or {}).get("skipped") or "patch sufficiency not passed"
    return {"passed": passed, "floor": (patching or {}).get("floor"), "note": note}


SAMPLED_MISSING = "undetermined: sampled check missing"


def sampled_override(
    a: dict[str, Any], sampled: dict | None, budget: str, *, n_boot: int, seed: int, required: bool = False
) -> dict:
    """A7: when the first-token proxy is not calibrated against sampled completions (pipeline.sampled_check), the
    sampled rate decides the primary pair at the primary `budget`: per level, compare |sampled rate - the level's
    measured rate| of affine vs curve on the same rows (clusters: the rows' clusters) at the sampled-unit margin
    (analysis.margin on the measured field), pooled at their mean; the pair's gates (edit scope, in-between,
    steerability, line hits target) stay those of the proxy analysis. The proxy's comparison is kept under "proxy".
    Calibrated or no check: unchanged. `required` (the steer run had params.sampled, review 5): a missing or failed
    check cannot leave the proxy verdicts standing: the primary pair's results at `budget` (pooled, per level, Holm)
    become SAMPLED_MISSING and the return has "missing": True (exp14 leaves such runs out of Holm). Returns
    {"applied", "calibrated", "note"}; `a` is changed in place."""
    if not sampled or sampled.get("error"):
        note = "no sampled check" if not sampled else f"sampled check failed: {sampled['error']}"
        if not required:
            return {"applied": False, "note": note}
        entry = a["by_budget"][budget]
        for block in (entry["comparisons"], *entry.get("per_level", {}).values()):
            c = block.get("affine_vs_curve", {})
            if c.get("verdict") in RESULTS:
                c.update(verdict=SAMPLED_MISSING, proxy_verdict=c["verdict"])
        for x in a.get("holm", []):
            if x["comparison"] == "affine_vs_curve" and x["budget"] == budget:
                x.update(verdict=SAMPLED_MISSING, line_enough=False, line_better=False, curve_better=False)
        return {
            "applied": False,
            "missing": True,
            "note": f"{note} (params.sampled set): the proxy verdicts cannot stand",
        }
    if sampled.get("calibrated"):
        return {"applied": False, "calibrated": True, "note": "proxy calibrated: the proxy verdicts stand"}
    entry = a["by_budget"][budget]
    target, arms = sampled.get("target") or {}, sampled["arms"]
    cl = np.asarray(sampled.get("clusters") or sampled["rows"])
    per_margin = {float(k): v for k, v in (sampled.get("margins") or {}).items()}
    diffs, clusters = [], []

    def decide(c: dict, d_aff: np.ndarray, d_cur: np.ndarray, groups: np.ndarray, sesoi: float | None) -> None:
        proxy = {k: v for k, v in c.items() if k != "proxy"}
        if sesoi is None:
            c.update(verdict="undetermined: proxy not calibrated, no sampled target", proxy=proxy, decided_by="sampled")
            return
        s = compare(d_aff, d_cur, groups, sesoi, n_boot=n_boot, seed=seed)
        s["raw_verdict"] = s["verdict"]
        pre, hits = c.get("precheck", {}), c.get("hits_target", {})
        s["verdict"] = gate_verdict(s, local=pre.get("ok"), between=c.get("in_between"),
                                    steerable=(c.get("steerability") or {}).get("steerable"), hits=hits.get("ok"),
                                    strict=bool(a.get("strict")))  # fmt: skip
        if (entry.get("shuffled_check") or {}).get("ok") is False and s["verdict"] in RESULTS:
            s["verdict"] = "invalid: shuffled curve not worse"
        c.clear()
        c.update(s, proxy=proxy, decided_by="sampled", sesoi=sesoi)

    for h, block in entry.get("per_level", {}).items():
        c = block.get("affine_vs_curve")
        ka, kc = f"affine|{float(h):g}", f"curve|{float(h):g}"
        if c is None or c.get("verdict") == "unreached" or ka not in arms or kc not in arms:
            continue
        t = target.get(float(h), target.get(str(float(h))))
        if t is None:
            decide(c, np.zeros(0), np.zeros(0), cl, None)
            continue
        ea = np.abs(np.asarray(arms[ka]["rate"], float) - t)
        ec = np.abs(np.asarray(arms[kc]["rate"], float) - t)
        decide(c, ea, ec, cl, per_margin.get(float(h)))
        diffs.append((ea, ec))
        clusters.append(cl)
    pooled = entry["comparisons"].get("affine_vs_curve")
    if pooled is not None and pooled.get("verdict") != "unreached":
        if diffs:
            decide(pooled, np.concatenate([d[0] for d in diffs]), np.concatenate([d[1] for d in diffs]),
                   np.concatenate(clusters), sampled.get("margin"))  # fmt: skip
        else:
            decide(pooled, np.zeros(0), np.zeros(0), cl, None)
    for x in a.get("holm", []):  # Holm keeps the proxy's p-values: a call now needs the sampled verdict too
        if x["comparison"] == "affine_vs_curve" and x["budget"] == budget and pooled is not None:
            x.update(verdict=pooled["verdict"], line_enough=x["line_enough"] and pooled["verdict"] == "line enough",
                     line_better=x["line_better"] and pooled["verdict"] == "line better",
                     curve_better=x["curve_better"] and pooled["verdict"] == "curve better")  # fmt: skip
    return {"applied": True, "calibrated": False, "note": "proxy not calibrated: the sampled rate decides"}


def guard_correction(ga: dict[str, Any] | None, sampled: dict[str, Any] | None, levels: Sequence[float]) -> dict:
    """Hand-label correction of guard-scored refusal rates (review 4), reported beside the raw rates, never changing a
    verdict: `ga` = exp08's guard_accuracy.json (Rogan-Gladen inputs per harvest level and pooled), `sampled` =
    exp12's sampled.json. Per held-out level: the measured (guard) refusal rate there (the steering target) raw,
    corrected with that level's own sensitivity / specificity and with the pooled ones; per sampled arm and level: the
    mean sampled guard rate, corrected alike. A level without usable labels (no labels on a side, or sens + spec <= 1)
    gets None for its own correction."""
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
    """Named KL budgets: the spec's fixed ones and "anchor" (the prompting arm's mean KL on neutral prompts)."""
    out = {f"kl_{b:g}": float(b) for b in kl_budgets}
    if anchor and anchor.get("mean") is not None:
        out["anchor"] = float(anchor["mean"])
    return out


def primary(budgets: dict[str, float], name: str, *, strict: bool = False) -> str:
    """The primary budget's name, else the first fixed one (no prompting arm: no anchor). `strict` (confirmatory
    runs, review 5): a missing primary budget raises, since a fallback would silently drop the Holm family, which
    names the primary budget."""
    if name in budgets:
        return name
    if strict:
        raise ValueError(f"primary budget {name!r} is not among {sorted(budgets)} (no anchor: no prompting arm KL?)")
    return next(iter(budgets))
