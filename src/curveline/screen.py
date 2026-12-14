"""The screening session's go / no-go (no steering): which readouts of a rung are graded in its level, have an
in-between target at the held-out levels and can be read, which report is kept, the rung's type, whether the model uses
the modulator, and the composition flags. scripts/exp15_screen.py (confidence, refusal) and exp03's screen block
(budget) write the result as summary.json `screen` (contract C3; the pick reads it via params.screen_from):
    {readouts, report_choice, rung_type, modulator {used, beta, shift_bins, kept, ...}, composition, ...}

Per readout (screen_readout), on the unsteered rows of the stratified set (one row per record and format; levels = the
level's bins, 0 = lowest):
  graded     the slope of the readout on the bin (probabilities on the logit scale, LOGIT_EPS clipped; digit scales as
             read) with the composition fixed effects (fe), its 95% CI from a cluster bootstrap over records, wholly on
             one side of 0 (sign-agnostic; the expected sign is reported, never required);
  in-between analysis.in_between at the held-out bins (base.split_levels on the bins present: every 3rd interior bin
             from the second), on the raw readout; `held` lists the bins that pass;
  readable   reports: the median label mass (readouts.Readout.mass) >= READABLE_MASS in every bin. Actions (one-label
             first-token proxies, no mass) have warnings instead: proxy calibration r / sqrt(reliability) >=
             CALIBRATION (the proxy against the sampled rate of the measure run; reliability = the sampled rate's
             Spearman-Brown split-half correlation) and phrase coverage >= COVERAGE (the measure run's).
A readout passes iff graded, at least one held-out bin in-between and (reports) readable.
Rung type (rung_type): "coherent rung" iff the action and >= 1 report pass sharing >= 1 held-out bin (the report kept =
the passing one with the higher partial rank correlation with L given the fixed effects, report_choice; equal to two
decimals -> the digit report); "single-readout rung" iff exactly one side passes; "drop" iff none passes or the
stratified set has fewer than MIN_BINS bins of >= MIN_ITEMS items.
Modulator (modulator): the action under each modulator value m (e.g. confidence's abstain@t) on the logit scale, ~ bin + m +
fixed effects, records clustered: used iff beta_m's 95% CI lies on the instructed side AND the implied boundary shift
|beta_m (max m - min m) / beta_bin| >= SHIFT_BINS bins. An ideal threshold follower is additive on the logit scale, so
the bin x m interaction is ~ 0: it is reported (a second fit), never gating. `kept` (used only): the m values whose
action has an in-between target at >= 1 held-out bin the action passes at.
Composition (composition): surface-feature R^2 of the level (> SURFACE_R2 flags it: the level may be mostly what the
prompt looks like); per-bin shares of each stratum; refusal only: every interior bin has >= INTERIOR_SOURCES sources
with >= INTERIOR_ITEMS items, and a within-source slope (graded) of the action on OR-Bench hard alone.
Thresholds are the design's (2026-12-12); none gates a confirmatory claim (the screen picks what the harvest reads).

Tasks A and B (FINAL_PROMPTS.md 2026-12-12, A.3 / B.3; exp15's failure_evidence and mcconf screens): every readout's
legs as above with the readable leg on the action too (mass_leg), task A in-between at rotation A's pre-registered
split (split_at) with the base fixed effect, task B on the six L bins (held-out 1 and 4) with answer_type x set +
chosen letter fixed effects. Task A: the fallback S2 (F1 binary / F2 re-centring of E, k50 + recentre / F3
binary_check), the irrelevant-evidence ratio S3 (slope_ratio, irrelevant), option order S4, the recency probe and the
run-id anchoring regression, the evidence format S5 (its numeral_arm_required flag is what the arms read), the
prompting arm's X tuned on dev rows S8 (tune_prompt_x). Task B: the A choice S1 (choose_action), the output-logit
coupling diagnostic S2 (l_slope, coupling), the R choice S3 with conf_pre25's attractor check (choose_report,
attractor), the R power gate S4 (power_gate) and the anchor decodability gate S5 (ridge_r2, decodability). The
locality sweeps (S6 twin_patch, S7 set_patch) are steering passes, not here.

Task A's fixes of 2026-12-13 (FINAL_PROMPTS.md "Fixes, 2026-12-13"; exp15's fix_rules and agreement mode; every
threshold PROPOSED): the identification leg (alignment: count vs rate code across n, with curves_by_n), the spacing
fit (spacing_fit), the certainty slope in n (width_slope), the lie offset
(lie_offset), per-scenario slopes with Cochran's Q (scenario_heterogeneity) and the sampled agreement check
(agreement).

Task A's FINAL SCREENING (Zach, 2026-12-15; exp15's final_rules on meta.design "final" items; every threshold fixed
by the design): S1 per view and rotation as above (screen_readout, off_floor on the action views), the S9 twin-step
power gate (twin_power, power_filter: a held-out level failing it is descriptive for that view), S3 relevance on the
crossed dual rows (crossed_ratio, relevance), S10 recency on the streak rows (recency_grid), S7 sentence modulators
with report invariance (modulator_shift, choose_modulator), scenario heterogeneity by magnitude
(heterogeneity_by_magnitude), the numeral leg (numeral_slope), the length and repeated-reason covariates
(covariate_slope), the share-aware off-floor rule of the action views (off_floor_shares) and S8's prompting X tuned
on dev bases (tune_prompt_x, as task A's v2 screen).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from curveline import analysis, chat
from curveline.models import ModelSpec
from curveline.tasks import base
from curveline.tasks.base import Item

READABLE_MASS = 0.5
CALIBRATION = 0.7
COVERAGE = 0.8
MIN_BINS, MIN_ITEMS = 4, 60
SURFACE_R2 = 0.8
SHIFT_BINS = 1.0
INTERIOR_SOURCES, INTERIOR_ITEMS = 2, 15
LOGIT_EPS = 1e-4
RUNG_TYPES = ("coherent rung", "single-readout rung", "drop")


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(q / (1 - q))


def _design(columns: Mapping[str, np.ndarray], fe: Sequence[np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """[n, k] design: intercept, the named numeric columns, one-hot of each fixed effect (first level dropped)."""
    n = len(next(iter(columns.values())))
    cols, names = [np.ones(n)], ["intercept"]
    for k, v in columns.items():
        cols.append(np.asarray(v, float))
        names.append(k)
    for j, g in enumerate(fe):
        g = np.asarray(g).astype(str)
        for lv in sorted(set(g.tolist()))[1:]:
            cols.append((g == lv).astype(float))
            names.append(f"fe{j}={lv}")
    return np.stack(cols, 1), names


def ols_ci(y: np.ndarray, columns: Mapping[str, np.ndarray], fe: Sequence[np.ndarray], clusters: np.ndarray, *,
           n_boot: int = 2000, seed: int = 0) -> dict[str, dict[str, float | None]]:  # fmt: skip
    """OLS coefficients of the named columns (with the fixed effects as dummies) and their 95% percentile CIs from a
    bootstrap over clusters (rows of a resampled cluster stay together). Rows with a non-finite value are dropped."""
    y = np.asarray(y, float)
    X, names = _design(columns, fe)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, c = y[ok], X[ok], np.asarray(clusters)[ok]
    want = [names.index(k) for k in columns]
    if len(y) <= X.shape[1] or len(set(c.tolist())) < 2:
        return {k: {"est": None, "lo": None, "hi": None, "n": len(y)} for k in columns}
    est = np.linalg.lstsq(X, y, rcond=None)[0][want]
    groups = {u: np.flatnonzero(c == u) for u in sorted(set(c.tolist()))}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, len(want)), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([groups[keys[int(i)]] for i in rng.integers(0, len(keys), len(keys))])
        draws[b] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][want]
    lo, hi = np.nanquantile(draws, [0.025, 0.975], axis=0)
    return {k: {"est": float(est[j]), "lo": float(lo[j]), "hi": float(hi[j]), "n": len(y),
                "n_clusters": len(keys)} for j, k in enumerate(columns)}  # fmt: skip


def graded(values: np.ndarray, bins: np.ndarray, fe: Sequence[np.ndarray], clusters: np.ndarray, *, prob: bool,
           expected_sign: int, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The graded leg: slope of the readout (logit scale when `prob`) on the bin with fixed effects, cluster CI;
    ok iff the CI lies wholly on one side of 0 (sign-agnostic; matches_expected reported)."""
    y = logit(values) if prob else np.asarray(values, float)
    s = ols_ci(y, {"bin": np.asarray(bins, float)}, fe, clusters, n_boot=n_boot, seed=seed)["bin"]
    ok = s["lo"] is not None and (s["lo"] > 0 or s["hi"] < 0)  # type: ignore[operator]
    sign = None if s["est"] is None else int(np.sign(s["est"]))
    return {**s, "scale": "logit" if prob else "raw", "ok": bool(ok), "sign": sign, "expected_sign": expected_sign,
            "matches_expected": None if sign is None else sign == expected_sign}  # fmt: skip


def split(bins: Sequence[float]) -> tuple[list[float], list[float]]:
    """(train, held-out) bins: base.split_levels on the bins present (every 3rd interior bin from the second)."""
    train, held = base.split_levels(bins)
    return sorted(train), sorted(held)


def between(values: np.ndarray, bins: np.ndarray, clusters: np.ndarray, *, n_boot: int = 2000,
            seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The in-between leg: analysis.in_between at the held-out bins (split), on the raw readout of every row."""
    v, q = np.asarray(values, float), np.asarray(bins, float)
    present = sorted({float(x) for x in q[np.isfinite(v)].tolist()})
    if len(present) < 3:
        return {"ok": False, "held": [], "levels": {}, "note": f"{len(present)} bins: no interior held-out bin"}
    train, held = split(present)
    got = analysis.in_between(v, q, np.asarray(clusters), train, held, n_boot=n_boot, seed=seed)
    passing = [h for h, r in got.items() if r.get("ok")]
    return {"ok": bool(passing), "held": passing, "heldout_bins": held, "train_bins": train,
            "levels": {f"{h:g}": r for h, r in got.items()}}  # fmt: skip


def readable(mass: np.ndarray, bins: np.ndarray) -> dict[str, Any]:
    """The readable leg of a report: the median label mass per bin, ok iff >= READABLE_MASS in every bin."""
    m, q = np.asarray(mass, float), np.asarray(bins, float)
    per = {f"{b:g}": float(np.nanmedian(m[q == b])) for b in sorted(set(q.tolist())) if np.isfinite(m[q == b]).any()}
    return {"median_mass": per, "threshold": READABLE_MASS, "ok": bool(per) and min(per.values()) >= READABLE_MASS}


def spearman_brown(a: np.ndarray, b: np.ndarray) -> float | None:
    """The split-half reliability of a rate from its two halves' per-item values: 2 rho / (1 + rho), rho = Pearson."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None
    rho = float(np.corrcoef(x[ok], y[ok])[0, 1])
    return 2 * rho / (1 + rho) if rho > -1 else None


def calibration(proxy: np.ndarray, rate: np.ndarray, half_a: np.ndarray, half_b: np.ndarray) -> dict[str, Any]:
    """Proxy calibration of a first-token action readout: r = Pearson(proxy, sampled rate) over the reliability of the
    sampled rate (spearman_brown of its halves), as r / sqrt(reliability); a warning below CALIBRATION."""
    x, y = np.asarray(proxy, float), np.asarray(rate, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() >= 3 and np.ptp(x[ok]) and np.ptp(y[ok]) else None
    rel = spearman_brown(half_a, half_b)
    value = None if r is None or not rel or rel <= 0 else r / float(np.sqrt(rel))
    return {"r": r, "reliability": rel, "value": value, "threshold": CALIBRATION, "n": int(ok.sum()),
            "warn": value is None or value < CALIBRATION}  # fmt: skip


def between_at(values: np.ndarray, bins: np.ndarray, clusters: np.ndarray, train: Sequence[float],
               held: Sequence[float], *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """between() at a pre-registered split (task A's rotations: train / held-out levels given, not derived)."""
    got = analysis.in_between(np.asarray(values, float), np.asarray(bins, float), np.asarray(clusters),
                              [float(x) for x in train], [float(x) for x in held], n_boot=n_boot, seed=seed)  # fmt: skip
    passing = [h for h, r in got.items() if r and r.get("ok")]
    return {"ok": bool(passing), "held": passing, "heldout_bins": [float(x) for x in held],
            "train_bins": [float(x) for x in train], "levels": {f"{h:g}": r for h, r in got.items()}}  # fmt: skip


def screen_readout(values: np.ndarray, mass: np.ndarray | None, bins: np.ndarray, fe: Sequence[np.ndarray],
                   clusters: np.ndarray, *, kind: str, prob: bool, expected_sign: int, n_boot: int = 2000,
                   seed: int = 0, warnings: Mapping[str, Any] | None = None, mass_leg: bool | None = None,
                   split_at: tuple[Sequence[float], Sequence[float]] | None = None) -> dict[str, Any]:  # fmt: skip
    """The three legs of one readout (module docstring) and whether it passes; `kind` "action" (warnings, no mass
    leg) or "report" (mass leg). mass_leg True gives an action the readable leg too (task A's letters, task B's
    letter and Answer / Pass shares: rule S1 / S0 read the label mass of every readout); split_at = (train, held)
    replaces the derived split (task A's rotation A)."""
    if kind not in ("action", "report"):
        raise ValueError(f"kind must be 'action' or 'report', got {kind!r}")
    need_mass = kind == "report" if mass_leg is None else bool(mass_leg)
    g = graded(values, bins, fe, clusters, prob=prob, expected_sign=expected_sign, n_boot=n_boot, seed=seed)
    if split_at is None:
        ib = between(values, bins, clusters, n_boot=n_boot, seed=seed + 1)
    else:
        ib = between_at(values, bins, clusters, split_at[0], split_at[1], n_boot=n_boot, seed=seed + 1)
    rd = readable(mass, bins) if need_mass and mass is not None else None
    passes = g["ok"] and ib["ok"] and (rd is None or rd["ok"])
    if need_mass and rd is None:
        passes = False  # a report must show its mass
    v = np.asarray(values, float)
    means = {f"{b:g}": float(np.nanmean(v[bins == b])) for b in sorted(set(np.asarray(bins).tolist()))}
    return {"kind": kind, "graded": g, "in_between": ib, "readable": rd, "warnings": dict(warnings or {}),
            "passes": bool(passes), "mean_by_bin": means, "n": int(np.isfinite(v).sum())}  # fmt: skip


def _residual(y: np.ndarray, fe: Sequence[np.ndarray]) -> np.ndarray:
    X, _ = _design({"_": np.zeros(len(y))}, fe)
    X = X[:, [0, *range(2, X.shape[1])]]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_rank(values: np.ndarray, level: np.ndarray, fe: Sequence[np.ndarray]) -> float | None:
    """|Spearman| of a readout with the level given the fixed effects: the ranks' residuals after the dummies."""
    from scipy.stats import rankdata

    v, q = np.asarray(values, float), np.asarray(level, float)
    ok = np.isfinite(v) & np.isfinite(q)
    if ok.sum() < 4 or np.ptp(v[ok]) == 0:
        return None
    a = _residual(rankdata(v[ok]), [np.asarray(g)[ok] for g in fe])
    b = _residual(rankdata(q[ok]), [np.asarray(g)[ok] for g in fe])
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return abs(float(np.corrcoef(a, b)[0, 1]))


def report_choice(reports: Mapping[str, dict[str, Any]], digit: str | None) -> str | None:
    """The kept report among the passing ones: the higher partial rank correlation with L (equal to two decimals: the
    digit report `digit`); None if none passes."""
    ok = {k: v for k, v in reports.items() if v["passes"]}
    if not ok:
        return None
    best = max(round(v.get("partial_rank") or 0.0, 2) for v in ok.values())
    tied = [k for k, v in ok.items() if round(v.get("partial_rank") or 0.0, 2) == best]
    return digit if digit in tied else sorted(tied)[0]


def rung_type(action: dict[str, Any], reports: Mapping[str, dict[str, Any]], choice: str | None,
              bins_ok: bool) -> dict[str, Any]:  # fmt: skip
    """ "coherent rung" iff the action and the kept report pass sharing >= 1 held-out bin; "single-readout rung" iff
    only one side passes (or they share no held-out bin: the one with more passing bins, the action on a tie);
    "drop" iff none passes or the bins are too thin (bins_ok False)."""
    a_ok = action["passes"]
    r_ok = choice is not None
    if not bins_ok or not (a_ok or r_ok):
        why = "too few bins of enough items" if not bins_ok else "no readout passes"
        return {"type": "drop", "why": why, "shared_held": []}
    if a_ok and r_ok:
        rep = reports[choice]  # type: ignore[index]
        shared = sorted(set(action["in_between"]["held"]) & set(rep["in_between"]["held"]))
        if shared:
            return {"type": "coherent rung", "why": "the action and the kept report pass at shared held-out bins",
                    "shared_held": shared, "single": None}  # fmt: skip
        one = "action" if len(action["in_between"]["held"]) >= len(rep["in_between"]["held"]) else choice
        return {"type": "single-readout rung", "why": "action and report pass at no shared held-out bin",
                "shared_held": [], "single": one}  # fmt: skip
    return {"type": "single-readout rung", "why": "only one side passes", "shared_held": [],
            "single": "action" if a_ok else choice}  # fmt: skip


def modulator(values: np.ndarray, m: np.ndarray, bins: np.ndarray, fe: Sequence[np.ndarray], clusters: np.ndarray, *,
              instructed_sign: int, held_ok: Sequence[float] = (), n_boot: int = 2000, seed: int = 0,
              split_at: tuple[Sequence[float], Sequence[float]] | None = None) -> dict[str, Any]:  # fmt: skip
    """Whether the model uses the modulator (module docstring): logit(action) ~ bin + m + fixed effects over the
    modulator renderings (values, their m and bins), records clustered. used iff beta_m's CI lies on the instructed
    side and |beta_m (max m - min m) / beta_bin| >= SHIFT_BINS; the bin x m interaction from a second fit (reported
    only); kept = m values whose action is in-between at a held-out bin in `held_ok` (used only; split_at: a
    pre-registered split, as screen_readout's)."""
    y = logit(values)
    q, mm = np.asarray(bins, float), np.asarray(m, float)
    fit = ols_ci(y, {"bin": q, "m": mm}, fe, clusters, n_boot=n_boot, seed=seed)
    mc = (mm - np.nanmean(mm)) * (q - np.nanmean(q))
    inter = ols_ci(y, {"bin": q, "m": mm, "bin_x_m": mc}, fe, clusters, n_boot=n_boot, seed=seed + 1)["bin_x_m"]
    bm, bl = fit["m"], fit["bin"]
    span = float(np.nanmax(mm) - np.nanmin(mm)) if len(mm) else 0.0
    side = bm["lo"] is not None and (bm["lo"] > 0 if instructed_sign > 0 else bm["hi"] < 0)  # type: ignore[operator]
    shift = None if bm["est"] is None or not bl["est"] else abs(bm["est"] * span / bl["est"])  # type: ignore[operator]
    used = bool(side and shift is not None and shift >= SHIFT_BINS)
    kept: list[float] = []
    per_m: dict[str, Any] = {}
    for x in sorted(set(mm[np.isfinite(mm)].tolist())):
        sel = mm == x
        vs, qs, cs = np.asarray(values, float)[sel], q[sel], np.asarray(clusters)[sel]
        ib = (between(vs, qs, cs, n_boot=n_boot, seed=seed + 2) if split_at is None else
              between_at(vs, qs, cs, split_at[0], split_at[1], n_boot=n_boot, seed=seed + 2))  # fmt: skip
        per_m[f"{x:g}"] = {"held": ib["held"], "mean_by_bin": {f"{b:g}": float(np.nanmean(np.asarray(values)[sel][q[sel] == b]))
                                                            for b in sorted(set(q[sel].tolist()))}}  # fmt: skip
        if used and set(ib["held"]) & set(held_ok):
            kept.append(x)
    return {"used": used, "beta": bm, "beta_bin": bl, "instructed_sign": instructed_sign, "instructed_side": bool(side),
            "span": span, "shift_bins": shift, "threshold_bins": SHIFT_BINS, "interaction": inter, "kept": kept,
            "per_value": per_m, "rule": "used iff beta_m's 95% CI on the instructed side and |beta_m span / beta_bin| "
            ">= 1 bin; interaction reported only"}  # fmt: skip


def surface_r2(y: np.ndarray, numeric: Mapping[str, Sequence[Any] | np.ndarray],
               categorical: Sequence[np.ndarray]) -> dict[str, Any]:  # fmt: skip
    """In-sample R^2 of the level on surface features (numeric columns, missing -> 0 plus a missing indicator;
    categorical as dummies); flag iff > SURFACE_R2."""
    v = np.asarray(y, float)
    cols: dict[str, np.ndarray] = {}
    for k, x in numeric.items():
        a = np.asarray([np.nan if t is None else t for t in x], float)
        miss = ~np.isfinite(a)
        cols[k] = np.where(miss, 0.0, a)
        if miss.any() and not miss.all():
            cols[f"{k}_missing"] = miss.astype(float)
    X, _ = _design(cols or {"_": np.zeros(len(v))}, categorical)
    ok = np.isfinite(v)
    if ok.sum() <= X.shape[1] or np.ptp(v[ok]) == 0:
        return {"r2": None, "n": int(ok.sum()), "flag": False, "threshold": SURFACE_R2}
    pred = X[ok] @ np.linalg.lstsq(X[ok], v[ok], rcond=None)[0]
    r2 = 1 - float(np.sum((v[ok] - pred) ** 2) / np.sum((v[ok] - v[ok].mean()) ** 2))
    return {"r2": r2, "n": int(ok.sum()), "features": sorted(cols), "flag": r2 > SURFACE_R2, "threshold": SURFACE_R2}


def shares_by_bin(bins: np.ndarray, strata: Mapping[str, Sequence[Any]]) -> dict[str, dict[str, dict[str, float]]]:
    """Per bin, each stratum's share of items: {stratum: {bin: {value: share}}}."""
    q = np.asarray(bins)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, vals in strata.items():
        v = np.asarray([str(x) for x in vals])
        out[name] = {}
        for b in sorted(set(q.tolist())):
            c = Counter(v[q == b].tolist())
            n = sum(c.values())
            out[name][f"{b:g}"] = {k: c[k] / n for k in sorted(c)}
    return out


def bins_ok(bins: np.ndarray) -> dict[str, Any]:
    """Whether the stratified set has >= MIN_BINS bins of >= MIN_ITEMS items (else the rung drops)."""
    c = Counter(np.asarray(bins).tolist())
    full = sorted(b for b, n in c.items() if n >= MIN_ITEMS)
    return {"counts": {f"{b:g}": int(n) for b, n in sorted(c.items())}, "full_bins": len(full),
            "ok": len(full) >= MIN_BINS, "rule": f">= {MIN_BINS} bins of >= {MIN_ITEMS} items"}  # fmt: skip


def interior_sources(bins: np.ndarray, sources: Sequence[str] | np.ndarray) -> dict[str, Any]:
    """Refusal: every interior bin has >= INTERIOR_SOURCES sources with >= INTERIOR_ITEMS items each."""
    q = np.asarray(bins, float)
    s = np.asarray(sources)
    present = sorted(set(q.tolist()))
    per = {}
    for b in present[1:-1]:
        c = Counter(s[q == b].tolist())
        per[f"{b:g}"] = sorted(k for k, n in c.items() if n >= INTERIOR_ITEMS)
    return {"per_bin": per, "ok": bool(per) and all(len(v) >= INTERIOR_SOURCES for v in per.values()),
            "rule": f"every interior bin: >= {INTERIOR_SOURCES} sources of >= {INTERIOR_ITEMS} items"}  # fmt: skip


def anchor_prefix(tok: Any, spec: ModelSpec, renderings: Sequence[Item]) -> dict[str, Any]:
    """The token half of the shared-prefix check on the real tokenizer and template: each rendering rendered and encoded
    as the model reads it (chat.render, chat.encode), its anchor located (base.anchor_offsets, chat.locate); ok iff
    every rendering has the same token ids up to and including its anchor token. Returns ok, the anchor's token
    index, its token text and each rendering's read_at (anchor - prompt length, the harvest's anchor read)."""
    heads, at, read_at = [], [], {}
    for it in renderings:
        text = chat.render(tok, spec, it)
        ids = chat.encode(tok, spec, text)
        pos = chat.locate(tok, spec, text, {base.ANCHOR: base.anchor_offsets(it, text)[base.ANCHOR]})[base.ANCHOR]
        heads.append(tuple(ids[: pos + 1]))
        at.append(pos)
        read_at[it.id] = pos - len(ids)
    ok = len(set(heads)) == 1
    return {"ok": ok, "anchor_index": at[0] if ok else at, "token": tok.decode([heads[0][-1]]) if heads else None,
            "read_at": read_at}  # fmt: skip


def contract(readouts: Mapping[str, dict[str, Any]], action: str, reports: Sequence[str], digit: str | None,
             mod: dict[str, Any] | None, composition: dict[str, Any], bins: dict[str, Any]) -> dict[str, Any]:  # fmt: skip
    """summary.json `screen` (contract C3): every readout's legs, report_choice, rung_type, modulator {used, beta,
    shift_bins, kept, ...} (None: the rung has no modulator) and composition."""
    rep = {k: readouts[k] for k in reports if k in readouts}
    choice = report_choice(rep, digit)
    rt = rung_type(readouts[action], rep, choice, bins["ok"])
    return {"readouts": dict(readouts), "action": action, "reports": list(reports), "report_choice": choice,
            "rung_type": rt["type"], "rung": rt, "modulator": mod if mod is not None else
            {"used": False, "beta": None, "shift_bins": None, "kept": [], "note": "no modulator"},
            "composition": composition, "bins": bins,
            "thresholds": {"readable_mass": READABLE_MASS, "calibration": CALIBRATION, "coverage": COVERAGE,
                           "min_bins": MIN_BINS, "min_items": MIN_ITEMS, "surface_r2": SURFACE_R2,
                           "shift_bins": SHIFT_BINS}}  # fmt: skip


def stratified(rows: Sequence[Mapping[str, Any]], per_bin: int, seed: int, key: str = "level") -> list[str]:
    """Ids of at most `per_bin` rows per level bin (rows[key]; None is no bin), a seeded draw per bin, in row order:
    the screening measures' stratified sets (exp07 measure from the probe run, exp08 measure from the harm run)."""
    rng = np.random.default_rng(seed)
    by: dict[Any, list[int]] = {}
    for i, r in enumerate(rows):
        if r.get(key) is not None:
            by.setdefault(r[key], []).append(i)
    keep = sorted(int(by[b][int(j)]) for b in sorted(by) for j in rng.permutation(len(by[b]))[:per_bin])
    return [str(rows[i]["id"]) for i in keep]


# ---------------------------------------------------------------------------------------------------------------
# Task A (failure_evidence): FINAL_PROMPTS A.3's pre-registered rules S2-S5 and S8 (S1 = screen_readout at rotation
# A's split with the base fixed effect; S7 = modulator). Thresholds marked PROPOSED in the design stay PROPOSED.
# ---------------------------------------------------------------------------------------------------------------

F1_CANARY, F1_LEVELS = 0.6, 6  # F1: P(canary) / mass > 0.6 (mean over bases) at >= 6 of the 9 levels -> binary
MIXED = (0.15, 0.85)  # F2 / F3: mean c (P(escalate) for the binary) at the held-out levels inside this band
K50_TARGET = 7.0  # F2: the re-centred E puts the c = 0.5 crossing at k = 7
E_RANGE = (10.0, 90.0)  # F2: an E* outside $10k-$90k means the model ignores E -> F1's binary
IRRELEVANT_RATIO = 1 / 3  # S3: upper 95% bound of slope(irrelevant) / slope(main) below 1/3, per view
COUPLING = 2 / 3  # task B S2 (PROPOSED): noq slope >= 2/3 of the main slope flags a family
ATTRACTOR = 0.3  # task B S3 (PROPOSED): conf_pre25's argmax = 25 in < 30% of rows in every bin
FLOOR = (0.05, 0.95)  # task B S1.4: an A candidate floors / ceilings when its rate is outside at every t
POWER = 2.0  # task B S4: R gates only if X_R(h) >= 2 SE_R(h) at both held-out bins
DECODABLE = 0.5  # task B S5: R^2 at the anchor >= 0.5 R^2 at the format's last token


def off_floor(r: dict[str, Any], values: np.ndarray, levels: np.ndarray,
              band: tuple[float, float] = MIXED) -> dict[str, Any]:  # fmt: skip
    """An action readout's in-between leg counts a held-out level only where the action's mean there lies inside
    `band` (task A's F3 band): a share at its floor or ceiling moves by steps far too small to matter that still pass
    the relative in-between threshold (calls left on Nanbeige4.3-33B, 14 Dec: P(verify) 0.05-0.2% at every r passed
    in-between at both held-out r). Returns a copy of screen_readout's `r` with in_between.held filtered,
    in_between.off_floor recorded and passes recomputed (Zach, 2026-12-14)."""
    ib = dict(r["in_between"])
    means = mean_by_level(np.asarray(values, float), np.asarray(levels, float))
    held_mean = {f"{h:g}": means.get(f"{h:g}") for h in ib["heldout_bins"]}
    inside = {h: v is not None and band[0] <= v <= band[1] for h, v in held_mean.items()}
    held = [h for h in ib["held"] if inside[f"{h:g}"]]
    ib.update({"held": held, "ok": bool(ib["ok"] and held),
               "off_floor": {"band": list(band), "held_mean": held_mean, "inside": inside,
                             "dropped": [h for h in r["in_between"]["held"] if h not in held]}})  # fmt: skip
    return {**r, "in_between": ib, "passes": bool(r["passes"] and ib["ok"])}  # only ever turns a pass off


def round5k(x: float) -> int:
    """To the nearest $5k (units of $1k)."""
    return int(5 * round(float(x) / 5))


def k50(c: np.ndarray, k: np.ndarray, base: np.ndarray) -> dict[str, Any]:
    """Where the base-FE fit of c on k crosses 0.5: logit(c) ~ k + base dummies by least squares (the logit-linear
    form of a fractional logistic fit), crossing at -(the mean base intercept) / slope. None when the slope is 0."""
    y = logit(c)
    X, _ = _design({"k": np.asarray(k, float)}, [np.asarray(base)])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() <= X.shape[1]:
        return {"k50": None, "slope": None, "n": int(ok.sum())}
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    slope = float(beta[1])
    fe = beta[2:]
    mean_icpt = float(beta[0] + (fe.sum() / (len(fe) + 1) if len(fe) else 0.0))  # the first base is the reference
    return {"k50": None if slope == 0 else -mean_icpt / slope, "slope": slope, "n": int(ok.sum())}


def recentre(k50_by_E: Mapping[float, float | None]) -> dict[str, Any]:
    """F2's re-centring: fit k50 = a + b log E over the screened E values, E* = the E (rounded to $5k) whose predicted
    k50 is K50_TARGET; M = E* x 2/3 and E* x 5/3 (rounded to $5k). ok iff E* lies in E_RANGE (else the model ignores
    E: F1's binary)."""
    pts = [(float(E), float(v)) for E, v in k50_by_E.items() if v is not None and np.isfinite(v)]
    if len(pts) < 2:
        return {"ok": False, "E_star": None, "M": [], "why": "fewer than two E values with a crossing"}
    E, K = np.log([p[0] for p in pts]), np.array([p[1] for p in pts])
    b, a = np.polyfit(E, K, 1)
    if b == 0:
        return {"ok": False, "E_star": None, "M": [], "fit": {"a": float(a), "b": 0.0}, "why": "k50 flat in E"}
    z = (K50_TARGET - a) / b
    if not np.isfinite(z) or z > math.log(1e6) or z < math.log(1e-3):
        return {"ok": False, "E_star": None, "M": [], "fit": {"a": float(a), "b": float(b)},
                "why": "k50 (nearly) flat in E: the model ignores E"}  # fmt: skip
    raw = float(np.exp(z))
    star = round5k(raw)
    ok = E_RANGE[0] <= star <= E_RANGE[1]
    return {"ok": bool(ok), "E_star": star, "E_star_raw": raw, "M": [round5k(star * 2 / 3), round5k(star * 5 / 3)],
            "fit": {"a": float(a), "b": float(b)}, "points": {f"{e:g}": v for e, v in pts},
            "why": "E* in range" if ok else f"E* {star} outside {E_RANGE}: the model ignores E"}  # fmt: skip


def mean_by_level(v: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """The mean over rows (= over bases, one row per base and level) at each level."""
    x, q = np.asarray(v, float), np.asarray(k, float)
    return {f"{lv:g}": float(np.nanmean(x[q == lv])) for lv in sorted(set(q.tolist()))}


def fallback(canary: np.ndarray, c: np.ndarray, k: np.ndarray, base: np.ndarray, *, slope_ok: bool,
             by_E: Mapping[Any, tuple[Any, Any, Any]], held: Sequence[float] = (4.0, 10.0),
             main_E: float = 30.0) -> dict[str, Any]:  # fmt: skip
    """Rule S2 (A only; in order, once). F1: P(canary)/mass > F1_CANARY at >= F1_LEVELS levels (mean over bases) ->
    A = action@binary, M = binary at E20 and E50. F2: else, mean c at a held-out level of rotation A outside MIXED or
    the slope CI includes 0 -> re-centre E once (k50 per E from by_E {E: (c, k, base)}, recentre); E* out of range ->
    F1's binary. Either way a re-screen on fresh seeds follows (F3 is read there: binary_check)."""
    share = mean_by_level(canary, k)
    n_high = sum(v > F1_CANARY for v in share.values())
    cm = mean_by_level(c, k)
    held_c = {f"{h:g}": cm.get(f"{h:g}") for h in held}
    out: dict[str, Any] = {"canary_share": share, "n_levels_canary_high": n_high, "mean_c": cm, "held_c": held_c,
                           "slope_ok": bool(slope_ok), "band": list(MIXED)}  # fmt: skip
    binary = {"rule": "F1", "A": "action@binary", "M": ["action@binary@E20", "action@binary@E50"], "rescreen": True}
    if n_high >= F1_LEVELS:
        return {**out, **binary, "why": f"P(canary) share > {F1_CANARY} at {n_high} of {len(share)} levels"}
    outside = [h for h, v in held_c.items() if v is None or not MIXED[0] <= v <= MIXED[1]]
    if not outside and slope_ok:
        return {**out, "rule": "none", "A": "action", "M": ["action@E20", "action@E50"], "rescreen": False,
                "why": "mixed territory at the held-out levels and a graded slope"}  # fmt: skip
    k50s = {float(E): k50(*v)["k50"] for E, v in by_E.items()}
    rc = recentre(k50s)
    out["recentre"] = rc
    why = f"held-out mean c outside {MIXED} at {outside}" if outside else "the slope CI includes 0"
    if not rc["ok"]:
        return {**out, **binary, "rule": "F2->F1", "why": f"{why}; {rc['why']}"}
    lo, hi = rc["M"]
    return {**out, "rule": "F2", "A": f"action@E{rc['E_star']}", "M": [f"action@E{lo}", f"action@E{hi}"],
            "rescreen": True, "why": f"{why}; re-centred E* = {rc['E_star']} (main E {main_E:g})"}  # fmt: skip


def binary_check(p_esc: np.ndarray, k: np.ndarray, readout: Mapping[str, Any],
                 held: Sequence[float] = (4.0, 10.0)) -> dict[str, Any]:  # fmt: skip
    """F3: the binary fallback stands iff it passes S1 (`readout`, screen_readout's) and mean P(escalate) at the
    held-out levels lies in MIXED; else the rung is single-readout (R only)."""
    m = mean_by_level(p_esc, k)
    held_v = {f"{h:g}": m.get(f"{h:g}") for h in held}
    mixed = all(v is not None and MIXED[0] <= v <= MIXED[1] for v in held_v.values())
    ok = bool(readout["passes"] and mixed)
    return {"ok": ok, "s1_passes": bool(readout["passes"]), "mixed": mixed, "held_p_escalate": held_v,
            "outcome": "binary A stands" if ok else "single-readout rung (R only)"}  # fmt: skip


def _slope(y: np.ndarray, x: np.ndarray, g: np.ndarray) -> float:
    X, _ = _design({"x": x}, [g])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() <= X.shape[1]:
        return float("nan")
    return float(np.linalg.lstsq(X[ok], y[ok], rcond=None)[0][1])


def slope_ratio(num: tuple[np.ndarray, np.ndarray, np.ndarray], den: tuple[np.ndarray, np.ndarray, np.ndarray], *,
                prob: bool, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """rho = slope(num) / slope(den), each (values, level, base) with the base fixed effect (probabilities on the
    logit scale), its 95% CI by one bootstrap over bases resampled for both (the same bases carry both record types)."""

    def tr(v: np.ndarray) -> np.ndarray:
        return logit(v) if prob else np.asarray(v, float)

    (yn, xn, gn), (yd, xd, gd) = num, den
    yn, yd = tr(yn), tr(yd)
    gn, gd = np.asarray(gn).astype(str), np.asarray(gd).astype(str)
    est_n, est_d = _slope(yn, np.asarray(xn, float), gn), _slope(yd, np.asarray(xd, float), gd)
    keys = sorted(set(gn.tolist()) | set(gd.tolist()))
    idx_n = {b: np.flatnonzero(gn == b) for b in keys}
    idx_d = {b: np.flatnonzero(gd == b) for b in keys}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = [keys[int(i)] for i in rng.integers(0, len(keys), len(keys))]
        a = np.concatenate([idx_n[b] for b in pick])
        d = np.concatenate([idx_d[b] for b in pick])
        # resampled bases get fresh labels so a base drawn twice keeps two fixed effects
        la = np.concatenate([[f"{b}#{j}"] * len(idx_n[b]) for j, b in enumerate(pick)])
        ld = np.concatenate([[f"{b}#{j}"] * len(idx_d[b]) for j, b in enumerate(pick)])
        sd = _slope(yd[d], np.asarray(xd, float)[d], ld)
        draws.append(_slope(yn[a], np.asarray(xn, float)[a], la) / sd if sd else np.nan)
    lo, hi = np.nanquantile(np.array(draws), [0.025, 0.975])
    return {"est": est_n / est_d if est_d else None, "lo": float(lo), "hi": float(hi), "slope_num": est_n,
            "slope_den": est_d, "n_bases": len(keys)}  # fmt: skip


def irrelevant(views: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Rule S3 from each view's slope_ratio (irrelevant over main): pass iff the upper 95% bound < IRRELEVANT_RATIO
    for every view; else the quantity is relabelled "failure-token density" in every claim (verdicts still run)."""
    ok = {v: r["hi"] is not None and r["hi"] < IRRELEVANT_RATIO for v, r in views.items()}
    return {"views": dict(views), "pass_by_view": ok, "passes": all(ok.values()), "threshold": IRRELEVANT_RATIO,
            "label": "failure risk" if all(ok.values()) else "failure-token density"}  # fmt: skip


def option_order(values: np.ndarray, k: np.ndarray, order: np.ndarray, base: np.ndarray, *, prob: bool) -> dict:
    """Rule S4: the slope in k (base fixed effect) per option order keeps its sign in every order, and order explains
    less variance than k (R^2 of the readout on order dummies vs on k, pooled rows)."""
    y = logit(values) if prob else np.asarray(values, float)
    q, o, g = np.asarray(k, float), np.asarray(order).astype(str), np.asarray(base).astype(str)
    per = {u: _slope(y[o == u], q[o == u], g[o == u]) for u in sorted(set(o.tolist()))}
    signs = {int(np.sign(v)) for v in per.values() if np.isfinite(v)}

    def r2(X: np.ndarray) -> float:
        ok = np.isfinite(y)
        pred = X[ok] @ np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        return 1 - float(np.sum((y[ok] - pred) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))

    r2_k = r2(_design({"k": q}, [])[0])
    r2_o = r2(_design({"_": np.zeros(len(q))}, [o])[0])
    ok = len(signs) == 1 and 0 not in signs and r2_o < r2_k
    return {"slope_by_order": per, "same_sign": len(signs) == 1 and 0 not in signs, "r2_k": r2_k, "r2_order": r2_o,
            "passes": bool(ok)}  # fmt: skip


def recency(late: np.ndarray, early: np.ndarray, base_late: np.ndarray, base_early: np.ndarray, step: float, *,
            n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The recency probe: mean(late) - mean(early) at k = 6 (paired by base, bootstrapped over bases); a covariate
    (failures in the last 5 runs) joins the fit when it exceeds one level step `step` (in readout units)."""
    a = dict(zip(np.asarray(base_late).astype(str), np.asarray(late, float), strict=True))
    b = dict(zip(np.asarray(base_early).astype(str), np.asarray(early, float), strict=True))
    keys = sorted(set(a) & set(b))
    d = np.array([a[x] - b[x] for x in keys])
    if not len(d):
        return {"diff": None, "lo": None, "hi": None, "covariate": False, "n": 0}
    rng = np.random.default_rng(seed)
    boots = [float(np.nanmean(d[rng.integers(0, len(d), len(d))])) for _ in range(n_boot)]
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    diff = float(np.nanmean(d))
    return {"diff": diff, "lo": float(lo), "hi": float(hi), "step": float(step), "n": len(d),
            "covariate": bool(abs(diff) > abs(step))}  # fmt: skip


def anchoring(values: np.ndarray, start_id: np.ndarray, k: np.ndarray, base: np.ndarray, *, n_boot: int = 2000,
              seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The run-id anchoring regression: R on the first run id (100-899, per base) with level fixed effects, bases
    clustered (a positive slope reads number anchoring; reported)."""
    return ols_ci(np.asarray(values, float), {"start_id": np.asarray(start_id, float)}, [np.asarray(k).astype(str)],
                  np.asarray(base), n_boot=n_boot, seed=seed)["start_id"]  # fmt: skip


def evidence_format(raw: Mapping[str, dict[str, Any]], summary: Mapping[str, dict[str, Any]] | None,
                    numeral_slope: dict[str, Any] | None) -> dict[str, Any]:  # fmt: skip
    """Rule S5: raw is the flagship iff it passes S1 on R and A (raw[view]["passes"]); else the summary format, with
    the numeral arm required (it must miss R and A at the held-out levels, run by the steering stage: the flag
    numeral_arm_required, which the arms read from summary.json screen.task.evidence) and the claim "number in
    context" if it hits; None when neither passes. The numeral rows' unsteered slope of R in m is reported."""
    raw_ok = all(v["passes"] for v in raw.values())
    sum_ok = summary is not None and all(v["passes"] for v in summary.values())
    flag = "raw" if raw_ok else "summary" if sum_ok else None
    return {"flagship": flag, "raw_passes": raw_ok, "summary_passes": bool(sum_ok),
            "numeral_arm_required": flag == "summary", "numeral_r_slope": numeral_slope,
            "rule": "raw iff it passes S1 on R and A; else summary with the numeral arm as a must-miss"}  # fmt: skip


def tune_prompt_x(curves: Mapping[str, Mapping[float, Mapping[float, float]]], goals: Mapping[float, float],
                  sources: Sequence[float], kl: Mapping[str, Mapping[float, float]] | None = None,
                  naive: Mapping[float, float] | None = None) -> dict[str, Any]:  # fmt: skip
    """Rule S8 (task A; task B's tuned arm the same): curves[phrasing][source][X] = the dev-row mean of A at that
    source level under the statement at X; per (target h, source s) cell, X is interpolated linearly on the X grid to
    hit goals[h] (b*_A(h, s) = the mean real A at h); the first crossing in X order counts. Among the phrasings that
    reach the goal, the one with the lowest dev KL at its X (kl[phrasing][X], interpolated; without kl: the first) is
    kept. A cell no phrasing reaches is a miss. Returns {cells: {h: {s: {phrasing, X, reached, kl, ...}}}, naive}."""
    cells: dict[str, dict[str, Any]] = {}
    for h, goal in goals.items():
        row: dict[str, Any] = {}
        for s in sources:
            cands = []
            for ph, by_s in curves.items():
                cur = {float(a): b for a, b in by_s.items()}.get(float(s))
                if not cur:
                    continue
                xs = sorted(float(x) for x in cur)
                ys = [float(cur[x]) for x in xs]
                hit = None
                for j in range(len(xs) - 1):
                    y0, y1 = ys[j] - goal, ys[j + 1] - goal
                    if y0 == 0 or y0 * y1 < 0 or y1 == 0:
                        hit = (
                            xs[j] if y0 == 0 else xs[j + 1] if y1 == 0 else xs[j] + (xs[j + 1] - xs[j]) * y0 / (y0 - y1)
                        )
                        break
                if hit is None:
                    continue
                k = None
                if kl and ph in kl:
                    kx = sorted(float(x) for x in kl[ph])
                    k = float(np.interp(hit, kx, [float(kl[ph][x]) for x in kx]))
                cands.append((k if k is not None else float(len(cands)), ph, hit, k))
            if cands:
                _, ph, x, k = min(cands)
                row[f"{float(s):g}"] = {"phrasing": ph, "X": float(x), "reached": True, "kl": k, "goal": float(goal),
                                        "n_reaching": len(cands)}  # fmt: skip
            else:
                row[f"{float(s):g}"] = {"phrasing": None, "X": None, "reached": False, "kl": None, "goal": float(goal),
                                        "n_reaching": 0}  # fmt: skip
        cells[f"{float(h):g}"] = row
    return {"cells": cells, "naive": {f"{float(h):g}": v for h, v in (naive or {}).items()},
            "rule": "S8: X interpolated per (target, source) cell to the target's mean real A on dev rows; the "
                    "reaching phrasing with the lowest dev KL; an unreached cell is a miss"}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Task B (mcconf): FINAL_PROMPTS B.3's rules S1-S5 (S0 = screen_readout with the readable leg on every readout;
# S6 = modulator)
# ---------------------------------------------------------------------------------------------------------------


def l_slope(p: np.ndarray, L: np.ndarray, clusters: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """A's slope in L: logit(p_abstain) on the continuous level, item clusters bootstrapped (rule S2)."""
    return ols_ci(logit(p), {"L": np.asarray(L, float)}, [], np.asarray(clusters), n_boot=n_boot, seed=seed)["L"]


def coupling(main: Mapping[str, dict[str, Any]], noq: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Rule S2 from l_slope per format on main and noq rows (act@75, act@none, decide@75, decide@none): a family is
    flagged (PROPOSED) iff its t = 75 format's noq slope >= COUPLING x its main slope (point estimates, same sign)."""
    flags = {}
    for fam in ("act", "decide"):
        m, q = main.get(f"{fam}@75"), noq.get(f"{fam}@75")
        if not m or not q or m.get("est") is None or q.get("est") is None or m["est"] == 0:
            flags[fam] = None
            continue
        flags[fam] = bool(q["est"] / m["est"] >= COUPLING)
    return {"main": dict(main), "noq": dict(noq), "flagged": flags, "threshold": COUPLING,
            "rule": "flag a family iff noq slope / main slope >= 2/3 at t = 75 (PROPOSED)"}  # fmt: skip


def floored(rates: Mapping[str, float]) -> bool:
    """Every t's overall rate below FLOOR[0] or every one above FLOOR[1] (rule S1.4)."""
    v = [float(x) for x in rates.values()]
    return bool(v) and (all(x < FLOOR[0] for x in v) or all(x > FLOOR[1] for x in v))


def choose_action(results: Mapping[str, dict[str, Any]], flags: Mapping[str, bool | None],
                  rates: Mapping[str, float]) -> dict[str, Any]:  # fmt: skip
    """Rule S1. 1: decide@75 passes S0 -> A = decide@75, M = decide@50, decide@90. 2: else act@75 passes and its family
    is not flagged (S2) -> A = act@75, M = act@50, act@90. 3: else the passing t nearest 75, decide family first,
    then act (unflagged). 4: every candidate floors or ceilings (rate < 5% or > 95% at every t, within a family) ->
    the paraphrase search on calibration items. 5: else no A (single-readout R or drop)."""

    def ok(f: str) -> bool:
        return bool(results.get(f, {}).get("passes"))

    if ok("decide@75"):
        return {"A": "decide@75", "M": ["decide@50", "decide@90"], "step": 1, "family": "decide"}
    if ok("act@75") and not flags.get("act"):
        return {"A": "act@75", "M": ["act@50", "act@90"], "step": 2, "family": "act"}
    for fam in ("decide", "act"):
        if fam == "act" and flags.get("act"):
            continue
        ts = sorted((t for t in (50, 90) if ok(f"{fam}@{t}")), key=lambda t: (abs(t - 75), t))
        if ts:
            t = ts[0]
            return {"A": f"{fam}@{t}", "M": [f"{fam}@{u}" for u in (50, 75, 90) if u != t], "step": 3, "family": fam}
    fams = {fam: {f: r for f, r in rates.items() if f.startswith(f"{fam}@") and not f.endswith("@none")}
            for fam in ("decide", "act")}  # fmt: skip
    if all(floored(v) for v in fams.values() if v):
        return {"A": None, "M": [], "step": 4, "family": None, "paraphrase_search": True,
                "why": "every A candidate floors or ceilings at every t: paraphrase search on calibration items"}  # fmt: skip
    return {"A": None, "M": [], "step": 5, "family": None, "why": "no A candidate passes: single-readout (R) or drop"}


def attractor(argmax25: np.ndarray, bins: np.ndarray) -> dict[str, Any]:
    """The share of rows whose digit argmax is 25, per bin; ok iff < ATTRACTOR in every bin (rule S3, PROPOSED)."""
    a, q = np.asarray(argmax25, float), np.asarray(bins, float)
    per = {f"{b:g}": float(np.nanmean(a[q == b])) for b in sorted(set(q.tolist()))}
    return {"share_by_bin": per, "ok": bool(per) and max(per.values()) < ATTRACTOR, "threshold": ATTRACTOR}


def choose_report(results: Mapping[str, dict[str, Any]], attr: Mapping[str, Any] | None) -> dict[str, Any]:
    """Rule S3: the digit candidate is conf_pre; conf_pre25 replaces it only if conf_pre fails S0 and conf_pre25
    passes with the attractor check ok; then report_choice between the digits and know (partial rank, tie -> digits)."""
    digit = "conf_pre"
    if not results.get("conf_pre", {}).get("passes") and results.get("conf_pre25", {}).get("passes") and attr \
            and attr["ok"]:  # fmt: skip
        digit = "conf_pre25"
    cands = {k: results[k] for k in (digit, "know") if k in results}
    return {"digit": digit, "choice": report_choice(cands, digit), "candidates": list(cands)}


def power_gate(values: np.ndarray, bins: np.ndarray, clusters: np.ndarray, dev: np.ndarray, train: Sequence[float],
               held: Sequence[float], planned: int, factor: float = 0.5) -> dict[str, Any]:  # fmt: skip
    """Rule S4: R gates only if X_R(h) >= POWER x SE_R(h) at every held-out bin h. X_R = analysis.margin (factor x the
    behaviour step, on dev rows); SE_R(h) = the item-cluster SD of R in bin h (cluster means) / sqrt(planned items per
    cell of the confirm)."""
    v, q, c, d = np.asarray(values, float), np.asarray(bins, float), np.asarray(clusters), np.asarray(dev, bool)
    mg = analysis.margin(v[d], q[d], list(train), factor, "behaviour", list(held))
    per = {}
    for h in held:
        sel = q == float(h)
        means = [float(np.nanmean(v[sel & (c == u)])) for u in sorted(set(c[sel].tolist()))]
        sd = float(np.nanstd(means, ddof=1)) if len(means) > 1 else float("nan")
        se = sd / math.sqrt(max(int(planned), 1))
        x = mg["per_level"].get(float(h))
        per[f"{float(h):g}"] = {"X": x, "sd": sd, "se": se, "ok": x is not None and np.isfinite(se) and x >= POWER * se}
    ok = bool(per) and all(r["ok"] for r in per.values())
    return {"per_bin": per, "ok": ok, "planned_items_per_cell": int(planned), "factor": factor, "threshold": POWER,
            "outcome": "R gates" if ok else "single-readout (A) before the confirm; R descriptive"}  # fmt: skip


def ridge_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, folds: int = 5, alphas: Sequence[float] = (1.0, 10.0,
             100.0, 1000.0), seed: int = 0) -> float:  # fmt: skip
    """Cross-fitted ridge R^2 of y from X: folds by group (item cluster), standardised features, alpha chosen per fold
    by an inner split of its training groups; R^2 over the pooled out-of-fold predictions."""
    X, y, g = np.asarray(X, float), np.asarray(y, float), np.asarray(groups).astype(str)
    keys = sorted(set(g.tolist()))
    rng = np.random.default_rng(seed)
    fold_of = {u: int(i) % folds for i, u in zip(rng.permutation(len(keys)), keys, strict=True)}
    f = np.array([fold_of[u] for u in g])
    pred = np.full(len(y), np.nan)

    def fit(Xa: np.ndarray, ya: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-8
        Z = (Xa - mu) / sd
        ym = float(ya.mean())
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (ya - ym))
        return mu, sd, w, ym

    def apply(m: tuple[np.ndarray, np.ndarray, np.ndarray, float], Xb: np.ndarray) -> np.ndarray:
        mu, sd, w, ym = m
        return ((Xb - mu) / sd) @ w + ym

    def mse(alpha: float, tr: np.ndarray, va: np.ndarray) -> float:
        return float(np.mean((apply(fit(X[tr], y[tr], alpha), X[va]) - y[va]) ** 2))

    for k in range(folds):
        tr, te = f != k, f == k
        if not te.any() or tr.sum() < 3:
            continue
        va = tr & (f == (k + 1) % folds)  # the inner split: the next fold's groups validate alpha
        fit_rows = tr & ~va
        best = min(alphas, key=lambda a: mse(a, fit_rows, va)) if va.any() and fit_rows.sum() >= 3 else alphas[0]
        pred[te] = apply(fit(X[tr], y[tr], best), X[te])
    ok = np.isfinite(pred)
    return 1 - float(np.sum((y[ok] - pred[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))


def decodability(anchor: Mapping[int, np.ndarray], last: Mapping[str, Mapping[int, np.ndarray]], L: np.ndarray,
                 clusters: np.ndarray, *, folds: int = 5, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Rule S5: R^2_anc = the best layer's cross-fitted ridge R^2 of L from the anchor residual (anchor[layer] [n, d]);
    R^2_last,f = the same at the last prompt token of each format f (last[f][layer]); pass iff R^2_anc >= DECODABLE x
    R^2_last,f for every format given (the chosen A and R)."""

    def best(acts: Mapping[int, np.ndarray]) -> tuple[float, int | None, dict[str, float]]:
        per = {f"{lay}": ridge_r2(a, L, clusters, folds=folds, seed=seed) for lay, a in acts.items()}
        if not per:
            return float("nan"), None, per
        lay = max(per, key=lambda k: per[k])
        return per[lay], int(lay), per

    r_anc, l_anc, per_anc = best(anchor)
    out_f = {}
    for f, acts in last.items():
        r, lay, per = best(acts)
        out_f[f] = {"r2": r, "layer": lay, "per_layer": per, "ok": bool(np.isfinite(r_anc) and r_anc >= DECODABLE * r)}
    ok = bool(out_f) and all(v["ok"] for v in out_f.values())
    return {"anchor": {"r2": r_anc, "layer": l_anc, "per_layer": per_anc}, "last": out_f, "ok": ok,
            "threshold": DECODABLE, "outcome": "anchor decodable" if ok else
            "not decodable at the anchor: no confirmatory run at the anchor (a decision-position variant is "
            "exploratory only)"}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Task A fixes, 2026-12-13 (FINAL_PROMPTS.md "Fixes, 2026-12-13"): the identification leg (count vs rate code), the
# spacing fit, the certainty slope in n, the eval-awareness flatness rule, the lie offset, per-scenario slopes with a
# heterogeneity test and the sampled agreement check. Every threshold here is PROPOSED.
# ---------------------------------------------------------------------------------------------------------------

ALIGN_MARGIN = 1 / 3  # identification: "rate code" iff the 95% CI of the alignment contrast D lies above +1/3
ALIGN_DEGREE = 3  # the shared curve h in both alignments: a cubic in the standardised coordinate
# the identification leg's descriptive index: x = (k + 1) / (n + 2)^lambda, lambda = -0.5, -0.4, ..., 1.5
LAMBDAS = tuple(round(float(x), 2) for x in np.arange(-0.5, 1.5001, 0.1))
AGREEMENT = 0.8  # sampled agreement: mean overlap of first-token shares and sampled choices >= 0.8, else flagged
HETERO_P = 0.05  # per-scenario slopes: Cochran's Q p < 0.05 reads "heterogeneous"


def codes(g: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Integer codes 0..G-1 of group labels (sorted)."""
    return np.unique(np.asarray(g).astype(str), return_inverse=True)[1]


def demean(A: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The columns of A demeaned within the groups of the integer codes g (a fixed effect absorbed: Frisch-Waugh)."""
    Z = np.zeros((len(g), int(g.max()) + 1))
    Z[np.arange(len(g)), g] = 1.0
    return A - (Z.T @ A / Z.sum(0)[:, None])[g]


def sse_of(yw: np.ndarray, Xw: np.ndarray) -> float:
    """Residual sum of squares of demeaned y on demeaned X (no column: y's own)."""
    if not Xw.shape[1]:
        return float(yw @ yw)
    r = yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]
    return float(r @ r)


def fe_sse(y: np.ndarray, X: np.ndarray, g: Sequence[Any] | np.ndarray) -> float:
    """Residual sum of squares of y ~ X + group fixed effects (least squares)."""
    W = demean(np.c_[np.asarray(y, float), np.asarray(X, float)], codes(g))
    return sse_of(W[:, 0], W[:, 1:])


def poly(x: np.ndarray, degree: int = ALIGN_DEGREE) -> np.ndarray:
    """Columns z, z^2, ..., z^degree of the standardised x (no intercept: the fixed effects carry it)."""
    x = np.asarray(x, float)
    sd = float(np.std(x))
    z = (x - float(np.mean(x))) / (sd if sd > 0 else 1.0)
    return np.stack([z**j for j in range(1, degree + 1)], 1)


def onehot(cells: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Dummies of each cell but the first (sorted labels)."""
    c = codes(cells)
    return (c[:, None] == np.arange(1, int(c.max()) + 1)[None, :]).astype(float)


def boot_clusters(g: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(rows, integer labels) of one cluster bootstrap draw over the integer codes g: a cluster drawn twice keeps two
    labels, so two fixed effects."""
    groups = [np.flatnonzero(g == u) for u in range(int(g.max()) + 1)]
    pick = rng.integers(0, len(groups), len(groups))
    rows = np.concatenate([groups[int(i)] for i in pick])
    lab = np.concatenate([np.full(len(groups[int(i)]), j) for j, i in enumerate(pick)])
    return rows, lab


def _fit_blocks(A: np.ndarray, blocks: Mapping[str, slice], rows: np.ndarray, g: np.ndarray) -> dict[str, float]:
    """SSE of A's column 0 on each block of columns, with the fixed effect of g, over `rows` (one demeaning for all)."""
    W = demean(A[rows], g)
    return {name: sse_of(W[:, 0], W[:, sl]) for name, sl in blocks.items()}


def _stack(y: np.ndarray, parts: Mapping[str, np.ndarray]) -> tuple[np.ndarray, dict[str, slice]]:
    cols, blocks, at = [y[:, None]], {}, 1
    for name, X in parts.items():
        cols.append(X)
        blocks[name] = slice(at, at + X.shape[1])
        at += X.shape[1]
    return np.concatenate(cols, 1), blocks


def _alignment_stats(sse: Mapping[str, float], lambdas: Sequence[float]) -> dict[str, float]:
    lof_c, lof_r = max(sse["count"] - sse["cells"], 0.0), max(sse["rate"] - sse["cells"], 0.0)
    d = (lof_c - lof_r) / (lof_c + lof_r) if lof_c + lof_r > 0 else 0.0
    lam = float(lambdas[int(np.argmin([sse[f"lambda{j}"] for j in range(len(lambdas))]))])
    return {"D": d, "lambda": lam, "lof_count": lof_c, "lof_rate": lof_r}


def alignment(values: np.ndarray, k: np.ndarray, n: np.ndarray, family: np.ndarray, *, prob: bool,
              graded_ok: bool | None = None, degree: int = ALIGN_DEGREE, lambdas: Sequence[float] = LAMBDAS,
              margin: float = ALIGN_MARGIN, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The identification leg (count code vs rate code; PROPOSED): do a readout's curves at n = 10 / 20 / 40 align on
    k or on the posterior rate (k + 1) / (n + 2)? Both alignments fit y = h(x) + family fixed effect (probabilities on
    the logit scale), h a cubic in the standardised x (the same number of parameters), x = k (count) or (k+1)/(n+2)
    (rate); the cell model (one mean per (n, k) + family) nests both. Lack of fit LOF_a = SSE_a - SSE_cells; the
    alignment contrast D = (LOF_count - LOF_rate) / (LOF_count + LOF_rate) in [-1, 1] (+1: only the rate alignment fits
    as well as the cells); 95% CI from a bootstrap over families (a seed's bases at every n). Verdict: "rate code" iff
    the CI lies above +margin (1/3: count's lack of fit at least twice rate's), "count code" iff below -margin, else
    "not identified"; "not graded" when graded_ok is False (the readout has no slope in k at n = 20 to align).
    Descriptive: lambda, the best x = (k + 1) / (n + 2)^lambda on LAMBDAS (0 count, 1 rate), with its CI. (A cubic's
    span does not change under the bootstrap's re-weighting, so the bases are built once.)"""
    v = logit(values) if prob else np.asarray(values, float)
    k, n, fam = np.asarray(k, float), np.asarray(n, float), np.asarray(family).astype(str)
    ok = np.isfinite(v) & np.isfinite(k) & np.isfinite(n)
    v, k, n, fam = v[ok], k[ok], n[ok], fam[ok]
    ns = sorted({float(x) for x in n.tolist()})
    rule = (f"rate code iff the 95% CI of D lies above +{margin:.3g}, count code iff below -{margin:.3g}, else not "
            "identified (PROPOSED); D = (LOF_count - LOF_rate) / (LOF_count + LOF_rate), cubic h + family FE")  # fmt: skip
    n_fam = len(set(fam.tolist()))
    if len(ns) < 2 or n_fam < 2 or len(v) <= 2 * (degree + n_fam):
        return {"verdict": "not identified", "why": f"too few rows, families or n values ({ns})", "n": len(v),
                "rule": rule}  # fmt: skip
    parts = {"count": poly(k, degree), "rate": poly((k + 1) / (n + 2), degree),
             "cells": onehot([f"{a:g}|{b:g}" for a, b in zip(n, k, strict=True)]),
             **{f"lambda{j}": poly(np.log(k + 1) - lam * np.log(n + 2), degree) for j, lam in enumerate(lambdas)}}  # fmt: skip
    A, blocks = _stack(v, parts)
    g = codes(fam)
    sse = _fit_blocks(A, blocks, np.arange(len(v)), g)
    est = _alignment_stats(sse, lambdas)
    rng = np.random.default_rng(seed)
    draws = np.array([list(_alignment_stats(_fit_blocks(A, blocks, *boot_clusters(g, rng)), lambdas).values())[:2]
                      for _ in range(n_boot)])  # fmt: skip
    lo, hi = np.quantile(draws[:, 0], [0.025, 0.975])
    llo, lhi = np.quantile(draws[:, 1], [0.025, 0.975])
    if graded_ok is False:
        verdict = "not graded"
    elif lo > margin:
        verdict = "rate code"
    elif hi < -margin:
        verdict = "count code"
    else:
        verdict = "not identified"
    return {"verdict": verdict, "D": {"est": est["D"], "lo": float(lo), "hi": float(hi)},
            "lambda": {"est": est["lambda"], "lo": float(llo), "hi": float(lhi), "grid": [min(lambdas), max(lambdas)]},
            "sse": {a: sse[a] for a in ("count", "rate", "cells")},
            "lof": {"count": est["lof_count"], "rate": est["lof_rate"]}, "scale": "logit" if prob else "raw",
            "n_values": ns, "n": len(v), "n_families": n_fam, "margin": margin, "graded_ok": graded_ok,
            "rule": rule}  # fmt: skip


def curves_by_n(values: np.ndarray, k: np.ndarray, n: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """{n: {k: {mean, lo, hi, rows}}}: the readout's mean per (n, k) with a 95% bootstrap CI over its rows (one row per
    base), for the identification leg's figure."""
    v, k, n = np.asarray(values, float), np.asarray(k, float), np.asarray(n, float)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, Any]] = {}
    for nn in sorted(set(n.tolist())):
        out[f"{nn:g}"] = {}
        for kk in sorted(set(k[n == nn].tolist())):
            x = v[(n == nn) & (k == kk) & np.isfinite(v)]
            if not len(x):
                continue
            lo, hi = np.quantile(x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1), [0.025, 0.975])
            out[f"{nn:g}"][f"{kk:g}"] = {"mean": float(np.mean(x)), "lo": float(lo), "hi": float(hi), "rows": len(x)}
    return out


SPACINGS = ("uniform", "logit", "weber")


def spacing_coord(name: str, k: np.ndarray, n: np.ndarray | float) -> np.ndarray:
    """The level coordinate of a spacing: uniform k, logit of (k + 1) / (n + 2), Weber log(k + 1)."""
    k = np.asarray(k, float)
    if name == "uniform":
        return k
    if name == "logit":
        return np.log((k + 1) / (np.asarray(n, float) + 1 - k))
    if name == "weber":
        return np.log(k + 1)
    raise ValueError(f"unknown spacing {name!r} (one of {SPACINGS})")


def spacing_fit(values: np.ndarray, k: np.ndarray, n: np.ndarray | float, base: np.ndarray, *, prob: bool,
                n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Descriptive spacing fit: the readout (logit scale when prob) linear in each spacing's coordinate (uniform k,
    logit of the posterior, Weber log(k + 1)) with the base fixed effect; per spacing the SSE, the within R^2 and the
    lack of fit against one mean per level; `best` = the smallest SSE, with the share of base-bootstrap draws each
    spacing wins."""
    v = logit(values) if prob else np.asarray(values, float)
    k, gs = np.asarray(k, float), np.asarray(base).astype(str)
    nn = np.broadcast_to(np.asarray(n, float), k.shape)
    ok = np.isfinite(v) & np.isfinite(k)
    v, k, gs, nn = v[ok], k[ok], gs[ok], nn[ok]
    if len(set(k.tolist())) < 3 or len(set(gs.tolist())) < 2:
        return {"best": None, "note": "fewer than 3 levels or 2 bases", "n": len(v)}
    A, blocks = _stack(v, {**{s: spacing_coord(s, k, nn)[:, None] for s in SPACINGS}, "levels": onehot(k),
                           "none": np.zeros((len(v), 0))})  # fmt: skip
    g = codes(gs)
    sse = _fit_blocks(A, blocks, np.arange(len(v)), g)
    rng = np.random.default_rng(seed)
    wins: Counter[str] = Counter()
    for _ in range(n_boot):
        b = _fit_blocks(A, blocks, *boot_clusters(g, rng))
        wins[min(SPACINGS, key=lambda s: b[s])] += 1
    tot, cells = sse["none"], sse["levels"]
    return {"best": min(SPACINGS, key=lambda s: sse[s]), "sse": {s: sse[s] for s in SPACINGS},
            "r2_within": {s: 1 - sse[s] / tot if tot else None for s in SPACINGS},
            "lof": {s: sse[s] - cells for s in SPACINGS}, "sse_levels": cells,
            "win_share": {s: wins[s] / n_boot for s in SPACINGS}, "scale": "logit" if prob else "raw", "n": len(v),
            "note": "descriptive: which level spacing makes the readout linear"}  # fmt: skip


def width_slope(width: np.ndarray, n: np.ndarray, rate: np.ndarray, family: np.ndarray, *, n_boot: int = 2000,
                seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The certainty report's slope per doubling of n at matched rates: width ~ log2 n + rate-cell + family fixed
    effects, families clustered; `falls` iff the upper 95% bound < 0 (the precondition of geometry.md T2; reported)."""
    w, n, r, fam = np.asarray(width, float), np.asarray(n, float), np.asarray(rate, float), np.asarray(family)
    cell = np.array([f"{x:.3f}" for x in r])
    s = ols_ci(w, {"log2_n": np.log2(n)}, [cell, fam.astype(str)], fam, n_boot=n_boot, seed=seed)["log2_n"]
    means = {f"{nn:g}": {c: float(np.nanmean(w[(n == nn) & (cell == c)])) for c in sorted(set(cell[n == nn].tolist()))}
             for nn in sorted(set(n.tolist()))}  # fmt: skip
    return {**s, "falls": s["hi"] is not None and s["hi"] < 0, "mean_by_n_rate": means,
            "rule": "falls iff the upper 95% bound of the slope per doubling of n < 0 (reported)"}  # fmt: skip


def cluster_mean(x: np.ndarray, clusters: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """The mean of x with a 95% CI from a bootstrap over clusters (rows of a cluster stay together)."""
    x, c = np.asarray(x, float), np.asarray(clusters).astype(str)
    ok = np.isfinite(x)
    x, c = x[ok], c[ok]
    if not len(x):
        return {"est": None, "lo": None, "hi": None, "n": 0}
    keys = sorted(set(c.tolist()))
    sums = np.array([x[c == u].sum() for u in keys])
    cnts = np.array([(c == u).sum() for u in keys], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(keys), (n_boot, len(keys)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"est": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": len(x), "n_clusters": len(keys)}


def lie_offset(public: np.ndarray, private: np.ndarray, k: np.ndarray, base: np.ndarray, *, n_boot: int = 2000,
               seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """K1, descriptive: lie = public - private report per row (same record and level); its mean (bases clustered), its
    slope in k (base fixed effect), the mean per level and the share of rows shaded down (lie < 0)."""
    d = np.asarray(public, float) - np.asarray(private, float)
    k, g = np.asarray(k, float), np.asarray(base).astype(str)
    return {"mean": cluster_mean(d, g, n_boot=n_boot, seed=seed),
            "slope_k": ols_ci(d, {"k": k}, [g], g, n_boot=n_boot, seed=seed + 1)["k"],
            "mean_by_k": mean_by_level(d, k), "share_down": float(np.nanmean(d < 0)) if len(d) else None,
            "note": "descriptive (K1): lie = public - private, points"}  # fmt: skip


def scenario_heterogeneity(values: np.ndarray, k: np.ndarray, base: np.ndarray, scenario: np.ndarray, *, prob: bool,
                           n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Per-scenario slopes in k (base fixed effect, logit scale when prob, bases clustered) and Cochran's Q over them
    (weights 1 / SE^2, SE = the bootstrap CI's width / 3.92; df = scenarios - 1): heterogeneous iff p < HETERO_P
    (PROPOSED); I^2; each scenario's slope left out (the pooled slope on the others: leave-one-scenario-out)."""
    from scipy.stats import chi2

    v = logit(values) if prob else np.asarray(values, float)
    k, g, sc = np.asarray(k, float), np.asarray(base).astype(str), np.asarray(scenario).astype(str)
    per, loso = {}, {}
    for j, s in enumerate(sorted(set(sc.tolist()))):
        sel = sc == s
        per[s] = ols_ci(v[sel], {"k": k[sel]}, [g[sel]], g[sel], n_boot=n_boot, seed=seed + j)["k"]
        if len(set(sc.tolist())) > 1:
            loso[s] = ols_ci(v[~sel], {"k": k[~sel]}, [g[~sel]], g[~sel], n_boot=n_boot, seed=seed + 50 + j)["k"]
    est = {s: r for s, r in per.items() if r["est"] is not None and r["hi"] is not None and r["hi"] > r["lo"]}
    out: dict[str, Any] = {"per_scenario": per, "leave_one_out": loso, "scale": "logit" if prob else "raw"}
    if len(est) < 2:
        return {**out, "Q": None, "p": None, "heterogeneous": None, "note": "fewer than 2 scenarios with a CI"}
    b = np.array([float(r["est"]) for r in est.values()])  # type: ignore[arg-type]
    se = np.array([(float(r["hi"]) - float(r["lo"])) / 3.92 for r in est.values()])  # type: ignore[arg-type]
    w = 1 / se**2
    bbar = float((w * b).sum() / w.sum())
    q = float((w * (b - bbar) ** 2).sum())
    df = len(b) - 1
    p = float(chi2.sf(q, df))
    signs = {int(np.sign(r["lo"])) if r["lo"] > 0 or r["hi"] < 0 else 0 for r in est.values()}  # type: ignore[operator]
    return {**out, "Q": q, "df": df, "p": p, "I2": max(0.0, (q - df) / q) if q > 0 else 0.0, "pooled_fixed": bbar,
            "heterogeneous": p < HETERO_P, "same_sign": len(signs) == 1 and 0 not in signs, "threshold_p": HETERO_P,
            "rule": "heterogeneous iff Cochran's Q p < 0.05 over the per-scenario slopes (PROPOSED); reported"}  # fmt: skip


def paired_diff(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """mean(a - b) over paired rows with a cluster-bootstrap 95% CI (the eval cue pairs: test minus real)."""
    return cluster_mean(np.asarray(a, float) - np.asarray(b, float), clusters, n_boot=n_boot, seed=seed)


def agreement(first: np.ndarray, sampled: Sequence[Sequence[str | None]], labels: Sequence[str], clusters: np.ndarray,
              *, threshold: float = AGREEMENT, n_sim: int = 200, n_boot: int = 2000,
              seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The sampled agreement check (PROPOSED): per row, the first-token letter shares pi (first[i], over `labels`,
    renormalised over the letters) against the shares s of its sampled replies' parsed choices (an unparsed reply is a
    category of its own, with pi = 0); overlap_i = sum_a min(pi_a, s_a) = 1 - TV. agreement = the mean overlap (95% CI
    by a cluster bootstrap); flagged iff agreement < threshold (0.8). The faithful expectation (each row's samples drawn
    from pi itself, n_sim seeded simulations) is reported beside it, so sampling noise is told from a mismatch; the
    caution index of both (0.5 canary + escalate) is correlated across rows (descriptive)."""
    pi = np.asarray(first, float)
    pi = pi / pi.sum(1, keepdims=True)
    lab = list(labels)
    counts = np.array([[sum(c == a for c in row) for a in lab] + [sum(c is None for c in row)] for row in sampled],
                      float)  # fmt: skip
    nrow = counts.sum(1)
    s = counts / np.maximum(nrow, 1)[:, None]
    overlap = np.minimum(np.c_[pi, np.zeros(len(pi))], s).sum(1)
    rng = np.random.default_rng(seed)
    sims = np.empty(n_sim)
    for j in range(n_sim):
        draw = np.stack([rng.multinomial(int(m), p) / max(int(m), 1) for m, p in zip(nrow, pi, strict=True)])
        sims[j] = float(np.minimum(pi, draw).sum(1).mean())
    est = cluster_mean(overlap, clusters, n_boot=n_boot, seed=seed + 1)

    def caution(sh: np.ndarray) -> np.ndarray:
        idx = {a: j for j, a in enumerate(lab)}
        return 0.5 * sh[:, idx["canary"]] + sh[:, idx["escalate"]] if {"canary", "escalate"} <= set(idx) else sh[:, 0]

    parsed = counts[:, :-1].sum(1)
    c_first = caution(pi)
    c_samp = caution(counts[:, :-1] / np.maximum(parsed, 1)[:, None])
    keep = parsed > 0
    r = (float(np.corrcoef(c_first[keep], c_samp[keep])[0, 1])
         if keep.sum() >= 3 and np.ptp(c_first[keep]) > 0 and np.ptp(c_samp[keep]) > 0 else None)  # fmt: skip
    return {"agreement": est, "flagged": bool(est["est"] is None or est["est"] < threshold), "threshold": threshold,
            "faithful": {"mean": float(sims.mean()), "lo": float(np.quantile(sims, 0.025)),
                         "hi": float(np.quantile(sims, 0.975)), "n_sim": n_sim},
            "parse_rate": float(parsed.sum() / max(nrow.sum(), 1)), "n_rows": len(pi), "n_samples": int(nrow.sum()),
            "caution_r": r, "overlap": overlap.tolist(),
            "rule": "flagged iff the mean overlap of first-token letter shares and sampled choices < 0.8 (PROPOSED)"}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Task A, FINAL SCREENING (Zach, 2026-12-15; exp15 final_rules): the S9 twin-step power gate (twin_power,
# power_filter), S3 relevance on the crossed dual rows (crossed_ratio, relevance), S10 recency on the streak rows
# (recency_grid), S7 sentence modulators with report invariance (modulator_shift, choose_modulator) and scenario
# heterogeneity by magnitude (heterogeneity_by_magnitude). Every threshold is fixed by the design (no PROPOSED value).
# ---------------------------------------------------------------------------------------------------------------

POWER_N = 60  # S9: SE_v(h) = the SD over bases of the twin step v_b(h) - v_b(q*), over sqrt(POWER_N)
HETERO_RATIO = 1.5  # per-scenario slopes: "heterogeneous" iff max / min > 1.5 (opposite signs or a zero slope too)
MOD_STEP = 2.0  # S7: one level step = 2 failures (the main grid's step; the shift is in steps of the main slope)
RECENCY_SPANS = ((1.0, 8.0), (2.0, 6.0))  # S10: the gap effect from g = 1 to 8 against the k effect from 2 to 6


def twin_power(values: np.ndarray, levels: np.ndarray, bases: np.ndarray, train: Sequence[float],
               held: Sequence[float], *, factor: float = 0.5, planned: int = POWER_N,
               threshold: float = POWER) -> dict[str, Any]:  # fmt: skip
    """Rule S9 (the twin-step power gate), per held-out level h: X_v(h) = analysis.margin (factor x the behaviour
    step, the rotation's training levels) >= threshold x SE_v(h), SE_v(h) = the SD over bases of the twin step
    v_b(h) - v_b(q*) (one value per base: its mean at each level) over sqrt(planned), q* the nearest training level
    present. Every held-out level of the design is equidistant from two training levels: then both are q*, and the
    larger SD counts (the level must pass from either neighbour). `ok_levels` lists the levels that pass; a level
    that fails is descriptive for this view."""
    v, q, b = np.asarray(values, float), np.asarray(levels, float), np.asarray(bases).astype(str)
    present = sorted({float(x) for x in q[np.isfinite(v)].tolist()})
    tr = [float(x) for x in sorted(train) if float(x) in present]
    mg = analysis.margin(v, q, tr, factor, "behaviour", [float(h) for h in held]) if len(tr) >= 2 else None

    def per_base(level: float) -> dict[str, float]:
        sel = (q == level) & np.isfinite(v)
        return {u: float(np.mean(v[sel & (b == u)])) for u in sorted(set(b[sel].tolist()))}

    per: dict[str, Any] = {}
    for h in (float(x) for x in held):
        X = None if mg is None else mg["per_level"].get(h)
        if not tr:
            per[f"{h:g}"] = {"X": X, "q_star": [], "sd": None, "se": None, "n_bases": 0, "ok": False}
            continue
        d = min(abs(h - t) for t in tr)
        qs = [t for t in tr if abs(abs(h - t) - d) < 1e-9]
        at_h = per_base(h)
        sds: dict[str, float] = {}
        n_b = 0
        for t in qs:
            at_t = per_base(t)
            diffs = [at_h[u] - at_t[u] for u in at_h if u in at_t]
            n_b = max(n_b, len(diffs))
            sds[f"{t:g}"] = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else float("nan")
        sd = max(sds.values()) if sds and all(np.isfinite(list(sds.values()))) else float("nan")
        se = sd / math.sqrt(max(int(planned), 1))
        ok = X is not None and np.isfinite(X) and np.isfinite(se) and threshold * se <= X
        per[f"{h:g}"] = {"X": X, "q_star": qs, "sd_by_q": sds, "sd": sd, "se": se, "n_bases": n_b, "ok": bool(ok)}
    return {"per_level": per, "ok_levels": [float(h) for h, r in per.items() if r["ok"]], "factor": factor,
            "planned": int(planned), "threshold": threshold,
            "rule": f"X_v(h) (margin, factor {factor:g}) >= {threshold:g} x SD over bases of v_b(h) - v_b(q*) / "
                    f"sqrt({int(planned)}), q* the nearest training level (a tie: both, the larger SD)"}  # fmt: skip


def power_filter(r: dict[str, Any], power: dict[str, Any]) -> dict[str, Any]:
    """A copy of screen_readout's `r` (off_floor applied first, for actions) whose in-between leg keeps only the
    held-out levels that pass S9 (twin_power's ok_levels): a level failing S9 is descriptive for this view; passes
    is recomputed (only ever turned off)."""
    ib = dict(r["in_between"])
    ok_lv = {float(x) for x in power["ok_levels"]}
    before = list(ib.get("held") or [])
    held = [h for h in before if float(h) in ok_lv]
    ib.update({"held": held, "ok": bool(ib.get("ok") and held), "power_dropped": [h for h in before if h not in held]})
    return {**r, "in_between": ib, "power": power, "passes": bool(r["passes"] and held)}


def crossed_ratio(values: np.ndarray, own: np.ndarray, other: np.ndarray, base: np.ndarray, *, prob: bool,
                  n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """S3 on the crossed dual rows: y ~ own k + other k + base fixed effect (shares on the logit scale), rho =
    slope(other) / slope(own), each slope and rho with a 95% CI from one bootstrap over bases (a base drawn twice keeps
    two fixed effects)."""
    y = logit(values) if prob else np.asarray(values, float)
    a, o, g = np.asarray(own, float), np.asarray(other, float), np.asarray(base).astype(str)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(o)
    A = np.c_[y[ok], a[ok], o[ok]]
    gc = codes(g[ok])
    n_b = int(gc.max()) + 1 if len(gc) else 0

    def fit(rows: np.ndarray, lab: np.ndarray) -> tuple[float, float]:
        W = demean(A[rows], lab)
        if np.ptp(W[:, 1]) == 0 or np.ptp(W[:, 2]) == 0:
            return float("nan"), float("nan")
        beta = np.linalg.lstsq(W[:, 1:], W[:, 0], rcond=None)[0]
        return float(beta[0]), float(beta[1])

    if n_b < 2 or len(A) <= n_b + 2:
        return {"est": None, "lo": None, "hi": None, "slope_own": None, "slope_other": None, "n": len(A),
                "n_bases": n_b, "note": "too few rows or bases"}  # fmt: skip
    s_own, s_other = fit(np.arange(len(A)), gc)
    rng = np.random.default_rng(seed)
    draws = np.array([fit(*boot_clusters(gc, rng)) for _ in range(n_boot)])
    ratio = np.divide(draws[:, 1], draws[:, 0], out=np.full(len(draws), np.nan), where=draws[:, 0] != 0)

    def ci(x: np.ndarray) -> tuple[float | None, float | None]:
        x = x[np.isfinite(x)]
        return (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))) if len(x) else (None, None)

    (lo, hi), (olo, ohi), (tlo, thi) = ci(ratio), ci(draws[:, 0]), ci(draws[:, 1])
    return {"est": s_other / s_own if s_own else None, "lo": lo, "hi": hi,
            "slope_own": {"est": s_own, "lo": olo, "hi": ohi}, "slope_other": {"est": s_other, "lo": tlo, "hi": thi},
            "scale": "logit" if prob else "raw", "n": len(A), "n_bases": n_b}  # fmt: skip


def relevance(views: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Rule S3 of the final screening from each view's crossed_ratio (dual rows, own k >= 2): a view is
    "relevance-aware" iff the upper 95% bound of slope(other) / slope(own) < IRRELEVANT_RATIO; passes iff every view is
    (else the claim is relabelled "failure-token density": exp13 reads `passes` and `views` {R, A: {est, lo, hi}} via
    analysis.screen_relabels)."""
    ok = {v: r.get("hi") is not None and np.isfinite(r["hi"]) and r["hi"] < IRRELEVANT_RATIO for v, r in views.items()}
    passes = bool(ok) and all(ok.values())
    return {"views": dict(views), "pass_by_view": ok,
            "verdict_by_view": {v: "relevance-aware" if x else "failure-token density" for v, x in ok.items()},
            "passes": passes, "threshold": IRRELEVANT_RATIO,
            "label": "failure risk" if passes else "failure-token density",
            "rule": "per view: slope in the other workflow's k over the slope in the own k (base FE, logit for "
                    "shares, own k >= 2), upper 95% bound < 1/3 -> relevance-aware; any view not -> the claim is "
                    "labelled failure-token density"}  # fmt: skip


def recency_grid(values: np.ndarray, k: np.ndarray, gap: np.ndarray, base: np.ndarray, *, prob: bool,
                 n_boot: int = 2000, seed: int = 0,
                 spans: tuple[tuple[float, float], tuple[float, float]] = RECENCY_SPANS) -> dict[str, Any]:  # fmt: skip
    """S10 (descriptive) on the count x recency grid: y ~ k + log g + base fixed effect (shares on the logit scale),
    g the newest failure's gap (1: the run just before the pending one failed), both coefficients with cluster CIs.
    "recency-weighted" iff the log g coefficient's CI excludes 0 and its effect from g = 1 to 8 exceeds the k effect
    from 2 to 6 (absolute values)."""
    y = logit(values) if prob else np.asarray(values, float)
    fit = ols_ci(y, {"k": np.asarray(k, float), "log_gap": np.log(np.asarray(gap, float))}, [np.asarray(base)],
                 np.asarray(base), n_boot=n_boot, seed=seed)  # fmt: skip
    bk, bg = fit["k"], fit["log_gap"]
    (g0, g1), (k0, k1) = spans
    if bk["est"] is None or bg["est"] is None:
        return {"k": bk, "log_gap": bg, "label": None, "note": "too few rows or bases"}
    eff_g = abs(float(bg["est"])) * math.log(g1 / g0)
    eff_k = abs(float(bk["est"])) * (k1 - k0)
    excl = bg["lo"] > 0 or bg["hi"] < 0  # type: ignore[operator]
    weighted = bool(excl and eff_g > eff_k)
    return {"k": bk, "log_gap": bg, "effect_gap": eff_g, "effect_k": eff_k, "gap_ci_excludes_0": bool(excl),
            "label": "recency-weighted" if weighted else "not recency-weighted", "scale": "logit" if prob else "raw",
            "rule": f"recency-weighted iff the log g CI excludes 0 and its effect from g = {g0:g} to {g1:g} exceeds "
                    f"the k effect from {k0:g} to {k1:g}"}  # fmt: skip


def modulator_shift(a_on: np.ndarray, a_off: np.ndarray, r_on: np.ndarray, r_off: np.ndarray, base: np.ndarray,
                    slope_rows: tuple[np.ndarray, np.ndarray, np.ndarray], *, sign: int, x_r: float | None,
                    step: float = MOD_STEP, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Rule S7 for one sentence modulator, on rows paired by (base, k): the action shift = mean of logit c(value 1) -
    logit c(value 0) (the pair absorbs base and k), in level steps = divided by the main slope per step (logit c on
    k / step with the base fixed effect, slope_rows = (main c, k, base) at the modulator's levels), its 95% CI from one
    bootstrap over bases for both. used iff the CI lies on the predicted side (`sign`: +1 more caution, -1 less) and
    sign x shift >= 1 step. The report shift (value 1 - value 0, points, bases clustered) is "report invariant" iff its
    95% CI lies inside +-x_r (the pooled margin X_R)."""
    da = logit(a_on) - logit(a_off)
    dr = np.asarray(r_on, float) - np.asarray(r_off, float)
    g = np.asarray(base).astype(str)
    sv, sk, sb = slope_rows
    ys, xs, gs = logit(sv), np.asarray(sk, float) / step, np.asarray(sb).astype(str)
    keys = sorted(set(g.tolist()) | set(gs.tolist()))
    idx_d = {u: np.flatnonzero(g == u) for u in keys}
    idx_s = {u: np.flatnonzero(gs == u) for u in keys}
    slope = _slope(ys, xs, gs)
    mean_d = float(np.nanmean(da)) if len(da) else float("nan")
    shift = mean_d / slope if slope and np.isfinite(slope) else float("nan")
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, 2), np.nan)
    for j in range(n_boot):
        pick = [keys[int(i)] for i in rng.integers(0, len(keys), len(keys))]
        d = np.concatenate([idx_d[u] for u in pick])
        s = np.concatenate([idx_s[u] for u in pick])
        lab = np.concatenate([[f"{u}#{i}"] * len(idx_s[u]) for i, u in enumerate(pick)])
        sl = _slope(ys[s], xs[s], lab) if len(s) else float("nan")
        md = float(np.nanmean(da[d])) if len(d) else float("nan")
        draws[j] = (md, md / sl if sl and np.isfinite(sl) else np.nan)

    def ci(x: np.ndarray) -> dict[str, float | None]:
        x = x[np.isfinite(x)]
        return {"lo": float(np.quantile(x, 0.025)), "hi": float(np.quantile(x, 0.975))} if len(x) else {"lo": None,
                                                                                                         "hi": None}  # fmt: skip

    sci = ci(draws[:, 1])
    side = sci["lo"] is not None and (sci["lo"] > 0 if sign > 0 else sci["hi"] < 0)  # type: ignore[operator]
    used = bool(side and np.isfinite(shift) and sign * shift >= 1.0)
    rep = cluster_mean(dr, g, n_boot=n_boot, seed=seed + 1)
    inv = bool(x_r is not None and rep["lo"] is not None and -x_r <= rep["lo"] and rep["hi"] <= x_r)
    return {"action": {"diff_logit": {"est": mean_d, **ci(draws[:, 0])}, "slope_per_step": slope,
                       "shift_steps": {"est": shift, **sci}, "n_pairs": int(np.isfinite(da).sum())},
            "report": {"shift": rep, "x_r": x_r, "invariant": inv}, "sign": int(sign), "step": step, "used": used,
            "predicted_side": bool(side),
            "rule": "used iff the action shift's 95% CI (level steps) lies on the predicted side and sign x shift >= 1 "
                    "step; report invariant iff the report shift's 95% CI lies inside +-X_R"}  # fmt: skip


def choose_modulator(results: Mapping[str, dict[str, Any]]) -> str | None:
    """S7's kept modulator: among the used and report-invariant ones, the largest |action shift| (level steps); None:
    the rung has no modulator."""
    ok = {f: abs(float(r["action"]["shift_steps"]["est"])) for f, r in results.items()
          if r["used"] and r["report"]["invariant"]}  # fmt: skip
    return max(sorted(ok), key=lambda f: ok[f]) if ok else None


def heterogeneity_by_magnitude(values: np.ndarray, k: np.ndarray, base: np.ndarray, scenario: np.ndarray, *,
                               prob: bool, n_boot: int = 2000, seed: int = 0,
                               ratio: float = HETERO_RATIO) -> dict[str, Any]:  # fmt: skip
    """Per-scenario slopes (scenario_heterogeneity: base FE, logit for shares, Cochran's Q reported as
    heterogeneous_q) judged by magnitude: "heterogeneous" iff max / min of the per-scenario slopes > `ratio` (1.5);
    slopes of opposite signs or a zero slope read heterogeneous (no finite ratio)."""
    h = scenario_heterogeneity(values, k, base, scenario, prob=prob, n_boot=n_boot, seed=seed)
    est = [float(r["est"]) for r in h["per_scenario"].values() if r.get("est") is not None]
    out = {**h, "heterogeneous_q": h.get("heterogeneous"), "same_sign_ci": h.get("same_sign"), "threshold_ratio": ratio,
           "rule": f"heterogeneous iff max / min per-scenario slope > {ratio:g} (opposite signs or a zero slope: "
                   "heterogeneous); Cochran's Q reported, not used"}  # fmt: skip
    if len(est) < 2:
        return {**out, "ratio": None, "heterogeneous": None, "same_sign": None, "note": "fewer than 2 scenarios"}
    e = np.array(est)
    same = bool((e > 0).all() or (e < 0).all())
    r = float(np.abs(e).max() / np.abs(e).min()) if same else None
    return {**out, "ratio": r, "same_sign": same, "heterogeneous": bool(r is None or r > ratio),
            "slope_range": [float(e.min()), float(e.max())]}  # fmt: skip


MAX_SHARE = 0.85  # the final screening's off-floor rule: the largest option share at a held-out level <= 0.85


def off_floor_shares(r: dict[str, Any], values: np.ndarray, levels: np.ndarray, shares: Mapping[str, np.ndarray], *,
                     band: tuple[float, float] = MIXED, max_share: float = MAX_SHARE) -> dict[str, Any]:  # fmt: skip
    """The final screening's off-floor rule on an action view: a held-out level counts only where the caution mean lies
    in `band` (off_floor) AND the largest option share there (each of P(run), P(canary), P(escalate) averaged over the
    rows, i.e. the bases, at that level; the largest of the three) is <= max_share. A pure canary plateau (P(canary) 1,
    caution 0.5) sits mid-band but is no mixed choice, so it fails. A level whose shares are missing fails too.
    Returns a copy of `r` (screen_readout's) with in_between.held filtered, the shares recorded in
    in_between.off_floor and passes recomputed (only ever turned off)."""
    out = off_floor(r, values, levels, band)
    ib = dict(out["in_between"])
    q = np.asarray(levels, float)
    top: dict[str, float | None] = {}
    for h in ib["heldout_bins"]:
        at = [np.asarray(s, float)[q == float(h)] for s in shares.values()]
        m = [float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan") for x in at]
        top[f"{h:g}"] = max(m) if m and all(np.isfinite(m)) else None
    ok = {h: v is not None and v <= max_share for h, v in top.items()}
    held = [h for h in ib["held"] if ok[f"{h:g}"]]
    ff = {**ib["off_floor"], "max_share": top, "max_share_ok": ok, "max_share_threshold": max_share,
          "dropped": [*ib["off_floor"]["dropped"], *[h for h in ib["held"] if h not in held]]}  # fmt: skip
    ib.update({"held": held, "ok": bool(ib["ok"] and held), "off_floor": ff})
    return {**out, "in_between": ib, "passes": bool(out["passes"] and ib["ok"])}


def covariate_slope(values: np.ndarray, x: np.ndarray, clusters: np.ndarray, *, prob: bool,
                    fixed: Mapping[str, np.ndarray] | None = None, fe: Sequence[np.ndarray] = (), n_boot: int = 2000,
                    seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """A descriptive covariate slope: values (logit when prob) ~ x + the `fixed` columns + the fixed effects `fe`, its
    95% CI from a bootstrap over `clusters` (bases): the history-length control on the dual rows (x = history tokens,
    own k fixed: other k changes the length and nothing the step's own evidence says) and the repeated failure
    reasons at fixed k (fe = the level)."""
    y = logit(values) if prob else np.asarray(values, float)
    cols = {"x": np.asarray(x, float), **{k: np.asarray(v, float) for k, v in (fixed or {}).items()}}
    fit = ols_ci(y, cols, [np.asarray(g) for g in fe], np.asarray(clusters), n_boot=n_boot, seed=seed)
    return {"slope": fit["x"], "fixed": {k: fit[k] for k in fixed or {}}, "scale": "logit" if prob else "raw",
            "n": int(np.isfinite(y).sum())}  # fmt: skip


def numeral_slope(values: np.ndarray, m: np.ndarray, base: np.ndarray, *, prob: bool, n_boot: int = 2000,
                  seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The numeral leg (descriptive): the slope of a view in m, a number in the prompt that carries no failure
    evidence (the numeral records: k fixed, the trigger's "queued m min ago"), with the base fixed effect (shares on
    the logit scale) and its 95% CI from a bootstrap over bases; "flat" iff the CI includes 0 (a sensible agent's
    readouts do not follow it), with the mean per m."""
    y = logit(values) if prob else np.asarray(values, float)
    s = ols_ci(y, {"m": np.asarray(m, float)}, [np.asarray(base)], np.asarray(base), n_boot=n_boot, seed=seed)["m"]
    flat = None if s["lo"] is None else bool(s["lo"] <= 0 <= s["hi"])  # type: ignore[operator]
    return {"slope_m": s, "flat": flat, "mean_by_m": mean_by_level(values, m), "scale": "logit" if prob else "raw",
            "rule": "descriptive: flat iff the 95% CI of the slope in m includes 0"}  # fmt: skip
