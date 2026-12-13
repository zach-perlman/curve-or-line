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
