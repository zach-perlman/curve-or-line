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
"""

from __future__ import annotations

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


def screen_readout(values: np.ndarray, mass: np.ndarray | None, bins: np.ndarray, fe: Sequence[np.ndarray],
                   clusters: np.ndarray, *, kind: str, prob: bool, expected_sign: int, n_boot: int = 2000,
                   seed: int = 0, warnings: Mapping[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """The three legs of one readout (module docstring) and whether it passes; `kind` "action" (warnings, no mass
    leg) or "report" (mass leg)."""
    if kind not in ("action", "report"):
        raise ValueError(f"kind must be 'action' or 'report', got {kind!r}")
    g = graded(values, bins, fe, clusters, prob=prob, expected_sign=expected_sign, n_boot=n_boot, seed=seed)
    ib = between(values, bins, clusters, n_boot=n_boot, seed=seed + 1)
    rd = readable(mass, bins) if kind == "report" and mass is not None else None
    passes = g["ok"] and ib["ok"] and (rd is None or rd["ok"])
    if kind == "report" and rd is None:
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
              instructed_sign: int, held_ok: Sequence[float] = (), n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Whether the model uses the modulator (module docstring): logit(action) ~ bin + m + fixed effects over the
    modulator renderings (values, their m and bins), records clustered. used iff beta_m's CI lies on the instructed
    side and |beta_m (max m - min m) / beta_bin| >= SHIFT_BINS; the bin x m interaction from a second fit (reported
    only); kept = m values whose action is in-between at a held-out bin in `held_ok` (used only)."""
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
        ib = between(np.asarray(values, float)[sel], q[sel], np.asarray(clusters)[sel], n_boot=n_boot, seed=seed + 2)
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
