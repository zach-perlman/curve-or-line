"""Rates, paired cluster bootstrap (clusters within strata), TOST / superiority decisions, multiplicity, and the
Rogan-Gladen correction of a scorer's rate.

Decision convention (docs/SPEC.md, "Verdicts"): diff = error_line - error_curve
per item on held-out levels, so positive means the curve is better. 'line enough' = the 90% CI lies inside ±SESOI
(TOST); 'curve better' = the lower 95% bound exceeds SESOI; otherwise 'undetermined' (a reportable outcome).
Few clusters (< SMALL_G): the percentile bootstrap is too narrow, so a t interval on cluster means (df = G - 1) is
computed too and the wider interval decides (Cameron, Gelbach & Miller 2008).
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "SMALL_G",
    "TOST_POWER_SE",
    "bh",
    "cluster_bootstrap",
    "decide",
    "holm",
    "ladder",
    "n_for_ci_width",
    "rogan_gladen",
    "small_g_ci",
    "superior",
    "t_cluster_ci",
    "tost",
    "tost_power",
    "tost_pvalues",
    "wilson",
]

SMALL_G = 30  # below this many clusters the t interval on cluster means is reported too and the wider one decides
# z(0.95) + z(0.90) = 1.645 + 1.282 = 2.93: a TOST of two one-sided 5% tests (the 90% CI inside +-X) has 80% power at
# a true difference of 0 (power 2 Phi(X / SE - 1.645) - 1, the misses split over both sides) only if the margin X is at
# least this many standard errors of the difference
TOST_POWER_SE = 2.9


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(rate, lower, upper) of the Wilson score interval for k hits out of n; nan for n = 0."""
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (p, centre - half, centre + half)


def _strata_groups(cid: np.ndarray, strata: ArrayLike, n: int) -> list[np.ndarray]:
    """Cluster indices per stratum; every cluster must lie inside one stratum."""
    s = np.asarray(strata)
    if len(s) != n:
        raise ValueError(f"values and strata must have the same length, got {n} and {len(s)}")
    _, sid = np.unique(s, return_inverse=True)
    pairs = np.unique(np.stack([cid, sid.ravel()], 1), axis=0)
    if len(pairs) != len(np.unique(cid)):
        raise ValueError("clusters must be nested in strata (a cluster spans two strata)")
    return [pairs[pairs[:, 1] == k, 0] for k in np.unique(pairs[:, 1])]


def cluster_bootstrap(
    values: ArrayLike,
    clusters: ArrayLike | None,
    stat: Callable[[np.ndarray], Any] = np.mean,
    n_boot: int = 10_000,
    seed: int = 0,
    strata: ArrayLike | None = None,
    *,
    two_stage: bool = False,
) -> np.ndarray:
    """(n_boot,) bootstrap draws of stat(values): resample clusters with replacement, each drawn cluster with all its
    rows (clusters only, the default). two_stage=True also resamples the rows within each drawn cluster with replacement
    (it adds the within-cluster variance a second time, so its intervals are wider than the design's). Rows of `values`
    are items; clusters=None: every item alone (both schemes agree). With `strata` (e.g. templates, with base
    transcripts as clusters) clusters are resampled within each stratum, so the stratum mix is held fixed (strata as
    fixed effects). A stat returning an array gives (n_boot, *its shape) draws, every entry from the same resample
    (paired)."""
    v = np.asarray(values, float)
    if len(v) == 0:
        raise ValueError("cluster_bootstrap needs at least one value")
    c = np.arange(len(v)) if clusters is None else np.asarray(clusters)
    if len(c) != len(v):
        raise ValueError(f"values and clusters must have the same length, got {len(v)} and {len(c)}")
    _, cid = np.unique(c, return_inverse=True)
    cid = cid.ravel()
    groups = None if strata is None else _strata_groups(cid, strata, len(v))
    order = np.argsort(cid, kind="stable")
    vs = v[order]
    sizes = np.bincount(cid)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rng = np.random.default_rng(seed)
    n_c = len(sizes)
    out: np.ndarray | None = None
    for b in range(n_boot):
        if groups is None:
            pick = rng.integers(0, n_c, n_c)
        else:
            pick = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        n_b = sizes[pick]
        if two_stage:
            within = (rng.random(int(n_b.sum())) * np.repeat(n_b, n_b)).astype(int)
        else:  # every row of each drawn cluster, in order
            ends = np.cumsum(n_b)
            within = np.arange(int(ends[-1])) - np.repeat(ends - n_b, n_b)
        idx = np.repeat(starts[pick], n_b) + within
        s = np.asarray(stat(vs[idx]), float)
        if out is None:
            out = np.empty((n_boot, *s.shape))
        out[b] = s
    return np.empty(0) if out is None else out


def _cluster_means(values: ArrayLike, clusters: ArrayLike | None) -> np.ndarray:
    v = np.asarray(values, float)
    c = np.arange(len(v)) if clusters is None else np.asarray(clusters)
    _, cid = np.unique(c, return_inverse=True)
    return np.bincount(cid.ravel(), weights=v) / np.bincount(cid.ravel())


def t_cluster_ci(
    values: ArrayLike, clusters: ArrayLike | None = None, level: float = 0.90
) -> tuple[float, float, float]:
    """(mean, lower, upper) of the t interval on cluster means (df = G - 1, each cluster counts once): the small-G
    companion of the percentile bootstrap. nan bounds with fewer than two clusters."""
    from scipy.stats import t

    m = _cluster_means(values, clusters)
    if len(m) < 2:
        return float(m.mean()), math.nan, math.nan
    half = float(t.ppf((1 + level) / 2, len(m) - 1)) * float(m.std(ddof=1)) / math.sqrt(len(m))
    return float(m.mean()), float(m.mean() - half), float(m.mean() + half)


def small_g_ci(
    boot: tuple[float, float] | ArrayLike, values: ArrayLike, clusters: ArrayLike | None, level: float
) -> dict[str, Any]:
    """The interval to report and decide with: the bootstrap's `boot` (lo, hi), or with fewer than SMALL_G clusters
    the union of it and the t interval on cluster means (t_cluster_ci), [min lower, max upper], so neither bound is
    tighter than either method's (picking the wider interval by width could raise the lower bound).
    {"ci", "method", "boot", "t", "n_clusters"}."""
    b = [float(x) for x in np.asarray(boot, float)]
    g = len(_cluster_means(values, clusters))
    out: dict[str, Any] = {"ci": b, "method": "bootstrap", "boot": b, "t": None, "n_clusters": g}
    if g < SMALL_G:
        _, lo, hi = t_cluster_ci(values, clusters, level)
        out["t"] = [lo, hi]
        if math.isfinite(hi - lo) and (lo < b[0] or hi > b[1]):
            u = [min(lo, b[0]), max(hi, b[1])]
            how = "t" if u == [lo, hi] else "t+bootstrap union"
            out.update(ci=u, method=f"{how} (G = {g} < {SMALL_G})")
    return out


def _t_pvalues(values: ArrayLike, clusters: ArrayLike | None, sesoi: float) -> tuple[float, float, float]:
    """(p_equiv, p_superior, p_line_better) of t tests on cluster means: TOST (max of the two one-sided p), H0 diff <=
    sesoi and H0 diff >= -sesoi."""
    from scipy.stats import t

    m = _cluster_means(values, clusters)
    if len(m) < 2:
        return 1.0, 1.0, 1.0
    mean, se, df = float(m.mean()), float(m.std(ddof=1)) / math.sqrt(len(m)), len(m) - 1

    def p_above(x: float) -> float:  # H0: diff <= x
        return float(t.sf((mean - x) / se, df)) if se > 0 else float(mean <= x)

    def p_below(x: float) -> float:  # H0: diff >= x
        return float(t.cdf((mean - x) / se, df)) if se > 0 else float(mean >= x)

    return max(p_above(-sesoi), p_below(sesoi)), p_above(sesoi), p_below(-sesoi)


def tost_pvalues(draws: ArrayLike, margin: float, values: ArrayLike, clusters: ArrayLike | None) -> dict[str, Any]:
    """One-sided bootstrap p-values of an equivalence test of a mean within +-margin, from its cluster-bootstrap
    `draws`: p_lower (H0: mean <= -margin) = P*(draw <= -margin), p_upper (H0: mean >= margin) = P*(draw >= margin),
    p (TOST) = the larger. With fewer than SMALL_G clusters of `values` the t tests on cluster means are computed too
    and the larger p is kept at each side, as small_g_ci takes the wider interval. p < 0.05 matches a 90% interval
    inside (-margin, margin)."""
    s = np.asarray(draws, float)
    lo, hi = float(np.mean(s <= -margin)), float(np.mean(s >= margin))
    method = "bootstrap"
    if len(_cluster_means(values, clusters)) < SMALL_G:
        from scipy.stats import t

        m = _cluster_means(values, clusters)
        if len(m) >= 2:
            mean, se, df = float(m.mean()), float(m.std(ddof=1)) / math.sqrt(len(m)), len(m) - 1
            tl = float(t.sf((mean + margin) / se, df)) if se > 0 else float(mean <= -margin)
            th = float(t.cdf((mean - margin) / se, df)) if se > 0 else float(mean >= margin)
            lo, hi, method = max(lo, tl), max(hi, th), f"bootstrap and t, the larger (G = {len(m)} < {SMALL_G})"
    return {"p": max(lo, hi), "p_lower": lo, "p_upper": hi, "method": method}


def tost(ci90: tuple[float, float] | ArrayLike, sesoi: float) -> str:
    """'equivalent' if the 90% CI lies strictly inside (-sesoi, sesoi) (two one-sided tests at 5%), else 'not ...'."""
    lo, hi = (float(x) for x in np.asarray(ci90, float))
    return "equivalent" if -sesoi < lo and hi < sesoi else "not equivalent"


def superior(ci95_low: float, sesoi: float) -> bool:
    """True if the lower 95% bound of the difference exceeds the SESOI (trivially small wins do not count)."""
    return bool(ci95_low > sesoi)


def decide(
    diff_samples: ArrayLike,
    sesoi: float,
    estimate: float | None = None,
    *,
    values: ArrayLike | None = None,
    clusters: ArrayLike | None = None,
    steerable: bool | None = None,
) -> dict[str, Any]:
    """Verdict from bootstrap draws of diff = error_line - error_curve on held-out levels.

    'line enough' (TOST: 90% CI inside ±SESOI) | 'curve better' (lower 95% bound > SESOI) | 'line better' (upper 95%
    bound < -SESOI) | 'undetermined'. With the per-item diffs (`values`, `clusters`), fewer than SMALL_G clusters
    also give t intervals on cluster means and the wider interval decides at each level (p-values: the larger of
    bootstrap and t). steerable=False (the steering gate failed: no arm moved behaviour by more than the SESOI) turns
    'line enough' and 'undetermined' into 'not steerable'. 'underpowered' flags a 90% CI wider than 2 x SESOI, where
    'line enough' is unreachable (pre-declare from a pilot with n_for_ci_width). p_equiv (TOST), p_superior
    (H0: diff <= SESOI) and p_line_better (H0: diff >= -SESOI) are bootstrap p-values for Holm."""
    s = np.asarray(diff_samples, float)
    boot90, boot95 = np.quantile(s, [0.05, 0.95]), np.quantile(s, [0.025, 0.975])
    p_equiv = float(max(np.mean(s <= -sesoi), np.mean(s >= sesoi)))
    p_superior = float(np.mean(s <= sesoi))
    p_line_better = float(np.mean(s >= -sesoi))
    extra: dict[str, Any] = {}
    if values is not None:
        c90, c95 = small_g_ci(boot90, values, clusters, 0.90), small_g_ci(boot95, values, clusters, 0.95)
        (lo90, hi90), (lo95, hi95) = c90["ci"], c95["ci"]
        extra = {"ci_method": c90["method"], "ci90_boot": c90["boot"], "ci95_boot": c95["boot"], "ci90_t": c90["t"],
                 "ci95_t": c95["t"], "n_clusters": c90["n_clusters"]}  # fmt: skip
        if c90["t"] is not None:
            pe, ps, pl = _t_pvalues(values, clusters, sesoi)
            p_equiv, p_superior, p_line_better = max(p_equiv, pe), max(p_superior, ps), max(p_line_better, pl)
    else:
        lo90, hi90 = (float(x) for x in boot90)
        lo95, hi95 = (float(x) for x in boot95)
    if tost((lo90, hi90), sesoi) == "equivalent":
        verdict = "line enough"
    elif superior(lo95, sesoi):
        verdict = "curve better"
    elif hi95 < -sesoi:
        verdict = "line better"
    else:
        verdict = "undetermined"
    if steerable is False and verdict in ("line enough", "undetermined"):
        verdict = "not steerable"
    return {
        "verdict": verdict,
        "estimate": float(s.mean()) if estimate is None else float(estimate),
        "ci90": [lo90, hi90],
        "ci95": [lo95, hi95],
        "sesoi": float(sesoi),
        "ci90_width": hi90 - lo90,
        "underpowered": hi90 - lo90 > 2 * sesoi,
        "p_equiv": p_equiv,
        "p_superior": p_superior,
        "p_line_better": p_line_better,
        "steerable": steerable,
        **extra,
    }


def tost_power(margin: float | None, se: float | None, k: float = TOST_POWER_SE) -> dict[str, Any]:
    """Whether a TOST at this margin is UNDERPOWERED: margin < k x SE of the difference, i.e. below 80%
    power to call "line enough" even when the true difference is 0 (k = TOST_POWER_SE). {margin, se, ratio (margin /
    se), k, underpowered (None when either is missing)}."""
    ratio = None
    if margin is not None and se is not None and math.isfinite(margin) and math.isfinite(se) and se > 0:
        ratio = float(margin) / float(se)
    return {"margin": margin, "se": se, "ratio": ratio, "k": k, "underpowered": None if ratio is None else ratio < k}


def holm(pvals: ArrayLike) -> np.ndarray:
    """Holm step-down adjusted p-values (original order): cummax over sorted p_(i) * (m - i + 1), capped at 1."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.minimum(np.maximum.accumulate(p[order] * (m - np.arange(m))), 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def bh(pvals: ArrayLike, q: float = 0.1) -> np.ndarray:
    """Benjamini-Hochberg discoveries at FDR q (boolean mask): adjusted p = cummin from the top of p_(i) m / i <= q."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m, bool)
    out[order] = np.minimum(adj, 1.0) <= q
    return out


def rogan_gladen(rate: ArrayLike, sens: float, spec: float) -> Any:
    """True rate from a scorer's observed rate: (rate + spec - 1) / (sens + spec - 1), clipped to [0, 1]."""
    j = sens + spec - 1
    if j <= 0:
        raise ValueError(f"sens + spec must exceed 1 (Youden J > 0), got sens={sens!r}, spec={spec!r}")
    out = np.clip((np.asarray(rate, float) + spec - 1) / j, 0.0, 1.0)
    return float(out) if out.ndim == 0 else out


def n_for_ci_width(
    pilot: ArrayLike,
    width: float,
    clusters: ArrayLike | None = None,
    *,
    level: float = 0.90,
    n_boot: int = 2000,
    seed: int = 0,
    strata: ArrayLike | None = None,
) -> int:
    """Items needed for a `level` CI of the mean no wider than `width`, scaled from a pilot (width ∝ 1/sqrt(n)).

    pilot = per-item paired differences; for 'line enough' to be reachable use width = 2 x SESOI. Assumes items per
    cluster stay fixed as n grows (more items = more templates); with a fixed template count this is optimistic."""
    v = np.asarray(pilot, float)
    draws = cluster_bootstrap(v, clusters, np.mean, n_boot, seed, strata=strata)
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    w0 = float(hi - lo)
    if w0 == 0:
        return len(v)
    return max(1, math.ceil(len(v) * (w0 / width) ** 2))


def _ols_slope(m: np.ndarray, x: np.ndarray) -> np.ndarray:
    """OLS slope of means m [..., K] on positions x [K], over each row's finite entries (nan below two)."""
    ok = np.isfinite(m)
    n = ok.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = np.where(ok, x, 0.0).sum(-1) / n
        mbar = np.where(ok, m, 0.0).sum(-1) / n
        dx = np.where(ok, x - xbar[..., None], 0.0)
        sxx = (dx**2).sum(-1)
        out = (dx * np.where(ok, m - mbar[..., None], 0.0)).sum(-1) / sxx
    return np.where((n >= 2) & (sxx > 0), out, np.nan)


def _interval(est: float, d: np.ndarray, level: float) -> dict[str, Any]:
    """Point estimate, percentile interval and SE of the finite draws d (None bounds with fewer than two)."""
    d = d[np.isfinite(d)]
    if len(d) < 2 or not math.isfinite(est):
        return {"mean": None if not math.isfinite(est) else float(est), "lo": None, "hi": None, "se": None}
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": float(est), "lo": float(lo), "hi": float(hi), "se": float(d.std(ddof=1))}


def ladder(
    values: ArrayLike,
    rungs: ArrayLike,
    clusters: ArrayLike,
    groups: ArrayLike | None = None,
    *,
    sign: int,
    n_rungs: int | None = None,
    check: Sequence[Any] | None = None,
    min_items: int = 1,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, Any]:
    """Which rungs of a prompt ladder move a measure in the expected direction (Gate B's rule; requiring every step
    within monotone_tol 0.02 of monotone has ~0% power at realistic n).

    Rows are items: `values` the per-item measure, `rungs` its rung's position 0..R-1 in the nominal order, `clusters`
    its record (resampled whole, so the rungs of a record stay paired), `groups` its category / source (the bootstrap
    strata, and the cells every step is checked in). One cluster bootstrap (n_boot draws) gives every interval.
    Cells (group, rung) with fewer than `min_items` items are left out (never block); `check` names the groups whose
    steps count (None: all), the pooled means always count. Rule:
      kept = the longest chain of rungs, in nominal order, with no clear reversal: no adjacent kept pair (i, j) whose
             interval of mean[j] - mean[i] lies wholly against `sign` in a checked group or pooled (ties: the
             earliest chain); a noisy reversal (interval across 0) never drops a rung;
      trend_ok = the OLS slope of the pooled means on rung position over EVERY rung has its interval wholly in the
             direction `sign` (a flat ladder keeps every rung and fails here). The slope is not taken over the kept
             chain: the chain is chosen on the same draws, and on a flat ladder dropping the rungs that look reversed
             lifted the false-pass rate from ~2.5% to ~10% in simulation (slope_kept is reported).
    Returns kept, trend_ok, slope, slope_kept, per-group slopes, the chain's steps, the adjacent-rung reversals
    (`reversals`: group -> positions j whose step from j - 1 is a clear reversal), point means and n per cell."""
    v = np.asarray(values, float)
    r = np.asarray(rungs, int)
    g_raw = np.zeros(len(v), int) if groups is None else np.asarray(groups)
    names, g = np.unique(g_raw, return_inverse=True)
    g = g.ravel()
    ok = np.isfinite(v)
    v, r, g, cl = v[ok], r[ok], g[ok], np.asarray(clusters)[ok]
    if not len(v):
        raise ValueError("ladder needs at least one finite value")
    R, G = int(n_rungs if n_rungs is not None else r.max() + 1), len(names)
    count = np.bincount(g * R + r, minlength=G * R).reshape(G, R)
    thin = count < max(min_items, 1)
    checked = np.array([check is None or n in set(check) for n in names.tolist()] + [True])

    def means(t: np.ndarray) -> np.ndarray:  # [G + 1, R]: per group, then pooled; nan where thin or empty
        gi, ri, x = t[:, 0].astype(int), t[:, 1].astype(int), t[:, 2]
        s = np.bincount(gi * R + ri, x, G * R).reshape(G, R)
        n = np.bincount(gi * R + ri, minlength=G * R).reshape(G, R).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            per = np.where(thin, np.nan, s / n)
            pooled = np.bincount(ri, x, R) / np.bincount(ri, minlength=R)
        return np.vstack([per, pooled])

    table = np.column_stack([g, r, v])
    point = means(table)
    draws = cluster_bootstrap(table, cl, means, n_boot, seed, strata=g)  # [B, G + 1, R]
    q = ((1 - level) / 2, (1 + level) / 2)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan cells give nan bounds
        diff = draws[:, :, None, :] - draws[:, :, :, None]  # [B, G + 1, i, j] = mean[j] - mean[i]
        lo, hi = np.nanquantile(diff, q, axis=0)
    finite = np.isfinite(point)[:, :, None] & np.isfinite(point)[:, None, :] & np.isfinite(lo) & np.isfinite(hi)
    against = finite & (sign * hi < 0) & (sign * lo < 0)  # [G + 1, i, j]: interval wholly against the sign

    def clear(i: int, j: int) -> bool:
        return bool(against[checked, i, j].any())

    best, prev = [1] * R, [-1] * R
    for j in range(R):
        for i in range(j):
            if not clear(i, j) and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    j = int(np.argmax(best)) if R else -1
    kept: list[int] = []
    while j >= 0:
        kept.append(j)
        j = prev[j]
    kept = kept[::-1]
    allx, x = np.arange(R, dtype=float), np.array(kept, float)
    size = {"n": len(v), "n_clusters": len(np.unique(cl))}
    slope = {**_interval(float(_ols_slope(point[-1], allx)), _ols_slope(draws[:, -1], allx), level), **size}
    trend_ok = slope["lo"] is not None and sign * slope["lo"] > 0 and sign * slope["hi"] > 0
    label = [str(n) for n in names.tolist()] + ["all"]
    by_group = {
        label[k]: _interval(float(_ols_slope(point[k], allx)), _ols_slope(draws[:, k], allx), level)
        for k in range(G + 1)
    }
    steps = {
        f"{a}-{b}": {label[k]: {**_interval(float(point[k, b] - point[k, a]), diff[:, k, a, b], level),
                                "reversal": bool(against[k, a, b])} for k in range(G + 1)}
        for a, b in itertools.pairwise(kept)
    }  # fmt: skip
    return {
        "sign": sign,
        "kept": kept,
        "trend_ok": bool(trend_ok),
        "slope": slope,
        "slope_kept": {
            **_interval(float(_ols_slope(point[-1, kept], x)), _ols_slope(draws[:, -1, kept], x), level),
            **size,
        },
        "slope_by_group": by_group,
        "steps": steps,
        "reversals": {label[k]: [b for b in range(1, R) if against[k, b - 1, b]] for k in range(G + 1)},
        "checked": [label[k] for k in range(G + 1) if checked[k]],
        "means": {label[k]: [None if not math.isfinite(m) else float(m) for m in point[k]] for k in range(G + 1)},
        "n": {label[k]: count[k].tolist() for k in range(G)} | {"all": count.sum(0).tolist()},
        "n_clusters": size["n_clusters"],
        "n_boot": n_boot,
        "level": level,
    }
