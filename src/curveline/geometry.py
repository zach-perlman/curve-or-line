"""Line or curve? Geometry of the level centroids of a graded quantity at one layer.

Port of the validated CPU prototype (curveline/geometry.py; its synthetic validation is rerun by
scripts/validate_geometry.py). Conventions:
- `acts` (n, d): one activation per row (one item, one read position, one layer).
- `levels` (n,): the graded quantity q of each row. Only the ORDER of the levels enters κ and the tangent profile.
- `clusters` (n,): the item (prompt) each row came from. Every resampling step (split halves, bootstrap, label
  permutation, probe folds) moves whole items, never single rows or tokens.

Noise correction: estimated centroids are M + E. An item-level split half gives one realisation of E (the rescaled
difference of the two half-sample centroids has the covariance of the full-sample centroid error); the expected
noise contribution to each quadratic statistic is averaged over splits and subtracted.

κ (curvature index) = noise-corrected share of between-level centroid variance that lies off the best-fit line:
0 for any 1-D affine arrangement (even, log or any monotone spacing), > 0 for curves. Entry point: `analyse`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike

__all__ = [
    "Curvature",
    "Whitener",
    "additive_vs_remaining",
    "analyse",
    "apply_whitener",
    "coordinate_r2",
    "curvature_index",
    "curvature_test",
    "drop_end_levels",
    "grouping_shares",
    "level_centroids",
    "linear_score_null",
    "noise_moments",
    "offline_rank",
    "predict_items_per_level",
    "probe_scores",
    "residualise_nuisance",
    "spectrum",
    "spike_whitener",
    "stratum_weights",
    "tangent_profile",
]

_TINY = 1e-12
_RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-1, 5, 13))
_CHUNK = 100  # null replicates processed at once (bounds memory at large d)


# =====================================================================================================================
# 0. Bookkeeping: levels, items, weighted centroids, split halves, nuisance
# =====================================================================================================================


@dataclass(frozen=True)
class _Design:
    """Index bookkeeping shared by all estimators."""

    levels: np.ndarray  # (L,) sorted unique level values
    li: np.ndarray  # (n,) level index 0..L-1 of each row
    ii: np.ndarray  # (n,) item index 0..J-1 of each row
    J: int  # number of items
    singleton: bool  # every item contributes exactly one row
    nested: bool = True  # every item's rows share one level (true for singletons; e.g. renderings of one problem)

    @property
    def L(self) -> int:
        return len(self.levels)

    @property
    def N(self) -> int:
        return len(self.li)


def _design(levels: ArrayLike, clusters: ArrayLike | None = None) -> _Design:
    """Level and item indices of each row; clusters=None makes every row its own item."""
    q = np.asarray(levels)
    if q.ndim != 1:
        raise ValueError(f"levels must be 1-D (one per row), got shape {q.shape!r}")
    lv, li = np.unique(q, return_inverse=True)
    li = li.ravel()
    if clusters is None:
        return _Design(lv, li, np.arange(len(q)), len(q), True)
    c = np.asarray(clusters)
    if c.shape != q.shape:
        raise ValueError(f"clusters must have the same shape as levels, got {c.shape!r} vs {q.shape!r}")
    _, ii = np.unique(c, return_inverse=True)
    ii = ii.ravel()
    J = int(ii.max()) + 1
    nested = bool((np.bincount(ii * len(lv) + li, minlength=J * len(lv)).reshape(J, -1) > 0).sum(1).max() == 1)
    return _Design(lv, li, ii, J, bool(np.bincount(ii).max() == 1), nested)


def _item_level_counts(design: _Design, w_item: np.ndarray) -> np.ndarray:
    """a[j, l] = (weight of item j) * (number of rows of item j at level l)."""
    idx = design.ii * design.L + design.li
    counts = np.bincount(idx, weights=w_item[design.ii], minlength=design.J * design.L)
    return counts.reshape(design.J, design.L)


def _centroid_coef(design: _Design, w_item: np.ndarray) -> np.ndarray:
    """(n,) weight of each row in its level's item-weighted centroid."""
    w = w_item[design.ii].astype(float)
    W = np.bincount(design.li, weights=w, minlength=design.L)
    if np.any(W <= 0):
        raise ValueError("some level has no (weighted) rows")
    return w / W[design.li]


def _centroid_rows(design: _Design, w_item: np.ndarray) -> sp.csr_matrix:
    """Sparse (L, n) matrix A with A @ X = item-weighted level centroids."""
    c = _centroid_coef(design, w_item)
    return sp.csr_matrix((c, (design.li, np.arange(design.N))), shape=(design.L, design.N))


def _level_sums(design: _Design, C: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(m, L, d): for each coefficient row C[i] (n,), the per-level sums of C[i, j] X[j] over the level's rows, as one
    dense GEMM per level (the rows sorted by level; about 7x faster than a sparse (m L, n) product, same sums)."""
    order = np.argsort(design.li, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(design.li, minlength=design.L))])
    out = np.empty((len(C), design.L, X.shape[1]))
    for lvl in range(design.L):
        idx = order[bounds[lvl] : bounds[lvl + 1]]
        out[:, lvl] = C[:, idx] @ X[idx]
    return out


def _stratified_halves(design: _Design, present: np.ndarray) -> Callable[[np.random.Generator], np.ndarray]:
    """Halves for items nested in levels (one-row items, or all rows at one level): split each level's items as
    equally as possible (odd extra item at random)."""
    item_level = np.empty(design.J, dtype=int)
    item_level[design.ii] = design.li
    lev_p = item_level[present]
    n_l = np.bincount(lev_p, minlength=design.L)
    start = np.concatenate([[0], np.cumsum(n_l)[:-1]])

    def draw(rng: np.random.Generator) -> np.ndarray:
        h = np.zeros(design.J, dtype=np.int8)
        order = np.lexsort((rng.random(len(present)), lev_p))  # random order within each level
        rank = np.empty(len(present), dtype=int)
        rank[order] = np.arange(len(present)) - start[lev_p[order]]
        n_a = n_l // 2 + ((n_l % 2) * (rng.random(design.L) < 0.5))
        h[present] = np.where(rank < n_a[lev_p], 1, -1)
        return h

    return draw


def _grouped_halves(design: _Design, present: np.ndarray) -> Callable[[np.random.Generator], np.ndarray]:
    """Halves for multi-row items: a global random split of the items."""

    def draw(rng: np.random.Generator) -> np.ndarray:
        h = np.zeros(design.J, dtype=np.int8)
        its = rng.permutation(present)
        h[its[: len(its) // 2]] = 1
        h[its[len(its) // 2 :]] = -1
        return h

    return draw


def _draw_halves(design: _Design, w_item: np.ndarray, rng: np.random.Generator, max_tries: int = 100) -> np.ndarray:
    """Assign every present item (w_item > 0) to half A (+1) or B (-1), redrawn until every level is in both halves."""
    present = np.flatnonzero(w_item > 0)
    a = _item_level_counts(design, w_item)
    draw = _stratified_halves(design, present) if design.nested else _grouped_halves(design, present)
    for _ in range(max_tries):
        h = draw(rng)
        if np.all(a[h == 1].sum(0) > 0) and np.all(a[h == -1].sum(0) > 0):
            return h
    raise ValueError("could not split items so that every level appears in both halves; need >= 2 items per level")


def _draw_halves_many(
    design: _Design, w_item: np.ndarray, rng: np.random.Generator, n: int, max_tries: int = 100
) -> np.ndarray:
    """(n, J) independent _draw_halves draws at once (the same schemes; a draw missing a level in a half is redrawn)."""
    present = np.flatnonzero(w_item > 0)
    a = _item_level_counts(design, w_item)[present]
    item_level = np.empty(design.J, dtype=int)
    item_level[design.ii] = design.li
    lev_p = item_level[present]
    n_l = np.bincount(lev_p, minlength=design.L)
    start = np.concatenate([[0], np.cumsum(n_l)[:-1]])
    h = np.zeros((n, design.J), dtype=np.int8)
    todo = np.arange(n)
    for _ in range(max_tries):
        k = len(todo)
        key = rng.random((k, len(present)))
        if design.nested:  # stratified by level: random order within each level, half of each level (odd: a coin)
            order = np.argsort(lev_p[None] + key, axis=1)
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(len(present))[None] - start[lev_p[order]], axis=1)
            n_a = n_l // 2 + (n_l % 2) * (rng.random((k, design.L)) < 0.5)
            hp = np.where(rank < np.take_along_axis(n_a, np.broadcast_to(lev_p, (k, len(present))), 1), 1, -1)
        else:  # a global random split of the items
            hp = np.where(np.argsort(np.argsort(key, axis=1), axis=1) < len(present) // 2, 1, -1)
        h[todo[:, None], present[None]] = hp
        ok = np.all((hp == 1) @ a > 0, 1) & np.all((hp == -1) @ a > 0, 1)
        todo = todo[~ok]
        if len(todo) == 0:
            return h
    raise ValueError("could not split items so that every level appears in both halves; need >= 2 items per level")


def _noise_coef_cells(
    design: _Design, w_item: np.ndarray, h: np.ndarray, item_c: np.ndarray, level_c: np.ndarray
) -> np.ndarray:
    """_noise_coef for many halves h (n, J) at once, per (item, level) cell (P,) instead of per row: (n, P)."""
    a = _item_level_counts(design, w_item)
    A, B = (h == 1).astype(float), (h == -1).astype(float)
    wa, wb = A @ a, B @ a
    va, vb = (A @ a**2) / wa**2, (B @ a**2) / wb**2
    f = np.sqrt((a**2).sum(0) / a.sum(0) ** 2 / (va + vb))
    hc, w = h[:, item_c], w_item[item_c].astype(float)
    coef = np.where(hc == 1, w / wa[:, level_c], np.where(hc == -1, -w / wb[:, level_c], 0.0))
    return coef * f[:, level_c]


def _half_scale(a: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Per-level factor sqrt(V_full / (V_A + V_B)) that turns a half difference into a full-sample noise draw.

    V = sum_j a_jl^2 / W^2 is the variance factor of a weighted centroid (a_jl = item weight * rows); for equal halves
    of unweighted one-row items the factor is 1/2."""
    A, B = h == 1, h == -1
    va = (a[A] ** 2).sum(0) / a[A].sum(0) ** 2
    vb = (a[B] ** 2).sum(0) / a[B].sum(0) ** 2
    vt = (a**2).sum(0) / a.sum(0) ** 2
    return np.sqrt(vt / (va + vb))


def _noise_coef(design: _Design, w_item: np.ndarray, h: np.ndarray) -> np.ndarray:
    """(n,) coefficient of each row in the rescaled split-half difference of its level (one realisation of centroid
    noise): the level sums of coef * X give it."""
    a = _item_level_counts(design, w_item)
    wa, wb = a[h == 1].sum(0), a[h == -1].sum(0)
    f = _half_scale(a, h)
    w = w_item[design.ii].astype(float)
    hs = h[design.ii]
    li = design.li
    return np.where(hs == 1, w / wa[li], np.where(hs == -1, -w / wb[li], 0.0)) * f[li]


def _nuisance_basis(nuisance: ArrayLike, n_knots: int = 10, degree: int = 3) -> np.ndarray:
    """Centred cubic B-spline basis (n, p) of one or more nuisance columns."""
    from sklearn.preprocessing import SplineTransformer

    Z = np.asarray(nuisance, float)
    Z = Z.reshape(len(Z), -1)
    B = SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False).fit_transform(Z)
    B = np.asarray(B, float)
    return B - B.mean(0)


def _resid_nuisance(X: np.ndarray, li: np.ndarray, L: int, B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """X - B @ beta_B, from weighted least squares of X on [onehot(level), B] (the level part is kept)."""
    Q = np.zeros((len(li), L))
    Q[np.arange(len(li)), li] = 1.0
    D = np.hstack([Q, B])
    DtW = D.T * w[None, :]
    G = DtW @ D
    G[np.diag_indices_from(G)] += 1e-9 * np.trace(G) / len(G) + 1e-12  # empty levels / rank deficiency
    beta_b = np.linalg.solve(G, DtW @ X)[L:]
    return X - B @ beta_b


def _centroids_and_noise_nuisance(
    X: np.ndarray, design: _Design, w_item: np.ndarray, n_splits: int, rng: np.random.Generator, B: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Centroids and noise stack with the nuisance regressed out on the full data for M and SEPARATELY within each half
    for the noise, so the noise stack carries the error of the estimated nuisance function. (Residualising first and
    analysing the residuals misses that error and reads it as curvature: 42% false positives in the validation.)"""
    w = w_item[design.ii].astype(float)
    on = w > 0
    Xr = np.zeros_like(X)
    Xr[on] = _resid_nuisance(X[on], design.li[on], design.L, B[on], w[on])
    M = _centroid_rows(design, w_item) @ Xr
    E = np.empty((n_splits, design.L, X.shape[1]))
    a = _item_level_counts(design, w_item)
    for s in range(n_splits):
        h = _draw_halves(design, w_item, rng)
        hs = h[design.ii]
        halves = []
        for sign in (1, -1):
            m = on & (hs == sign)
            Xh = np.zeros_like(X)
            Xh[m] = _resid_nuisance(X[m], design.li[m], design.L, B[m], w[m])
            halves.append(_centroid_rows(design, np.where(h == sign, w_item, 0.0)) @ Xh)
        E[s] = (halves[0] - halves[1]) * _half_scale(a, h)[:, None]
    return M, E


def _centroids_and_noise(
    X: np.ndarray,
    design: _Design,
    w_item: np.ndarray,
    n_splits: int,
    rng: np.random.Generator,
    B: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted centroids M (L, d) and split-half noise stack E (n_splits, L, d); B = nuisance spline basis or None."""
    if B is not None:
        return _centroids_and_noise_nuisance(X, design, w_item, n_splits, rng, B)
    coef = [_centroid_coef(design, w_item)]
    coef += [_noise_coef(design, w_item, _draw_halves(design, w_item, rng)) for _ in range(n_splits)]
    Y = _level_sums(design, np.stack(coef), X)
    return Y[0], Y[1:]


def _center(M: np.ndarray) -> np.ndarray:
    """Centre centroids over levels (unweighted mean across levels)."""
    return M - M.mean(axis=-2, keepdims=True)


def level_centroids(acts: ArrayLike, levels: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(levels (L,), centroids (L, d), rows per level (L,)): plain class means."""
    X = np.asarray(acts, float)
    d = _design(levels)
    return d.levels, np.asarray(_centroid_rows(d, np.ones(d.J)) @ X), np.bincount(d.li, minlength=d.L)


# =====================================================================================================================
# 1. Curvature index and tangent profile
# =====================================================================================================================


def curvature_index(M: ArrayLike) -> float:
    """Naive κ = 1 - PC1 share of the centred centroid variance; biased upward by centroid noise (diagnostic only)."""
    s = np.linalg.svd(_center(np.asarray(M, float)), compute_uv=False)
    return float(1 - s[0] ** 2 / max(float((s**2).sum()), _TINY))


def _curv_batch(Mc: np.ndarray, Ec: np.ndarray, En2: np.ndarray) -> dict[str, np.ndarray]:
    """Naive and noise-corrected curvature statistics for a batch of centred centroids Mc (B, L, d).

    Ec (S, L, d) is the centred noise stack and En2 (S,) its squared norms, shared by the batch, or (B, S, L, d) and
    (B, S): one stack per centroid matrix (the line-null's re-estimated noise). The rank-1 fit absorbs the noise along
    the fitted level pattern m and the fitted direction u, so the off-line noise is ||P_m⊥ E P_u⊥||^2 (split average).
    """
    U, s, Vt = np.linalg.svd(Mc, full_matrices=False)
    m, u = U[..., :, 0], Vt[..., 0, :]
    T = (s**2).sum(-1)
    O = T - s[..., 0] ** 2  # noqa: E741
    own = Ec.ndim == 4
    mE = np.einsum("bl,bsld->bsd" if own else "bl,sld->bsd", m, Ec, optimize=True)
    Eu = np.einsum("bsld,bd->bsl" if own else "sld,bd->bsl", Ec, u, optimize=True)
    mEu = np.einsum("bsd,bd->bs", mE, u)
    En2b = En2 if own else En2[None]
    noise_off = (En2b - (mE**2).sum(-1) - (Eu**2).sum(-1) + mEu**2).mean(-1)
    noise_tot = En2b.mean(-1)
    Tc, Oc = T - noise_tot, O - noise_off
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = np.where(Tc > 0, Oc / np.where(Tc > 0, Tc, 1.0), np.nan)
    return {
        "m": m,
        "u": u,
        "sv": s,
        "total": T,
        "offline": O,
        "naive": O / np.maximum(T, _TINY),
        "noise_total": np.broadcast_to(noise_tot, T.shape).astype(float),
        "noise_offline": noise_off,
        "total_corr": Tc,
        "offline_corr": Oc,
        "kappa": kappa,
    }


def _curv_stats(M: np.ndarray, E: np.ndarray) -> dict[str, np.ndarray]:
    """_curv_batch for one centroid matrix (batch of one)."""
    Ec = _center(E)
    return _curv_batch(_center(M)[None], Ec, (Ec**2).sum((1, 2)))


def _tangent_summary(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lag profile and pooled cosine from a tangent Gram matrix (..., T, T).

    Lag k pools the pairs (i, i+k): c_k = sum G_ij / sqrt(sum G_ii * sum G_jj), the cosine between the stacked tangent
    sequences, which stays stable when single steps sit below the noise floor. A lag is nan when a corrected sum of
    squared steps is <= 0. 'pooled' is the pair-count-weighted mean of the defined lags."""
    n_t = G.shape[-1]
    dg = np.diagonal(G, axis1=-2, axis2=-1)
    prof, wts = [], []
    for k in range(1, n_t):
        num = np.diagonal(G, offset=k, axis1=-2, axis2=-1).sum(-1)
        a, b = dg[..., : n_t - k].sum(-1), dg[..., k:].sum(-1)
        ok = (a > 0) & (b > 0)
        prof.append(np.where(ok, num / np.sqrt(np.where(ok, a * b, 1.0)), np.nan))
        wts.append(n_t - k)
    prof = np.stack(prof, -1)
    w = np.broadcast_to(np.asarray(wts, float), prof.shape)
    ok = ~np.isnan(prof)
    wsum = (w * ok).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = np.where(wsum > 0, np.where(ok, prof * w, 0).sum(-1) / np.where(wsum > 0, wsum, 1), np.nan)
    return prof, pooled


def _tangent_noise_gram(E: np.ndarray) -> np.ndarray:
    """Expected noise Gram of adjacent-level steps, averaged over the noise stack."""
    Et = np.diff(E, axis=-2)
    return np.einsum("sid,sjd->ij", Et, Et) / E.shape[0]


def tangent_profile(M: ArrayLike, E: ArrayLike | None = None) -> dict[str, Any]:
    """Descriptive tangent cosines cos(t_i, t_j) by lag |i - j|, t_i = mu(q_{i+1}) - mu(q_i).

    ~1 at every lag for a line (0.95-1 for smooth uneven spacing); curves decay or oscillate. Needs far more signal than
    κ, so it is descriptive only. With E (noise stack) the tangent noise Gram is subtracted ('corrected').
    Returns lags, raw, mean_raw, corrected, mean_corrected."""
    M = np.asarray(M, float)
    Dt = np.diff(M, axis=0)
    raw, mraw = _tangent_summary(Dt @ Dt.T)
    out: dict[str, Any] = {
        "lags": np.arange(1, len(Dt)),
        "raw": raw,
        "mean_raw": float(mraw),
        "corrected": None,
        "mean_corrected": None,
    }
    if E is not None:
        cor, mcor = _tangent_summary(Dt @ Dt.T - _tangent_noise_gram(np.asarray(E, float)))
        out.update(corrected=cor, mean_corrected=float(mcor))
    return out


# =====================================================================================================================
# 2. Linear-score null (non-Gaussian activation clouds, heterogeneous items)
# =====================================================================================================================


def probe_scores(
    acts: ArrayLike,
    levels: ArrayLike,
    clusters: ArrayLike | None = None,
    n_folds: int = 5,
    seed: int = 0,
    *,
    value: bool = False,
) -> tuple[np.ndarray, float]:
    """(out-of-fold ridge-probe scores (n,), out-of-fold R^2) for the level INDEX (value=True: the level value, so
    uneven level spacing counts); folds split by item."""
    from sklearn.linear_model import RidgeCV

    X = np.asarray(acts, float)
    design = _design(levels, clusters)
    y = np.asarray(levels, float) if value else design.li.astype(float)
    folds = np.random.default_rng(seed).permutation(np.arange(design.J) % n_folds)[design.ii]
    s = np.empty(design.N)
    for f in range(n_folds):
        tr, te = folds != f, folds == f
        s[te] = RidgeCV(alphas=_RIDGE_ALPHAS).fit(X[tr], y[tr]).predict(X[te])
    r2 = 1 - ((y - s) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return s, float(r2)


def _rank_discretize(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Labels 0..L-1 assigned by rank of `values`, with the given count per label."""
    lab = np.empty(len(values), dtype=int)
    lab[np.argsort(values, kind="stable")] = np.repeat(np.arange(len(counts)), counts)
    return lab


def _pseudolabels(
    scores: np.ndarray, li: np.ndarray, n_draws: int, rng: np.random.Generator, n_calib: int = 8
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Pseudo-levels rank-discretize(rho' z(score) + sqrt(1 - rho'^2) noise) with the real level counts, rho' tuned by
    bisection (common random numbers) so corr(pseudo-level, score) matches corr(level, score)."""
    counts = np.bincount(li)
    z = (scores - scores.mean()) / max(float(scores.std()), _TINY)
    target = float(np.corrcoef(li, z)[0, 1]) if z.std() > 0 else 0.0
    zc_all = rng.standard_normal((n_calib, len(z)))

    def mean_corr(rp: float) -> float:
        return float(
            np.mean([np.corrcoef(_rank_discretize(rp * z + np.sqrt(1 - rp**2) * zc, counts), z)[0, 1] for zc in zc_all])
        )

    rp = 0.0
    if target > 0:
        lo, hi = 0.0, 0.999999
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mean_corr(mid) < target else (lo, mid)
        rp = 0.5 * (lo + hi)
    draws = [
        _rank_discretize(rp * z + np.sqrt(1 - rp**2) * rng.standard_normal(len(z)), counts) for _ in range(n_draws)
    ]
    return draws, {"target_corr": target, "rho_prime": rp}


def _kappa_for_labels(
    X: np.ndarray, design: _Design, li_new: np.ndarray, n_splits: int, rng: np.random.Generator, B: np.ndarray | None
) -> float:
    """Corrected κ of X re-binned by new level labels (same items)."""
    d2 = replace(design, li=np.asarray(li_new))
    M, E = _centroids_and_noise(X, d2, np.ones(design.J), n_splits, rng, B)
    return float(_curv_stats(M, E)["kappa"][0])


def linear_score_null(
    acts: ArrayLike,
    levels: ArrayLike,
    clusters: ArrayLike | None = None,
    *,
    n_null: int = 100,
    n_splits: int = 8,
    n_folds: int = 5,
    seed: int = 0,
    kappa_obs: float | None = None,
    nuisance_basis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Null of κ when the rows are re-binned by a noisy copy of a cross-fitted linear probe score.

    If q is encoded only linearly, (pseudo-level, x) has about the joint law of (q, x), so non-Gaussian clouds or mixed
    items bend the pseudo-centroids just as much. No power as probe R^2 -> 1 (pseudo-levels -> real levels).
    Returns kappa_null, probe_r2, target_corr, rho_prime and p (when kappa_obs is given)."""
    X = np.asarray(acts, float)
    design = _design(levels, clusters)
    rng = np.random.default_rng(seed)
    scores, r2 = probe_scores(X, levels, clusters, n_folds=n_folds, seed=seed)
    draws, info = _pseudolabels(scores, design.li, n_null, rng)
    kap = np.array([_kappa_for_labels(X, design, lab, n_splits, rng, nuisance_basis) for lab in draws])
    out: dict[str, Any] = {"kappa_null": kap, "probe_r2": r2, **info}
    if kappa_obs is not None:  # conservative with nan: an undefined observed κ gives p = 1, an undefined draw counts
        k = np.where(np.isnan(kap), np.inf, kap)  # as >= the observed one
        out["p"] = 1.0 if math.isnan(kappa_obs) else float((1 + np.sum(k >= kappa_obs)) / (1 + len(k)))
    return out


# =====================================================================================================================
# 3. Whitening of spiked noise directions (estimated on separate reference activations only)
# =====================================================================================================================


@dataclass(frozen=True)
class Whitener:
    """x -> x + ((x V^T) * (f - 1)) V: shrinks the k spiked noise directions V (k, d) by factors f (k,)."""

    V: np.ndarray
    f: np.ndarray


def spike_whitener(reference: ArrayLike, levels: ArrayLike | None = None, max_k: int = 50, seed: int = 0) -> Whitener:
    """Whitener that rescales every residual eigenvalue above the Marchenko-Pastur bulk edge to the bulk level.

    Estimate it on REFERENCE activations that are not analysed (other prompts or positions, same layer): estimated on
    the analysed data the line-null became anti-conservative (FPR 0.10-0.14). levels=None means plain mean-centring.
    An invertible linear map keeps lines lines, so the line-vs-curve tests stay valid in the whitened space."""
    from sklearn.utils.extmath import randomized_svd

    X = np.asarray(reference, float)
    if levels is None:
        R, nu = X - X.mean(0), max(len(X) - 1, 1)
    else:
        design = _design(levels)
        R = X - (_centroid_rows(design, np.ones(design.J)) @ X)[design.li]
        nu = max(design.N - design.L, 1)
    d = X.shape[1]
    k = int(min(max_k, min(R.shape) - 1))
    _, s, Vt = randomized_svd(R, k, random_state=seed)
    lam = s**2 / nu
    tr = (R**2).sum() / nu
    edge = (1 + np.sqrt(d / nu)) ** 2
    spikes = np.zeros(k, bool)
    bulk = tr / d
    for _ in range(10):  # bulk level excluding the current spikes
        bulk = (tr - lam[spikes].sum()) / max(d - int(spikes.sum()), 1)
        new = lam > bulk * edge
        if np.array_equal(new, spikes):
            break
        spikes = new
    return Whitener(V=Vt[spikes], f=np.sqrt(bulk / lam[spikes]))


def apply_whitener(acts: ArrayLike, whitener: Whitener) -> np.ndarray:
    """x -> x + ((x V^T) * (f - 1)) V (see spike_whitener)."""
    X = np.asarray(acts, float)
    if len(whitener.f) == 0:
        return X
    return X + ((X @ whitener.V.T) * (whitener.f - 1)) @ whitener.V


# =====================================================================================================================
# 4. The curvature test: κ with its CI, structure test, line-null, linear-score null, weak-signal guard
# =====================================================================================================================


@dataclass
class Curvature:
    """Everything curvature_test computes; null and bootstrap draws are kept for plots."""

    levels: np.ndarray
    counts: np.ndarray  # rows per level
    centroids: np.ndarray  # (L, d), nuisance removed when given
    naive: float  # naive κ (noise-biased)
    kappa: float  # noise-corrected κ (Euclidean metric)
    kappa_ci: tuple[float, float]  # percentile bootstrap CI over items
    total: float  # between-level centroid variance
    offline: float  # its off-line part
    noise_total: float  # expected noise part of `total`
    noise_offline: float  # expected noise part of `offline`
    tangent: dict[str, Any]  # tangent_profile (descriptive)
    p_structure: float  # any between-level structure? (label permutation, or item sign flips of the residuals)
    p_line: float  # leading direction above pure-noise PC1? (weak-signal guard)
    p_curve: float  # corrected off-line variance vs the line-null
    p_tangent: float  # pooled tangent cosine vs the line-null (descriptive)
    p_linear: float = math.nan  # κ vs the linear-score null
    probe_r2: float = math.nan
    kappa_whitened: float = math.nan  # κ in the test (whitened) metric
    n_whitened: int = 0  # spiked noise directions shrunk
    null_line_kappa: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    null_linear_kappa: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    null_perm_total: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    boot_kappa: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    alpha: float = 0.05

    @property
    def verdict(self) -> str:
        """'no structure' | 'unresolved' (structure, but the line is not above noise) | 'line' | 'curved' (beats the
        line-null and, when run, the linear-score null)."""
        if self.p_structure > self.alpha:
            return "no structure"
        if self.p_line > self.alpha:
            return "unresolved"
        curved = self.p_curve < self.alpha
        if not math.isnan(self.p_linear):
            curved = curved and self.p_linear < self.alpha
        return "curved" if curved else "line"

    @property
    def signal_share(self) -> float:
        """Noise-corrected share of the between-level variance that is signal (weak-signal diagnostic)."""
        return 1 - self.noise_total / max(self.total, _TINY)


def _permute_labels(design: _Design, rng: np.random.Generator, scheme: str) -> np.ndarray:
    """Shuffled level labels: across all rows ('global'), across items with each item's rows kept together ('items',
    for items nested in levels) or among each item's own rows ('within_item')."""
    if scheme == "global":
        return rng.permutation(design.li)
    if scheme == "items":
        item_level = np.empty(design.J, dtype=int)
        item_level[design.ii] = design.li
        return rng.permutation(item_level)[design.ii]
    order = np.lexsort((rng.random(design.N), design.ii))
    by_item = np.argsort(design.ii, kind="stable")
    li = np.empty_like(design.li)
    li[by_item] = design.li[order]
    return li


def _bootstrap_weights(design: _Design, rng: np.random.Generator, max_tries: int = 100) -> np.ndarray:
    """Item multiplicities of one bootstrap draw (stratified by level for items nested in levels), >= 2 items per
    level."""
    item_level = np.empty(design.J, dtype=int)
    item_level[design.ii] = design.li
    by_level = [np.flatnonzero(item_level == lvl) for lvl in range(design.L)] if design.nested else []
    for _ in range(max_tries):
        if design.nested:  # keep the number of items per level fixed
            w = np.zeros(design.J)
            for its in by_level:
                np.add.at(w, rng.choice(its, len(its)), 1)
        else:
            w = np.bincount(rng.integers(0, design.J, design.J), minlength=design.J).astype(float)
        if np.all((_item_level_counts(design, w) > 0).sum(0) >= 2):
            return w
    raise ValueError("bootstrap failed to keep >= 2 items per level")


def _residual_cells(
    Xt: np.ndarray, design: _Design, Mt: np.ndarray, w0: np.ndarray, B: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The level-centred residuals summed per (item, level) cell: (S (P, d) leverage-corrected cell sums, cell item
    (P,), cell level (P,), one row of each cell (P,)). Residuals are about the item-weighted centroids (with B, of the
    joint level + nuisance fit). A cell's residual sum is scaled by 1/sqrt(1 - c), c its share of its level's weight,
    so sign-flipped residuals have the centroid noise's variance (c = 1/n for n equal items)."""
    w = w0[design.ii].astype(float)
    X = Xt
    if B is not None:
        on = w > 0
        X = np.zeros_like(Xt)
        X[on] = _resid_nuisance(Xt[on], design.li[on], design.L, B[on], w[on])
    R = np.where((w > 0)[:, None], X - Mt[design.li], 0.0)
    cells, rep, cell_of = np.unique(design.ii * design.L + design.li, return_index=True, return_inverse=True)
    item_c, level_c = cells // design.L, cells % design.L
    S = sp.csr_matrix((np.ones(design.N), (cell_of.ravel(), np.arange(design.N))), shape=(len(cells), design.N)) @ R
    a = _item_level_counts(design, w0)
    c = a[item_c, level_c] / a.sum(0)[level_c]
    return S / np.sqrt(np.clip(1 - c, _TINY, None))[:, None], item_c, level_c, rep


def _line_null(
    Xt: np.ndarray,
    design: _Design,
    Mt: np.ndarray,
    E: np.ndarray,
    st: dict[str, np.ndarray],
    n_null: int,
    rng: np.random.Generator,
    B: np.ndarray | None,
    w0: np.ndarray | None = None,
    null_splits: int = 8,
) -> dict[str, Any]:
    """Line-null: the rank-1 fit (fitted direction u, empirical possibly uneven spacing m) plus noise, with the noise
    correction RE-ESTIMATED in every replicate (review 5: reusing the observed correction left out its variance, and
    the null was anti-conservative with few items or clusters: 'curved' on 13% of planted lines at 3 items/level).

    Replicate b is the data the line would give: centroids line + N_b and a noise stack from null_splits fresh split
    halves, both from the level-centred residuals with each item's sign flipped at random (a wild cluster bootstrap:
    items, the resampling unit, keep their rows' correlation across levels; _residual_cells), then the same corrected
    statistics as the observed data. Vectorised over the (item, level) cells, in the span of the cell residuals and u.
    With a nuisance, the residuals are those of the joint fit and the null does not refit the nuisance per half.
    The line variance is calibrated so null replicates' refitted PC1 variance matches the observed one (at low SNR
    PC1 also absorbs the largest noise direction). Also gives the sign-flip structure test and the weak-signal guard
    p_line (observed PC1 variance vs pure-noise PC1). Statistic for p_curve: corrected off-line variance (the ratio is
    unstable when the signal variance is small)."""
    w0 = np.ones(design.J) if w0 is None else w0
    s1_obs = float(st["sv"][0, 0] ** 2)
    line_var = max(s1_obs - float(st["noise_total"][0] - st["noise_offline"][0]), 0.0)
    S, item_c, level_c, rep = _residual_cells(Xt, design, Mt, w0, B)
    m, u = st["m"][0], st["u"][0]
    if S.shape[1] > len(S) + 1:  # coordinates of the cell residuals and u with the same inner products (every
        Z = np.vstack([S, u[None]])  # replicate lives in their span): rows of U sqrt(lam), Z Z^T = U lam U^T
        lam, U = np.linalg.eigh(Z @ Z.T)
        keep = lam > lam[-1] * 1e-12
        Y = U[:, keep] * np.sqrt(lam[keep])
        S, u = Y[:-1], Y[-1]
    cd = replace(design, li=level_c)  # cells as rows, for _level_sums
    c0 = _centroid_coef(design, w0)[rep]
    signs = rng.choice([-1.0, 1.0], size=(n_null, design.J))[:, item_c]  # (n_null, P)
    halves = _draw_halves_many(design, w0, rng, n_null * null_splits)
    ncoef = _noise_coef_cells(design, w0, halves, item_c, level_c).reshape(n_null, null_splits, -1)
    noise = _center(_level_sums(cd, signs * c0, S))  # (n_null, L, k): centroid noise of every replicate
    G0, z = noise @ noise.swapaxes(-1, -2), noise @ u
    mm, mz = np.outer(m, m), m[None, :, None] * z[:, None, :]

    def s1_line(var: float) -> np.ndarray:  # PC1 variance of sqrt(var) m u^T + noise, from the L x L Gram
        a = math.sqrt(var)
        return np.linalg.eigvalsh(var * mm + a * (mz + mz.swapaxes(-1, -2)) + G0)[:, -1]

    for _ in range(4):
        line_var = max(line_var + s1_obs - float(s1_line(line_var).mean()), 0.0)
    unit = math.sqrt(line_var) * np.outer(m, u)
    P, k = S.shape
    step = max(1, min(_CHUNK, int(1e7 // ((1 + null_splits) * design.L * k))))
    off, kap, tan = [], [], []
    for i in range(0, n_null, step):
        sg = signs[i : i + step]
        coef = np.concatenate([np.broadcast_to(c0, (len(sg), 1, P)), ncoef[i : i + step]], 1) * sg[:, None, :]
        Y = _level_sums(cd, coef.reshape(-1, P), S).reshape(len(sg), 1 + null_splits, design.L, k)
        m_star = unit + _center(Y[:, 0])
        Ec = _center(Y[:, 1:])
        nl = _curv_batch(m_star, Ec, (Ec**2).sum((-2, -1)))
        off.append(nl["offline_corr"])
        kap.append(nl["kappa"])
        dt, et = np.diff(m_star, axis=-2), np.diff(Ec, axis=-2)
        gn = np.einsum("bsid,bsjd->bij", et, et) / null_splits
        tan.append(_tangent_summary(dt @ dt.swapaxes(-1, -2) - gn)[1])
    off_null, tan_null = np.concatenate(off), np.concatenate(tan)
    tan_obs = tangent_profile(Mt, E)["mean_corrected"]
    tan_null = np.where(np.isnan(tan_null), np.inf, tan_null)
    t_obs = float(st["total"][0])
    return {
        "p_curve": float((1 + np.sum(off_null >= st["offline_corr"][0])) / (1 + n_null)),
        "p_tangent": float((1 + np.sum(tan_null <= tan_obs)) / (1 + n_null)) if np.isfinite(tan_obs) else math.nan,
        "p_signflip": float((1 + np.sum(np.trace(G0, axis1=1, axis2=2) >= t_obs)) / (1 + n_null)),
        "p_line": float((1 + np.sum(np.linalg.eigvalsh(G0)[:, -1] >= s1_obs)) / (1 + n_null)),
        "kappa_null": np.concatenate(kap),
    }


def _permutation_null(
    Xt: np.ndarray,
    design: _Design,
    t_obs: float,
    n_perm: int,
    scheme: str,
    rng: np.random.Generator,
    B: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """(p, null totals): between-level variance vs shuffled labels (nuisance refitted for each shuffle)."""
    if scheme == "auto":  # items nested in levels: shuffle whole items (a within-item shuffle would change nothing)
        multi = np.bincount(design.ii).min() >= 2
        scheme = "global" if design.singleton else "items" if design.nested else "within_item" if multi else "global"
    ones = np.ones(design.J)
    totals = np.empty(n_perm)
    for p in range(n_perm):
        dp = replace(design, li=_permute_labels(design, rng, scheme))
        Xp = Xt if B is None else _resid_nuisance(Xt, dp.li, dp.L, B, np.ones(dp.N))
        totals[p] = (np.linalg.svd(_center(_centroid_rows(dp, ones) @ Xp), compute_uv=False) ** 2).sum()
    return float((1 + np.sum(totals >= t_obs)) / (1 + n_perm)), totals


def _bootstrap_kappa(
    X: np.ndarray,
    design: _Design,
    n_boot: int,
    n_splits: int,
    rng: np.random.Generator,
    B: np.ndarray | None,
    w0: np.ndarray | None = None,
) -> np.ndarray:
    """κ over item bootstraps (multiplicities times the item weights w0); each draw re-estimates the noise with
    duplicated items kept in the same half."""
    out = np.empty(n_boot)
    for b in range(n_boot):
        w = _bootstrap_weights(design, rng) * (1.0 if w0 is None else w0)
        out[b] = _curv_stats(*_centroids_and_noise(X, design, w, n_splits, rng, B))["kappa"][0]
    return out


def curvature_test(
    acts: ArrayLike,
    levels: ArrayLike,
    clusters: ArrayLike | None = None,
    *,
    nuisance: ArrayLike | None = None,
    whitener: Whitener | None = None,
    n_splits: int = 32,
    n_line_null: int = 200,
    n_perm: int = 200,
    n_boot: int = 200,
    n_linear_null: int = 100,
    boot_splits: int = 8,
    linear_null_splits: int = 8,
    perm_scheme: str = "auto",
    nuisance_knots: int = 10,
    alpha: float = 0.05,
    seed: int = 0,
    weights: ArrayLike | None = None,
) -> Curvature:
    """Line-vs-curve analysis of the level centroids (one-sided tests, p = (1 + #null >= obs) / (1 + #null)).

    p_structure: between-level variance vs shuffled labels (n_perm > 0; within-item shuffles when every item has >= 2
    rows) or else vs item sign flips of the residuals. p_line: weak-signal guard ('unresolved' when the leading
    direction is not above pure-noise PC1). p_curve / p_tangent: vs the line-null (its replicates re-estimate the
    noise correction). p_linear: vs the linear-score null (n_linear_null > 0).
    nuisance (n,) or (n, p): a cubic-spline function of it is regressed out jointly with one-hot(level) INSIDE the
    analysis and refitted within every split half. whitener: from spike_whitener(reference); the tests run in the
    whitened space, κ, its CI and the tangent profile stay Euclidean. n_perm = n_boot = n_linear_null = 0 is fast.
    weights (n,): per-row weights (an item gets its rows' mean), e.g. stratum_weights, so every level's centroid has the
    same stratum mix; they enter the centroids, the noise, the line-null and the bootstrap. The linear-score null is
    not defined for weighted centroids and is skipped (p_linear nan: the verdict rests on the line-null)."""
    X = np.asarray(acts, float)
    design = _design(levels, clusters)
    if design.L < 3:
        raise ValueError(f"need at least 3 levels, got {design.L}")
    B = None if nuisance is None else _nuisance_basis(nuisance, nuisance_knots)
    Xt = X if whitener is None else apply_whitener(X, whitener)
    n_spikes = 0 if whitener is None else len(whitener.f)
    rng = np.random.default_rng(seed)
    ones = np.ones(design.J)
    if weights is not None:
        wr = np.asarray(weights, float)
        ones = np.bincount(design.ii, weights=wr, minlength=design.J) / np.bincount(design.ii, minlength=design.J)
        n_linear_null = 0

    M, E = _centroids_and_noise(X, design, ones, n_splits, rng, B)  # point estimates, Euclidean metric
    st0 = _curv_stats(M, E)
    Mt, Et = _centroids_and_noise(Xt, design, ones, n_splits, rng, B) if n_spikes else (M, E)  # test space
    st = _curv_stats(Mt, Et) if n_spikes else st0
    line = _line_null(Xt, design, Mt, Et, st, n_line_null, rng, B, ones)
    p_structure, perm_total = line["p_signflip"], np.empty(0)
    if n_perm > 0:
        p_structure, perm_total = _permutation_null(Xt, design, float(st["total"][0]), n_perm, perm_scheme, rng, B)
    boot = _bootstrap_kappa(X, design, n_boot, boot_splits, rng, B, ones) if n_boot > 0 else np.empty(0)
    ci = (math.nan, math.nan)
    if np.any(np.isfinite(boot)):
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        ci = (float(lo), float(hi))
    p_lin, r2, lin_null = math.nan, math.nan, np.empty(0)
    if n_linear_null > 0:
        ln = linear_score_null(
            Xt,
            levels,
            clusters,
            n_null=n_linear_null,
            n_splits=linear_null_splits,
            seed=seed + 1,
            kappa_obs=float(st["kappa"][0]),
            nuisance_basis=B,
        )
        p_lin, r2, lin_null = ln["p"], ln["probe_r2"], ln["kappa_null"]
    return Curvature(
        levels=design.levels,
        counts=np.bincount(design.li, minlength=design.L),
        centroids=M,
        naive=float(st0["naive"][0]),
        kappa=float(st0["kappa"][0]),
        kappa_ci=ci,
        total=float(st0["total"][0]),
        offline=float(st0["offline"][0]),
        noise_total=float(st0["noise_total"][0]),
        noise_offline=float(st0["noise_offline"][0]),
        tangent=tangent_profile(M, E),
        p_structure=p_structure,
        p_line=line["p_line"],
        p_curve=line["p_curve"],
        p_tangent=line["p_tangent"],
        p_linear=p_lin,
        probe_r2=r2,
        kappa_whitened=float(st["kappa"][0]),
        n_whitened=n_spikes,
        null_line_kappa=line["kappa_null"],
        null_linear_kappa=lin_null,
        null_perm_total=perm_total,
        boot_kappa=boot,
        alpha=alpha,
    )


def drop_end_levels(levels: ArrayLike, *, n_low: int = 1, n_high: int = 0) -> np.ndarray:
    """Boolean keep-mask without the n_low lowest and n_high highest levels (the line+hinge rival).

    Dropping a level is the same as giving it a free centroid, so 'line without the end level' is the line+hinge model:
    a line plus an end detector has large κ with all levels and ~0 without the end; a real curve stays curved."""
    q = np.asarray(levels)
    lv = np.unique(q)
    drop = np.concatenate([lv[:n_low], lv[len(lv) - n_high :] if n_high else lv[:0]])
    return ~np.isin(q, drop)


# =====================================================================================================================
# 5. Organisation: which coordinate is encoded (elapsed e, remaining r = K - e, total K)?
# =====================================================================================================================


def _cells(*coords: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Unique coordinate tuples (C, k) and the cell index of each row."""
    stacked = np.stack([np.asarray(c) for c in coords], 1)
    cells, idx = np.unique(stacked, axis=0, return_inverse=True)
    return cells, idx.ravel()


def _onehot(v: np.ndarray) -> np.ndarray:
    """One-hot design of the unique values of v."""
    _, inv = np.unique(v, return_inverse=True)
    return np.eye(int(inv.max()) + 1)[inv.ravel()]


def _loo_onehot(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-cell-out smoother: a cell is predicted by the mean of the OTHER cells sharing v."""
    same = (v[:, None] == v[None, :]).astype(float)
    np.fill_diagonal(same, 0)
    m = same.sum(1)
    return same / np.maximum(m, 1)[:, None], m > 0


def _loo_ridge(D: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact leave-one-cell-out smoother of ridge regression on design D."""
    H = D @ np.linalg.solve(D.T @ D + lam * np.eye(D.shape[1]), D.T)
    h = np.diag(H).copy()
    W = H / (1 - np.minimum(h, 1 - 1e-9))[:, None]
    np.fill_diagonal(W, 0)
    return W, np.ones(len(D), bool)


def _spline_basis(v: np.ndarray, n_knots: int) -> np.ndarray:
    """Cubic B-spline basis of one coordinate."""
    from sklearn.preprocessing import SplineTransformer

    nk = int(min(n_knots, max(2, len(np.unique(v)))))
    return np.asarray(SplineTransformer(n_knots=nk, degree=3).fit_transform(np.asarray(v, float)[:, None]), float)


def _cv_r2(M: np.ndarray, E: np.ndarray, W: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Raw and noise-corrected leave-one-cell-out R^2 of smoother W (noise terms averaged over the stack E)."""
    R = (M - W @ M)[valid]
    Mv = M[valid] - M[valid].mean(0)
    sse, sst = float((R**2).sum()), float((Mv**2).sum())
    RE = (E - np.matmul(W, E))[:, valid]
    Ev = E[:, valid] - E[:, valid].mean(1, keepdims=True)
    nsse, nsst = float((RE**2).sum((1, 2)).mean()), float((Ev**2).sum((1, 2)).mean())
    return {
        "r2": 1 - sse / sst,
        "r2_corr": 1 - (sse - nsse) / max(sst - nsst, _TINY),
        "sse": sse,
        "sst": sst,
        "noise_sse": nsse,
        "noise_sst": nsst,
        "n_cells": int(valid.sum()),
    }


def coordinate_r2(
    acts: ArrayLike,
    e: ArrayLike,
    K: ArrayLike,
    clusters: ArrayLike | None = None,
    *,
    model: str = "onehot",
    n_splits: int = 32,
    spline_knots: int = 6,
    ridge: float = 1e-3,
    seed: int = 0,
) -> dict[str, Any]:
    """Coordinate-vs-remaining R^2: how well is each (e, K) cell centroid predicted from the OTHER cells by a function
    of e alone, r = K - e alone, or K alone? model 'onehot' (mean of cells sharing the value) or 'spline' (ridge on a
    cubic B-spline basis). R^2 on the cells all three can predict; 'r2_corr' subtracts the expected noise.
    Returns {'e': {...}, 'r': {...}, 'K': {...}, 'n_cells': C}."""
    X = np.asarray(acts, float)
    ev, Kv = np.asarray(e), np.asarray(K)
    cells, cidx = _cells(ev, Kv)
    design = _design(cidx, clusters)
    M, E = _centroids_and_noise(X, design, np.ones(design.J), n_splits, np.random.default_rng(seed))
    ce, cK = cells[:, 0], cells[:, 1]
    smoothers = {}
    for name, v in {"e": ce, "r": cK - ce, "K": cK}.items():
        if model == "onehot":
            smoothers[name] = _loo_onehot(v)
        elif model == "spline":
            smoothers[name] = _loo_ridge(_spline_basis(v, spline_knots), ridge * len(v))
        else:
            raise ValueError(f"model must be 'onehot' or 'spline', got {model!r}")
    valid = np.logical_and.reduce([ok for _, ok in smoothers.values()])
    out: dict[str, Any] = {name: _cv_r2(M, E, W, valid) for name, (W, _) in smoothers.items()}
    out["n_cells"] = len(cells)
    return out


def additive_vs_remaining(
    acts: ArrayLike,
    N: ArrayLike,
    k: ArrayLike,
    clusters: ArrayLike | None = None,
    *,
    n_splits: int = 32,
    n_null: int = 100,
    ridge: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Cross-validated test: do the (N, k) cell centroids need a one-hot(r = N - k) term beyond f(N) + g(k)?

    Statistic: noise-corrected leave-one-cell-out SSE reduction from adding one-hot(r); null: the in-sample additive fit
    plus fresh split-half noise. A code LINEAR in r is exactly additive (bN - bk), so only nonlinear r-dependence (end
    detectors, log spacing, place cells in r) is detected; coordinate_r2 identifies the linear case."""
    X = np.asarray(acts, float)
    Nv, kv = np.asarray(N), np.asarray(k)
    cells, cidx = _cells(Nv, kv)
    design = _design(cidx, clusters)
    rng = np.random.default_rng(seed)
    M, E = _centroids_and_noise(X, design, np.ones(design.J), n_splits, rng)
    cN, ck = cells[:, 0], cells[:, 1]
    Da = np.hstack([_onehot(cN), _onehot(ck)])
    Df = np.hstack([Da, _onehot(cN - ck)])
    lam = ridge * len(cells)
    Wa, Wf = _loo_ridge(Da, lam)[0], _loo_ridge(Df, lam)[0]
    valid = np.ones(len(cells), bool)
    ra, rf = _cv_r2(M, E, Wa, valid), _cv_r2(M, E, Wf, valid)
    gain = (ra["sse"] - ra["noise_sse"]) - (rf["sse"] - rf["noise_sse"])
    Ha = Da @ np.linalg.solve(Da.T @ Da + lam * np.eye(Da.shape[1]), Da.T)
    IWa, IWf = np.eye(len(cells)) - Wa, np.eye(len(cells)) - Wf
    null = []
    for start in range(0, n_null, 25):  # chunks keep memory bounded
        En = _centroids_and_noise(X, design, np.ones(design.J), min(25, n_null - start), rng)[1]
        Mn = (Ha @ M)[None] + En
        sse_a = (np.matmul(IWa, Mn) ** 2).sum((1, 2)) - ra["noise_sse"]
        sse_f = (np.matmul(IWf, Mn) ** 2).sum((1, 2)) - rf["noise_sse"]
        null.append(sse_a - sse_f)
    null_gain = np.concatenate(null)
    return {
        "r2_additive": ra["r2_corr"],
        "r2_full": rf["r2_corr"],
        "delta_r2": rf["r2_corr"] - ra["r2_corr"],
        "p": float((1 + np.sum(null_gain >= gain)) / (1 + n_null)),
        "sse_gain": gain,
        "r2_additive_raw": ra["r2"],
        "r2_full_raw": rf["r2"],
        "n_cells": len(cells),
        "null_gain": null_gain,
    }


# =====================================================================================================================
# 6. Nuisance-cleaned activations (for plots only; tests take nuisance= instead)
# =====================================================================================================================


def residualise_nuisance(acts: ArrayLike, levels: ArrayLike, nuisance: ArrayLike, n_knots: int = 10) -> np.ndarray:
    """X minus a cubic-spline function of the nuisance, fitted jointly with one-hot(level) (Frisch-Waugh).

    For plots only. NEVER analyse its output: the estimated nuisance function bends the centroids in a way split halves
    of cleaned data cannot see (42% false positives in the validation); pass nuisance= to curvature_test instead."""
    X = np.asarray(acts, float)
    B = _nuisance_basis(np.asarray(nuisance, float).reshape(len(X), -1), n_knots)
    Q = _onehot(np.asarray(levels))
    beta = np.linalg.lstsq(np.hstack([Q, B]), X, rcond=None)[0]
    return X - B @ beta[Q.shape[1] :]


# =====================================================================================================================
# 7. Power
# =====================================================================================================================


def noise_moments(acts: ArrayLike, levels: ArrayLike) -> dict[str, float]:
    """Pooled within-level noise: tr(Σ), an unbiased tr(Σ^2) and d_eff = tr(Σ)^2 / tr(Σ^2) (participation ratio)."""
    X = np.asarray(acts, float)
    design = _design(levels)
    R = X - (_centroid_rows(design, np.ones(design.J)) @ X)[design.li]
    nu = design.N - design.L
    C = R @ R.T if R.shape[0] < R.shape[1] else R.T @ R
    tr_s2 = float((C**2).sum()) / nu**2
    tr_s = float((R**2).sum()) / nu
    tr_s2_u = nu**2 / ((nu - 1) * (nu + 2)) * (tr_s2 - tr_s**2 / nu)  # Bai-Saranadasa-style correction
    return {"tr_sigma": tr_s, "tr_sigma_sq": tr_s2_u, "d_eff": tr_s**2 / tr_s2_u}


def predict_items_per_level(
    offline_signal_var: float,
    tr_sigma_sq: float,
    n_levels: int,
    alpha: float = 0.05,
    power: float = 0.8,
    sigma2_signal: float = 0.0,
    n_splits: int = 32,
) -> float:
    """Items per level to call 'curved' with the given power (Gaussian approximation; within ~25% of simulation).

    offline_signal_var = κ x corrected between-level variance (pilot or hypothesis); tr_sigma_sq from noise_moments;
    sigma2_signal = noise variance along the off-line directions (~tr(Σ)/d). Solves O = z_a sd0(n) + z_b sd1(n) with
    sd0 = sqrt(2 (L-2) tr(Σ^2) (1 + 1/S)) / n and sd1^2 = sd0^2 + 4 O sigma2_signal / n."""
    from scipy.optimize import root_scalar
    from scipy.stats import norm

    if offline_signal_var <= 0:
        return math.inf
    za, zb = float(norm.ppf(1 - alpha)), float(norm.ppf(power))
    c0 = 2 * (n_levels - 2) * tr_sigma_sq * (1 + 1 / n_splits)

    def gap(n: float) -> float:
        sd1 = math.sqrt(c0 / n**2 + 4 * offline_signal_var * sigma2_signal / n)
        return offline_signal_var - za * math.sqrt(c0) / n - zb * sd1

    return float(root_scalar(gap, bracket=(1e-3, 1e9), method="brentq").root)


# =====================================================================================================================
# 8. One call for the gate note and the explorer
# =====================================================================================================================


def _jsonable(x: Any) -> Any:
    """Plain JSON values: numpy -> Python, nan/inf -> None (the explorer parses strict JSON)."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, bool | np.bool_):
        return bool(x)
    if isinstance(x, int | np.integer):
        return int(x)
    if isinstance(x, float | np.floating):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.str_):
        return str(x)
    return x


def _summary(r: Curvature) -> dict[str, Any]:
    """The short form of a Curvature (used for the end-dropped rival)."""
    return {"kappa": r.kappa, "verdict": r.verdict, "p_curve": r.p_curve, "p_line": r.p_line, "levels": r.levels}


def analyse(
    acts: ArrayLike,
    levels: ArrayLike,
    clusters: ArrayLike,
    *,
    nuisance: ArrayLike | None = None,
    reference: ArrayLike | None = None,
    seed: int = 0,
    n_null: int = 1000,
    n_boot: int = 1000,
    alpha: float = 0.05,
    power_kappas: Sequence[float] = (0.1, 0.2, 0.3),
    weights: ArrayLike | None = None,
) -> dict[str, Any]:
    """Everything the gate note and explorer need for one layer, as plain JSON-able values.

    clusters = the resampling unit (item / prompt id; pass template ids to move whole templates). nuisance is handled
    inside the analysis; reference = separate activations for the spike whitener (never the analysed rows). n_null draws
    each for the line-null, label permutations and the linear-score null (report: >= 1000). The end-dropped analyses
    (line+hinge rival) use the line-null only. Returns verdict, κ with CI, p-values, nulls, tangent profile (descriptive),
    κ without each end level, line_plus_hinge, n per level, noise moments and items/level for 80% power at
    power_kappas, plus the centroids on their top 3 PCs. weights (n,): per-row weights for the centroids (e.g.
    stratum_weights; see curvature_test)."""
    X = np.asarray(acts, float)
    lv, cl = np.asarray(levels), np.asarray(clusters)
    wr = None if weights is None else np.asarray(weights, float)
    nz = None if nuisance is None else np.asarray(nuisance, float)
    whitener = None if reference is None else spike_whitener(reference, seed=seed)
    res = curvature_test(
        X,
        lv,
        cl,
        nuisance=nz,
        whitener=whitener,
        n_line_null=n_null,
        n_perm=n_null,
        n_boot=n_boot,
        n_linear_null=n_null,
        alpha=alpha,
        seed=seed,
        weights=wr,
    )
    ends: dict[str, Any] = {}
    for name, (lo, hi) in {"low": (1, 0), "high": (0, 1)}.items():
        keep = drop_end_levels(lv, n_low=lo, n_high=hi)
        if len(np.unique(lv[keep])) < 3:
            continue
        r = curvature_test(
            X[keep],
            lv[keep],
            cl[keep],
            nuisance=None if nz is None else nz[keep],
            whitener=whitener,
            n_line_null=n_null,
            n_perm=0,
            n_boot=0,
            n_linear_null=0,
            alpha=alpha,
            seed=seed,
            weights=None if wr is None else wr[keep],
        )
        ends[name] = _summary(r)
    design = _design(lv, cl)
    nm = noise_moments(X, lv)
    signal = max(res.total - res.noise_total, 0.0)
    power = {
        str(k): predict_items_per_level(
            k * signal, nm["tr_sigma_sq"], design.L, sigma2_signal=nm["tr_sigma"] / X.shape[1]
        )
        for k in power_kappas
    }
    Mc = _center(res.centroids)
    _, s, Vt = np.linalg.svd(Mc, full_matrices=False)
    n_pc = min(3, len(s))
    out = {
        "verdict": res.verdict,
        "kappa": res.kappa,
        "kappa_ci": list(res.kappa_ci),
        "kappa_naive": res.naive,
        "kappa_whitened": res.kappa_whitened,
        "n_whitened": res.n_whitened,
        "signal_share": res.signal_share,
        "p": {
            "structure": res.p_structure,
            "line": res.p_line,
            "curve": res.p_curve,
            "linear": res.p_linear,
            "tangent": res.p_tangent,
        },
        "probe_r2": res.probe_r2,
        "null": {
            "line_kappa": res.null_line_kappa,
            "linear_kappa": res.null_linear_kappa,
            "boot_kappa": res.boot_kappa,
        },
        "tangent": res.tangent,
        "without_end": ends,
        "line_plus_hinge": res.verdict == "curved" and any(e["verdict"] == "line" for e in ends.values()),
        "levels": res.levels,
        "n_per_level": res.counts,
        "items_per_level": (_item_level_counts(design, np.ones(design.J)) > 0).sum(0),
        "n_rows": design.N,
        "n_items": design.J,
        "noise": nm,
        "items_per_level_for_80pct_power": power,
        "centroids_pc": Mc @ Vt[:n_pc].T,
        "pc_share": (s[:n_pc] ** 2) / max(float((s**2).sum()), _TINY),
        "settings": {
            "n_null": n_null,
            "n_boot": n_boot,
            "alpha": alpha,
            "seed": seed,
            "nuisance": nz is not None,
            "whitened": whitener is not None,
            "weighted": wr is not None,
        },
    }
    return _jsonable(out)


def stratum_weights(levels: ArrayLike, strata: ArrayLike) -> np.ndarray:
    """Per-row weights that give every level's centroid the overall stratum mix (strata absent from a level: the mix
    of the strata it has, renormalised): w = share(s overall) / share(s within the level). With them, a stratum whose
    share drifts across levels (a source, category or correctness mix) cannot bend the centroids."""
    lv, st = np.asarray(levels), np.asarray(strata).astype(str)
    keys, inv = np.unique(st, return_inverse=True)
    overall = np.bincount(inv.ravel(), minlength=len(keys)) / len(st)
    w = np.empty(len(st))
    for x in np.unique(lv):
        m = lv == x
        here = np.bincount(inv.ravel()[m], minlength=len(keys))
        total = overall[here > 0].sum()
        w[m] = (overall[inv.ravel()[m]] / total) / (here[inv.ravel()[m]] / m.sum())
    return w


def offline_rank(
    acts: ArrayLike,
    levels: ArrayLike,
    clusters: ArrayLike,
    direction: ArrayLike,
    *,
    n_splits: int = 50,
    q: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """How many off-line directions of the level centroids rise above centroid noise (the curve arm's dimension rule):
    the eigenvalues of the centred centroids with `direction` projected out that exceed the q-quantile of the LARGEST
    eigenvalue of split-half noise draws (Simplex's noise eigenvalues, with the same projection). Comparing rank i with
    the noise's rank i would count noise as signal: each signal direction pushes the noise eigenvalues one rank down.
    At most L - 2 (L levels span L - 1 directions, one of them the line's)."""
    X = np.asarray(acts, float)
    design = _design(levels, clusters)
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    M, E = _centroids_and_noise(X, design, np.ones(design.J), n_splits, np.random.default_rng(seed))

    def off(A: np.ndarray) -> np.ndarray:
        A = _center(A)
        return A - (A @ u)[..., None] * u

    k = max(design.L - 2, 0)
    sig = (np.linalg.svd(off(M), compute_uv=False) ** 2)[:k]
    noise = float(np.quantile((np.linalg.svd(off(E), compute_uv=False) ** 2)[:, 0], q))
    return {"n_above": int(np.sum(sig > noise)), "signal": sig, "noise": noise, "q": q, "n_splits": n_splits}


def spectrum(acts: ArrayLike, levels: ArrayLike, clusters: ArrayLike, *, n_splits: int = 32, seed: int = 0) -> dict:
    """The level centroids' spectrum at one layer, as Simplex report it (B1 reproduction): raw kappa = 1 - λ1/Σλ of the
    centred centroids (equal weight per level), noise-corrected kappa (this module's), the top-3 PC share, the PCs whose
    eigenvalue exceeds the mean same-rank eigenvalue of split-half noise ("above noise"), n95 (PCs for 95% of the
    variance) and the noise / signal total variance ratio. "Above noise" compares with the mean LARGEST noise
    eigenvalue (a same-rank comparison counts noise pushed down a rank by the signal)."""
    X = np.asarray(acts, float)
    design = _design(levels, clusters)
    M, E = _centroids_and_noise(X, design, np.ones(design.J), n_splits, np.random.default_rng(seed))
    lam = np.linalg.svd(_center(M), compute_uv=False) ** 2
    noise = float(np.mean((np.linalg.svd(_center(E), compute_uv=False) ** 2)[:, 0]))
    st = _curv_stats(M, E)
    share = np.cumsum(lam) / lam.sum()
    return {
        "kappa_raw": float(1 - lam[0] / lam.sum()),
        "kappa": float(st["kappa"][0]),
        "top3_share": float(share[min(2, len(share) - 1)]),
        "pcs_above_noise": int(np.sum(lam > noise)),
        "n95": int(np.searchsorted(share, 0.95) + 1),
        "noise_to_signal": float(st["noise_total"][0] / max(float(st["total"][0]), _TINY)),
        "levels": len(lam),
    }


def grouping_shares(
    acts: ArrayLike,
    w: ArrayLike,
    c: ArrayLike,
    *,
    r_max: float = 40,
    min_rows: int = 2,
    n_null: int = 20,
    seed: int = 0,
) -> dict:
    """Simplex's variance decomposition (B1): over the (w, c) cell centroids with r = w - c < r_max and >= min_rows rows
    (equal weight per cell), the share of their variance explained by grouping the cells by c and by r (each group's
    mean of cell centroids), with a null from shuffling the c labels across cells (mean of n_null shuffles)."""
    X, W, C = np.asarray(acts, float), np.asarray(w, float), np.asarray(c, float)
    keep = r_max > (W - C)
    cells: dict[tuple[float, float], list[int]] = {}
    for i in np.flatnonzero(keep):
        cells.setdefault((float(W[i]), float(C[i])), []).append(int(i))
    cells = {k: v for k, v in cells.items() if len(v) >= min_rows}
    if len(cells) < 3:
        return {"skipped": f"{len(cells)} cells"}
    keys = list(cells)
    mu = np.stack([X[cells[k]].mean(0) for k in keys])
    mu = mu - mu.mean(0)
    total = float((mu**2).sum())

    def share(labels: np.ndarray) -> float:
        g = np.zeros_like(mu)
        for x in np.unique(labels):
            g[labels == x] = mu[labels == x].mean(0)
        return float((g**2).sum() / total)

    cl = np.array([k[1] for k in keys])
    rl = np.array([k[0] - k[1] for k in keys])
    rng = np.random.default_rng(seed)
    null = float(np.mean([share(rng.permutation(cl)) for _ in range(n_null)]))
    return {"by_c": share(cl), "by_r": share(rl), "null_c_shuffled": null, "cells": len(keys)}
