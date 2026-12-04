"""Steering arms as target maps fitted on TRAINING levels only, and the edit functions that apply them.

The line, affine and curve arms share MAxBench's replacement form h' = (1 - λ) h + λ·target: they differ only in the
target point, and λ traces each arm's damage frontier. The random arm is the null; plain additive h + αv is the
secondary arm. Edit functions take fp32 hidden states [n, d] as a numpy array or a torch tensor and return the same
type (hooks.Edit.fn); torch is imported lazily.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline, PchipInterpolator

__all__ = [
    "ARMS",
    "Fit",
    "add_fn",
    "fit",
    "leakage_check",
    "offline_basis",
    "offline_fns",
    "random_subspace_fns",
    "replace_fn",
    "target",
    "target_error",
]

ARMS = ("line", "affine", "curve", "random")

Edit = Callable[[Any], Any]  # [n, d] numpy array or torch tensor -> same type and shape


@dataclass
class Fit:
    """Everything the arms need, fitted on training items at one layer."""

    levels: np.ndarray  # (L,) sorted training levels
    centroids: np.ndarray  # (L, d) training-level centroids
    direction: np.ndarray  # (d,) unit difference-of-means direction (upper minus lower half of the levels)
    pca: np.ndarray  # (k, d) orthonormal top-k PCs of the centred centroids
    mean: np.ndarray  # (d,) mean of the training centroids: line origin, PCA centre, necessity mean
    steps: dict[float, float]  # level -> (centroid - mean)·direction (calibrated line)
    ref: np.ndarray  # (d,) ACE-style reference point: origin of the affine arm
    act_pcs: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # (m, d) top PCs of the training rows


def fit(
    acts: ArrayLike,
    levels: ArrayLike,
    *,
    k_pca: int = 3,
    ref_mask: ArrayLike | None = None,
    n_act_pcs: int = 50,
    seed: int = 0,
) -> Fit:
    """Fit all arms on training rows; rows in ref_mask only set the reference point (default: lowest-level centroid).

    direction u = mean of the centroids above the median level minus mean of those below (difference of means, Im &
    Li); steps s_l = (mu_l - mean)·u, one per training level; pca = top-k PCs of the centred centroids; act_pcs = top
    n_act_pcs PCs of the training rows (for the random-subspace control; seed for the randomized SVD)."""
    from sklearn.utils.extmath import randomized_svd

    X = np.asarray(acts, float)
    q = np.asarray(levels, float)
    if X.ndim != 2 or q.shape != (len(X),):
        raise ValueError(f"acts must be (n, d) and levels (n,), got {X.shape!r} and {q.shape!r}")
    ref_rows = np.zeros(len(X), bool) if ref_mask is None else np.asarray(ref_mask, bool)
    use = ~ref_rows
    lv, inv = np.unique(q[use], return_inverse=True)
    if len(lv) < 2:
        raise ValueError(f"need at least 2 training levels, got {len(lv)}")
    M = np.stack([X[use][inv.ravel() == i].mean(0) for i in range(len(lv))])
    mean = M.mean(0)
    med = float(np.median(lv))
    u = M[lv > med].mean(0) - M[lv < med].mean(0)
    norm = float(np.linalg.norm(u))
    if norm == 0:
        raise ValueError("upper and lower level halves have the same mean: no difference-of-means direction")
    u = u / norm
    _, s, Vt = np.linalg.svd(M - mean, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-10)) if s[0] > 0 else 0
    ref = X[ref_rows].mean(0) if ref_rows.any() else M[0]
    Xc = X[use] - X[use].mean(0)
    m = int(min(n_act_pcs, min(Xc.shape) - 1))
    act_pcs = randomized_svd(Xc, m, random_state=seed)[2] if m > 0 else np.empty((0, X.shape[1]))
    return Fit(
        levels=lv,
        centroids=M,
        direction=u,
        pca=Vt[: max(1, min(k_pca, rank))],
        mean=mean,
        steps={float(a): float(b) for a, b in zip(lv, (M - mean) @ u, strict=True)},
        ref=ref,
        act_pcs=np.asarray(act_pcs, float),
    )


def _linear_extrapolation(f: Any, lo: float, hi: float, x: float) -> np.ndarray:
    """f(x) inside [lo, hi]; outside, the tangent line at the nearer end (natural-spline convention)."""
    if lo <= x <= hi:
        return np.asarray(f(x))
    end = lo if x < lo else hi
    return np.asarray(f(end)) + np.asarray(f.derivative()(end)) * (x - end)


def _step(fit: Fit, level: float) -> float:
    """Calibrated step at any level: shape-preserving (monotone) PCHIP through the training steps."""
    lv = fit.levels
    f = PchipInterpolator(lv, [fit.steps[float(a)] for a in lv])
    return float(_linear_extrapolation(f, float(lv[0]), float(lv[-1]), float(level)))


def _curve(fit: Fit, level: float) -> np.ndarray:
    """PCA coordinates (k,) at any level: natural cubic spline through the training centroids' coordinates."""
    lv = fit.levels
    f = CubicSpline(lv, (fit.centroids - fit.mean) @ fit.pca.T, bc_type="natural")
    return _linear_extrapolation(f, float(lv[0]), float(lv[-1]), float(level))


def _unit(rng: int | np.random.Generator | None, d: int) -> np.ndarray:
    """Seeded uniform random unit vector in R^d."""
    if rng is None:
        raise ValueError("the random arm needs rng (an int seed or np.random.Generator)")
    v = np.random.default_rng(rng).standard_normal(d)
    return v / np.linalg.norm(v)


def target(fit: Fit, arm: str, level: float, rng: int | np.random.Generator | None = None) -> np.ndarray:
    """Target point (d,) of an arm for a (possibly held-out) level.

    line: mean + s(level) u. affine: ref + (s(level) + (mean - ref)·u) u (same position along u, ACE origin).
    curve: mean + spline(level) @ pca. random: mean + |s(level)| v, v a seeded random unit vector (pass the same int
    seed at every level to keep one direction)."""
    if arm == "line":
        return fit.mean + _step(fit, level) * fit.direction
    if arm == "affine":
        return fit.ref + (_step(fit, level) + float((fit.mean - fit.ref) @ fit.direction)) * fit.direction
    if arm == "curve":
        return fit.mean + _curve(fit, level) @ fit.pca
    if arm == "random":
        return fit.mean + abs(_step(fit, level)) * _unit(rng, len(fit.mean))
    raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")


def target_error(
    fit: Fit, arm: str, levels: Iterable[float], centroids: ArrayLike, rng: int | np.random.Generator | None = None
) -> float:
    """Relative squared target error against known centroids (synthetic validation only):
    sum_h ||target(h) - mu(h)||^2 / sum_h mean_q ||mu(h) - c_q||^2 over the fit's training centroids c_q."""
    mu = np.asarray(centroids, float)
    lv = list(levels)
    num = sum(float(((target(fit, arm, h, rng) - m) ** 2).sum()) for h, m in zip(lv, mu, strict=True))
    den = sum(float(((m - fit.centroids) ** 2).sum(1).mean()) for m in mu)
    return num / den


def _like(arr: np.ndarray, h: Any, cache: dict[Any, Any], name: str = "") -> Any:
    """`arr` as h's type, dtype and device (torch copies cached per name, device and dtype)."""
    if isinstance(h, np.ndarray):
        return arr.astype(h.dtype, copy=False)
    key = (name, h.device, h.dtype)
    if key not in cache:
        import torch

        cache[key] = torch.as_tensor(arr, dtype=h.dtype, device=h.device)
    return cache[key]


def replace_fn(target: ArrayLike, lam: float) -> Edit:
    """Edit h -> (1 - lam) h + lam·target (target (d,) or (n, d)); lam = 0 returns h, lam = 1 returns the target."""
    t = np.asarray(target, float)
    cache: dict[Any, Any] = {}

    def fn(h: Any) -> Any:
        if lam == 0:
            return h
        tt = _like(t, h, cache)
        if lam == 1:
            return np.broadcast_to(tt, h.shape).copy() if isinstance(h, np.ndarray) else tt.expand(h.shape).clone()
        return (1 - lam) * h + lam * tt

    return fn


def add_fn(direction: ArrayLike, alpha: float) -> Edit:
    """Edit h -> h + alpha·v (secondary additive arm); alpha = 0 or v = 0 returns h unchanged."""
    v = np.asarray(direction, float)
    cache: dict[Any, Any] = {}
    noop = alpha == 0 or not np.any(v)

    def fn(h: Any) -> Any:
        return h if noop else h + alpha * _like(v, h, cache)

    return fn


def offline_basis(fit: Fit) -> np.ndarray:
    """Orthonormal basis (k-1, d) of the top-k centroid PCs with the line direction projected out (their intersection
    with u⊥: the top k-1 right singular vectors of P = V (I - u u^T))."""
    V, u = fit.pca, fit.direction
    P = V - np.outer(V @ u, u)
    return np.linalg.svd(P, full_matrices=False)[2][: len(V) - 1]


def _subspace_fns(B: np.ndarray, mean: np.ndarray, target_acts: ArrayLike) -> tuple[Edit, Edit]:
    """(sufficiency, necessity) edits on the subspace with orthonormal basis B (k, d)."""
    t_in = (np.atleast_2d(np.asarray(target_acts, float)) @ B.T) @ B  # component of the real target activations
    m_in = (mean @ B.T) @ B  # component of the training mean
    cache: dict[Any, Any] = {}

    def swap(h: Any, comp: np.ndarray, name: str) -> Any:
        Bt = _like(B, h, cache, "B")
        return h - (h @ Bt.T) @ Bt + _like(comp, h, cache, name)

    def sufficiency(h: Any) -> Any:
        """h -> h - (h B^T) B + (t B^T) B: swap in the subspace component of a real target activation."""
        return swap(h, t_in, "t")

    def necessity(h: Any) -> Any:
        """h -> h - (h B^T) B + (mean B^T) B: replace the subspace component with its training mean."""
        return swap(h, m_in, "m")

    return sufficiency, necessity


def offline_fns(fit: Fit, target_acts: ArrayLike) -> tuple[Edit, Edit]:
    """(sufficiency, necessity) edits of the off-line component (offline_basis); target_acts (d,) or (n, d) are real
    activations at the target level, one per edited row or one for all."""
    return _subspace_fns(offline_basis(fit), fit.mean, target_acts)


def random_subspace_fns(
    fit: Fit, target_acts: ArrayLike, rng: int | np.random.Generator, *, where: str = "outside"
) -> tuple[Edit, Edit]:
    """Control for offline_fns: the same edits on a random subspace of the same dimension (k-1), orthogonal to the
    centroid span, inside the top PCs of the training rows (fit.act_pcs, 'inside') or orthogonal to them too
    ('outside'); report: a sufficient off-line patch must beat both."""
    k = len(fit.pca) - 1
    g = np.random.default_rng(rng)
    _, s, Vt = np.linalg.svd(fit.centroids - fit.mean, full_matrices=False)
    span = Vt[s > s[0] * 1e-10]  # centroid span (contains u)
    P = fit.act_pcs
    if where == "inside":  # orthonormal basis of span(P) ∩ span⊥ = P^T null(span P^T)
        _, sc, Wt = np.linalg.svd(span @ P.T, full_matrices=True)
        room = Wt[int(np.sum(sc > 1e-10)) :] @ P
        if len(room) < k:
            raise ValueError(f"only {len(room)} activation-PC directions outside the centroid span, need {k}")
        A = g.standard_normal((k, len(room))) @ room
    elif where == "outside":
        Q = np.linalg.qr(np.vstack([span, P]).T)[0].T  # orthonormal, spans the centroid span and the top PCs
        A = g.standard_normal((k, len(fit.mean)))
        A = A - (A @ Q.T) @ Q
    else:
        raise ValueError(f"where must be 'inside' or 'outside', got {where!r}")
    B = np.linalg.qr(A.T)[0].T if k else A
    return _subspace_fns(B, fit.mean, target_acts)


def leakage_check(train_ids: Iterable[Any], heldout_ids: Iterable[Any]) -> None:
    """Raise ValueError if any id is in both the training and the held-out set."""
    both = set(train_ids) & set(heldout_ids)
    if both:
        raise ValueError(f"{len(both)} ids are in both train and held-out, e.g. {sorted(map(str, both))[:5]!r}")
