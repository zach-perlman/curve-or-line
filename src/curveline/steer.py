"""Steering arms fitted on TRAINING levels only, and the edit functions that apply them.

Every arm is a λ-indexed family whose λ traces its damage frontier (arm_fn). The headline pair shares one edit form,
ACE's projection (Marshall et al.): only coordinates in the fitted subspace move, a fraction λ of the way to the
target's, from the same reference. affine (the line): h' = h + λ (ref·u + s_ref(level) - h·u) u, the u-coordinate
only; curve: h' = h + λ ((p - h) B^T) B with B the top-k PCs of the training centroids and p the spline point. The
headline's bounds and checks use the curve's form too: chord (straight between the two neighbouring training
centroids) and snap_lo / snap_hi (the lower / upper neighbouring training centroid; analysis keeps the better one).
random (the null for affine) is affine's edit along a seeded random unit direction v: the same reference and step
schedule, h' = h + λ (ref·v + s_ref(level) - h·v) v. The path-shape pair uses MAxBench's replacement form
h' = (1 - λ) h + λ·target: line_point (the calibrated line as a point on u) and curve_point (the spline point).
Plain additive h + αv is the secondary arm. Edit functions take fp32 hidden states [n, d] as a numpy array or a torch
tensor and return the same type (hooks.Edit.fn); torch is imported lazily.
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
    "POINTS",
    "SPAN_ARMS",
    "Fit",
    "add_fn",
    "affine_coord",
    "arm_fn",
    "fit",
    "geometric_error",
    "leakage_check",
    "offline_basis",
    "offline_fns",
    "project_fn",
    "random_norm",
    "random_subspace_fns",
    "ref_step",
    "replace_fn",
    "span_fn",
    "step",
    "target",
]

# lambda-indexed arms fitted on training levels, as named in params.arms ("snap" runs as snap_lo and snap_hi)
ARMS = ("random", "line_point", "affine", "curve", "curve_point", "chord", "snap")
# target points (target); the random point is validate_geometry's null, the random ARM is a projection (arm_fn)
POINTS = ("line_point", "curve", "chord", "snap_lo", "snap_hi", "random")
SPAN_ARMS = ("curve", "chord", "snap_lo", "snap_hi")  # projection form on the centroids' PCA span (span_fn)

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
    ref: np.ndarray  # (d,) ACE-style reference point; the affine arm uses only ref·direction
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


def step(fit: Fit, level: float) -> float:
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


def random_norm(fit: Fit) -> float:
    """Offset norm of the random arm: the RMS of the training steps, one constant for every level (|s(level)| would
    be about 0 at mid levels, making the null a no-op exactly where the arms are compared)."""
    return float(np.sqrt(np.mean(np.square(list(fit.steps.values())))))


def target(fit: Fit, point: str, level: float, rng: int | np.random.Generator | None = None) -> np.ndarray:
    """Target point (d,) for a (possibly held-out) level (POINTS).

    line_point: mean + s(level) u. curve: mean + spline(level) @ pca. chord: the straight interpolation between the
    two training centroids that bracket the level (beyond the range, the end chord extended). snap_lo / snap_hi: the
    lower / upper of those two centroids. random: mean + random_norm(fit) v, v a seeded random unit vector (pass the
    same int seed at every level to keep one direction). The affine arm has no target point: it sets only the
    u-coordinate (affine_coord, arm_fn)."""
    if point == "line_point":
        return fit.mean + step(fit, level) * fit.direction
    if point == "curve":
        return fit.mean + _curve(fit, level) @ fit.pca
    if point in ("chord", "snap_lo", "snap_hi"):
        j = int(np.clip(np.searchsorted(fit.levels, level), 1, len(fit.levels) - 1))
        if point != "chord":
            return fit.centroids[j - 1 if point == "snap_lo" else j]
        lo, hi = fit.levels[j - 1], fit.levels[j]
        w = (float(level) - lo) / (hi - lo)
        return (1 - w) * fit.centroids[j - 1] + w * fit.centroids[j]
    if point == "random":
        return fit.mean + random_norm(fit) * _unit(rng, len(fit.mean))
    if point == "affine":
        raise ValueError("the affine arm sets only the u-coordinate (affine_coord / arm_fn): it has no target point")
    raise ValueError(f"point must be one of {POINTS}, got {point!r}")


def affine_coord(fit: Fit, level: float) -> float:
    """u-coordinate the affine arm sets: ref·u + s_ref(level), with s_ref the calibrated step measured from the
    reference (ACE's α·r with r = μ_level - ref along u, SPEC's step'). It equals the line's mean·u + s(level), so
    level ℓ gets the u-coordinate of the real level-ℓ centroid and the reference cancels: only its projection on u
    enters, and the arm differs from line_point only off u, where it changes nothing."""
    return float(fit.ref @ fit.direction) + ref_step(fit, level)


def ref_step(fit: Fit, level: float) -> float:
    """The calibrated step measured from the reference along u (SPEC's step'): s(level) + (mean - ref)·u."""
    return step(fit, level) + float((fit.mean - fit.ref) @ fit.direction)


def arm_fn(fit: Fit, arm: str, level: float, lam: float, rng: int | np.random.Generator | None = None) -> Edit:
    """The edit of a λ-indexed arm steering toward `level`: affine -> project_fn(u, affine_coord(level), lam); random
    -> the same along a seeded random unit v, project_fn(v, ref·v + ref_step(level), lam) (affine's reference and step
    schedule, another direction); the SPAN_ARMS -> span_fn(pca, their point, lam) (only the PCA-span coordinates
    move); curve_point -> replace_fn(the curve point, lam); line_point -> replace_fn(its point, lam)."""
    if arm == "affine":
        return project_fn(fit.direction, affine_coord(fit, level), lam)
    if arm == "random":
        v = _unit(rng, len(fit.mean))
        return project_fn(v, float(fit.ref @ v) + ref_step(fit, level), lam)
    if arm in SPAN_ARMS:
        return span_fn(fit.pca, target(fit, arm, level), lam)
    return replace_fn(target(fit, "curve" if arm == "curve_point" else arm, level, rng), lam)


def geometric_error(
    fit: Fit, point: str, levels: Iterable[float], centroids: ArrayLike, rng: int | np.random.Generator | None = None
) -> float:
    """Relative squared error of a target point (POINTS) against known centroids (synthetic validation only):
    sum_h ||target(h) - mu(h)||^2 / sum_h mean_q ||mu(h) - c_q||^2 over the fit's training centroids c_q."""
    mu = np.asarray(centroids, float)
    lv = list(levels)
    num = sum(float(((target(fit, point, h, rng) - m) ** 2).sum()) for h, m in zip(lv, mu, strict=True))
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


def project_fn(direction: ArrayLike, coord: float, lam: float) -> Edit:
    """Edit h -> h + lam (coord - h·u) u (u a unit vector): only the u-coordinate moves, a fraction lam of the way to
    `coord`; lam = 0 returns h."""
    u = np.asarray(direction, float)
    cache: dict[Any, Any] = {}

    def fn(h: Any) -> Any:
        if lam == 0:
            return h
        uu = _like(u, h, cache)
        return h + lam * (coord - h @ uu)[..., None] * uu

    return fn


def span_fn(basis: ArrayLike, point: ArrayLike, lam: float) -> Edit:
    """Edit h -> h + lam ((point - h) B^T) B (B orthonormal rows): only the coordinates in span(B) move, a fraction lam
    of the way to the point's; lam = 0 returns h."""
    B = np.asarray(basis, float)
    c = np.asarray(point, float)
    cache: dict[Any, Any] = {}

    def fn(h: Any) -> Any:
        if lam == 0:
            return h
        Bt, ct = _like(B, h, cache, "B"), _like(c, h, cache, "c")
        return h + lam * ((ct - h) @ Bt.T) @ Bt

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


def leakage_check(
    train_ids: Iterable[Any],
    heldout_ids: Iterable[Any],
    *,
    fit_levels: Iterable[float] | None = None,
    train_levels: Iterable[float] | None = None,
) -> None:
    """Raise ValueError if any id is in both the training and the held-out set, or (both level sets given) if any
    level of the fit's input rows is not a training level."""
    both = set(train_ids) & set(heldout_ids)
    if both:
        raise ValueError(f"{len(both)} ids are in both train and held-out, e.g. {sorted(map(str, both))[:5]!r}")
    if fit_levels is not None and train_levels is not None:
        bad = {float(x) for x in fit_levels} - {float(x) for x in train_levels}
        if bad:
            raise ValueError(f"fit rows at non-training levels {sorted(bad)!r}")
