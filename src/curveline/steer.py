"""Steering arms fitted on TRAINING levels only, and the edit functions that apply them.

Every arm is a λ-indexed family whose λ traces its damage frontier (arm_fn). The headline pair shares one edit form,
ACE's projection (Marshall et al.): only coordinates in the fitted subspace move, a fraction λ of the way to the
target's, from the same reference. affine (the line): h' = h + λ (ref·u + s_ref(level) - h·u) u, the u-coordinate
only; curve: h' = h + λ ((p - h) B^T) B on the span B = [u, the top k-1 PCs of the centred training centroids with u
projected out], so the curve's span contains the line's (curve ⊇ line). p has the line's u-coordinate (the same PCHIP
step) and natural-cubic-spline coordinates off u, so the two headline arms differ ONLY in the off-line coordinates.
The headline's bounds and checks use the curve's form too: chord (straight between the two neighbouring training
centroids) and snap_lo / snap_hi (the lower / upper neighbouring training centroid). random (the null for affine) is
affine's edit along a seeded random unit direction v: the same reference and step schedule. add_fn (h + αv) is the
shift edit (pipeline's full-space oracle_shift). target() also serves line_point (the calibrated line as a point),
used by validate_geometry. Edit functions take fp32 hidden states [n, d] as a numpy array or a torch tensor and
return the same type (hooks.Edit.fn); torch is imported lazily.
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
    "compose",
    "fit",
    "geometric_error",
    "leakage_check",
    "matched_fn",
    "offline_basis",
    "project_fn",
    "random_direction",
    "random_norm",
    "ref_step",
    "replace_fn",
    "span_fn",
    "step",
    "target",
]

# lambda-indexed arms fitted on training levels, as named in params.arms ("snap" runs as snap_lo and snap_hi)
ARMS = ("random", "affine", "curve", "chord", "snap")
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
    pca: np.ndarray  # (k, d) orthonormal span of the curve arm: row 0 = direction, rows 1.. = off-line centroid PCs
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
    Li); steps s_l = (mu_l - mean)·u, one per training level; pca = the curve's span [u, top k_pca - 1 PCs of the
    centred centroids with u projected out] (k_pca counts u; fewer rows when the centroids span fewer directions);
    act_pcs = top n_act_pcs PCs of the training rows (for the random control; seed for the randomized SVD)."""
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
    off = (M - mean) - np.outer((M - mean) @ u, u)  # the centroids with the line direction projected out
    _, s, Vt = np.linalg.svd(off, full_matrices=False)
    # absolute cutoff: exactly collinear centroids leave only rounding noise off u, which a cutoff relative to s[0]
    # let into the span (review 5)
    rank = int(np.sum(s > 1e-8 * float(np.linalg.norm(M - mean))))
    span = _span_with(u, Vt[: max(0, min(k_pca - 1, rank))])
    ref = X[ref_rows].mean(0) if ref_rows.any() else M[0]
    Xc = X[use] - X[use].mean(0)
    m = int(min(n_act_pcs, min(Xc.shape) - 1))
    act_pcs = randomized_svd(Xc, m, random_state=seed)[2] if m > 0 else np.empty((0, X.shape[1]))
    return Fit(
        levels=lv,
        centroids=M,
        direction=u,
        pca=span,
        mean=mean,
        steps={float(a): float(b) for a, b in zip(lv, (M - mean) @ u, strict=True)},
        ref=ref,
        act_pcs=np.asarray(act_pcs, float),
    )


def _span_with(u: np.ndarray, P: np.ndarray) -> np.ndarray:
    """[u, P re-orthonormalised against u] (rows), with row 0 exactly u; asserts the rows are orthonormal."""
    if len(P):
        P = P - np.outer(P @ u, u)
        Q, R = np.linalg.qr(P.T)
        P = (Q * np.where(np.diag(R) < 0, -1.0, 1.0)).T  # same orientation as the PCs
    B = np.vstack([u[None, :], P])
    assert np.allclose(B @ B.T, np.eye(len(B)), atol=1e-8), "curve span is not orthonormal"
    return B


def _linear_extrapolation(f: Any, lo: float, hi: float, x: float) -> np.ndarray:
    """f(x) inside [lo, hi]; outside, the tangent line at the nearer end (natural-spline convention)."""
    if lo <= x <= hi:
        return np.asarray(f(x))
    end = lo if x < lo else hi
    return np.asarray(f(end)) + np.asarray(f.derivative()(end)) * (x - end)


def step(fit: Fit, level: float) -> float:
    """Calibrated step at any level: shape-preserving (monotone) PCHIP through the training steps; beyond the training
    range, the end secant extended (as chord), not PCHIP's end derivative (review 5: that is 0 for saturating steps and
    up to 3x the end secant for convex ones). Shared by affine, random and the curve's u-coordinate."""
    lv = fit.levels
    s = [fit.steps[float(a)] for a in lv]
    x = float(level)
    if lv[0] <= x <= lv[-1]:
        return float(PchipInterpolator(lv, s)(x))
    j = 0 if x < lv[0] else len(lv) - 1
    k = 1 if j == 0 else j - 1
    return float(s[j] + (s[j] - s[k]) / (lv[j] - lv[k]) * (x - lv[j]))


def _curve(fit: Fit, level: float) -> np.ndarray:
    """Span coordinates (k,) at any level: the line's step on u (coordinate 0: the same PCHIP as affine and line_point)
    and a natural cubic spline through the training centroids' off-line coordinates (1..)."""
    lv = fit.levels
    off = fit.pca[1:]
    c0 = np.array([step(fit, level)])
    if len(off) == 0:
        return c0
    f = CubicSpline(lv, (fit.centroids - fit.mean) @ off.T, bc_type="natural")
    return np.concatenate([c0, _linear_extrapolation(f, float(lv[0]), float(lv[-1]), float(level))])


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
    schedule, another direction); the SPAN_ARMS -> span_fn(span, their point, lam) (only the span coordinates move)."""
    if arm == "affine":
        return project_fn(fit.direction, affine_coord(fit, level), lam)
    if arm == "random":
        v = _unit(rng, len(fit.mean))
        return project_fn(v, float(fit.ref @ v) + ref_step(fit, level), lam)
    if arm in SPAN_ARMS:
        return span_fn(fit.pca, target(fit, arm, level), lam)
    raise ValueError(f"arm must be one of {ARMS} (snap as snap_lo / snap_hi), got {arm!r}")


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
    """Orthonormal basis (k-1, d) of the curve's span off the line: the span's rows after u (all orthogonal to u)."""
    return fit.pca[1:]


def compose(*fns: Edit) -> Edit:
    """Edit applying fns in order (the first one first)."""

    def fn(h: Any) -> Any:
        for f in fns:
            h = f(h)
        return h

    return fn


def matched_fn(basis: ArrayLike, point: ArrayLike, direction: ArrayLike) -> Edit:
    """Norm-matched control for span_fn(basis, point, 1): h -> h + ||((point - h) B^T)|| w, a step of the size the span
    edit would take on that row, along the unit vector w instead (Simplex's norm-matched random control)."""
    B = np.asarray(basis, float)
    c = np.asarray(point, float)
    w = np.asarray(direction, float)
    cache: dict[Any, Any] = {}

    def fn(h: Any) -> Any:
        Bt, ct, wt = _like(B, h, cache, "B"), _like(c, h, cache, "c"), _like(w, h, cache, "w")
        size = (ct - h) @ Bt.T
        norm = np.linalg.norm(size, axis=-1) if isinstance(h, np.ndarray) else size.norm(dim=-1)
        return h + norm[..., None] * wt

    return fn


def random_direction(fit: Fit, rng: int | np.random.Generator, where: str = "outside") -> np.ndarray:
    """Seeded random unit vector (d,) orthogonal to the centroids' span and the curve's span: inside the top activation
    PCs of the training rows (fit.act_pcs, 'inside': in their intersection with that complement) or orthogonal to them
    too ('outside'); the patch test's norm-matched control."""
    g = np.random.default_rng(rng)
    _, s, Vt = np.linalg.svd(fit.centroids - fit.mean, full_matrices=False)
    span = np.linalg.qr(np.vstack([Vt[s > s[0] * 1e-10], fit.pca]).T)[0].T  # orthonormal; contains u
    P = fit.act_pcs
    if where == "inside":  # orthonormal basis of span(P) ∩ span⊥ = P^T null(span P^T)
        if len(P) == 0:
            raise ValueError("no activation PCs for an 'inside' direction")
        _, sc, Wt = np.linalg.svd(span @ P.T, full_matrices=True)
        room = Wt[int(np.sum(sc > 1e-10)) :] @ P
        if len(room) == 0:
            raise ValueError("no activation-PC direction outside the centroid span")
        a = g.standard_normal(len(room)) @ room
    elif where == "outside":
        Q = np.linalg.qr(np.vstack([span, P]).T)[0].T
        a = g.standard_normal(len(fit.mean))
        a = a - (a @ Q.T) @ Q
    else:
        raise ValueError(f"where must be 'inside' or 'outside', got {where!r}")
    norm = float(np.linalg.norm(a))
    if norm < 1e-10:
        raise ValueError(f"no room for a random direction {where} the activation PCs")
    return a / norm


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
