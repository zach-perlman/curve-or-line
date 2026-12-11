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

The line direction u is the least-squares slope of the centroids on the level value (DIRECTIONS; the median-split
difference of means is the reported secondary); centroids can be fixed-effects adjusted (adjusted_centroids: base or
stratum means removed, nuisance covariates regressed out); the curve's knots are cross-fitted over two cluster halves
(CURVE_FITS: a basis chosen on one half, coordinates from the other); its off-line PCs can be chosen in the
spike-whitened space (pc_space, the `whitener` argument; edits stay raw); norm_fn is the norm-matched line (affine_norm:
affine, then each row's norm scaled toward the target level's).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline, PchipInterpolator

from curveline import geometry

__all__ = [
    "AGREE_THRESHOLD",
    "ARMS",
    "CURVE_FITS",
    "DIRECTIONS",
    "PC_NULL_K",
    "POINTS",
    "RANDOM_PC",
    "SPAN_ARMS",
    "Fit",
    "Unidentified",
    "add_fn",
    "adjusted_centroids",
    "affine_coord",
    "arm_fn",
    "compose",
    "family_agreement",
    "fit",
    "geometric_error",
    "knots_of",
    "leakage_check",
    "matched_fn",
    "norm_at",
    "norm_fn",
    "offline_basis",
    "pc_direction",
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
# a second null for the line (params.random_pc_dirs): a random direction in the span of the top PC_NULL_K activation PCs
# of the training rows (u projected out; one seeded full-space draw per direction, so every fold's fit takes the same
# one: pc_direction), on affine's schedule, read at affine's KL budget (arm_fn); not in ARMS: it runs as random_pc_0 ..
# like random (passes.steer_eval)
RANDOM_PC = "random_pc"
PC_NULL_K = 8
# the line direction u. "slope" (primary): the least-squares slope of the centroids on the level value,
# u ∝ sum_l w_l (l - lbar_w)(mu_l - mubar_w), w_l = rows per level (the row-level least-squares slope of the
# activations on the level; equal weights when the levels are balanced, as twins are), so every level enters and far
# ones weigh more. "median_dom" (secondary): the median-split rule, the mean of the centroids above the median level
# minus those below (a middle level never enters, near and far levels count the same)
DIRECTIONS = ("slope", "median_dom")
# the curve's knots. "crossfit": the off-line basis chosen on one cluster half, centroid coordinates from the other
# (both ways, averaged, read on the full-data basis); "insample": the full-data centroids' own coordinates in the basis
# chosen on them (inflated by the noise that basis was chosen to capture)
CURVE_FITS = ("crossfit", "insample")

Edit = Callable[[Any], Any]  # [n, d] numpy array or torch tensor -> same type and shape


@dataclass
class Fit:
    """Everything the arms need, fitted on training items at one layer."""

    levels: np.ndarray  # (L,) sorted training levels
    centroids: np.ndarray  # (L, d) training-level centroids (fixed-effects adjusted when fit had groups / nuisance)
    direction: np.ndarray  # (d,) unit line direction u (DIRECTIONS; the level slope by default)
    pca: np.ndarray  # (k, d) orthonormal span of the curve arm: row 0 = direction, rows 1.. = off-line centroid PCs
    mean: np.ndarray  # (d,) mean of the training centroids: line origin, PCA centre, necessity mean
    steps: dict[float, float]  # level -> (centroid - mean)·direction (calibrated line)
    ref: np.ndarray  # (d,) ACE-style reference point; the affine arm uses only ref·direction
    act_pcs: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))  # (m, d) top PCs of the training rows
    # (L, k - 1) the curve's knots: each training level's coordinates on pca[1:] (cross-fitted by default);
    # None: the in-sample coordinates (centroids - mean) @ pca[1:].T
    knots: np.ndarray | None = None
    norms: dict[float, float] = field(default_factory=dict)  # level -> mean row norm of its training rows (norm_fn)
    norm_mean: float = math.nan  # mean row norm over every training row (norm_fn's source norm when unknown)
    info: dict[str, Any] = field(default_factory=dict)  # how it was fitted (fit's docstring), for the run's summary


class Unidentified(ValueError):
    """adjusted_centroids: the fixed effects leave some level contrast without within-group variation."""


def _onehot(idx: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(idx), k))
    out[np.arange(len(idx)), idx] = 1.0
    return out


def adjusted_centroids(
    acts: ArrayLike,
    levels: ArrayLike,
    groups: Sequence[Any] | np.ndarray | None = None,
    nuisance: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(levels (L,), centroids (L, d), rows per level (L,)). Without groups and nuisance: the plain level means.

    With `groups` (n,) (a twin's base transcript, a stratum; None entries share one pooled group) and / or `nuisance`
    (n, p) covariates (a centred cubic spline basis each, geometry._nuisance_basis), the level effects m of X ~ level +
    group + spline(nuisance) by least squares, everything demeaned within groups first (base / stratum fixed effects:
    what a row's group adds is removed, so transcript content cancels between the levels of one base, and a covariate
    constant within a group, as calls made k is within an N-family twin base, drops out). A tiny ridge keeps the solve
    well-posed (a group seen at one level adds nothing; collinear nuisance columns). Location: centroid_l = m_l +
    mean_i(x_i - spline_i - m_(l_i)), the level-l centroid of a row with the average group effect; for balanced twins
    (every base once at every level) the plain level means exactly. Raises Unidentified when no chain of groups spanning
    two levels connects every level (the within-group level design has rank < L - 1)."""
    X = np.asarray(acts, float)
    lv, li = np.unique(np.asarray(levels, float), return_inverse=True)
    li = li.ravel()
    L, counts = len(lv), np.bincount(li, minlength=len(lv))
    if groups is None and nuisance is None:
        return lv, np.stack([X[li == i].mean(0) for i in range(L)]), counts
    g = np.zeros(len(X), int)
    if groups is not None:
        _, g = np.unique(np.array(["\x00pooled" if x is None else str(x) for x in groups]), return_inverse=True)
        g = g.ravel()
    B = np.zeros((len(X), 0))
    if nuisance is not None:
        Z = np.asarray(nuisance, float).reshape(len(X), -1)
        if not np.isfinite(Z).all():
            raise ValueError("the fit's nuisance covariates are missing (nan) on some rows")
        B = geometry._nuisance_basis(Z)
    n_g = np.bincount(g).astype(float)

    def within(A: np.ndarray) -> np.ndarray:
        s = np.zeros((len(n_g), A.shape[1]))
        np.add.at(s, g, A)
        return A - (s / n_g[:, None])[g]

    Dw = within(np.hstack([_onehot(li, L), B]))
    if np.linalg.matrix_rank(Dw[:, :L]) < L - 1:  # e.g. every group seen at one level only (tiny or smoke data)
        raise Unidentified("the fixed-effects groups leave a level contrast unidentified (no group spans it)")
    G = Dw.T @ Dw
    G[np.diag_indices_from(G)] += 1e-9 * max(float(np.trace(G)), 1.0) / len(G) + 1e-12
    beta = np.linalg.solve(G, Dw.T @ within(X))
    m = beta[:L] - beta[:L].mean(0)
    resid = X - B @ beta[L:] - m[li]
    return lv, m + resid.mean(0), counts


def _directions(lv: np.ndarray, M: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Both line directions (DIRECTIONS), unit, oriented toward higher levels. slope: sum_l w_l (l - lbar_w)(mu_l -
    mubar_w) (for two levels exactly the difference of means); median_dom: upper minus lower half by the median."""
    lbar = float((w * lv).sum() / w.sum())
    mbar = (w[:, None] * M).sum(0) / w.sum()
    med = float(np.median(lv))
    out = {}
    for name, v in (("slope", ((w * (lv - lbar))[:, None] * (M - mbar)).sum(0)),
                    ("median_dom", M[lv > med].mean(0) - M[lv < med].mean(0))):  # fmt: skip
        norm = float(np.linalg.norm(v))
        if norm == 0:
            raise ValueError(f"the level centroids give no {name} direction (equal centroids)")
        out[name] = v / norm
    return out


def _offline_dirs(M: np.ndarray, u: np.ndarray, k: int, whitener: Any = None) -> np.ndarray:
    """Up to k off-line PCs (rows) of the centred centroids M with u projected out, as raw-space directions (not yet
    orthonormalised against u: _span_with does that). With `whitener` (geometry.Whitener; pc_space spike_whitened) the
    PCs are chosen in the spike-whitened space (u whitened too) and mapped back by the inverse whitener to the raw
    displacements they stand for. Absolute rank cutoff: exactly collinear centroids leave only rounding noise off u,
    which a cutoff relative to the first singular value would let into the span."""
    A = M - M.mean(0)
    uu = u
    if whitener is not None:
        A = geometry.apply_whitener(A, whitener)
        uu = geometry.apply_whitener(u[None], whitener)[0]
        uu = uu / np.linalg.norm(uu)
    off = A - np.outer(A @ uu, uu)
    _, s, Vt = np.linalg.svd(off, full_matrices=False)
    rank = int(np.sum(s > 1e-8 * float(np.linalg.norm(A))))
    V = Vt[: max(0, min(k, rank))]
    if whitener is not None and len(V):
        V = geometry.apply_whitener(V, geometry.Whitener(V=whitener.V, f=1.0 / whitener.f))
    return V


def _rms(K: np.ndarray) -> float:
    """RMS over levels of the norm of a level's off-line coordinates: the curve's off-line excursion."""
    return float(np.sqrt(np.mean((K**2).sum(1)))) if K.size else 0.0


def _crossfit_knots(
    X: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    P: np.ndarray,
    *,
    clusters: np.ndarray,
    groups: np.ndarray | None,
    nuisance: np.ndarray | None,
    whitener: Any,
    half_k: str,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cross-fitted knots (L, len(P)) on the full-data off-line basis P and a record of how they were made.

    The rows split into two halves by cluster (geometry._draw_halves: clusters nested in levels split within each
    level, clusters spanning levels, as twinned bases do, split as wholes; every level in both halves). Each half
    chooses its own off-line basis Q (orthonormal, ⊥ u; its number of PCs by the noise rule on that half,
    geometry.offline_rank with its clusters, clipped to 1..len(P), when half_k is "noise", else len(P)), and the OTHER
    half's centred centroids are projected on it: knots = the mean of (M_B - mean_B) Q_A^T Q_A and (M_A - mean_A)
    Q_B^T Q_B, read on P. Noise in a half's centroids is independent of the basis it is projected on, so it adds
    variance but no excursion, whereas in-sample coordinates keep the noise the basis was chosen to capture.
    Projectors make the halves' signs, order and number of PCs irrelevant (sign alignment is the special case of
    matching bases)."""
    design = geometry._design(q, clusters)
    h = geometry._draw_halves(design, np.ones(design.J), np.random.default_rng(seed))[design.ii]
    rec: dict[str, Any] = {"half_k": "noise rule per half, 1..len(P)" if half_k == "noise" else "len(P)"}
    parts = []
    for side, name in ((1, "A"), (-1, "B")):
        m = h == side
        _, Mh, _ = adjusted_centroids(X[m], q[m], None if groups is None else groups[m],
                                      None if nuisance is None else nuisance[m])  # fmt: skip
        k, n_above = len(P), None
        if half_k == "noise":
            Xr, ur = X[m], u
            if whitener is not None:
                Xr, ur = geometry.apply_whitener(Xr, whitener), geometry.apply_whitener(u[None], whitener)[0]
            try:
                n_above = int(geometry.offline_rank(Xr, q[m], clusters[m], ur, seed=seed)["n_above"])
                k = max(1, min(n_above, len(P)))
            except ValueError as e:  # too few clusters per level in the half for split-half noise: len(P) PCs
                rec.setdefault("notes", []).append(f"half {name}: the noise rule failed ({e}); {len(P)} PCs")
        Q = _span_with(u, _offline_dirs(Mh, u, k, whitener))[1:]
        parts.append((Mh - Mh.mean(0), Q, k, n_above, int(np.unique(clusters[m]).size)))
    (Ma, Qa, ka, na, ca), (Mb, Qb, kb, nb, cb) = parts
    K = 0.5 * ((Mb @ Qa.T) @ Qa + (Ma @ Qb.T) @ Qb)
    rec.update(k_halves=[ka, kb], n_above_halves=[na, nb], clusters_halves=[ca, cb])
    return K @ P.T, rec


def fit(
    acts: ArrayLike,
    levels: ArrayLike,
    *,
    k_pca: int = 3,
    ref_mask: ArrayLike | None = None,
    n_act_pcs: int = 50,
    seed: int = 0,
    direction: str = "slope",
    curve: str = "crossfit",
    clusters: ArrayLike | None = None,
    groups: Sequence[Any] | np.ndarray | None = None,
    nuisance: ArrayLike | None = None,
    whitener: Any = None,
    half_k: str = "noise",
) -> Fit:
    """Fit all arms on training rows; rows in ref_mask only set the reference point (default: lowest-level centroid).
    clusters, groups and nuisance are per row (ref rows included, ignored there).

    Centroids: adjusted_centroids (plain level means without `groups` / `nuisance`; with them, base or stratum fixed
    effects and nuisance covariates removed). direction u (DIRECTIONS): "slope", the least-squares slope of the
    centroids on the level value weighted by rows per level, or "median_dom", the median-split difference of means (Im &
    Li); info cos_slope_median_dom reports the cosine between the two. steps s_l = (mu_l - mean)·u, one per training
    level (PCHIP between them). pca = the curve's span [u, top k_pca - 1 PCs of the centred centroids with u projected
    out] (k_pca counts u; fewer rows when the centroids span fewer directions); `whitener` (pc_space spike_whitened):
    those PCs chosen in the spike-whitened space, mapped back and orthonormalised against u (edits stay raw). knots
    (CURVE_FITS): "crossfit" (_crossfit_knots, halves by `clusters`, else by row; half_k "noise": each half's PCs
    counted by the noise rule, "fixed": len(pca) - 1) or "insample" (the full-data centroids' own coordinates); a split
    that cannot put every level in both halves falls back to in-sample knots, noted in info. info: the rules used, the
    cosine of the two directions, the off-line excursion (RMS norm) of the knots and of the in-sample knots, the halves.
    norms: the mean row norm per training level and overall (norm_fn). act_pcs = top n_act_pcs PCs of the training rows
    (for the random control; seed for the randomized SVD and the halves)."""
    from sklearn.utils.extmath import randomized_svd

    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if curve not in CURVE_FITS:
        raise ValueError(f"curve must be one of {CURVE_FITS}, got {curve!r}")
    X = np.asarray(acts, float)
    q = np.asarray(levels, float)
    if X.ndim != 2 or q.shape != (len(X),):
        raise ValueError(f"acts must be (n, d) and levels (n,), got {X.shape!r} and {q.shape!r}")
    ref_rows = np.zeros(len(X), bool) if ref_mask is None else np.asarray(ref_mask, bool)
    use = ~ref_rows
    Xu, qu = X[use], q[use]
    gu = None if groups is None else np.asarray(groups, object)[use]
    zu = None if nuisance is None else np.asarray(nuisance, float).reshape(len(X), -1)[use]
    cu = np.arange(len(Xu)) if clusters is None else np.asarray(clusters)[use]
    adjust_note = None
    try:
        lv, M, counts = adjusted_centroids(Xu, qu, gu, zu)
    except Unidentified as e:  # recorded: plain means, and no adjustment in the halves either
        adjust_note, gu, zu = f"plain means: {e}", None, None
        lv, M, counts = adjusted_centroids(Xu, qu)
    if len(lv) < 2:
        raise ValueError(f"need at least 2 training levels, got {len(lv)}")
    mean = M.mean(0)
    dirs = _directions(lv, M, counts.astype(float))
    u = dirs[direction]
    span = _span_with(u, _offline_dirs(M, u, k_pca - 1, whitener))
    insample = (M - mean) @ span[1:].T
    knots, cf = insample, None
    if curve == "crossfit" and len(span) > 1:
        try:
            knots, cf = _crossfit_knots(Xu, qu, u, span[1:], clusters=cu, groups=gu, nuisance=zu, whitener=whitener,
                                        half_k=half_k, seed=seed)  # fmt: skip
        except ValueError as e:  # a level with < 2 clusters cannot be in both halves
            cf = {"fallback": f"in-sample knots: {e}"}
    ref = X[ref_rows].mean(0) if ref_rows.any() else M[0]
    Xc = Xu - Xu.mean(0)
    m = int(min(n_act_pcs, min(Xc.shape) - 1))
    act_pcs = randomized_svd(Xc, m, random_state=seed)[2] if m > 0 else np.empty((0, X.shape[1]))
    rn = np.linalg.norm(Xu, axis=1)
    info = {
        "direction": direction,
        "direction_weights": "rows per level",
        "cos_slope_median_dom": float(dirs["slope"] @ dirs["median_dom"]),
        "curve": curve if cf is None or "fallback" not in cf else "insample (fallback)",
        "crossfit": cf,
        "excursion": {"knots": _rms(knots), "insample": _rms(insample)},
        "pc_space": "raw" if whitener is None else "spike_whitened",
        "whitened_spikes": 0 if whitener is None else len(whitener.f),
        "adjusted": {
            "groups": gu is not None,
            "nuisance_columns": 0 if zu is None else zu.shape[1],
            **({"fallback": adjust_note} if adjust_note else {}),
        },
        "rows_per_level": {f"{a:g}": int(c) for a, c in zip(lv, counts, strict=True)},
    }
    return Fit(
        levels=lv,
        centroids=M,
        direction=u,
        pca=span,
        mean=mean,
        steps={float(a): float(b) for a, b in zip(lv, (M - mean) @ u, strict=True)},
        ref=ref,
        act_pcs=np.asarray(act_pcs, float),
        knots=knots,
        norms={float(a): float(rn[qu == a].mean()) for a in lv},
        norm_mean=float(rn.mean()),
        info=info,
    )


# The agreement check's pre-stated reading for the k-cut twins (family_agreement): the lower bound of the 95% bootstrap
# interval of the noise-corrected cos(u_N, u_k) must reach AGREE_THRESHOLD for "calls-left direction". Why 0.5: if u_N
# and u_k are a shared part plus family-specific parts of equal size, their cosine is the shared part's share of each
# direction's squared norm, so the bound says at least half of each family's direction is common to both. Why
# noise-corrected: estimation noise in thousands of dimensions shrinks the raw cosine toward 0 even for one shared
# direction (its expectation is the true cosine times the two estimates' reliabilities), so a rule on the raw cosine
# reads "separately" for a real calls-left code unless the directions are nearly noise-free (CPU simulation in
# DECISIONS.md). Noise still counts against agreement through the interval: a noisy fit reads "separately" (the cautious
# write-up), never "calls left". The raw cosine and its interval are reported beside it.
AGREE_THRESHOLD = 0.5
AGREE_READINGS = {True: "calls-left direction", False: "stated number and calls made coded separately"}
AGREE_NOTE = "the budget rung's write-up must say the direction may track the stated number"
AGREE_RULE = (f"lower 95% bound of the noise-corrected cos(u_N, u_k) >= {AGREE_THRESHOLD:g}: '{AGREE_READINGS[True]}'; "
              f"otherwise '{AGREE_READINGS[False]}' ({AGREE_NOTE})")  # fmt: skip


def _contrast(lv: np.ndarray, direction: str) -> np.ndarray:
    """The level contrast c (L,) whose sum_l c_l mu_l is the direction rule's vector at equal rows per level (_directions:
    slope, l - mean level; median_dom, the upper-half mean minus the lower-half mean)."""
    if direction == "slope":
        return lv - lv.mean()
    med = float(np.median(lv))
    hi, lo = lv > med, lv < med
    return hi / max(int(hi.sum()), 1) - lo / max(int(lo.sum()), 1)


def _base_contrasts(X: np.ndarray, q: np.ndarray, groups: np.ndarray, lv: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(B, d) per base: sum_l c_l (its rows' mean at level l), bases with a row at every level only. The contrast sums
    to 0, so a base's own mean (its fixed effect) cancels; with every base at every level once, the mean over bases is
    the fit's direction vector after base fixed effects (adjusted_centroids: plain means for balanced twins)."""
    out = []
    for b in dict.fromkeys(groups.tolist()):
        m = groups == b
        means = [X[m & (q == x)] for x in lv]
        if all(len(v) for v in means):
            out.append(c @ np.stack([v.mean(0) for v in means]))
    return np.array(out).reshape(len(out), X.shape[1])


def _agree_stats(VA: np.ndarray, VB: np.ndarray) -> tuple[float, float, float, float]:
    """(raw cosine, noise-corrected cosine, signal share A, signal share B) of the directions mean(VA), mean(VB). The
    mean's squared norm is |signal|^2 + its noise, whose expectation tr Cov(v_b) / B is estimated without bias by the
    spread of the per-base vectors; the two families' bases are disjoint, so their means' dot product is an unbiased
    signal dot product. corrected = mA.mB / sqrt(S_A S_B), S = |m|^2 - noise (nan when S <= 0: no signal above the noise);
    signal share = S / |m|^2 (reliability, the expected squared cosine of the estimate with its target)."""
    out = []
    for V in (VA, VB):
        m = V.mean(0)
        nm = float(m @ m)
        noise = float(((V - m) ** 2).sum()) / (len(V) * (len(V) - 1)) if len(V) > 1 else math.nan
        out.append((m, nm, nm - noise))
    (ma, na, sa), (mb, nb, sb) = out
    dot = float(ma @ mb)
    raw = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else math.nan
    corrected = dot / math.sqrt(sa * sb) if sa > 0 and sb > 0 else math.nan
    return raw, corrected, sa / na if na > 0 else math.nan, sb / nb if nb > 0 else math.nan


def _quantiles(d: list[float]) -> list[float | None]:
    """The 95% percentile interval of bootstrap draws; a nan draw (no signal above the noise) counts as the lowest
    agreement (-inf), so it lowers the bound instead of being dropped; an infinite bound is None."""
    v = np.array([-math.inf if not math.isfinite(x) else x for x in d], float)
    if len(v) < 2:
        return [None, None]
    return [float(x) if math.isfinite(x) else None for x in np.quantile(v, [0.025, 0.975])]


def family_agreement(
    acts: ArrayLike,
    levels: ArrayLike,
    groups: Sequence[Any] | np.ndarray,
    families: Sequence[Any] | np.ndarray,
    *,
    pair: tuple[str, str] = ("N", "k"),
    direction: str = "slope",
    n_boot: int = 1000,
    seed: int = 0,
    threshold: float = AGREE_THRESHOLD,
) -> dict[str, Any]:
    """Do the two twin families give one direction? u_N and u_k are the line directions (`direction`, the fit's rule) of
    each family's rows alone after base fixed effects (`groups`: each row's base; pass training-level rows): within an
    N-family base only the stated budget moves with r, within a k-family base only calls made, so one calls-left code
    gives u_N = u_k, while a stated-number code and a calls-made code on separate directions give a cosine near 0. Each
    direction is the mean over its family's bases of their own level contrasts (_base_contrasts: exactly the fit's for
    twins, every base once at every level; a base missing a level is left out and counted).

    Returns the raw cosine (both oriented toward higher levels) and the noise-corrected one (_agree_stats), each with
    a 95% percentile interval from n_boot resamples of bases within each family, the pre-stated reading (AGREE_RULE:
    the corrected cosine's lower bound against `threshold`) and, per family, its bases, rows, signal share (the
    direction estimate's reliability) and cos_pooled (the raw cosine with the pooled direction, both families' bases
    together: the primary fit's estimate without nuisance). Raises if a family has fewer than 2 complete bases."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    X = np.asarray(acts, float)
    q = np.asarray(levels, float)
    fam, g = np.asarray(families, object), np.asarray(groups, object)
    if X.ndim != 2 or q.shape != (len(X),) or fam.shape != q.shape or g.shape != q.shape:
        raise ValueError(f"acts (n, d) and levels, groups, families (n,) needed, got {X.shape!r}, {q.shape!r}, "
                         f"{g.shape!r}, {fam.shape!r}")  # fmt: skip
    lv = np.unique(q)
    c = _contrast(lv, direction)
    V: dict[str, np.ndarray] = {}
    per: dict[str, Any] = {}
    for f in pair:
        m = fam == f
        if any(x is None for x in g[m]):
            raise ValueError(f"every row of twin family {f!r} needs its base (groups)")
        V[f] = _base_contrasts(X[m], q[m], g[m], lv, c)
        n_all = len(set(g[m].tolist()))
        if len(V[f]) < 2:
            raise ValueError(f"twin family {f!r}: {len(V[f])} of {n_all} bases have a row at every level {lv.tolist()}")
        per[f] = {"bases": len(V[f]), "bases_left_out": n_all - len(V[f]), "rows": int(m.sum())}
    A, B = V[pair[0]], V[pair[1]]
    raw, corr, sa, sb = _agree_stats(A, B)
    rng = np.random.default_rng(seed)
    draws = [_agree_stats(A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))])
             for _ in range(n_boot)]  # fmt: skip
    raw_ci, corr_ci = _quantiles([d[0] for d in draws]), _quantiles([d[1] for d in draws])
    pooled = np.vstack([A, B]).mean(0)
    for f, share in zip(pair, (sa, sb), strict=True):
        uf = V[f].mean(0)
        per[f].update(signal_share=share, cos_pooled=float(uf @ pooled / (np.linalg.norm(uf) * np.linalg.norm(pooled))))
    shared = corr_ci[0] is not None and corr_ci[0] >= threshold
    why = None
    if not shared:  # descriptive: too noisy to tell, or the corrected cosine itself is low
        why = ("a family has no signal above its noise" if not math.isfinite(corr)
               else "the corrected cosine reaches the threshold, its interval does not (too noisy to tell)"
               if corr >= threshold else "the corrected cosine is below the threshold")  # fmt: skip
    return {"cos": raw, "ci": raw_ci, "cos_corrected": corr if math.isfinite(corr) else None, "ci_corrected": corr_ci,
            "ci_level": 0.95, "n_boot": n_boot, "no_signal_draws": int(sum(not math.isfinite(d[1]) for d in draws)),
            "threshold": threshold, "reading": AGREE_READINGS[shared], "note": None if shared else AGREE_NOTE,
            "why": why, "rule": AGREE_RULE, "pair": list(pair), "direction": direction,
            "levels": [float(x) for x in lv], "families": per}  # fmt: skip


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


def _pchip(lv: np.ndarray, values: list[float], x: float) -> float:
    """Shape-preserving (monotone) PCHIP through (lv, values) inside the range; beyond it, the end secant extended (as
    chord), not PCHIP's end derivative (that is 0 for saturating values and up to 3x the end secant for convex ones)."""
    if lv[0] <= x <= lv[-1]:
        return float(PchipInterpolator(lv, values)(x))
    j = 0 if x < lv[0] else len(lv) - 1
    k = 1 if j == 0 else j - 1
    return float(values[j] + (values[j] - values[k]) / (lv[j] - lv[k]) * (x - lv[j]))


def step(fit: Fit, level: float) -> float:
    """Calibrated step at any level: _pchip through the training steps (beyond the range the end secant). Shared by
    affine, random and the curve's u-coordinate."""
    return _pchip(fit.levels, [fit.steps[float(a)] for a in fit.levels], float(level))


def knots_of(fit: Fit) -> np.ndarray:
    """The curve's knots (L, k - 1): fit.knots (cross-fitted by default), else the in-sample coordinates of the
    centroids on the off-line basis (a Fit built without knots)."""
    return fit.knots if fit.knots is not None else (fit.centroids - fit.mean) @ fit.pca[1:].T


def _curve(fit: Fit, level: float) -> np.ndarray:
    """Span coordinates (k,) at any level: the line's step on u (coordinate 0: the same PCHIP as affine and line_point)
    and a natural cubic spline through the knots, the training levels' off-line coordinates (1..; knots_of)."""
    lv = fit.levels
    c0 = np.array([step(fit, level)])
    if len(fit.pca) == 1:
        return c0
    f = CubicSpline(lv, knots_of(fit), bc_type="natural")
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


def norm_at(fit: Fit, level: float | None) -> float:
    """The row norm n(level): _pchip through the training levels' mean row norms (beyond the range the end secant); the
    mean norm of every training row when the level is None (a row whose source level is unknown)."""
    if level is None:
        return fit.norm_mean
    return _pchip(fit.levels, [fit.norms[float(a)] for a in fit.levels], float(level))


def norm_fn(fit: Fit, level: float, lam: float, source: float | None = None) -> Edit:
    """The norm-matched line (affine_norm, descriptive): affine's edit toward `level` at lam, then each edited row's
    norm moved a fraction lam of the way to its target norm ||h|| n(level) / n(source) (norm_at; source None: the
    population mean norm), h' = h_aff (1 + lam (target / ||h_aff|| - 1)): at lam 1 the row has exactly that norm, at lam
    0 it is h. If "curve better" holds but this arm matches the curve, the curve's gain is magnitude."""
    u = np.asarray(fit.direction, float)
    coord = affine_coord(fit, level)
    ratio = norm_at(fit, level) / norm_at(fit, source)
    cache: dict[Any, Any] = {}

    def fn(h: Any) -> Any:
        if lam == 0:
            return h
        uu = _like(u, h, cache)
        out = h + lam * (coord - h @ uu)[..., None] * uu
        if isinstance(h, np.ndarray):
            n0, n1 = np.linalg.norm(h, axis=-1), np.linalg.norm(out, axis=-1)
            scale = np.where(n1 > 0, 1 + lam * (ratio * n0 / np.where(n1 > 0, n1, 1.0) - 1), 1.0)
        else:
            n0, n1 = h.norm(dim=-1), out.norm(dim=-1)
            scale = 1 + lam * (ratio * n0 / n1.clamp_min(1e-30) - 1)
        return out * scale[..., None]

    return fn


def pc_direction(fit: Fit, rng: int | np.random.Generator, k: int = PC_NULL_K) -> np.ndarray:
    """The random_pc null: one seeded Gaussian vector g ~ N(0, I_d), drawn in the full space and so the same for every
    fit given the seed (the two cross-fit folds take one direction, up to the difference of their PCs), projected onto
    the span of the top k activation PCs of the training rows (fit.act_pcs[:k], orthonormal), with u's part in that span
    removed, then normalised: a unit vector (d,) uniform over the part of that span orthogonal to u, an
    in-distribution, high-variance direction that is not the line's. Raises when there are no PCs or no room
    orthogonal to u."""
    P = np.asarray(fit.act_pcs[:k], float)
    if len(P) == 0:
        raise ValueError("random_pc needs the training rows' activation PCs (fit.act_pcs is empty)")
    g = np.random.default_rng(rng).standard_normal(P.shape[1])  # fold-independent: drawn before any fit's basis
    a, c = P @ np.asarray(fit.direction, float), P @ g  # u's and g's coordinates on the PCs
    if float(a @ a) > 1e-20:
        c = c - (c @ a) / (a @ a) * a  # off u: c·a = 0 makes (c @ P)·u = 0, inside the span
    v = c @ P
    norm = float(np.linalg.norm(v))
    if norm < 1e-10 * float(np.linalg.norm(g)):
        raise ValueError("no activation-PC direction orthogonal to u for random_pc")
    return v / norm


def arm_fn(fit: Fit, arm: str, level: float, lam: float, rng: int | np.random.Generator | None = None) -> Edit:
    """The edit of a λ-indexed arm steering toward `level`: affine -> project_fn(u, affine_coord(level), lam); random ->
    the same along a seeded random unit v, project_fn(v, ref·v + ref_step(level), lam) (affine's reference and step
    schedule, another direction); random_pc (RANDOM_PC) -> the same along pc_direction (a random direction in the top
    PC_NULL_K activation PCs, u projected out), compared with affine at the same KL budget (analysis reads every arm at
    the budget: KL-matched, not norm-matched); the SPAN_ARMS -> span_fn(span, their point, lam) (only the span
    coordinates move)."""
    if arm == "affine":
        return project_fn(fit.direction, affine_coord(fit, level), lam)
    if arm in ("random", RANDOM_PC):
        if rng is None:
            raise ValueError(f"the {arm} arm needs rng (an int seed or np.random.Generator)")
        v = _unit(rng, len(fit.mean)) if arm == "random" else pc_direction(fit, rng)
        return project_fn(v, float(fit.ref @ v) + ref_step(fit, level), lam)
    if arm in SPAN_ARMS:
        return span_fn(fit.pca, target(fit, arm, level), lam)
    raise ValueError(f"arm must be one of {ARMS} or {RANDOM_PC} (snap as snap_lo / snap_hi), got {arm!r}")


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
    too ('outside'); 'inside_pc8': a random direction in the top PC_NULL_K PCs (the random_pc arm's space) with the
    spans projected out (their strict intersection is usually empty: the spans can have more dimensions than 8 PCs); the
    patch test's norm-matched control."""
    g = np.random.default_rng(rng)
    _, s, Vt = np.linalg.svd(fit.centroids - fit.mean, full_matrices=False)
    span = np.linalg.qr(np.vstack([Vt[s > s[0] * 1e-10], fit.pca]).T)[0].T  # orthonormal; contains u
    P = fit.act_pcs
    if where == "inside_pc8":
        if len(P) == 0:
            raise ValueError("no activation PCs for an 'inside_pc8' direction")
        a = g.standard_normal(len(P[:PC_NULL_K])) @ P[:PC_NULL_K]
        a = a - (a @ span.T) @ span
    elif where == "inside":  # orthonormal basis of span(P) ∩ span⊥ = P^T null(span P^T)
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
        raise ValueError(f"where must be 'inside', 'inside_pc8' or 'outside', got {where!r}")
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
