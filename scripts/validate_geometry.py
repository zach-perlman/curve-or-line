"""Synthetic validation of curveline.geometry and curveline.steer (CPU only; port of the prototype's validate.py).

Activations live in d = 512: isotropic N(0, 1) noise plus 4 strong nuisance directions (std 8, 6, 5, 4), so
tr(Σ) = 653 and tr(Σ^2) = 6785. SNR = (||mu_c||^2 / L) / (tr(Σ) / d); the level explains eta^2 = SNR / (SNR + d) of
the activation variance (SNR 4 -> 0.8%). Planted cases on levels t = linspace(0, 10, L):
  (i) even line  (ii) log-spaced line  (iii) ringing from Gaussian place cells (width 1, 2, 3 or mixed 1-3)
  (iv) even line + curved confound g(p) driven by a nuisance p correlated with q (raw / residualised first /
       nuisance inside the analysis / decorrelated design)  (v) pure noise
  (vi) heterogeneous items with a non-Gaussian cloud (linear code via a latent a, plus a feature a^2)
  (vii) line + hinge (end detector at t = 0)
Sections A-D, F, G use the prototype's seeds, so full mode reproduces its tables; E evaluates the new steering arms.

    uv run python scripts/validate_geometry.py [--quick] [--jobs N] [--only main,fpr,...]

Writes cache/validation/<YYYYmmdd-HHMMSS>[_quick]/validation_results.{md,json}; never overwrites. --quick runs in
about two minutes on two cores.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelise over processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from curveline import geometry as G
from curveline import steer

D = 512
NUIS_STD = np.array([8.0, 6.0, 5.0, 4.0])
OUT_ROOT = Path(__file__).resolve().parents[1] / "cache" / "validation"

CASE_LABEL = {
    "line": "(i) even line",
    "log": "(ii) log-spaced line",
    "ring1": "(iii) ringing, width 1",
    "ring2": "(iii) ringing, width 2",
    "ring3": "(iii) ringing, width 3",
    "ringmix": "(iii) ringing, widths 1-3",
    "confound_raw": "(iv) line + curved confound, raw",
    "confound_residfirst": "(iv) ... residualised first, then analysed",
    "confound_resid": "(iv) ... nuisance regressed out inside the analysis",
    "confound_decor": "(iv) ... decorrelated design",
    "noise": "(v) pure noise",
    "hetero": "(vi) hetero items, non-Gaussian",
    "hinge": "(vii) line + end hinge",
}
CASE_TRUTH = {
    "line": "line",
    "log": "line",
    "ring1": "curved",
    "ring2": "curved",
    "ring3": "curved",
    "ringmix": "curved",
    "confound_raw": "line*",
    "confound_residfirst": "line",
    "confound_resid": "line",
    "confound_decor": "line",
    "noise": "no structure",
    "hetero": "line**",
    "hinge": "line+hinge",
}


# =====================================================================================================================
# Synthetic data
# =====================================================================================================================


def tr_sigma(d: int = D) -> float:
    """tr(Σ) of the synthetic noise."""
    return float(d + (NUIS_STD**2).sum())


def tr_sigma_sq(d: int = D) -> float:
    """tr(Σ^2) of the synthetic noise."""
    return float(d + (NUIS_STD**4).sum())


def basis(rng: np.random.Generator, k: int, d: int = D) -> np.ndarray:
    """k random orthonormal directions in R^d (rows)."""
    return np.linalg.qr(rng.standard_normal((d, k)))[0].T


def place_cells(t: np.ndarray, rng: np.random.Generator, widths: float | np.ndarray, d: int = D) -> np.ndarray:
    """Centroids from Gaussian-bump features tiling [-3, 13] every 0.5 levels (Gurnee-style ringing)."""
    c = np.arange(-3, 13.01, 0.5)
    w = np.broadcast_to(np.asarray(widths, float), c.shape)
    F = np.exp(-((t[:, None] - c[None]) ** 2) / (2 * w[None] ** 2))
    return F @ rng.standard_normal((len(c), d))


def shape_centroids(kind: str, t: np.ndarray, rng: np.random.Generator, d: int = D) -> np.ndarray:
    """Noise-free centroids (L, d) of a planted shape, before SNR scaling."""
    u, v = basis(rng, 2, d)
    if kind == "line":
        return np.outer(t, u)
    if kind == "log":
        return np.outer(np.log1p(t), u)
    if kind.startswith("ring"):
        w = kind[4:]
        return place_cells(t, rng, rng.uniform(1, 3, 33) if w == "mix" else float(w), d)
    if kind.startswith("bend"):  # line + quadratic arc with true κ = int(kind[4:]) / 100
        k0 = int(kind[4:]) / 100
        a = t - t.mean()
        b = a**2 - (a**2).mean()
        return np.outer(a, u) + np.sqrt(k0 / (1 - k0) * (a @ a) / (b @ b)) * np.outer(b, v)
    if kind == "hinge":  # line + end detector, κ = 0.2 before SNR scaling
        bump = np.exp(-(t**2) / (2 * 0.5**2))
        a, bc = t - t.mean(), bump - bump.mean()
        return np.outer(t, u) + np.sqrt(0.2 / 0.8 * (a @ a) / (bc @ bc)) * np.outer(bump, v)
    if kind == "noise":
        return np.zeros((len(t), d))
    raise ValueError(f"unknown shape {kind!r}")


def scale_to_snr(M: np.ndarray, snr: float) -> np.ndarray:
    """Centre M and scale it to the given SNR."""
    Mc = M - M.mean(0)
    v = (Mc**2).sum() / len(M)
    return Mc if v == 0 else Mc * np.sqrt(snr * tr_sigma(M.shape[1]) / M.shape[1] / v)


def noise(rng: np.random.Generator, n: int, nuis: np.ndarray) -> np.ndarray:
    """n noise rows: isotropic N(0, 1) plus the strong nuisance directions."""
    return rng.standard_normal((n, nuis.shape[1])) + (rng.standard_normal((n, len(NUIS_STD))) * NUIS_STD) @ nuis


def make_dataset(case: str, L: int, n: int, snr: float, rng: np.random.Generator, d: int = D) -> dict[str, Any]:
    """dict(X, q, true_M, nuisance): q = level index 0..L-1, n rows per level, one row per item."""
    t = np.linspace(0, 10, L)
    nuis = basis(rng, len(NUIS_STD), d)
    q = np.repeat(np.arange(L), n)
    out: dict[str, Any] = {"q": q, "nuisance": None}
    if case in ("line", "log", "ring1", "ring2", "ring3", "ringmix", "bend10", "bend30", "hinge", "noise"):
        M = scale_to_snr(shape_centroids(case, t, rng, d), snr)
        out.update(X=M[q] + noise(rng, len(q), nuis), true_M=M)
    elif case.startswith("confound"):
        # line + position-helix confound g(p); p = t_q + 2 eps (corr ~0.85), or independent of q when decorrelated
        M = scale_to_snr(shape_centroids("line", t, rng, d), snr)
        cu, cv = basis(rng, 2, d)
        tq = t[rng.integers(0, L, len(q))] if case == "confound_decor" else t[q]
        p = tq + 2.0 * rng.standard_normal(len(q))
        period = 8.0
        att = np.exp(-2 * np.pi**2 * 2.0**2 / period**2)  # E[cos] attenuation
        A = np.sqrt(0.5 * (M**2).sum() / L) / att  # confound ~ half the line variance
        ang = 2 * np.pi * p / period
        X = M[q] + A * (np.cos(ang)[:, None] * cu + np.sin(ang)[:, None] * cv) + noise(rng, len(q), nuis)
        if case == "confound_residfirst":  # residualise, then analyse: not calibrated
            X = G.residualise_nuisance(X, q, p, n_knots=10)
        out.update(X=X, true_M=M, nuisance=p if case == "confound_resid" else None)
    elif case == "hetero":
        u, v = basis(rng, 2, d)
        z = (t[q] - t.mean()) / t.std()
        a = z + 1.0 * rng.standard_normal(len(q))
        X = 2.5 * a[:, None] * u + 1.86 * (a**2 - 2)[:, None] * v + noise(rng, len(q), nuis)
        out.update(X=X, true_M=None)
    else:
        raise ValueError(f"unknown case {case!r}")
    return out


def make_clustered(
    case: str, L: int, n_clusters: int, rows: int, snr: float, rng: np.random.Generator, d: int = D
) -> dict[str, Any]:
    """dict(X, q, clusters): every cluster (template) spans every level with `rows` rows per level; a cluster offset
    (std 8 in 3 directions) and a cluster-specific slope deviation (std 0.4 in 3 other directions, times the centred
    level position: the truth stays a line for case 'line') shared by the cluster's rows, plus the usual noise."""
    t = np.linspace(0, 10, L)
    nuis = basis(rng, len(NUIS_STD), d)
    M = scale_to_snr(shape_centroids(case, t, rng, d), snr)
    dirs = basis(rng, 6, d)
    cl = np.repeat(np.arange(n_clusters), L * rows)
    q = np.tile(np.repeat(np.arange(L), rows), n_clusters)
    off = (rng.standard_normal((n_clusters, 3)) * 8.0) @ dirs[:3]
    slope = (rng.standard_normal((n_clusters, 3)) * 0.4) @ dirs[3:]
    X = M[q] + off[cl] + (t[q] - t.mean())[:, None] * slope[cl] + noise(rng, len(q), nuis)
    return {"X": X, "q": q, "clusters": cl}


def true_kappa(case: str, L: int, rng: np.random.Generator) -> float:
    """Population κ of a planted shape (0 for confounded lines, nan where undefined)."""
    if case in ("noise", "hetero"):
        return float("nan")
    if case.startswith("confound"):
        return 0.0
    return G.curvature_index(shape_centroids(case, np.linspace(0, 10, L), rng))


# =====================================================================================================================
# Workers (top level so that they pickle)
# =====================================================================================================================


def _fast_run(args: tuple) -> dict[str, Any]:
    """One dataset -> fast analysis (line-null + sign-flip structure test), optionally without the lowest level."""
    case, L, n, snr, seed, n_lin, n_null = args[:7]
    do_end = args[7] if len(args) > 7 else True
    ds = make_dataset(case, L, n, snr, np.random.default_rng(seed))
    nz = ds["nuisance"]
    kw = {"n_perm": 0, "n_boot": 0, "n_line_null": n_null, "seed": seed}
    r = G.curvature_test(ds["X"], ds["q"], nuisance=nz, n_linear_null=n_lin, **kw)
    r_end = None
    if do_end:
        keep = G.drop_end_levels(ds["q"], n_low=1)
        r_end = G.curvature_test(
            ds["X"][keep], ds["q"][keep], nuisance=None if nz is None else nz[keep], n_linear_null=0, **kw
        )
    return {
        "verdict": r.verdict,
        "kappa": r.kappa,
        "naive": r.naive,
        "p_curve": r.p_curve,
        "p_tangent": r.p_tangent,
        "p_linear": r.p_linear,
        "end_verdict": None if r_end is None else r_end.verdict,
        "end_kappa": float("nan") if r_end is None else r_end.kappa,
    }


def _few_run(args: tuple) -> bool:
    """One dataset with few items per level ("items": one-row items nested in levels) or few clusters spanning every
    level ("clusters": 2 rows per cluster and level) -> called curved? (fast analysis, d = 128)."""
    kind, case, size, seed, n_null = args
    rng = np.random.default_rng(seed)
    if kind == "items":
        ds = make_dataset(case, 7, size, 16.0, rng, d=128)
        X, q, cl = ds["X"], ds["q"], None
    else:
        ds = make_clustered(case, 7, size, 2, 16.0, rng, d=128)
        X, q, cl = ds["X"], ds["q"], ds["clusters"]
    r = G.curvature_test(X, q, cl, n_perm=0, n_boot=0, n_linear_null=0, n_line_null=n_null, seed=seed)
    return r.verdict == "curved"


def _main_row(args: tuple) -> dict[str, Any]:
    """Full analysis of one representative dataset per case."""
    i, case, L, n, snr, cfg = args
    ds = make_dataset(case, L, n, snr, np.random.default_rng(1000 + i))
    nz = ds["nuisance"]
    r = G.curvature_test(
        ds["X"], ds["q"], n_perm=cfg["n_perm"], n_boot=cfg["n_boot"], n_linear_null=cfg["n_lin"], seed=i, nuisance=nz
    )
    keep = G.drop_end_levels(ds["q"], n_low=1)
    re = G.curvature_test(
        ds["X"][keep],
        ds["q"][keep],
        n_perm=0,
        n_boot=0,
        n_linear_null=0,
        seed=i,
        nuisance=None if nz is None else nz[keep],
    )
    tk = true_kappa(case, L, np.random.default_rng(1000 + i))
    if case == "confound_raw":  # population κ of the confounded centroids
        big = make_dataset(case, L, 4000, snr, np.random.default_rng(1000 + i))
        tk = G.curvature_index(G.level_centroids(big["X"], big["q"])[1])
    return {
        "case": case,
        "true_kappa": tk,
        "naive": r.naive,
        "kappa": r.kappa,
        "ci": r.kappa_ci,
        "p_struct": r.p_structure,
        "p_line": r.p_line,
        "p_curve": r.p_curve,
        "p_tan": r.p_tangent,
        "p_lin": r.p_linear,
        "probe_r2": r.probe_r2,
        "tangent": r.tangent["mean_corrected"],
        "verdict": r.verdict,
        "end_kappa": re.kappa,
        "end_verdict": re.verdict,
    }


def _whiten_run(args: tuple) -> dict[str, Any]:
    """Line / ring at low SNR, analysed raw vs with a whitener from 2000 reference (noise-only) activations."""
    case, L, n, snr, seed, n_null = args
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, L)
    nuis = basis(rng, len(NUIS_STD))
    M = scale_to_snr(shape_centroids(case, t, rng), snr)
    q = np.repeat(np.arange(L), n)
    X = M[q] + noise(rng, len(q), nuis)
    W = G.spike_whitener(noise(rng, 2000, nuis))
    kw = {"n_perm": 0, "n_boot": 0, "n_linear_null": 0, "n_line_null": n_null, "seed": seed}
    r0 = G.curvature_test(X, q, **kw)
    r1 = G.curvature_test(X, q, whitener=W, **kw)
    return {"raw": r0.verdict, "white": r1.verdict, "n_spikes": len(W.f)}


def _grouped_run(args: tuple) -> bool:
    """Items spanning several levels with a shared item effect; analysed with or without item ids."""
    seed, use_items, n_null = args
    rng = np.random.default_rng(seed)
    L = 11
    nuis = basis(rng, len(NUIS_STD))
    M = scale_to_snr(shape_centroids("line", np.linspace(0, 10, L), rng), 4.0)
    item_dir = basis(rng, 3)
    X, q, items = [], [], []
    for j in range(150):  # each item covers a random run of levels
        K = int(rng.integers(4, L + 1))
        lo = int(rng.integers(0, L - K + 1))
        lv = np.arange(lo, lo + K)
        eff = (rng.standard_normal(3) * 12.0) @ item_dir  # shared by all of the item's rows
        X.append(M[lv] + eff + noise(rng, K, nuis))
        q += list(lv)
        items += [j] * K
    r = G.curvature_test(
        np.vstack(X),
        np.array(q),
        np.array(items) if use_items else None,
        n_perm=0,
        n_boot=0,
        n_linear_null=0,
        n_line_null=n_null,
        seed=seed,
    )
    return r.verdict == "curved"


def _coord_run(args: tuple) -> dict[str, Any]:
    """Full N x k factorial with a planted code; coordinate R^2 (one-hot, spline) and the additive test."""
    code, seed, n_cell = args
    rng = np.random.default_rng(seed)
    cells = [(N, k) for N in range(3, 13) for k in range(N + 1)]
    NN = np.repeat([c[0] for c in cells], n_cell)
    kk = np.repeat([c[1] for c in cells], n_cell)
    rr = NN - kk
    B = basis(rng, 3)
    nuis = basis(rng, len(NUIS_STD))
    codes = {
        "r (log r + end bump)": lambda: np.outer(6 * np.log1p(rr), B[0]) + np.outer(8.0 * (rr == 0), B[1]),
        "e (log(1+e))": lambda: np.outer(6 * np.log1p(kk), B[0]),
        "K (log K)": lambda: np.outer(8 * np.log(NN), B[0]),
        "additive f(N)+g(k)": lambda: np.outer(6 * np.log1p(kk), B[0]) + np.outer(1.2 * NN, B[1]),
        "linear r (= additive)": lambda: np.outer(1.6 * rr, B[0]),
    }
    X = codes[code]() + noise(rng, len(NN), nuis)
    c1 = G.coordinate_r2(X, kk, NN, model="onehot", seed=seed)
    c2 = G.coordinate_r2(X, kk, NN, model="spline", seed=seed)
    av = G.additive_vs_remaining(X, NN, kk, n_null=100, seed=seed)
    return {
        "onehot": {k: c1[k]["r2_corr"] for k in "erK"},
        "spline": {k: c2[k]["r2_corr"] for k in "erK"},
        "r2_add": av["r2_additive"],
        "r2_full": av["r2_full"],
        "p": av["p"],
    }


ARMS = steer.POINTS  # target points; the affine arm is a projection edit with none (steer.arm_fn)
HELD_OUT = (1, 4, 7)  # every third interior level of L = 11 (tasks.base.split_levels(every=3, offset=1))


def _steer_run(args: tuple) -> dict[str, float]:
    """Arm targets (λ = 1) at held-out levels vs the true centroids; fit on training levels only."""
    case, snr, n, seed = args
    rng = np.random.default_rng(seed)
    ds = make_dataset(case, 11, n, snr, rng)
    train = ~np.isin(ds["q"], HELD_OUT)
    f = steer.fit(ds["X"][train], ds["q"][train])
    true_M = ds["true_M"][list(HELD_OUT)]
    return {a: steer.geometric_error(f, a, HELD_OUT, true_M, rng=seed) for a in ARMS}


def _struct_run(args: tuple) -> tuple[bool, bool, bool]:
    """Pure noise: structure-test rejections (sign flip vs 199 shuffled labels) and 'curved' calls."""
    L, seed, n_null = args
    ds = make_dataset("noise", L, 100, 0.0, np.random.default_rng(seed))
    kw = {"n_boot": 0, "n_linear_null": 0, "n_line_null": n_null, "seed": seed}
    r0 = G.curvature_test(ds["X"], ds["q"], n_perm=0, **kw)
    r1 = G.curvature_test(ds["X"], ds["q"], n_perm=199, **kw)
    return r0.p_structure < 0.05, r1.p_structure < 0.05, r1.verdict == "curved"


# =====================================================================================================================
# Experiments
# =====================================================================================================================


def pmap(fn: Callable[[Any], Any], args: Sequence[Any], jobs: int) -> list[Any]:
    """map over processes (serial for jobs <= 1)."""
    if jobs <= 1:
        return [fn(a) for a in args]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(fn, args, chunksize=max(1, len(args) // (4 * jobs))))


def fmt(x: Any, nd: int = 3) -> str:
    """Number for a table; nan for missing."""
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


Log = Callable[[str], None]


def exp_main(cfg: dict[str, Any], log: Log) -> dict[str, Any]:
    """A: one representative dataset per case (full analysis), A2: rates over datasets, A3: linear-score null."""
    L, n, snr = 11, 100, 4.0
    cases = list(CASE_LABEL)
    log(f"\n## A. Planted cases (L={L}, n={n} items/level, SNR={snr}, d={D})\n")
    rows = pmap(_main_row, [(i, c, L, n, snr, cfg) for i, c in enumerate(cases)], cfg["jobs"])
    log(
        "| case | truth | true kappa | naive kappa | corrected kappa [95% CI] | tangent cos (corr.) | p struct "
        "| p curve (line-null) | p linear-score null (probe R2) | verdict | kappa w/o lowest level |"
    )
    log("|---|---|---|---|---|---|---|---|---|---|---|")
    for w in rows:
        log(
            f"| {CASE_LABEL[w['case']]} | {CASE_TRUTH[w['case']]} | {fmt(w['true_kappa'], 2)} | {fmt(w['naive'], 2)} "
            f"| {fmt(w['kappa'], 2)} [{fmt(w['ci'][0], 2)}, {fmt(w['ci'][1], 2)}] | {fmt(w['tangent'], 2)} "
            f"| {w['p_struct']:.3f} | {w['p_curve']:.3f} | {w['p_lin']:.3f} ({w['probe_r2']:.2f}) "
            f"| **{w['verdict']}** | {fmt(w['end_kappa'], 2)} ({w['end_verdict']}) |"
        )
    log(
        "\n`*` the confounded centroids really are curved; the curvature belongs to the nuisance. `**` centroids "
        "really bend, but no more than for a linearly-decodable score (not specific to q)."
    )
    reps = cfg["reps_rates"]
    log(
        f"\n### A2. Classification rates over {reps} datasets per case (fast analysis: line-null + sign-flip "
        "structure test, no linear-score null)\n"
    )
    log(
        "| case | P(no structure) | P(unresolved) | P(line) | P(curved) | P(tangent test p<.05) "
        "| mean corrected kappa (sd) | mean naive kappa | P(curved) w/o lowest level |"
    )
    log("|---|---|---|---|---|---|---|---|---|")
    rates = {}
    for i, case in enumerate(cases):
        res = pmap(
            _fast_run, [(case, L, n, snr, 50_000 + 1000 * i + s, 0, cfg["n_null"]) for s in range(reps)], cfg["jobs"]
        )
        v = np.array([x["verdict"] for x in res])
        ve = np.array([x["end_verdict"] for x in res])
        k = np.array([x["kappa"] for x in res])
        pt = np.array([x["p_tangent"] for x in res])
        rr = {
            "none": np.mean(v == "no structure"),
            "unres": np.mean(v == "unresolved"),
            "line": np.mean(v == "line"),
            "curved": np.mean(v == "curved"),
            "tan": np.mean(np.where(np.isnan(pt), 1, pt) < 0.05),
            "kappa": np.nanmean(k) if np.any(np.isfinite(k)) else float("nan"),
            "kappa_sd": np.nanstd(k) if np.any(np.isfinite(k)) else float("nan"),
            "naive": np.mean([x["naive"] for x in res]),
            "end_curved": np.mean(ve == "curved"),
        }
        rates[case] = rr
        kstr = "undefined (no signal)" if np.mean(np.isnan(k)) > 0.5 else f"{rr['kappa']:.3f} ({rr['kappa_sd']:.3f})"
        log(
            f"| {CASE_LABEL[case]} | {rr['none']:.2f} | {rr['unres']:.2f} | {rr['line']:.2f} | {rr['curved']:.2f} "
            f"| {rr['tan']:.2f} | {kstr} | {rr['naive']:.2f} | {rr['end_curved']:.2f} |"
        )
    reps_l = cfg["reps_linear"]
    log(f"\n### A3. Linear-score null ({reps_l} datasets per case, {cfg['n_lin_rates']} pseudo-label draws each)\n")
    log("| case | P(curved), line-null only | P(curved), line-null AND linear-score null |")
    log("|---|---|---|")
    linear = {}
    for i, case in enumerate(["line", "ring2", "ring3", "hetero"]):
        args = [
            (case, L, n, snr, 90_000 + 1000 * i + s, cfg["n_lin_rates"], cfg["n_null"], False) for s in range(reps_l)
        ]
        res = pmap(_fast_run, args, cfg["jobs"])
        a = np.mean([(x["p_curve"] < 0.05) and x["verdict"] != "no structure" for x in res])
        b = np.mean([x["verdict"] == "curved" for x in res])
        linear[case] = (a, b)
        log(f"| {CASE_LABEL[case]} | {a:.2f} | {b:.2f} |")
    return {"rows": rows, "rates": rates, "linear": linear}


def exp_fpr(cfg: dict[str, Any], log: Log) -> list[dict[str, Any]]:
    """B: false-positive rate of 'curved' for lines, noise and the confound designs."""
    reps = cfg["reps_fpr"]
    log(f"\n## B. False-positive rates ({reps} datasets per cell, n=100 items/level, alpha=0.05)\n")
    log(
        "'curved' = structure detected AND leading direction resolved AND line-null p < .05. Naive rule for "
        "comparison: call 'curved' if naive kappa > 0.1.\n"
    )
    log("| case | L | SNR | P(called curved) | P(naive kappa > 0.1) | mean naive kappa | mean corrected kappa |")
    log("|---|---|---|---|---|---|---|")
    out = []
    for j, (case, L, snr) in enumerate(cfg["fpr_grid"]):
        args = [(case, L, 100, snr, 200_000 + 1000 * j + s, 0, cfg["n_null"], False) for s in range(reps)]
        res = pmap(_fast_run, args, cfg["jobs"])
        fp = float(np.mean([x["verdict"] == "curved" for x in res]))
        nv = np.array([x["naive"] for x in res])
        ks = np.array([x["kappa"] for x in res])
        kc = float("nan") if np.mean(np.isnan(ks)) > 0.5 else float(np.nanmean(ks))
        out.append({"case": case, "L": L, "snr": snr, "fpr": fp, "naive_fpr": np.mean(nv > 0.1), "kappa": kc})
        se = np.sqrt(max(fp * (1 - fp), 0.05 * 0.95) / reps)
        log(
            f"| {CASE_LABEL[case]} | {L} | {snr:g} | {fp:.3f} (se {se:.3f}) | {np.mean(nv > 0.1):.2f} "
            f"| {nv.mean():.2f} | {fmt(kc)} |"
        )
    log("\n(For (iv) raw and residualised-first, 'P(called curved)' is the rate at which the confound fools the test.)")
    return out


def exp_few(cfg: dict[str, Any], log: Log) -> list[dict[str, Any]]:
    """B4: 'curved' on a planted line (FPR) and arc (power) with few items or clusters per level (review 5)."""
    reps = cfg["reps_few"]
    log(f"\n## B4. Few items or clusters per level ({reps} datasets per cell, L=7, d=128, SNR=16, alpha=0.05)\n")
    log(
        "items: one-row items nested in levels; clusters: every cluster spans every level (2 rows per level), with a "
        "shared offset and slope deviation (make_clustered). Planted line: P(curved) is the false-positive rate; "
        "planted arc (bend30, true kappa 0.3): power. The line-null re-estimates the noise correction per replicate.\n"
    )
    log("| design | n | P(curved), line (FPR) | P(curved), arc (power) |")
    log("|---|---|---|---|")
    out = []
    for j, (kind, size) in enumerate(cfg["few_grid"]):
        rates = []
        for case in ("line", "bend30"):
            args = [(kind, case, size, 1_000_000 + 10_000 * j + s, cfg["n_null"]) for s in range(reps)]
            rates.append(float(np.mean(pmap(_few_run, args, cfg["jobs"]))))
        out.append({"design": kind, "n": size, "fpr": rates[0], "power": rates[1]})
        se = np.sqrt(max(rates[0] * (1 - rates[0]), 0.05 * 0.95) / reps)
        label = "items / level" if kind == "items" else "clusters"
        log(f"| {label} | {size} | {rates[0]:.3f} (se {se:.3f}) | {rates[1]:.3f} |")
    return out


def exp_whiten(cfg: dict[str, Any], log: Log) -> list[dict[str, Any]]:
    """B2: whitening spiked noise directions with a whitener estimated on reference activations."""
    reps = cfg["reps_whiten"]
    log(f"\n## B2. Whitening strong noise directions with a REFERENCE set ({reps} datasets per cell)\n")
    log(
        "Whitener = spike_whitener(2000 noise-only activations from 'other prompts'); tests run in the whitened space "
        "(an invertible linear map, so lines stay lines).\n"
    )
    log("| case | SNR | raw: P(curved) | raw: P(unresolved) | whitened: P(curved) | whitened: P(unresolved) |")
    log("|---|---|---|---|---|---|")
    out = []
    for j, (case, snr) in enumerate([("line", 0.5), ("line", 1.0), ("ring2", 0.5), ("ring2", 1.0)]):
        args = [(case, 11, 100, snr, 300_000 + 1000 * j + s, cfg["n_null"]) for s in range(reps)]
        res = pmap(_whiten_run, args, cfg["jobs"])
        a = [float(np.mean([x[k] == "curved" for x in res])) for k in ("raw", "white")]
        b = [float(np.mean([x[k] == "unresolved" for x in res])) for k in ("raw", "white")]
        out.append({"case": case, "snr": snr, "raw": a[0], "white": a[1], "raw_unres": b[0], "white_unres": b[1]})
        log(f"| {CASE_LABEL[case]} | {snr:g} | {a[0]:.2f} | {b[0]:.2f} | {a[1]:.2f} | {b[1]:.2f} |")
    return out


def exp_grouped(cfg: dict[str, Any], log: Log) -> dict[str, float]:
    """B3: items spanning several levels; item-level vs row-level resampling."""
    reps = cfg["reps_grouped"]
    log(f"\n## B3. Items spanning several levels with a shared item effect ({reps} datasets)\n")
    log(
        "150 prompts, each covering a random run of 4-11 consecutive levels, item effect std 12 in 3 directions, "
        "planted even line (SNR 4).\n"
    )
    a = float(np.mean(pmap(_grouped_run, [(400_000 + s, True, cfg["n_null"]) for s in range(reps)], cfg["jobs"])))
    b = float(np.mean(pmap(_grouped_run, [(400_000 + s, False, cfg["n_null"]) for s in range(reps)], cfg["jobs"])))
    log(
        f"| resampling unit | P(called curved) |\n|---|---|\n| item (clusters given) | {a:.3f} |\n"
        f"| row (clusters ignored) | {b:.3f} |"
    )
    return {"item": a, "row": b}


def exp_power(cfg: dict[str, Any], log: Log) -> list[dict[str, Any]]:
    """C: items per level for 80% power, simulated and from predict_items_per_level."""
    reps, ns = cfg["reps_power"], cfg["power_ns"]
    log(f"\n## C. Power: items per level needed to call 'curved' ({reps} datasets per cell)\n")
    log(
        "Detection = verdict 'curved' (Euclidean metric, no whitening). n80 = items/level for 80% power "
        "(log-interpolated; '>' = not reached). Formula = predict_items_per_level() with the true off-line variance.\n"
    )
    log(
        "| shape | L | true kappa | SNR | eta^2 | power at n = "
        + ", ".join(map(str, ns))
        + " | n80 (sim) | n80 (formula) |"
    )
    log("|---|---|---|---|---|---|---|---|")
    out = []
    for si, shape in enumerate(cfg["power_shapes"]):
        for L in cfg["power_L"]:
            k0 = G.curvature_index(shape_centroids(shape, np.linspace(0, 10, L), np.random.default_rng(7)))
            for snr in cfg["power_snrs"]:
                pw: list[float] = []
                for ni, n in enumerate(ns):
                    if pw and pw[-1] >= 0.95:  # saturated: skip larger n
                        pw.append(1.0)
                        continue
                    base = 500_000 + 100_000 * si + 10_000 * ni + 1000 * L + int(10 * snr) * 7
                    args = [(shape, L, n, snr, base + s, 0, cfg["n_null"], False) for s in range(reps)]
                    pw.append(float(np.mean([x["verdict"] == "curved" for x in pmap(_fast_run, args, cfg["jobs"])])))
                p = np.array(pw)
                n80 = float("nan")
                above = np.flatnonzero(p >= 0.8)
                if len(above):
                    j = int(above[0])
                    if j == 0:
                        n80 = float(ns[0])
                    else:
                        x0, x1 = np.log(ns[j - 1]), np.log(ns[j])
                        n80 = float(np.exp(x0 + (0.8 - p[j - 1]) / (p[j] - p[j - 1]) * (x1 - x0)))
                pred = G.predict_items_per_level(
                    k0 * L * snr * tr_sigma() / D, tr_sigma_sq(), L, sigma2_signal=tr_sigma() / D
                )
                eta2 = snr / (snr + D)
                out.append(
                    {"shape": shape, "L": L, "true_kappa": k0, "snr": snr, "power": pw, "n80": n80, "pred": pred}
                )
                n80s = f">{ns[-1]}" if np.isnan(n80) else f"{n80:.0f}"
                log(
                    f"| {shape} | {L} | {k0:.2f} | {snr:g} | {100 * eta2:.2f}% | "
                    + ", ".join(f"{x:.2f}" for x in pw)
                    + f" | {n80s} | {pred:.0f} |"
                )
    return out


def exp_coord(cfg: dict[str, Any], log: Log) -> dict[str, Any]:
    """D: which coordinate (e, r, K) is encoded, and the additive f(N) + g(k) vs r test."""
    reps = cfg["reps_coord"]
    log(
        "\n## D. Which coordinate? (e = calls made k, K = budget N, r = N - k; full N x k factorial N=3..12, "
        f"k=0..N, 12 items/cell; {reps} datasets per code)\n"
    )
    log(
        "Noise-corrected leave-one-cell-out R^2 of cell centroids from a function of e, r or K alone; additive test = "
        "does one-hot(r) improve on one-hot(N) + one-hot(k)?\n"
    )
    log(
        "| planted code | onehot R2 e / r / K | spline R2 e / r / K | R2 additive | R2 additive + r "
        "| P(additive test p < .05) |"
    )
    log("|---|---|---|---|---|---|")
    out = {}
    codes = ["r (log r + end bump)", "e (log(1+e))", "K (log K)", "additive f(N)+g(k)", "linear r (= additive)"]
    for ci, code in enumerate(codes):
        res = pmap(_coord_run, [(code, 600_000 + 1000 * ci + s, 12) for s in range(reps)], cfg["jobs"])
        oh = {k: float(np.mean([x["onehot"][k] for x in res])) for k in "erK"}
        spl = {k: float(np.mean([x["spline"][k] for x in res])) for k in "erK"}
        ra, rf = float(np.mean([x["r2_add"] for x in res])), float(np.mean([x["r2_full"] for x in res]))
        pr = float(np.mean([x["p"] < 0.05 for x in res]))
        out[code] = {"onehot": oh, "spline": spl, "r2_add": ra, "r2_full": rf, "p_rate": pr}
        log(
            f"| {code} | {oh['e']:.2f} / {oh['r']:.2f} / {oh['K']:.2f} | {spl['e']:.2f} / {spl['r']:.2f} / "
            f"{spl['K']:.2f} | {ra:.2f} | {rf:.2f} | {pr:.2f} |"
        )
    log(
        "\nA code linear in r is exactly additive (bN - bk): the additive test cannot (and should not) flag it; the "
        "coordinate R^2 (r alone vs e alone vs K alone) still identifies it."
    )
    return out


def exp_steer(cfg: dict[str, Any], log: Log) -> list[dict[str, Any]]:
    """E: the steering arms' targets at held-out levels (new arms; not comparable with the prototype's section E)."""
    reps = cfg["reps_steer"]
    log(
        f"\n## E. Steering arms at held-out levels (L=11, levels {list(HELD_OUT)} held out, n=300 items/level, "
        f"{reps} datasets per case)\n"
    )
    log(
        "steer.fit on training levels only (difference-of-means direction, per-level steps with monotone PCHIP "
        "interpolation, natural cubic spline through the centroids on 3 PCs, random arm at the RMS step). "
        "Error = sum_h ||target(h) - mu(h)||^2 / sum_h mean_q ||mu(h) - c_q||^2 against the TRUE centroids "
        "(lambda = 1; lower is better).\n"
    )
    log("| case | SNR | " + " | ".join(ARMS) + " | P(curve < line_point) |")
    log("|---|---|" + "---|" * (len(ARMS) + 1))
    out = []
    cases = [("line", 16.0), ("log", 16.0), ("hinge", 16.0), ("ring2", 16.0), ("ringmix", 16.0), ("ring2", 4.0)]
    for ci, (case, snr) in enumerate(cases):
        res = pmap(_steer_run, [(case, snr, 300, 700_000 + 1000 * ci + s) for s in range(reps)], cfg["jobs"])
        m = {a: float(np.mean([x[a] for x in res])) for a in ARMS}
        win = float(np.mean([x["curve"] < x["line_point"] for x in res]))
        out.append({"case": case, "snr": snr, **m, "p_curve_wins": win})
        best = min(ARMS, key=lambda a: m[a])
        cells = " | ".join(f"**{m[a]:.3f}**" if a == best else f"{m[a]:.3f}" for a in ARMS)
        log(f"| {CASE_LABEL[case]} | {snr:g} | {cells} | {win:.2f} |")
    return out


def exp_tangent(cfg: dict[str, Any], log: Log) -> dict[str, Any]:
    """F: noise-corrected tangent-cosine profiles at high SNR (descriptive)."""
    reps = cfg["reps_tangent"]
    log(
        f"\n## F. Tangent-cosine profiles (noise-corrected), L=11, n=300 items/level, SNR=16, mean over {reps} datasets\n"
    )
    log("cos(t_i, t_j) pooled over pairs with |i-j| = lag (nan lags skipped in the mean).\n")
    log("| case | " + " | ".join(f"lag {k}" for k in range(1, 10)) + " | pooled | P(tangent test p<.05) |")
    log("|---|" + "---|" * 11)
    out = {}
    for ci, case in enumerate(["line", "log", "hinge", "ring3", "ring2", "ring1"]):
        profs, pooled, sig = [], [], []
        for s in range(reps):
            ds = make_dataset(case, 11, 300, 16.0, np.random.default_rng(800_000 + 1000 * ci + s))
            r = G.curvature_test(
                ds["X"], ds["q"], n_perm=0, n_boot=0, n_linear_null=0, n_line_null=cfg["n_null"], seed=s
            )
            profs.append(r.tangent["corrected"])
            pooled.append(r.tangent["mean_corrected"])
            sig.append(np.nan_to_num(r.p_tangent, nan=1.0) < 0.05)
        pr = np.nanmean(np.array(profs), 0)
        out[case] = {"profile": pr.tolist(), "pooled": float(np.nanmean(pooled)), "p_rate": float(np.mean(sig))}
        log(
            f"| {CASE_LABEL[case]} | "
            + " | ".join(f"{x:.2f}" for x in pr)
            + f" | {np.nanmean(pooled):.2f} | {np.mean(sig):.2f} |"
        )
    return out


def exp_structure(cfg: dict[str, Any], log: Log) -> dict[str, Any]:
    """G: structure-test calibration on pure noise."""
    reps = cfg["reps_struct"]
    log(f"\n## G. Structure test on pure noise ({reps} datasets per L, n=100 items/level)\n")
    log("| L | P(p<.05), sign-flip null (n_perm=0) | P(p<.05), shuffled-label null (199 perms) | P(verdict curved) |")
    log("|---|---|---|---|")
    out = {}
    for L in (11, 5):
        args = [(L, 900_000 + 1000 * L + s, cfg["n_null"]) for s in range(reps)]
        res = np.array(pmap(_struct_run, args, cfg["jobs"]))
        out[L] = res.mean(0).tolist()
        log(f"| {L} | {res[:, 0].mean():.3f} | {res[:, 1].mean():.3f} | {res[:, 2].mean():.3f} |")
    return out


FULL: dict[str, Any] = {
    "n_perm": 200,
    "n_boot": 200,
    "n_lin": 100,
    "n_null": 200,
    "reps_rates": 100,
    "reps_linear": 40,
    "n_lin_rates": 40,
    "reps_fpr": 200,
    "fpr_grid": [(c, L, s) for c in ("line", "log") for L in (11, 5) for s in (1.0, 4.0, 16.0)]
    + [("noise", 11, 0.0), ("noise", 5, 0.0)]
    + [(c, 11, 4.0) for c in ("confound_raw", "confound_residfirst", "confound_resid", "confound_decor")],
    "reps_few": 300,
    "few_grid": [(k, n) for k, ns in (("items", (3, 6, 20)), ("clusters", (6, 12, 22, 60))) for n in ns],
    "reps_whiten": 150,
    "reps_grouped": 150,
    "reps_power": 30,
    "power_ns": [10, 20, 40, 80, 160, 320],
    "power_snrs": [0.5, 1.0, 2.0, 4.0],
    "power_shapes": ["ring2", "bend10"],
    "power_L": [11, 5],
    "reps_coord": 20,
    "reps_steer": 10,
    "reps_tangent": 20,
    "reps_struct": 300,
}
QUICK: dict[str, Any] = {
    **FULL,
    "n_perm": 30,
    "n_boot": 30,
    "n_lin": 20,
    "n_null": 100,
    "reps_rates": 4,
    "reps_linear": 4,
    "n_lin_rates": 20,
    "reps_fpr": 8,
    "fpr_grid": [("line", 11, 4.0), ("log", 5, 4.0), ("noise", 11, 0.0)]
    + [(c, 11, 4.0) for c in ("confound_raw", "confound_residfirst", "confound_resid")],
    "reps_few": 8,
    "few_grid": [("items", 3), ("clusters", 6), ("clusters", 22)],
    "reps_whiten": 8,
    "reps_grouped": 8,
    "reps_power": 6,
    "power_ns": [20, 80],
    "power_snrs": [4.0],
    "power_shapes": ["ring2"],
    "power_L": [11],
    "reps_coord": 2,
    "reps_steer": 3,
    "reps_tangent": 2,
    "reps_struct": 16,
}
EXPERIMENTS: dict[str, Callable[[dict[str, Any], Log], Any]] = {
    "main": exp_main,
    "fpr": exp_fpr,
    "few": exp_few,
    "whiten": exp_whiten,
    "grouped": exp_grouped,
    "power": exp_power,
    "coord": exp_coord,
    "steer": exp_steer,
    "tangent": exp_tangent,
    "structure": exp_structure,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="few repetitions (about two minutes on two cores)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ",".join(EXPERIMENTS))
    args = ap.parse_args()
    only = [s for s in args.only.split(",") if s]
    unknown = set(only) - set(EXPERIMENTS)
    assert not unknown, f"unknown sections {sorted(unknown)}; choose from {list(EXPERIMENTS)}"
    cfg = {**(QUICK if args.quick else FULL), "jobs": args.jobs}
    out_dir = OUT_ROOT / (time.strftime("%Y%m%d-%H%M%S") + ("_quick" if args.quick else ""))
    out_dir.mkdir(parents=True, exist_ok=False)  # runs are written once
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    log("# curveline synthetic validation" + (" (QUICK MODE)" if args.quick else ""))
    log(
        f"\nd={D}, noise = isotropic N(0,1) + nuisance stds {NUIS_STD.tolist()}; tr(Sigma)={tr_sigma():.0f}, "
        f"tr(Sigma^2)={tr_sigma_sq():.0f}. SNR = (||mu_c||^2/L)/(tr(Sigma)/d); eta^2 = SNR/(SNR+d)."
    )
    results = {}
    for name, fn in EXPERIMENTS.items():
        if only and name not in only:
            continue
        t1 = time.time()
        results[name] = fn(cfg, log)
        print(f"[{name} done in {time.time() - t1:.0f}s]", flush=True)
    log(f"\n_Total runtime {time.time() - t0:.0f} s on {cfg['jobs']} process(es)._")
    (out_dir / "validation_results.md").write_text("\n".join(lines) + "\n")
    with open(out_dir / "validation_results.json", "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
