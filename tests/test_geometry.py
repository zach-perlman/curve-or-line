"""curveline.geometry on small planted cases from the synthetic validation (CPU, deterministic).

Re-checks the prototype's headline behaviours: lines (even or log-spaced) are not called curved, ringing is, mixed
items are caught by the linear-score null, line + hinge resolves when the end level is dropped, a nuisance handled
inside the analysis is calibrated, and pure noise has no structure."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from curveline import geometry as G

D_TEST = 64  # small d keeps every analysis well under a second
FAST: dict[str, Any] = {"n_perm": 0, "n_boot": 0, "n_linear_null": 0, "n_line_null": 200}


def _validation() -> ModuleType:
    """The planted cases of scripts/validate_geometry.py (one source of synthetic data)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_geometry.py"
    spec = importlib.util.spec_from_file_location("validate_geometry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VG = _validation()


def _data(case: str, L: int, n: int, snr: float, seed: int) -> dict[str, Any]:
    return VG.make_dataset(case, L, n, snr, np.random.default_rng(seed), d=D_TEST)


def _fast(ds: dict[str, Any], seed: int, **kw: Any) -> G.Curvature:
    return G.curvature_test(ds["X"], ds["q"], nuisance=ds["nuisance"], seed=seed, **{**FAST, **kw})


def test_noise_free_shapes_give_planted_kappa() -> None:
    t = np.linspace(0, 10, 9)
    zeros = np.zeros((4, 9, D_TEST))
    for kind, k0 in [("line", 0.0), ("log", 0.0), ("bend30", 0.30)]:
        M = VG.shape_centroids(kind, t, np.random.default_rng(0), d=D_TEST)
        assert G.curvature_index(M) == pytest.approx(k0, abs=1e-9)
        assert G._curv_stats(M, zeros)["kappa"][0] == pytest.approx(k0, abs=1e-9)


def test_tangent_profile_is_one_for_a_line_and_decays_for_ringing() -> None:
    t = np.linspace(0, 10, 11)
    line = G.tangent_profile(VG.shape_centroids("line", t, np.random.default_rng(0), d=D_TEST))
    assert np.allclose(line["raw"], 1.0)
    assert line["lags"].tolist() == list(range(1, 10))
    ring = G.tangent_profile(VG.shape_centroids("ring2", t, np.random.default_rng(0), d=D_TEST))
    assert ring["raw"][3] < 0.5


@pytest.mark.parametrize("case", ["line", "log"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_lines_are_not_called_curved(case: str, seed: int) -> None:
    r = _fast(_data(case, 7, 60, 8.0, seed), seed)
    assert r.verdict == "line"
    assert abs(r.kappa) < 0.2
    assert r.naive > r.kappa  # centroid noise inflates the naive index


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ringing_is_called_curved(seed: int) -> None:
    r = _fast(_data("ring2", 11, 60, 8.0, seed), seed)
    assert r.verdict == "curved"
    assert r.kappa > 0.2


def test_pure_noise_has_no_structure() -> None:
    r = _fast(_data("noise", 7, 60, 0.0, 0), 0)
    assert r.verdict == "no structure"


@pytest.mark.parametrize("seed", [0, 1])
def test_linear_score_null_catches_mixed_items(seed: int) -> None:
    ds = _data("hetero", 11, 100, 4.0, seed)
    r = _fast(ds, seed, n_linear_null=40)
    assert r.p_curve < 0.05  # the split-half line-null alone is fooled
    assert r.p_linear > 0.05
    assert r.verdict == "line"
    assert len(r.null_linear_kappa) == 40


@pytest.mark.parametrize("seed", [0, 1])
def test_line_plus_hinge_resolves_without_the_end_level(seed: int) -> None:
    ds = _data("hinge", 11, 100, 16.0, seed)
    assert _fast(ds, seed).verdict == "curved"
    keep = G.drop_end_levels(ds["q"], n_low=1)
    assert sorted(set(ds["q"][~keep])) == [0]
    r = G.curvature_test(ds["X"][keep], ds["q"][keep], seed=seed, **FAST)
    assert r.verdict == "line"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nuisance_inside_the_analysis(seed: int) -> None:
    assert _fast(_data("confound_raw", 11, 60, 8.0, seed), seed).verdict == "curved"
    ds = _data("confound_resid", 11, 60, 8.0, seed)
    assert ds["nuisance"] is not None
    assert _fast(ds, seed).verdict == "line"


def test_items_spanning_levels_resample_as_items() -> None:
    rng = np.random.default_rng(0)
    L = 7
    M = VG.scale_to_snr(VG.shape_centroids("line", np.linspace(0, 10, L), rng, d=D_TEST), 8.0)
    nuis = VG.basis(rng, 4, D_TEST)
    item_dir = VG.basis(rng, 2, D_TEST)
    X, q, items = [], [], []
    for j in range(80):  # every item covers all levels and carries a strong shared effect
        X.append(M + (rng.standard_normal(2) * 12.0) @ item_dir + VG.noise(rng, L, nuis))
        q += list(range(L))
        items += [j] * L
    r = G.curvature_test(np.vstack(X), np.array(q), np.array(items), seed=0, n_perm=50, n_boot=20, n_line_null=200)
    assert r.verdict == "line"
    assert np.isfinite(r.kappa_ci).all()


def test_whitener_from_reference_shrinks_the_spikes() -> None:
    rng = np.random.default_rng(0)
    nuis = VG.basis(rng, 4, D_TEST)
    W = G.spike_whitener(VG.noise(rng, 2000, nuis))
    assert len(W.f) == 4
    assert np.all(W.f < 0.5)
    X = VG.noise(rng, 2000, nuis)
    var_before = ((X - X.mean(0)) @ nuis.T).var(0)
    var_after = ((G.apply_whitener(X, W) - G.apply_whitener(X, W).mean(0)) @ nuis.T).var(0)
    assert np.all(var_after < 2.0) and np.all(var_before > 10.0)
    empty = G.Whitener(V=np.empty((0, D_TEST)), f=np.empty(0))
    assert np.array_equal(G.apply_whitener(X, empty), X)


def test_whitened_test_keeps_lines_lines() -> None:
    rng = np.random.default_rng(3)
    nuis = VG.basis(rng, 4, D_TEST)
    W = G.spike_whitener(VG.noise(rng, 2000, nuis))
    ds = _data("line", 7, 60, 8.0, 1)
    r = G.curvature_test(ds["X"], ds["q"], whitener=W, seed=1, **FAST)
    assert r.verdict == "line" and r.n_whitened == 4


def test_kappa_bootstrap_ci_covers_the_planted_value() -> None:
    ds = _data("ring2", 11, 100, 8.0, 0)
    r = G.curvature_test(ds["X"], ds["q"], seed=0, n_perm=0, n_boot=60, n_linear_null=0, n_line_null=100)
    true = G.curvature_index(ds["true_M"])
    assert r.kappa_ci[0] < true < r.kappa_ci[1]


def test_analyse_returns_plain_json() -> None:
    ds = _data("ring2", 7, 40, 8.0, 0)
    rng = np.random.default_rng(1)
    reference = VG.noise(rng, 500, VG.basis(rng, 4, D_TEST))
    nuisance = rng.normal(size=len(ds["q"]))
    clusters = np.arange(len(ds["q"])) // 2  # two rows per item
    out = G.analyse(ds["X"], ds["q"], clusters, nuisance=nuisance, reference=reference, seed=0, n_null=40, n_boot=10)
    json.dumps(out, allow_nan=False)  # strict JSON: nan became None
    assert out["verdict"] in {"no structure", "unresolved", "line", "curved"}
    assert out["n_per_level"] == [40] * 7
    assert out["items_per_level"] == [20] * 7
    assert out["n_items"] == len(ds["q"]) // 2
    assert set(out["without_end"]) == {"low", "high"}
    assert len(out["kappa_ci"]) == 2 and len(out["null"]["line_kappa"]) == 40
    assert set(out["p"]) == {"structure", "line", "curve", "linear", "tangent"}
    assert len(out["tangent"]["raw"]) == 5  # lags 1..L-2
    assert np.array(out["centroids_pc"]).shape == (7, 3)
    assert out["settings"]["whitened"] and out["settings"]["nuisance"]


@pytest.mark.parametrize(("code", "flagged"), [("r", True), ("additive", False)])
def test_coordinate_r2_and_additive_test(code: str, flagged: bool) -> None:
    rng = np.random.default_rng(0)
    cells = [(N, k) for N in range(3, 13) for k in range(N + 1)]
    N = np.repeat([c[0] for c in cells], 6)
    k = np.repeat([c[1] for c in cells], 6)
    r = N - k
    B = VG.basis(rng, 3, D_TEST)
    nuis = VG.basis(rng, 4, D_TEST)
    if code == "r":  # log r plus an end detector at r = 0: needs r beyond f(N) + g(k)
        signal = np.outer(6 * np.log1p(r), B[0]) + np.outer(8.0 * (r == 0), B[1])
    else:
        signal = np.outer(6 * np.log1p(k), B[0]) + np.outer(1.2 * N, B[1])
    X = signal + VG.noise(rng, len(N), nuis)
    c = G.coordinate_r2(X, k, N, seed=0)
    av = G.additive_vs_remaining(X, N, k, n_null=100, seed=0)
    assert (av["p"] < 0.05) == flagged
    best = max("erK", key=lambda name: c[name]["r2_corr"])
    assert best == ("r" if code == "r" else "e")


def test_power_helpers() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, D_TEST))
    nm = G.noise_moments(X, np.repeat(np.arange(4), 500))
    assert nm["tr_sigma"] == pytest.approx(D_TEST, rel=0.05)
    assert nm["d_eff"] == pytest.approx(D_TEST, rel=0.1)
    n_small = G.predict_items_per_level(10.0, 6785.0, 11, sigma2_signal=1.3)
    n_big = G.predict_items_per_level(20.0, 6785.0, 11, sigma2_signal=1.3)
    assert n_big < n_small
    assert G.predict_items_per_level(0.0, 6785.0, 11) == float("inf")


def test_drop_end_levels_and_input_checks() -> None:
    q = np.array([0, 0, 1, 2, 3, 3])
    assert G.drop_end_levels(q).tolist() == [False, False, True, True, True, True]
    assert G.drop_end_levels(q, n_low=0, n_high=1).tolist() == [True, True, True, True, False, False]
    with pytest.raises(ValueError, match="at least 3 levels"):
        G.curvature_test(np.zeros((4, 3)), [0, 0, 1, 1])
    with pytest.raises(ValueError):
        G.curvature_test(np.zeros((4, 3)), [0, 1, 2, 2], clusters=[0, 1])


def _renderings(seed: int, signal: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """6 levels x 4 problems x 8 renderings: a problem effect shared by its renderings, plus a level line."""
    rng = np.random.default_rng(seed)
    lv = np.repeat(np.arange(6), 32).astype(float)
    prob = np.repeat(np.arange(24), 8)
    X = (
        signal * np.outer(lv, np.eye(20)[0])
        + rng.standard_normal((24, 20))[prob]
        + 0.2 * rng.standard_normal((192, 20))
    )
    return X, lv, prob


def test_clusters_nested_in_levels_are_resampled_whole():
    """Audit 4 Dec (months: each (start, offset) problem rendered 8 times): with the problem as the cluster, split
    halves, bootstrap and label permutations move whole problems, so problem effects are not level structure; a
    within-problem shuffle (the old auto scheme for multi-row items) would change nothing and miss real structure."""
    X, lv, prob = _renderings(0, 0.0)
    assert G._design(lv, prob).nested and not G._design(lv, np.arange(len(lv)) % 7).nested
    assert G.analyse(X, lv, np.arange(len(lv)), seed=0, n_null=99, n_boot=20)["p"]["structure"] < 0.05  # renderings
    assert G.analyse(X, lv, prob, seed=0, n_null=99, n_boot=20)["p"]["structure"] > 0.05  # problems
    X, lv, prob = _renderings(0, 3.0)
    assert G.analyse(X, lv, prob, seed=0, n_null=99, n_boot=20)["p"]["structure"] < 0.05


def _stratum_confound(seed: int, n: int = 60, L: int = 7, d: int = D_TEST) -> tuple[np.ndarray, ...]:
    """A line along u whose levels mix two strata in a U-shaped share: the stratum offset v bends the centroids."""
    rng = np.random.default_rng(seed)
    u, v = np.eye(d)[0], np.eye(d)[1]
    q = np.repeat(np.arange(L), n)
    share = 0.15 + 0.7 * ((q - (L - 1) / 2) / ((L - 1) / 2)) ** 2
    s = (rng.random(len(q)) < share).astype(int)
    X = np.outer(q, u) + 4.0 * np.outer(s, v) + rng.normal(0, 1.0, (len(q), d))
    return X, q, s


@pytest.mark.parametrize("seed", [0, 1])
def test_stratum_weights_remove_a_mix_that_bends_a_line(seed: int) -> None:
    X, q, s = _stratum_confound(seed)
    assert _fast({"X": X, "q": q, "nuisance": None}, seed).verdict == "curved"
    w = G.stratum_weights(q, s)
    for lv in np.unique(q):  # every level's weighted stratum mix is the overall one
        k = q == lv
        assert np.sum(w[k] * s[k]) / np.sum(w[k]) == pytest.approx(s.mean())
    r = G.curvature_test(X, q, weights=w, seed=seed, **FAST)
    assert r.verdict == "line"
    assert G.curvature_test(X, q, weights=np.ones(len(q)), seed=seed, **FAST).kappa == pytest.approx(
        G.curvature_test(X, q, seed=seed, **FAST).kappa
    )


def test_dense_level_sums_match_the_sparse_centroids() -> None:
    rng = np.random.default_rng(0)
    q = rng.integers(0, 5, 200)
    items = rng.integers(0, 40, 200)
    X = rng.normal(size=(200, 8))
    design = G._design(q, items)
    w = rng.random(design.J)
    C = np.stack([G._centroid_coef(design, w), rng.normal(size=200)])  # centroids, and arbitrary row coefficients
    dense = G._level_sums(design, C, X)
    for i in range(len(C)):
        A = sp.csr_matrix((C[i], (design.li, np.arange(design.N))), shape=(design.L, design.N))
        assert np.allclose(dense[i], A @ X, atol=1e-12)
    assert np.allclose(dense[0], G._centroid_rows(design, w) @ X, atol=1e-12)


def test_offline_rank_counts_bends_above_noise_only() -> None:
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(7), 50)
    items = np.arange(len(q))
    u = np.eye(D_TEST)[0]
    line = np.outer(q, u) + rng.normal(0, 1.0, (len(q), D_TEST))
    assert G.offline_rank(line, q, items, u, n_splits=30)["n_above"] == 0
    bend = line + 3.0 * np.outer(np.cos(np.pi * q / 6), np.eye(D_TEST)[1])
    r = G.offline_rank(bend, q, items, u, n_splits=30)
    assert r["n_above"] == 1 and r["signal"][0] > r["noise"] > r["signal"][1]


def test_spectrum_and_grouping_shares_on_a_planted_line() -> None:
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(7), 40)
    X = np.outer(q, np.eye(D_TEST)[0]) + rng.normal(0, 0.5, (len(q), D_TEST))
    spec = G.spectrum(X, q, np.arange(len(q)))
    assert spec["kappa_raw"] > spec["kappa"] and abs(spec["kappa"]) < 0.05 and spec["pcs_above_noise"] == 1
    w = rng.integers(0, 10, 600)
    c = rng.integers(0, 10, 600)
    keep = w >= c
    Y = np.outer((w - c)[keep], np.eye(D_TEST)[0]) + rng.normal(0, 0.3, (keep.sum(), D_TEST))  # coded by r = w - c
    g = G.grouping_shares(Y, w[keep], c[keep])
    assert g["by_r"] > 0.8 and g["by_c"] < 0.4 and g["cells"] > 40
    Z = np.outer(c[keep], np.eye(D_TEST)[0]) + rng.normal(0, 0.3, (keep.sum(), D_TEST))  # coded by c instead
    g = G.grouping_shares(Z, w[keep], c[keep])
    assert g["by_c"] > 0.8 and g["by_r"] < 0.4 and g["null_c_shuffled"] < 0.3


def test_linear_score_null_p_is_conservative_with_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _data("line", 5, 20, 8.0, 0)
    draws = iter([0.1, np.nan, 0.3, np.nan] * 2)
    monkeypatch.setattr(G, "_kappa_for_labels", lambda *a, **k: next(draws))
    kw = {"n_null": 4, "n_splits": 2, "seed": 0}
    assert G.linear_score_null(ds["X"], ds["q"], kappa_obs=float("nan"), **kw)["p"] == 1.0
    assert G.linear_score_null(ds["X"], ds["q"], kappa_obs=0.2, **kw)["p"] == pytest.approx(4 / 5)  # 0.3 + two nan


@pytest.mark.parametrize("nested", [True, False])
def test_vectorised_halves_and_noise_coefficients_match_the_scalar_ones(nested: bool) -> None:
    rng = np.random.default_rng(0)
    if nested:  # 3-5 one- or two-row items per level
        q = np.repeat(np.arange(5), [3, 4, 5, 3, 4])
        items = np.arange(len(q))
        items[1] = items[0]  # a two-row item
    else:  # items spanning levels
        items = np.repeat(np.arange(8), 5)
        q = np.tile(np.arange(5), 8)
    design = G._design(q, items)
    w = rng.uniform(0.5, 2.0, design.J)
    cells, rep = np.unique(design.ii * design.L + design.li, return_index=True)
    item_c, level_c = cells // design.L, cells % design.L
    for _ in range(5):
        h = G._draw_halves(design, w, rng)
        got = G._noise_coef_cells(design, w, h[None], item_c, level_c)[0]
        np.testing.assert_allclose(got, G._noise_coef(design, w, h)[rep], rtol=1e-12)
    H = G._draw_halves_many(design, w, rng, 200)
    a = G._item_level_counts(design, w)
    assert np.all(((H == 1) @ a > 0) & ((H == -1) @ a > 0)) and set(np.unique(H)) == {-1, 1}
    if nested:  # each level split as evenly as possible
        lv = np.zeros(design.J, int)
        lv[design.ii] = design.li
        n_a = np.stack([(H[:, lv == k] == 1).sum(1) for k in range(design.L)], 1)
        n_l = np.bincount(lv)
        assert np.all((n_a == n_l // 2) | (n_a == n_l - n_l // 2))


def test_line_null_is_not_anticonservative_with_three_items_per_level() -> None:
    """Review 5: with 3 one-row items per level the line-null that reused the observed noise correction called 14% of
    planted lines curved (nominal 5%); re-estimating the correction in every replicate fixes that."""
    curved = [_fast(_data("line", 7, 3, 16.0, 500 + s), s, n_line_null=100).verdict == "curved" for s in range(80)]
    assert np.mean(curved) <= 0.075
