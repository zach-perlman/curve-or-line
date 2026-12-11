"""curveline.steer: arm targets fitted on training levels, edit functions on numpy and torch (CPU, deterministic)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from curveline import steer

HELD_OUT = [1, 4, 7]  # every third interior level of 11


def _validation() -> ModuleType:
    """The planted cases of scripts/validate_geometry.py (one source of synthetic data)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_geometry.py"
    spec = importlib.util.spec_from_file_location("validate_geometry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VG = _validation()


def _line_data(levels: np.ndarray, d: int = 8, n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Rows on an exact even line (no noise, no jitter): centroid(l) = l * e_0."""
    q = np.repeat(levels, n).astype(float)
    X = np.zeros((len(q), d))
    X[:, 0] = q
    return X, q


def _fit_heldout(case: str, seed: int) -> tuple[steer.Fit, np.ndarray]:
    ds = VG.make_dataset(case, 11, 200, 16.0, np.random.default_rng(seed))
    train = ~np.isin(ds["q"], HELD_OUT)
    steer.leakage_check(np.flatnonzero(train), np.flatnonzero(~train))
    return steer.fit(ds["X"][train], ds["q"][train]), ds["true_M"][HELD_OUT]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_curve_beats_calibrated_line_on_ringing_at_heldout_levels(seed: int) -> None:
    f, mu = _fit_heldout("ring2", seed)
    curve = steer.geometric_error(f, "curve", HELD_OUT, mu)
    line = steer.geometric_error(f, "line_point", HELD_OUT, mu)
    assert curve < 0.5 * line
    assert steer.geometric_error(f, "random", HELD_OUT, mu, rng=seed) > line


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_calibrated_line_beats_curve_on_log_line_at_heldout_levels(seed: int) -> None:
    f, mu = _fit_heldout("log", seed)
    assert steer.geometric_error(f, "line_point", HELD_OUT, mu) < steer.geometric_error(f, "curve", HELD_OUT, mu)


def test_fit_on_exact_line() -> None:
    X, q = _line_data(np.array([0, 1, 2, 3, 5]))
    f = steer.fit(X, q, k_pca=3)
    assert f.levels.tolist() == [0, 1, 2, 3, 5]
    assert abs(f.direction[0]) == pytest.approx(1.0, abs=1e-6)
    assert f.direction[0] > 0  # oriented so steps increase with the level
    assert list(f.steps.values()) == pytest.approx([-2.2, -1.2, -0.2, 0.8, 2.8], abs=1e-6)
    assert np.allclose(f.pca @ f.pca.T, np.eye(len(f.pca)), atol=1e-8)
    assert np.allclose(f.ref, f.centroids[0])  # default ACE reference: lowest training level
    h = np.random.default_rng(1).normal(size=(3, 8))
    for level in (0.0, 4.0, 7.0):  # training, interpolated (held out), extrapolated
        for arm in ("line_point", "curve"):
            assert steer.target(f, arm, level)[0] == pytest.approx(level, abs=1e-5)
        assert steer.arm_fn(f, "affine", level, 1.0)(h)[:, 0] == pytest.approx([level] * 3, abs=1e-5)


def test_line_steps_interpolate_monotonically() -> None:
    X, q = _line_data(np.array([0, 1, 2, 8, 9, 10]))
    f = steer.fit(X, q)
    grid = np.linspace(0, 10, 101)
    pos = [steer.target(f, "line_point", g) @ f.direction for g in grid]
    assert np.all(np.diff(pos) >= -1e-9)  # PCHIP keeps the monotone steps monotone across the gap


def test_arm_geometry() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 16))
    q = np.repeat(np.arange(6.0), 50)
    X[:, 0] += q
    X[:, 1] += (q - 2.5) ** 2  # a bend
    ref = np.zeros(300, bool)
    ref[:20] = True
    f = steer.fit(X, q, ref_mask=ref)
    assert np.allclose(f.ref, X[:20].mean(0))
    assert len(f.centroids) == 6
    line = steer.target(f, "line_point", 2.5)
    assert steer.affine_coord(f, 2.5) == pytest.approx(line @ f.direction)  # the line's u-position, ACE-calibrated
    with pytest.raises(ValueError, match="no target point"):
        steer.target(f, "affine", 2.5)
    curve = steer.target(f, "curve", 3.0)
    fi = steer.fit(X, q, ref_mask=ref, curve="insample")  # the in-sample knots, behind the flag
    assert np.allclose(steer.target(fi, "curve", 3.0), fi.mean + ((fi.centroids[3] - fi.mean) @ fi.pca.T) @ fi.pca)
    assert np.linalg.norm(curve - steer.target(fi, "curve", 3.0)) < 0.3  # cross-fitted: the same bend within noise
    r1, r2 = steer.target(f, "random", 4.0, rng=7), steer.target(f, "random", 4.0, rng=7)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1, steer.target(f, "random", 4.0, rng=8))
    with pytest.raises(ValueError):
        steer.target(f, "random", 4.0)
    with pytest.raises(ValueError):
        steer.target(f, "spline", 4.0)


def test_random_arm_offset_is_the_rms_step_at_every_level() -> None:
    """|s(level)| is about 0 at mid levels, so an offset of |s(level)| would make the null a no-op exactly where the
    arms are compared."""
    X, q = _line_data(np.arange(9.0))
    f = steer.fit(X, q)
    rms = float(np.sqrt(np.mean(np.square(list(f.steps.values())))))
    assert steer.random_norm(f) == pytest.approx(rms) and rms > 1
    assert abs(steer.target(f, "line_point", 4.0) @ f.direction - f.mean @ f.direction) < 1e-6  # the mid level: s = 0
    for level in (0.0, 4.0, 5.5, 8.0, 10.0):
        assert np.linalg.norm(steer.target(f, "random", level, rng=3) - f.mean) == pytest.approx(rms)


def test_affine_arm_moves_only_the_u_coordinate_and_costs_neutral_rows_what_the_line_does_along_u() -> None:
    """Task and neutral clouds apart. A replacement-form affine target would sit near the neutral cloud (small
    displacement on neutral rows, the KL axis; large on task rows); the projection form moves both only along u."""
    rng = np.random.default_rng(0)
    d, u_true = 256, rng.standard_normal(256)
    u_true /= np.linalg.norm(u_true)
    mu_task, mu_neut = rng.standard_normal(d) * 3, rng.standard_normal(d) * 3
    lv = np.repeat(np.arange(9.0), 50)
    task = mu_task + np.outer(lv - 4, u_true) + rng.standard_normal((len(lv), d))
    neut = mu_neut + rng.standard_normal((100, d))
    train = np.isin(lv, [0, 2, 3, 5, 6])
    ref = np.r_[np.zeros(train.sum(), bool), np.ones(100, bool)]
    f = steer.fit(np.vstack([task[train], neut]), np.r_[lv[train], np.full(100, np.nan)], ref_mask=ref)
    affine, line = steer.arm_fn(f, "affine", 4.0, 1.0), steer.replace_fn(steer.target(f, "line_point", 4.0), 1.0)
    u = f.direction
    for rows in (neut, task[lv == 2]):
        da, dl = affine(rows) - rows, line(rows) - rows
        assert np.allclose(da - np.outer(da @ u, u), 0, atol=1e-9)  # nothing off u moves
        assert np.allclose(da @ u, dl @ u)  # along u: exactly the line's displacement
    dist = {name: np.linalg.norm(affine(r) - r, axis=1).mean() for name, r in (("neut", neut), ("task", task[lv == 2]))}
    line_neut = np.linalg.norm(line(neut) - neut, axis=1).mean()
    assert (
        max(dist.values()) < 0.25 * line_neut
    )  # a replacement-form affine would move task rows about as far as the line moves neutral
    half = steer.arm_fn(f, "affine", 4.0, 0.5)(neut)
    assert np.allclose(half - neut, 0.5 * (affine(neut) - neut))  # lambda-indexed like the other arms
    assert steer.arm_fn(f, "affine", 4.0, 0.0)(neut) is neut


def test_project_fn_on_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    u = np.zeros(4)
    u[1] = 1.0
    h = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    out = steer.project_fn(u, 2.0, 0.5)(torch.from_numpy(h))
    assert isinstance(out, torch.Tensor) and out.dtype == torch.float32
    assert np.allclose(out.numpy(), steer.project_fn(u, 2.0, 0.5)(h), atol=1e-6)
    assert np.allclose(out.numpy()[:, 1], 0.5 * h[:, 1] + 1.0, atol=1e-6)


def test_replace_fn_numpy() -> None:
    h = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    t = np.arange(4.0)
    assert steer.replace_fn(t, 0.0)(h) is h
    out = steer.replace_fn(t, 1.0)(h)
    assert out.dtype == np.float32 and out.shape == h.shape
    assert np.array_equal(out, np.broadcast_to(t.astype(np.float32), h.shape))
    assert np.allclose(steer.replace_fn(t, 0.25)(h), 0.75 * h + 0.25 * t)
    assert np.array_equal(steer.replace_fn(h, 0.5)(h), h)  # replacing a state by itself changes nothing


def test_add_fn_numpy() -> None:
    h = np.random.default_rng(0).normal(size=(3, 4))
    assert steer.add_fn(np.zeros(4), 3.0)(h) is h
    assert steer.add_fn(np.ones(4), 0.0)(h) is h
    assert np.allclose(steer.add_fn(np.ones(4), 2.0)(h), h + 2.0)


def test_edits_on_torch_keep_type_and_dtype() -> None:
    torch = pytest.importorskip("torch")
    h = torch.randn(5, 4, dtype=torch.float32)
    t = np.arange(4.0)
    assert steer.replace_fn(t, 0.0)(h) is h
    out = steer.replace_fn(t, 1.0)(h)
    assert isinstance(out, torch.Tensor) and out.dtype == torch.float32 and out.shape == h.shape
    assert torch.equal(out, torch.arange(4.0).expand(5, 4))
    mid = steer.replace_fn(t, 0.5)(h)
    assert torch.allclose(mid, 0.5 * h + 0.5 * torch.arange(4.0))
    assert steer.add_fn(np.zeros(4), 1.0)(h) is h
    assert torch.allclose(steer.add_fn(np.ones(4), 2.0)(h), h + 2.0)
    X, q = _line_data(np.arange(6), d=6)
    f = steer.fit(X + np.random.default_rng(0).normal(size=X.shape), q)
    off = steer.offline_basis(f)
    hn = np.random.default_rng(1).normal(size=(5, 6)).astype(np.float32)
    for fn in (steer.span_fn(off, X[0], 1.0), steer.matched_fn(off, X[0], np.eye(6)[0]),
               steer.compose(steer.arm_fn(f, "affine", 2.5, 1.0), steer.span_fn(off, X[0], 1.0))):  # fmt: skip
        assert np.allclose(fn(torch.from_numpy(hn)).numpy(), fn(hn), atol=1e-5)


def test_curve_span_contains_the_line_and_the_offline_basis_is_its_rest() -> None:
    """C1: span = [u, off-line centroid PCs]; offline_basis = the rows after u; the swap moves only those coordinates."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 12))
    q = np.repeat(np.arange(6.0), 100)
    X[:, 0] += 3 * q
    X[:, 1] += 2 * np.sin(q)
    X[:, 2] += 2 * np.cos(q)
    f = steer.fit(X, q, k_pca=3)
    assert np.allclose(f.pca[0], f.direction) and np.allclose(f.pca @ f.pca.T, np.eye(3), atol=1e-10)
    B = steer.offline_basis(f)
    assert B.shape == (2, 12) and np.allclose(B @ f.direction, 0, atol=1e-10)
    target_acts = X[q == 5][:4]
    h = X[q == 0][:4]
    hs = steer.span_fn(B, target_acts, 1.0)(h)
    assert np.allclose(hs @ B.T, target_acts @ B.T)
    delta = hs - h
    assert np.allclose(delta - (delta @ B.T) @ B, 0, atol=1e-10)  # nothing outside the off-line subspace moves
    a, c = steer.arm_fn(f, "affine", 2.5, 1.0)(h), steer.arm_fn(f, "curve", 2.5, 1.0)(h)
    assert np.allclose(a @ f.direction, c @ f.direction)  # the two headline arms agree on u: they differ off the line
    line_only = steer.fit(X, q, k_pca=1)
    assert line_only.pca.shape == (1, 12) and len(steer.offline_basis(line_only)) == 0


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_norm_matched_random_control(where: str) -> None:
    """The patch test's random control: a step of the off-line swap's size per row, along a seeded random direction off both spans."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 80)) * np.linspace(3, 0.5, 80)
    q = np.repeat(np.arange(8.0), 50)
    X[:, 0] += q
    X[:, 5] += (q - 3.5) ** 2 / 4
    f = steer.fit(X, q, n_act_pcs=20)
    off, t = steer.offline_basis(f), X[q == 7][:3].mean(0)
    h = X[q == 0][:3]
    w = steer.random_direction(f, 1, where)
    _, sc, Vc = np.linalg.svd(f.centroids - f.mean, full_matrices=False)
    span = Vc[sc > 1e-10 * sc[0]]
    assert np.allclose(w @ span.T, 0, atol=1e-8) and np.allclose(f.pca @ w, 0, atol=1e-8)
    assert np.linalg.norm(f.act_pcs @ w) == pytest.approx(1.0 if where == "inside" else 0.0, abs=1e-6)
    moved = steer.matched_fn(off, t, w)(h) - h
    swap = steer.span_fn(off, t, 1.0)(h) - h
    assert np.allclose(np.linalg.norm(moved, axis=1), np.linalg.norm(swap, axis=1))  # norm-matched per row
    assert np.allclose(moved - np.outer(moved @ w, w), 0, atol=1e-10)  # along w only
    assert np.array_equal(steer.random_direction(f, 1, where), w)  # seeded


def test_random_pc_is_affines_edit_along_a_random_direction_in_the_top_pcs_off_u() -> None:
    """random_pc's direction lies in the span of the top 8 activation PCs with u projected out (seeded), and its edit is
    affine's schedule along it; the patch test's inside_pc8 null lies in those PCs, off the span."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 40)) * np.linspace(3, 0.5, 40)
    q = np.repeat(np.arange(8.0), 50)
    X[:, 0] += q
    X[:, 5] += (q - 3.5) ** 2 / 4
    f = steer.fit(X, q, n_act_pcs=20)
    P = f.act_pcs[: steer.PC_NULL_K]
    v = steer.pc_direction(f, 3)
    assert np.linalg.norm(P @ v) == pytest.approx(1.0, abs=1e-8) and abs(v @ f.direction) < 1e-10
    assert np.array_equal(steer.pc_direction(f, 3), v) and not np.allclose(steer.pc_direction(f, 4), v)
    assert np.linalg.norm(f.act_pcs[steer.PC_NULL_K :] @ v) < 1e-8  # not in the later PCs
    h = rng.normal(size=(4, 40))
    out = steer.arm_fn(f, "random_pc", 2.5, 1.0, rng=3)(h)
    d = out - h
    np.testing.assert_allclose(d - np.outer(d @ v, v), 0, atol=1e-10)  # only the v-coordinate moves
    np.testing.assert_allclose(out @ v, f.ref @ v + steer.ref_step(f, 2.5), atol=1e-10)
    with pytest.raises(ValueError, match="rng"):
        steer.arm_fn(f, "random_pc", 2.5, 1.0)
    w = steer.random_direction(f, 1, "inside_pc8")
    _, sc, Vc = np.linalg.svd(f.centroids - f.mean, full_matrices=False)
    assert np.allclose(w @ Vc[sc > 1e-10 * sc[0]].T, 0, atol=1e-8) and np.allclose(f.pca @ w, 0, atol=1e-8)
    assert np.linalg.norm(w) == pytest.approx(1.0) and np.array_equal(steer.random_direction(f, 1, "inside_pc8"), w)
    empty = steer.fit(X, q, n_act_pcs=0)
    with pytest.raises(ValueError, match="activation PCs"):
        steer.pc_direction(empty, 0)


def test_random_pc_is_one_direction_in_both_cross_fit_folds() -> None:
    """The two folds' fits (overlapping pools, as the confirm's cross-fit) have nearly the same u and top-8 PCs, so
    random_pc_k, drawn once in the full space per seed and projected per fold, is nearly one direction in both (it
    used to be drawn on each fold's own PC basis: cosines anywhere in [-1, 1]); different seeds stay different."""
    rng = np.random.default_rng(0)
    d, L, per = 256, 5, 80
    lv = np.repeat(np.arange(L, dtype=float), per)
    scales = np.r_[np.linspace(40, 20, 8), np.ones(d - 8)]  # 8 well-separated top PCs
    X = rng.standard_normal((L * per, d)) * scales + np.outer(lv, rng.standard_normal(d))
    half = rng.permutation(len(lv)) < len(lv) // 2
    drop_a, drop_b = np.zeros(len(lv), bool), np.zeros(len(lv), bool)
    drop_a[np.flatnonzero(half)[:60]], drop_b[np.flatnonzero(~half)[:60]] = True, True
    fa = steer.fit(X[~drop_a], lv[~drop_a], k_pca=3, seed=0)
    fb = steer.fit(X[~drop_b], lv[~drop_b], k_pca=3, seed=0)
    cos = [float(steer.pc_direction(fa, 1000 + k) @ steer.pc_direction(fb, 1000 + k)) for k in range(10)]
    assert min(cos) > 0.95, cos
    assert abs(float(steer.pc_direction(fa, 1000) @ steer.pc_direction(fa, 1001))) < 0.9


def test_leakage_check() -> None:
    steer.leakage_check(["a", "b"], ["c"])
    with pytest.raises(ValueError, match="1 ids"):
        steer.leakage_check(["a", "b"], ["b", "c"])
    steer.leakage_check(["a"], ["c"], fit_levels=[0.0, 2.0], train_levels=[0, 2, 3])
    with pytest.raises(ValueError, match="non-training levels"):
        steer.leakage_check(["a"], ["c"], fit_levels=[0.0, 1.0], train_levels=[0, 2, 3])


def test_chord_and_snap_targets():
    """Chord = straight between the two neighbouring training centroids; snap_lo / snap_hi = those two centroids
    (both neighbours are run and analysis keeps the better, so every-third splits never tie)."""
    lv = np.repeat([0.0, 2.0, 3.0, 6.0], 10)
    X = np.random.default_rng(0).standard_normal((40, 8)) + np.outer(lv**2, np.eye(8)[0])
    f = steer.fit(X, lv)
    c = dict(zip(f.levels.tolist(), f.centroids, strict=True))
    np.testing.assert_allclose(steer.target(f, "chord", 1.0), 0.5 * c[0.0] + 0.5 * c[2.0])
    np.testing.assert_allclose(steer.target(f, "chord", 4.5), 0.5 * c[3.0] + 0.5 * c[6.0])
    np.testing.assert_allclose(steer.target(f, "chord", 7.0), c[6.0] + (c[6.0] - c[3.0]) / 3)  # the end chord extended
    np.testing.assert_allclose(steer.target(f, "snap_lo", 1.0), c[0.0])
    np.testing.assert_allclose(steer.target(f, "snap_hi", 1.0), c[2.0])
    np.testing.assert_allclose(steer.target(f, "snap_hi", 7.0), c[6.0])  # beyond the range: the end pair
    assert set(steer.POINTS) == {"line_point", "curve", "random", "chord", "snap_lo", "snap_hi"}


def test_headline_curve_and_its_bounds_move_only_the_pca_span():
    """The headline curve (and chord, snap) share the affine arm's projection form: only the coordinates in the
    curve's span move, to the target point's."""
    lv = np.repeat(np.arange(6.0), 20)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 10)) + np.outer(np.cos(lv), np.eye(10)[0]) + np.outer(np.sin(lv), np.eye(10)[1])
    f = steer.fit(X, lv, k_pca=2)
    h = rng.standard_normal((4, 10))
    P = f.pca.T @ f.pca
    for arm in steer.SPAN_ARMS:
        out = steer.arm_fn(f, arm, 2.5, 1.0)(h)
        np.testing.assert_allclose((out - h) @ (np.eye(10) - P), 0, atol=1e-10)  # nothing outside the span moves
        np.testing.assert_allclose(out @ P, np.broadcast_to(steer.target(f, arm, 2.5) @ P, (4, 10)), atol=1e-10)
    half = steer.arm_fn(f, "curve", 2.5, 0.5)(h)
    np.testing.assert_allclose(half, h + 0.5 * (steer.arm_fn(f, "curve", 2.5, 1.0)(h) - h), atol=1e-10)
    with pytest.raises(ValueError):
        steer.arm_fn(f, "curve_point", 2.5, 1.0)
    assert set(steer.ARMS) == {"random", "affine", "curve", "chord", "snap"}


def test_random_arm_is_affines_edit_along_a_random_direction():
    """random sets the coordinate along a seeded random unit v to ref·v + affine's step from the reference, so
    random_vs_affine compares one-direction projections with the same schedule."""
    lv = np.repeat(np.arange(6.0), 20)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 10)) + np.outer(lv, np.eye(10)[0])
    f = steer.fit(X, lv, ref_mask=None)
    h = rng.standard_normal((4, 10))
    out = steer.arm_fn(f, "random", 2.5, 1.0, rng=7)(h)
    v = steer._unit(7, 10)
    d = out - h
    np.testing.assert_allclose(d - np.outer(d @ v, v), 0, atol=1e-10)  # only the v-coordinate moves
    np.testing.assert_allclose(out @ v, f.ref @ v + steer.ref_step(f, 2.5), atol=1e-10)
    assert steer.affine_coord(f, 2.5) - f.ref @ f.direction == pytest.approx(steer.ref_step(f, 2.5))
    half = steer.arm_fn(f, "random", 2.5, 0.5, rng=7)(h)
    np.testing.assert_allclose(half, h + 0.5 * (out - h), atol=1e-10)


@pytest.mark.parametrize("n_levels", [2, 3, 4, 6])
def test_exactly_collinear_centroids_give_a_span_of_u_alone(n_levels: int) -> None:
    """No jitter: rounding noise off u must not enter the span (it would break curve ⊇ line)."""
    for seed in range(3):
        w = np.random.default_rng(seed).normal(size=16)
        q = np.repeat(np.arange(n_levels, dtype=float), 5) * 0.7 + 1.3
        X = q[:, None] * (w / np.linalg.norm(w)) + np.random.default_rng(seed + 9).normal(size=16) * 3
        f = steer.fit(X, q, k_pca=3)
        assert f.pca.shape == (1, 16) and np.array_equal(f.pca[0], f.direction)
        h = np.random.default_rng(seed).normal(size=(3, 16))
        a, c = steer.arm_fn(f, "affine", 1.5, 1.0)(h), steer.arm_fn(f, "curve", 1.5, 1.0)(h)
        np.testing.assert_allclose(a, c, atol=1e-10)  # a line: the curve arm is the affine arm


def test_curve_span_is_orthonormal_with_u_first() -> None:
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(7.0), 30)
    X = rng.normal(size=(len(q), 12)) + np.outer(q, np.eye(12)[0]) + np.outer((q - 3) ** 2, np.eye(12)[1])
    f = steer.fit(X, q, k_pca=4)
    assert np.array_equal(f.pca[0], f.direction) and len(f.pca) == 4
    np.testing.assert_allclose(f.pca @ f.pca.T, np.eye(4), atol=1e-12)


@pytest.mark.parametrize(("steps", "slope"), [([0.0, 2.0, 3.0, 3.2], 0.2), ([0.0, 0.2, 1.0, 3.0], 2.0)])
def test_extrapolation_extends_the_end_secant(steps: list[float], slope: float) -> None:
    """Beyond the training range step() follows the end secant (as chord), for affine and the curve's u."""
    lv = np.arange(4.0)
    q = np.repeat(lv, 5)
    X = np.zeros((len(q), 6))
    X[:, 0] = np.repeat(steps, 5)
    f = steer.fit(X, q, k_pca=1)
    mean_u = f.mean @ f.direction
    assert steer.step(f, 4.0) == pytest.approx(steps[-1] - np.mean(steps) + slope, abs=1e-12)
    assert steer.step(f, -1.0) == pytest.approx(steps[0] - np.mean(steps) - (steps[1] - steps[0]), abs=1e-12)
    h = np.zeros((2, 6))
    assert steer.arm_fn(f, "affine", 4.0, 1.0)(h)[:, 0] == pytest.approx([steps[-1] + slope] * 2, abs=1e-12)
    assert steer.target(f, "curve", 4.0) @ f.direction == pytest.approx(mean_u + steer.step(f, 4.0), abs=1e-12)
    assert steer.target(f, "chord", 4.0)[0] == pytest.approx(steps[-1] + slope, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# Method: the slope direction, fixed-effects centroids, cross-fitted knots, spike-whitened PCs, affine_norm
# ---------------------------------------------------------------------------------------------------------------


def test_slope_direction_is_the_difference_of_means_for_two_levels() -> None:
    """With two levels the level slope is the difference of means, whatever the rows per level."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 12))
    q = np.r_[np.full(20, 1.0), np.full(30, 4.0)]
    dom = X[q == 4].mean(0) - X[q == 1].mean(0)
    dom /= np.linalg.norm(dom)
    for direction in steer.DIRECTIONS:
        f = steer.fit(X, q, k_pca=1, direction=direction)
        np.testing.assert_allclose(f.direction, dom, atol=1e-12)
        assert f.info["direction"] == direction and f.info["cos_slope_median_dom"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="direction must be"):
        steer.fit(X, q, direction="dom")


def test_slope_is_the_row_least_squares_slope_and_uses_the_middle_level() -> None:
    """u ∝ sum_l w_l (l - lbar)(mu_l - mubar) with w_l = rows per level is the least-squares slope of the rows
    on the level; at training levels {1, 3, 4, 6, 7} the median split never sees level 4, the slope does."""
    lv = np.array([1.0, 3.0, 4.0, 6.0, 7.0])
    rng = np.random.default_rng(1)
    q = np.repeat(lv, [10, 30, 20, 25, 15])
    X = np.outer(q, np.eye(8)[0]) + rng.normal(size=(len(q), 8))
    X[q == 4, 1] += 5.0  # a bump at the middle level only
    f, fd = steer.fit(X, q, k_pca=1), steer.fit(X, q, k_pca=1, direction="median_dom")
    beta = np.linalg.lstsq(np.c_[np.ones(len(q)), q], X, rcond=None)[0][1]
    np.testing.assert_allclose(f.direction, beta / np.linalg.norm(beta), atol=1e-10)
    assert abs(f.direction[1]) > 0.01  # the bump at 4 enters the slope
    Y = X.copy()
    Y[q == 4, 1] -= 5.0
    np.testing.assert_allclose(fd.direction, steer.fit(Y, q, k_pca=1, direction="median_dom").direction, atol=1e-12)
    assert f.info["cos_slope_median_dom"] < 1 and f.info["rows_per_level"] == {"1": 10, "3": 30, "4": 20, "6": 25,
                                                                                "7": 15}  # fmt: skip


def _twins(n_bases: int, lv: np.ndarray, d: int, rng: np.random.Generator, noise: float = 0.0) -> dict:
    """Every base once at every level: x = base content a_b + level code m_l (+ noise)."""
    base = np.repeat(np.arange(n_bases), len(lv))
    q = np.tile(lv, n_bases)
    a = rng.normal(size=(n_bases, d)) * 3
    m = np.outer(lv, np.eye(d)[0]) + np.outer(np.sin(lv), np.eye(d)[1])
    X = a[base] + m[np.searchsorted(lv, q)] + noise * rng.normal(size=(len(q), d))
    return {"X": X, "q": q, "base": base, "m": m, "a": a}


def test_base_fixed_effects_equal_the_plain_means_for_balanced_twins_and_fix_an_unbalanced_mix() -> None:
    """Centroids after removing per-base means. Balanced twins: exactly the plain means. Bases missing at some
    levels (content mix drifting with the level): the plain means bend, the fixed-effects centroids keep the true
    level differences."""
    lv = np.array([1.0, 3.0, 4.0, 6.0, 7.0])
    t = _twins(12, lv, 6, np.random.default_rng(0), noise=0.3)
    _, plain, _ = steer.adjusted_centroids(t["X"], t["q"])
    _, fe, _ = steer.adjusted_centroids(t["X"], t["q"], groups=t["base"])
    np.testing.assert_allclose(fe, plain, atol=1e-8)
    t = _twins(12, lv, 6, np.random.default_rng(1))  # noise-free: the fixed effects recover m exactly
    keep = ~((t["base"] < 6) & (t["q"] > 4)) & ~((t["base"] >= 6) & (t["q"] < 2))  # half the bases never reach 6, 7
    X, q, b = t["X"][keep], t["q"][keep], t["base"][keep]
    _, plain, _ = steer.adjusted_centroids(X, q)
    _, fe, n = steer.adjusted_centroids(X, q, groups=b)
    true = t["m"] - t["m"].mean(0)
    np.testing.assert_allclose(fe - fe.mean(0), true, atol=1e-6)
    assert np.abs(plain - plain.mean(0) - true).max() > 0.5 and n.tolist() == [6, 12, 12, 6, 6]
    f = steer.fit(X, q, k_pca=1, groups=b)
    assert f.info["adjusted"]["groups"] and f.direction[0] > 0.9  # the level code, not the content drift
    one = np.arange(len(q))  # every group at one level: nothing within a group to compare, so no fixed effects
    with pytest.raises(steer.Unidentified):
        steer.adjusted_centroids(X, q, groups=one)
    g = steer.fit(X, q, k_pca=1, groups=one)
    assert not g.info["adjusted"]["groups"] and "plain means" in g.info["adjusted"]["fallback"]
    np.testing.assert_allclose(g.centroids, plain, atol=1e-12)


def test_nuisance_is_regressed_out_of_the_fit_where_rows_are_not_twinned() -> None:
    """A covariate that drifts with the level (calls made k, items so far e) and moves the rows bends the plain
    centroids; as fit's nuisance (a cubic spline, jointly with the levels) it does not. Rows whose group is None share
    one pooled group, so their nuisance effect is identified across them."""
    rng = np.random.default_rng(0)
    q = np.repeat([1.0, 3.0, 4.0, 6.0, 7.0], 40)
    k = rng.integers(1, 9, len(q)) + (q > 4) * 2  # k drifts with the level
    X = np.outer(q, np.eye(5)[0]) + np.outer(0.3 * k**2, np.eye(5)[2])
    _, plain, _ = steer.adjusted_centroids(X, q)
    _, adj, _ = steer.adjusted_centroids(X, q, groups=[None] * len(q), nuisance=k[:, None])
    assert np.ptp(plain[:, 2]) > 3 and np.ptp(adj[:, 2]) < 1e-5  # cubic splines reproduce k^2 exactly
    np.testing.assert_allclose(np.diff(adj[:, 0]), np.diff([1.0, 3.0, 4.0, 6.0, 7.0]), atol=1e-6)
    with pytest.raises(ValueError, match="nan"):
        steer.adjusted_centroids(X, q, nuisance=np.r_[k[:-1], np.nan][:, None])


_LV = np.array([1.0, 3.0, 4.0, 6.0, 7.0])


def _families(code: str, *, d: int = 64, sigma: float = 0.3, n_b: int = 60, seed: int = 0) -> tuple:
    """Synthetic twinned rows at the training levels. N-family bases keep calls made k_b = 1..4 (N = k_b + r),
    k-family bases keep N_b = 9..12 (k = N_b - r); acts = base content + code(N, k) + noise; codes: "r" (calls left on
    one direction e0), "separate" (N on e0, k on e1), "N" (the stated number only), "half" (calls left on e0 plus
    N and k on their own directions of equal size: a true cosine of 0.5)."""
    rng = np.random.default_rng(seed)
    e = np.eye(d)
    fn = {"r": lambda N, k: (N - k) * e[0], "separate": lambda N, k: N * e[0] - k * e[1],
          "N": lambda N, k: N * e[0], "half": lambda N, k: (N - k) * e[0] + N * e[1] - k * e[2]}[code]  # fmt: skip
    X, q, g, f = [], [], [], []
    for fam in ("N", "k"):
        for b in range(n_b):
            content = 3 * rng.normal(size=d)
            for r in _LV:
                N, k = (1 + b % 4 + r, 1 + b % 4) if fam == "N" else (9 + b % 4, 9 + b % 4 - r)
                X.append(content + fn(N, k) + sigma * rng.normal(size=d))
                q.append(r)
                g.append(f"{fam}{b}")
                f.append(fam)
    return np.array(X), np.array(q), np.array(g, object), np.array(f, object)


@pytest.mark.parametrize(("code", "shared"), [("r", True), ("separate", False), ("N", False), ("half", False)])
def test_family_agreement_reads_one_calls_left_direction_and_rejects_separate_codes(code, shared):
    """One direction coding calls left gives u_N = u_k (corrected cosine near 1, interval above 0.5: "calls-left
    direction"); N and k on orthogonal directions give a cosine near 0, a stated-number code alone leaves the
    k-family without signal, and a shared part of only half the squared norm gives about 0.5: each reads "separately"
    with the cautious note."""
    a = steer.family_agreement(*_families(code), n_boot=300)
    assert a["reading"] == steer.AGREE_READINGS[shared] and (a["note"] is None) == shared
    assert a["families"]["N"]["bases"] == a["families"]["k"]["bases"] == 60 and a["n_boot"] == 300
    if code == "r":
        assert a["cos_corrected"] == pytest.approx(1.0, abs=0.05) and a["ci_corrected"][0] >= 0.5
        assert min(f["signal_share"] for f in a["families"].values()) > 0.5 and a["why"] is None
    elif code == "separate":
        assert abs(a["cos"]) < 0.1 and abs(a["cos_corrected"]) < 0.15 and a["ci_corrected"][1] < 0.5
        assert a["why"] == "the corrected cosine is below the threshold"
    elif code == "N":
        assert a["families"]["k"]["signal_share"] < 0.2 and (a["ci_corrected"][0] or -1.0) < 0.5
    else:
        assert a["cos_corrected"] == pytest.approx(0.5, abs=0.1)


def test_family_agreement_corrects_the_noise_that_shrinks_the_raw_cosine():
    """With one calls-left direction and noisy estimates (signal share well under 1 in each family) the raw cosine falls
    far below 1 (about the product of the reliabilities) while the noise-corrected one stays near 1; the per-family
    direction is the fit's (steer.fit with base fixed effects) exactly."""
    X, q, g, f = _families("r", d=1024, sigma=1.0, n_b=100, seed=1)
    a = steer.family_agreement(X, q, g, f, n_boot=200)
    sn, sk = (a["families"][x]["signal_share"] for x in ("N", "k"))
    assert a["cos"] < 0.85 and a["cos"] == pytest.approx(math.sqrt(sn * sk), abs=0.05)
    assert a["cos_corrected"] == pytest.approx(1.0, abs=0.1) and a["ci"][0] < a["ci_corrected"][0]
    m = f == "N"
    u = steer.fit(X[m], q[m], k_pca=1, groups=g[m], n_act_pcs=0).direction
    V = steer._base_contrasts(X[m], q[m], g[m], _LV, steer._contrast(_LV, "slope")).mean(0)
    assert float(u @ V) / np.linalg.norm(V) == pytest.approx(1.0, abs=1e-7)
    with pytest.raises(ValueError, match="0 of 0 bases"):
        steer.family_agreement(X[m], q[m], g[m], f[m])


@pytest.mark.parametrize("seed", [0, 1])
def test_crossfitted_knots_shrink_with_the_noise_where_in_sample_knots_stay_inflated(seed: int) -> None:
    """True centroids collinear, rows = centroid + noise. In-sample knots carry the top noise directions the
    basis was chosen on (excursion ~ several noise SDs of a centroid at every noise level); cross-fitted knots project
    one half's centroids on the other half's basis, so their excursion is about one noise SD and falls toward 0 with
    the noise."""
    rng = np.random.default_rng(seed)
    d, n = 200, 40
    q = np.repeat(np.arange(7.0), n)
    clusters = np.arange(len(q))
    Z = rng.normal(size=(len(q), d))
    cf, ins = [], []
    for sigma in (1.0, 0.5, 0.25, 0.125):
        X = np.outer(3 * q, np.eye(d)[0]) + sigma * Z
        f = steer.fit(X, q, k_pca=3, clusters=clusters, n_act_pcs=0, seed=seed)
        cf.append(f.info["excursion"]["knots"] / (sigma / np.sqrt(n)))  # in centroid noise SDs
        ins.append(f.info["excursion"]["insample"] / (sigma / np.sqrt(n)))
        assert f.info["curve"] == "crossfit" and f.info["crossfit"]["k_halves"] == [1, 1]  # nothing above noise
        assert steer.fit(X, q, k_pca=3, curve="insample", n_act_pcs=0).info["excursion"]["knots"] == pytest.approx(
            f.info["excursion"]["insample"])  # fmt: skip
        if sigma == 0.125:
            held = np.linalg.norm(steer._curve(f, 2.5)[1:])
            assert held < 0.2 * np.linalg.norm(steer._curve(steer.fit(X, q, k_pca=3, curve="insample",
                                                                      n_act_pcs=0), 2.5)[1:])  # fmt: skip
    assert min(ins) > 5 and max(cf) < 2.5  # inflated by the selection vs about one noise SD
    absolute = [c * s for c, s in zip(cf, (1.0, 0.5, 0.25, 0.125), strict=True)]
    assert all(np.diff(absolute) < 0) and absolute[-1] < 0.2 * absolute[0]  # shrinks toward 0 with the noise


def test_crossfitted_knots_keep_a_real_bend_and_fall_back_without_two_clusters_per_level() -> None:
    """Cross-fitting only removes the noise the basis chose: a planted arc's knots are recovered within noise. With one
    row (cluster) per level no half split exists: in-sample knots, noted."""
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(7.0), 40)
    X = np.outer(q, np.eye(30)[0]) + np.outer(0.5 * (q - 3) ** 2, np.eye(30)[1]) + 0.5 * rng.normal(size=(len(q), 30))
    f = steer.fit(X, q, k_pca=2, n_act_pcs=0)
    true = 0.5 * (np.arange(7.0) - 3) ** 2
    np.testing.assert_allclose(np.abs(steer.knots_of(f)[:, 0]), np.abs(true - true.mean()), atol=0.35)
    assert f.info["crossfit"]["k_halves"] == [1, 1] and f.info["crossfit"]["n_above_halves"][0] >= 1
    one = steer.fit(X[::40], q[::40], k_pca=2, n_act_pcs=0)
    assert one.info["curve"] == "insample (fallback)" and "fallback" in one.info["crossfit"]
    np.testing.assert_allclose(steer.knots_of(one), (one.centroids - one.mean) @ one.pca[1:].T)


def test_spike_whitened_pc_space_finds_the_bend_a_massive_dimension_hides() -> None:
    """pc_space spike_whitened: one dimension with massive noise variance (a spike) puts centroid noise above a small
    real bend, so the raw off-line PC is the spike; whitened on reference rows (spike_whitener), the PC is the bend,
    mapped back to raw space and orthonormal to u. Edits stay raw: only the span coordinates move."""
    from curveline import geometry

    rng = np.random.default_rng(0)
    d, n = 40, 30
    scale = np.ones(d)
    scale[2] = 40.0  # the massive dimension
    q = np.repeat(np.arange(7.0), n)
    X = np.outer(q, np.eye(d)[0]) + np.outer(0.4 * (q - 3) ** 2, np.eye(d)[1]) + rng.normal(size=(len(q), d)) * scale
    W = geometry.spike_whitener(rng.normal(size=(2000, d)) * scale)
    assert len(W.f) == 1 and abs(W.V[0, 2]) > 0.99
    raw = steer.fit(X, q, k_pca=2, curve="insample", n_act_pcs=0)
    wh = steer.fit(X, q, k_pca=2, curve="insample", n_act_pcs=0, whitener=W)
    assert abs(raw.pca[1, 2]) > 0.9 and abs(wh.pca[1, 1]) > 0.9  # raw: the spike; whitened: the bend
    np.testing.assert_allclose(wh.pca @ wh.pca.T, np.eye(2), atol=1e-10)
    assert np.array_equal(wh.pca[0], wh.direction) and wh.info["pc_space"] == "spike_whitened"
    h = rng.normal(size=(3, d)) * scale
    out = steer.arm_fn(wh, "curve", 2.5, 1.0)(h)
    np.testing.assert_allclose((out - h) - ((out - h) @ wh.pca.T) @ wh.pca, 0, atol=1e-9)
    assert steer.fit(X, q, k_pca=2, n_act_pcs=0, whitener=W).info["crossfit"]["k_halves"][0] >= 1  # halves too


def test_affine_norm_hits_a_level_coded_only_by_the_norm() -> None:
    """The level sets only the rows' norm (every level has the same spread of directions), so the centroids lie on a
    line through 0 but a row's norm is mostly its off-u part, which affine leaves alone. affine_norm (affine, then the
    norm scaled to ||h|| n(target) / n(source)) reaches the target norm; affine misses it."""
    rng = np.random.default_rng(0)
    d, lv = 64, np.array([1.0, 3.0, 4.0, 6.0, 7.0])
    c = {x: 10 + 2 * x for x in [*lv, 2.0, 5.0]}  # norm per level (held out 2 and 5 included)
    m = np.eye(d)[0]

    def rows(x: float, k: int) -> np.ndarray:
        v = m + 0.8 * rng.normal(size=(k, d)) / np.sqrt(d) * 4
        return c[x] * v / np.linalg.norm(v, axis=1, keepdims=True)

    q = np.repeat(lv, 200)
    X = np.vstack([rows(x, 200) for x in lv])
    f = steer.fit(X, q, k_pca=1, n_act_pcs=0)
    assert steer.norm_at(f, 3.0) == pytest.approx(c[3.0], rel=1e-9) and steer.norm_at(f, 5.0) == pytest.approx(
        c[5.0], rel=0.01)  # fmt: skip
    assert steer.norm_at(f, None) == pytest.approx(np.linalg.norm(X, axis=1).mean())
    h = X[q == 1.0][:50]
    for t in (2.0, 5.0):
        aff = np.linalg.norm(steer.arm_fn(f, "affine", t, 1.0)(h), axis=1)
        nrm = np.linalg.norm(steer.norm_fn(f, t, 1.0, source=1.0)(h), axis=1)
        assert np.abs(nrm - steer.norm_at(f, t)).max() < 1e-9 * c[t]  # exactly the target level's norm
        assert np.abs(aff - c[t]).mean() > 0.5 * (c[5.0] - c[4.0])  # affine stays near the source norm
    half = steer.norm_fn(f, 5.0, 0.5, source=1.0)(h)
    a_half = steer.arm_fn(f, "affine", 5.0, 0.5)(h)
    want = 0.5 * np.linalg.norm(a_half, axis=1) + 0.5 * np.linalg.norm(h, axis=1) * steer.norm_at(f, 5.0) / c[1.0]
    np.testing.assert_allclose(np.linalg.norm(half, axis=1), want, rtol=1e-12)  # the scale interpolated with lambda
    np.testing.assert_allclose(half @ f.direction, a_half @ f.direction * (half / a_half)[:, 0], rtol=1e-9)
    assert steer.norm_fn(f, 5.0, 0.0)(h) is h
    torch = pytest.importorskip("torch")
    fn = steer.norm_fn(f, 5.0, 0.7)
    np.testing.assert_allclose(fn(torch.from_numpy(h)).numpy(), fn(h), rtol=1e-10)
