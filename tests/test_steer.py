"""curveline.steer: arm targets fitted on training levels, edit functions on numpy and torch (CPU, deterministic)."""

from __future__ import annotations

import importlib.util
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
    assert np.allclose(curve, f.mean + ((f.centroids[3] - f.mean) @ f.pca.T) @ f.pca)  # training level: projection
    r1, r2 = steer.target(f, "random", 4.0, rng=7), steer.target(f, "random", 4.0, rng=7)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1, steer.target(f, "random", 4.0, rng=8))
    with pytest.raises(ValueError):
        steer.target(f, "random", 4.0)
    with pytest.raises(ValueError):
        steer.target(f, "spline", 4.0)


def test_random_arm_offset_is_the_rms_step_at_every_level() -> None:
    """|s(level)| is about 0 at mid levels, which made the null a no-op exactly where the arms are compared."""
    X, q = _line_data(np.arange(9.0))
    f = steer.fit(X, q)
    rms = float(np.sqrt(np.mean(np.square(list(f.steps.values())))))
    assert steer.random_norm(f) == pytest.approx(rms) and rms > 1
    assert abs(steer.target(f, "line_point", 4.0) @ f.direction - f.mean @ f.direction) < 1e-6  # the mid level: s = 0
    for level in (0.0, 4.0, 5.5, 8.0, 10.0):
        assert np.linalg.norm(steer.target(f, "random", level, rng=3) - f.mean) == pytest.approx(rms)


def test_affine_arm_moves_only_the_u_coordinate_and_costs_neutral_rows_what_the_line_does_along_u() -> None:
    """/tmp/review/affine.py: task and neutral clouds apart. The old affine target sat near the neutral cloud (small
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
    )  # the old affine moved task rows about as far as the line moves neutral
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
    """A1's control: a step of the off-line swap's size per row, along a seeded random direction off both spans."""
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


def test_leakage_check() -> None:
    steer.leakage_check(["a", "b"], ["c"])
    with pytest.raises(ValueError, match="1 ids"):
        steer.leakage_check(["a", "b"], ["b", "c"])
    steer.leakage_check(["a"], ["c"], fit_levels=[0.0, 2.0], train_levels=[0, 2, 3])
    with pytest.raises(ValueError, match="non-training levels"):
        steer.leakage_check(["a"], ["c"], fit_levels=[0.0, 1.0], train_levels=[0, 2, 3])


def test_chord_and_snap_targets():
    """Chord = straight between the two neighbouring training centroids; snap_lo / snap_hi = those two centroids
    (round 3: both neighbours are run and analysis keeps the better, so every-third splits never tie)."""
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
    """Round 3: the headline curve (and chord, snap) share the affine arm's projection form: only the coordinates in
    the curve's span move, to the target point's; the replacement-form pair is gone (review 3)."""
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
    """Round 4: random sets the coordinate along a seeded random unit v to ref·v + affine's step from the reference,
    so random_vs_affine compares one-direction projections with the same schedule."""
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
    """Review 5: no jitter. Rounding noise off u must not enter the span (it broke curve ⊇ line)."""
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
    """Review 5: beyond the training range step() follows the end secant (as chord), for affine and the curve's u."""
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
