"""curveline.stats on hand-computed examples and small synthetic cases (CPU, deterministic)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from curveline import stats


def test_wilson_matches_hand_computation() -> None:
    # 19/63: centre (p + z^2/2n)/(1 + z^2/n) = 0.31299, half-width 0.11061 -> [0.2024, 0.4236] ("30% [20-42%]")
    rate, lo, hi = stats.wilson(19, 63)
    assert rate == pytest.approx(19 / 63)
    assert lo == pytest.approx(0.20238, abs=1e-4)
    assert hi == pytest.approx(0.42360, abs=1e-4)
    assert stats.wilson(0, 10)[1] == pytest.approx(0.0, abs=1e-12)
    assert stats.wilson(10, 10)[2] == pytest.approx(1.0, abs=1e-12)
    assert all(math.isnan(x) for x in stats.wilson(0, 0))


def test_tost_and_superiority_on_hand_examples() -> None:
    assert stats.tost((-0.04, 0.07), 0.1) == "equivalent"
    assert stats.tost((-0.04, 0.12), 0.1) == "not equivalent"
    assert stats.tost((-0.1, 0.05), 0.1) == "not equivalent"  # the bound itself is not inside
    assert stats.superior(0.11, 0.1)
    assert not stats.superior(0.1, 0.1)
    assert not stats.superior(0.05, 0.1)


@pytest.mark.parametrize(
    ("centre", "spread", "verdict"),
    [(0.0, 0.02, "line enough"), (0.5, 0.05, "curve better"), (-0.5, 0.05, "line better"), (0.05, 0.3, "undetermined")],
)
def test_decide_rules(centre: float, spread: float, verdict: str) -> None:
    draws = np.random.default_rng(0).normal(centre, spread, 20_000)
    out = stats.decide(draws, sesoi=0.1)
    assert out["verdict"] == verdict
    lo90, hi90 = out["ci90"]
    lo95, hi95 = out["ci95"]
    assert lo95 < lo90 < hi90 < hi95
    assert out["underpowered"] == (hi90 - lo90 > 0.2)


def test_decide_uses_the_report_bounds() -> None:
    # draws spread evenly on [0, 1]: 90% CI [0.05, 0.95], 95% CI [0.025, 0.975]
    draws = np.linspace(0, 1, 100_001)
    out = stats.decide(draws, sesoi=0.02)
    assert out["ci90"] == pytest.approx([0.05, 0.95])
    assert out["ci95"] == pytest.approx([0.025, 0.975])
    assert out["verdict"] == "curve better"  # lower 95% bound 0.025 > 0.02
    assert stats.decide(draws, sesoi=0.03)["verdict"] == "undetermined"
    assert stats.decide(draws - 0.5, sesoi=0.96)["verdict"] == "line enough"


def test_holm_hand_example() -> None:
    # sorted 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> cummax 0.02, 0.03, 0.06, 0.06
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_bh_hand_example() -> None:
    # sorted 0.005, 0.01, 0.03, 0.04 -> x4/1, x4/2, x4/3, x4/4 = 0.02, 0.02, 0.04, 0.04 (already monotone)
    p = [0.01, 0.04, 0.03, 0.005]
    assert stats.bh(p, 0.03).tolist() == [True, False, False, True]
    assert stats.bh(p, 0.05).tolist() == [True, True, True, True]
    assert stats.bh(p, 0.01).tolist() == [False, False, False, False]


def test_rogan_gladen_hand_examples() -> None:
    # (0.3 + 0.95 - 1) / (0.9 + 0.95 - 1) = 0.25 / 0.85
    assert stats.rogan_gladen(0.3, sens=0.9, spec=0.95) == pytest.approx(0.25 / 0.85)
    assert stats.rogan_gladen(0.02, sens=0.9, spec=0.95) == 0.0  # (0.02 - 0.05) / 0.85 < 0 -> clipped
    assert stats.rogan_gladen(0.99, sens=0.9, spec=0.95) == 1.0  # 0.94 / 0.85 > 1 -> clipped
    assert stats.rogan_gladen(np.array([0.3, 0.5]), 1.0, 1.0) == pytest.approx([0.3, 0.5])
    with pytest.raises(ValueError):
        stats.rogan_gladen(0.3, sens=0.5, spec=0.5)


def test_cluster_bootstrap_is_seeded_and_resamples_clusters() -> None:
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(10), 20)
    values = rng.normal(0, 1, 10)[clusters] + rng.normal(0, 0.1, 200)  # strong template effect
    a = stats.cluster_bootstrap(values, clusters, n_boot=2000, seed=3)
    b = stats.cluster_bootstrap(values, clusters, n_boot=2000, seed=3)
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(values.mean(), abs=0.05)
    iid = stats.cluster_bootstrap(values, None, n_boot=2000, seed=3)
    assert a.std() > 3 * iid.std()  # clustered SEs are much larger than naive ones


def test_cluster_bootstrap_two_stage_matches_cluster_means_for_constant_clusters() -> None:
    # within-cluster resampling cannot change a constant cluster: draws are means over drawn clusters' items
    clusters = np.repeat(np.arange(4), [1, 2, 3, 4])
    values = np.repeat([0.0, 1.0, 2.0, 3.0], [1, 2, 3, 4])
    draws = stats.cluster_bootstrap(values, clusters, n_boot=500, seed=0)
    assert np.all((draws >= 0) & (draws <= 3))
    assert len(np.unique(np.round(draws, 12))) > 5


def test_cluster_bootstrap_resamples_whole_clusters_by_default() -> None:
    """Review 6: the default draws clusters only, every row of each drawn cluster in order (no within-cluster
    resampling); two_stage=True keeps the old scheme, whose extra within-cluster draw widens the interval. An
    array-valued stat still shares each resample across its entries."""
    one = stats.cluster_bootstrap(np.arange(6.0), [0, 0, 0, 1, 1, 1], lambda v: v, 200, seed=0)
    for r in one:  # each half of a draw is one whole cluster, in order
        assert r[:3].tolist() in ([0, 1, 2], [3, 4, 5]) and r[3:].tolist() in ([0, 1, 2], [3, 4, 5])
    rng = np.random.default_rng(5)
    clusters = np.repeat(np.arange(30), 10)
    values = rng.normal(0, 0.3, 30)[clusters] + rng.normal(0, 1.0, 300)
    cmeans = np.bincount(clusters, values) / np.bincount(clusters)
    means = stats.cluster_bootstrap(values, clusters, n_boot=4000, seed=0)
    two = stats.cluster_bootstrap(values, clusters, n_boot=4000, seed=0, two_stage=True)
    exact = float(np.sqrt(np.var(cmeans) / 30))  # bootstrap SE of the mean of 30 equal-size cluster means
    assert means.std() == pytest.approx(exact, rel=0.1) and two.std() > 1.2 * means.std()
    a = np.column_stack([values, values + 1])
    paired = stats.cluster_bootstrap(a, clusters, lambda v: v.mean(0), 300, seed=0, strata=clusters % 2)
    assert paired.shape == (300, 2) and np.allclose(paired[:, 1] - paired[:, 0], 1.0)


def test_cluster_bootstrap_custom_stat_on_rows() -> None:
    a = np.column_stack([np.arange(6.0), np.zeros(6)])
    draws = stats.cluster_bootstrap(a, [0, 0, 1, 1, 2, 2], lambda v: v[:, 0].mean() - v[:, 1].mean(), 200, seed=0)
    assert draws.shape == (200,)
    assert np.all((draws >= 0) & (draws <= 5))


def test_cluster_bootstrap_vector_stat_shares_each_resample() -> None:
    """Day-1 fixes (Gate B): a stat returning an array gives (n_boot, *shape) draws from ONE resample per draw, so
    differences between its entries are paired (here column 1 = column 0 + 1 on every row: their difference is 1 in
    every draw, though each column's mean varies)."""
    a = np.column_stack([np.arange(8.0), np.arange(8.0) + 1])
    draws = stats.cluster_bootstrap(a, None, lambda v: v.mean(0), 300, seed=0, strata=[0, 0, 0, 0, 1, 1, 1, 1])
    assert draws.shape == (300, 2) and draws[:, 0].std() > 0.1
    assert np.allclose(draws[:, 1] - draws[:, 0], 1.0)


def test_n_for_ci_width_scales_as_inverse_square() -> None:
    pilot = np.random.default_rng(4).normal(0, 1, 20)
    n_same = stats.n_for_ci_width(pilot, width=1.0, n_boot=4000, seed=0)
    n_half = stats.n_for_ci_width(pilot, width=0.5, n_boot=4000, seed=0)
    assert 4 * (n_same - 1) < n_half <= 4 * n_same  # both are ceilings of n0 (w0 / width)^2
    assert stats.n_for_ci_width(np.ones(10), width=0.1) == 10  # no spread: the pilot size suffices


def test_cluster_bootstrap_within_strata_holds_the_stratum_mix_fixed() -> None:
    """Base transcripts (clusters) nested in templates (strata): resampling within strata removes the between-template
    variance that an unstratified bootstrap over 2 strata x 10 clusters would add."""
    rng = np.random.default_rng(0)
    strata = np.repeat(["a", "b"], 100)
    clusters = np.repeat(np.arange(20), 10)
    values = np.where(strata == "a", 0.0, 10.0) + rng.normal(0, 0.1, 200)
    flat = stats.cluster_bootstrap(values, clusters, n_boot=2000, seed=0)
    within = stats.cluster_bootstrap(values, clusters, n_boot=2000, seed=0, strata=strata)
    assert within.std() < 0.1 * flat.std() and within.mean() == pytest.approx(5.0, abs=0.05)
    with pytest.raises(ValueError, match="nested"):
        stats.cluster_bootstrap(values, np.repeat(np.arange(2), 100), strata=np.tile(["a", "b"], 100))


def test_t_cluster_ci_hand_example() -> None:
    # cluster means 1, 2, 3, 4: mean 2.5, sd 1.2910, se 0.6455, t(0.95; 3) = 2.3534 -> half-width 1.5191
    values, clusters = np.repeat([1.0, 2.0, 3.0, 4.0], 3), np.repeat(np.arange(4), 3)
    mean, lo, hi = stats.t_cluster_ci(values, clusters, level=0.90)
    assert mean == pytest.approx(2.5) and lo == pytest.approx(2.5 - 1.5191, abs=1e-3)
    assert hi == pytest.approx(2.5 + 1.5191, abs=1e-3)
    assert math.isnan(stats.t_cluster_ci([1.0, 2.0], [0, 0])[1])


def test_small_g_uses_the_wider_interval_below_thirty_clusters() -> None:
    rng = np.random.default_rng(1)
    few = np.repeat(np.arange(6), 20)
    values = rng.normal(0, 1, 6)[few] + rng.normal(0, 0.1, 120)
    boot = np.quantile(stats.cluster_bootstrap(values, few, n_boot=4000, seed=0), [0.05, 0.95])
    out = stats.small_g_ci(boot, values, few, 0.90)
    _, tlo, thi = stats.t_cluster_ci(values, few, 0.90)
    assert out["t"] == pytest.approx([tlo, thi]) and thi - tlo > boot[1] - boot[0]  # percentile too narrow at G = 6
    assert out["ci"] == pytest.approx([tlo, thi]) and out["method"].startswith("t (G = 6")
    many = np.repeat(np.arange(stats.SMALL_G), 4)
    wide = stats.small_g_ci((-1.0, 1.0), np.zeros(len(many)), many, 0.90)
    assert wide["method"] == "bootstrap" and wide["t"] is None and wide["ci"] == [-1.0, 1.0]


def test_decide_small_g_and_steerability_gate() -> None:
    rng = np.random.default_rng(2)
    clusters = np.repeat(np.arange(5), 40)
    d = rng.normal(0, 0.04, 5)[clusters] + rng.normal(0, 0.01, 200)
    draws = stats.cluster_bootstrap(d, clusters, n_boot=4000, seed=0)
    boot_only = stats.decide(draws, 0.1)
    small = stats.decide(draws, 0.1, values=d, clusters=clusters)
    assert small["ci_method"].startswith("t") and small["ci90_width"] > boot_only["ci90_width"]
    assert small["p_equiv"] >= boot_only["p_equiv"] and small["n_clusters"] == 5
    tight = rng.normal(0, 0.005, 200)
    ok = stats.decide(stats.cluster_bootstrap(tight, None, n_boot=2000), 0.1, values=tight, steerable=True)
    assert ok["verdict"] == "line enough" and ok["ci_method"] == "bootstrap"  # 200 items alone: no small-G
    gated = stats.decide(stats.cluster_bootstrap(tight, None, n_boot=2000), 0.1, values=tight, steerable=False)
    assert gated["verdict"] == "not steerable" and gated["steerable"] is False
    better = stats.decide(np.random.default_rng(3).normal(0.5, 0.05, 4000), 0.1, steerable=False)
    assert better["verdict"] == "curve better"  # a real difference between arms needs no gate


def test_small_g_takes_the_union_not_the_wider_interval() -> None:
    # t interval (2.5 +- 1.519, wider) sits above a narrower bootstrap interval: the lower bound must not rise
    values, clusters = np.repeat([1.0, 2.0, 3.0, 4.0], 3), np.repeat(np.arange(4), 3)
    out = stats.small_g_ci((0.5, 3.0), values, clusters, 0.90)
    assert out["ci"][0] == pytest.approx(0.5) and out["ci"][1] == pytest.approx(2.5 + 1.5191, abs=1e-3)
    assert out["method"].startswith("t+bootstrap union (G = 4")
    inside = stats.small_g_ci((0.0, 5.0), values, clusters, 0.90)  # t inside the bootstrap: bootstrap stands
    assert inside["ci"] == [0.0, 5.0] and inside["method"] == "bootstrap"


def _ladder_data(mu, rng, *, records=20, groups=3, n=20, item_sd=0.15):
    """Per-item rates of `records` records per group at every rung: record effect + binomial noise of n samples."""
    v, r, c, g = [], [], [], []
    for s in range(groups):
        for k in range(records):
            eff = rng.normal(0, item_sd)
            for j, m in enumerate(mu):
                v.append(rng.binomial(n, float(np.clip(m + eff, 0.02, 0.98))) / n)
                r.append(j)
                c.append(f"{s}-{k}")
                g.append(f"g{s}")
    return np.array(v), np.array(r), np.array(c), np.array(g)


def _ladder_passes(mu, sign, trials, seed, need, **kw):
    rng, out = np.random.default_rng(seed), []
    for t in range(trials):
        res = stats.ladder(*_ladder_data(mu, rng, **kw), sign=sign, n_boot=400, seed=t)
        out.append(res["trend_ok"] and len(res["kept"]) >= need)
    return float(np.mean(out))


def test_ladder_rule_flat_fails_graded_passes_at_realistic_n() -> None:
    """Review 6 (exp07 / exp08 ladder rule): at the ladder gates' n (confidence: 20 records x 3 sources, 20 samples;
    refusal: 20 prompts x 5 categories) a graded ladder passes every time and a flat one about 2.5% of the time (the
    one-sided slope test), where the old monotone_tol 0.02 chain kept >= 4 flat rungs ~12% of the time."""
    assert _ladder_passes(np.linspace(0.95, 0.45, 7), -1, 8, 0, 5) == 1.0
    assert _ladder_passes(np.linspace(0.1, 0.4, 7), 1, 8, 1, 4, groups=5, item_sd=0.2) == 1.0
    assert _ladder_passes(np.full(7, 0.7), -1, 40, 2, 5) <= 0.1
    assert _ladder_passes(np.full(7, 0.3), 1, 40, 3, 4, groups=5, item_sd=0.2) <= 0.1


def test_ladder_rule_noisy_reversal_stays_and_a_clear_one_drops_its_rung() -> None:
    """A step reversed by noise (true -0.02 against the sign) does not fail the ladder; a clear reversal (+0.3 when
    agreement should fall) drops that rung from the kept chain, and the rest still passes."""
    noisy = np.linspace(0.95, 0.45, 7)
    noisy[3] = noisy[2] + 0.02
    assert _ladder_passes(noisy, -1, 8, 4, 6) >= 0.75
    clear = np.linspace(0.95, 0.45, 7)
    clear[3] = clear[2] + 0.3
    res = stats.ladder(*_ladder_data(clear, np.random.default_rng(5)), sign=-1, n_boot=400, seed=0)
    assert 3 not in res["kept"] and len(res["kept"]) == 6 and res["trend_ok"]
    assert 3 in res["reversals"]["all"]  # the step into rung 3 rises wholly above 0, pooled


def test_ladder_rule_thin_cells_and_unchecked_groups_never_block() -> None:
    """Cells under min_items items and groups outside `check` never drop a rung; the pooled means always count."""
    v = np.array([0.1, 0.5, 0.9] * 4 + [0.9, 0.1, 0.5])  # four records rise; one record in group b reverses
    r = np.array([0, 1, 2] * 5)
    c = np.repeat(np.arange(5), 3)
    g = np.array(["a"] * 12 + ["b"] * 3)
    res = stats.ladder(v, r, c, g, sign=1, n_boot=200, seed=0, min_items=2)
    assert res["kept"] == [0, 1, 2] and res["means"]["b"] == [None, None, None] and res["n"]["b"] == [1, 1, 1]
    res = stats.ladder(v, r, c, g, sign=1, n_boot=200, seed=0, check=["a"])
    assert res["kept"] == [0, 1, 2] and res["checked"] == ["a", "all"]


def test_tost_power_flags_a_margin_under_2_9_standard_errors() -> None:
    """Review 6: a 90% TOST has 80% power at a true difference of 0 iff the margin is >= (z_0.95 + z_0.80) SE."""
    from statistics import NormalDist

    z = NormalDist()
    assert abs(stats.TOST_POWER_SE - (z.inv_cdf(0.95) + z.inv_cdf(0.90))) < 0.03  # the misses split over two sides
    power = 2 * z.cdf(stats.TOST_POWER_SE - z.inv_cdf(0.95)) - 1  # P(|estimate| + 1.645 SE < X) at diff 0
    assert power == pytest.approx(0.8, abs=0.01)
    assert stats.tost_power(0.28, 0.1)["underpowered"] and not stats.tost_power(0.3, 0.1)["underpowered"]
    assert stats.tost_power(None, 0.1)["underpowered"] is None and stats.tost_power(0.3, 0.0)["ratio"] is None
