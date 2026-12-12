"""Screening worlds for screen.py's go / no-go (design section 3): a graded readout passes and a flat one fails; a
threshold follower (a main effect of the modulator on the logit scale, no interaction) reads "used" and an ignorer
does not; a level that is mostly its prompts' source is flagged; the rung type follows the legs."""

import numpy as np
import pytest

from curveline import screen

N_BOOT = 300


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def world(n_per_bin=80, bins=6, seed=0):
    """Records spread over `bins` level bins, three sources (fixed effects) independent of the bin."""
    rng = np.random.default_rng(seed)
    b = np.repeat(np.arange(bins, dtype=float), n_per_bin)
    src = rng.choice(["a", "b", "c"], len(b))
    rec = np.array([f"r{i}" for i in range(len(b))])
    off = {"a": -0.3, "b": 0.0, "c": 0.4}
    return rng, b, src, rec, np.array([off[s] for s in src])


def test_a_graded_readout_passes_and_a_flat_one_fails():
    rng, b, src, rec, off = world()
    up = sigmoid(-2.5 + 1.0 * b + off + rng.normal(0, 0.3, len(b)))
    flat = sigmoid(0.0 + off + rng.normal(0, 0.3, len(b)))
    g = screen.screen_readout(up, None, b, [src], rec, kind="action", prob=True, expected_sign=1, n_boot=N_BOOT)
    f = screen.screen_readout(flat, None, b, [src], rec, kind="action", prob=True, expected_sign=1, n_boot=N_BOOT)
    assert g["graded"]["ok"] and g["graded"]["est"] == pytest.approx(1.0, abs=0.1) and g["passes"]
    assert g["in_between"]["heldout_bins"] == [1.0, 4.0] and g["in_between"]["held"] == [1.0, 4.0]
    assert not f["graded"]["ok"] and not f["in_between"]["ok"] and not f["passes"]
    down = sigmoid(2.5 - 1.0 * b + off)  # sign-agnostic: a falling readout is graded too, against the expected sign
    d = screen.graded(down, b, [src], rec, prob=True, expected_sign=1, n_boot=N_BOOT)
    assert d["ok"] and d["sign"] == -1 and d["matches_expected"] is False


def test_a_report_needs_its_label_mass_in_every_bin():
    rng, b, src, rec, _ = world()
    rep = 20 + 10 * b + rng.normal(0, 3, len(b))  # a digit report on the raw scale
    mass = np.where(b == 5, 0.3, 0.9)  # unreadable in the top bin
    r = screen.screen_readout(rep, mass, b, [src], rec, kind="report", prob=False, expected_sign=1, n_boot=N_BOOT)
    assert r["graded"]["ok"] and r["in_between"]["ok"] and not r["readable"]["ok"] and not r["passes"]
    ok = screen.screen_readout(rep, np.full(len(b), 0.9), b, [src], rec, kind="report", prob=False, expected_sign=1,
                               n_boot=N_BOOT)  # fmt: skip
    assert ok["passes"] and ok["readable"]["median_mass"]["5"] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="kind"):
        screen.screen_readout(rep, mass, b, [src], rec, kind="other", prob=False, expected_sign=1)


def _modulated(c, inter=0.0, seed=1):
    """Action rows under three modulator values (abstain@50/70/90): logit = 2 - 1.0 bin + c (t - 70) / 20 +
    inter (bin - 2.5)(t - 70) / 20 + source + noise, three rows per record."""
    rng, b, src, rec, off = world(seed=seed)
    t = np.array([50.0, 70.0, 90.0])
    B, S, R, off3 = (np.repeat(x, 3) for x in (b, src, rec, off))
    T = np.tile(t, len(b))
    y = sigmoid(2 - 1.0 * B + c * (T - 70) / 20 + inter * (B - 2.5) * (T - 70) / 20 + off3 + rng.normal(0, 0.3, len(B)))
    return y, T, B, S, R


def test_a_threshold_follower_reads_used_and_an_ignorer_does_not():
    """An ideal threshold follower is additive on the logit scale (a main effect of t, no bin x t interaction): it reads
    "used" (beta_t on the instructed side, a boundary shift of 2 bins >= 1); an ignorer (c = 0) does not, nor does a
    follower whose shift is under a bin; the interaction is reported, never needed."""
    y, T, B, S, R = _modulated(c=1.0)
    m = screen.modulator(y, T, B, [S], R, instructed_sign=1, held_ok=[1.0, 4.0], n_boot=N_BOOT)
    assert m["used"] and m["shift_bins"] == pytest.approx(2.0, rel=0.15) and m["instructed_side"]
    assert abs(m["interaction"]["est"]) < 0.1 * m["beta"]["est"] and m["kept"]  # ~ no interaction, none needed
    y0, T0, B0, S0, R0 = _modulated(c=0.0)
    m0 = screen.modulator(y0, T0, B0, [S0], R0, instructed_sign=1, n_boot=N_BOOT)
    assert not m0["used"] and m0["kept"] == []
    small, T1, B1, S1, R1 = _modulated(c=0.3)  # instructed side, shift 0.6 bins
    ms = screen.modulator(small, T1, B1, [S1], R1, instructed_sign=1, n_boot=N_BOOT)
    assert ms["instructed_side"] and not ms["used"]
    wrong = screen.modulator(y, T, B, [S], R, instructed_sign=-1, n_boot=N_BOOT)  # the other side: not used
    assert not wrong["used"]


def test_a_composition_confounded_level_is_flagged():
    rng, b, src, _, _ = world()
    by_source = {"a": 0.1, "b": 0.5, "c": 0.9}
    level = np.array([by_source[s] for s in src]) + rng.normal(0, 0.03, len(b))
    flagged = screen.surface_r2(level, {"n_words": rng.integers(5, 30, len(b))}, [src])
    assert flagged["flag"] and flagged["r2"] > 0.9
    clean = screen.surface_r2(b + rng.normal(0, 0.5, len(b)), {"n_words": rng.integers(5, 30, len(b))}, [src])
    assert not clean["flag"] and clean["r2"] < 0.2
    one_source = np.where(b >= 1, "a", "b")
    assert not screen.interior_sources(b, one_source)["ok"]
    assert screen.interior_sources(b, src)["ok"]


def test_the_rung_type_follows_the_legs():
    rng, b, src, rec, off = world()
    act = screen.screen_readout(sigmoid(-2.5 + b + off), None, b, [src], rec, kind="action", prob=True,
                                expected_sign=1, n_boot=N_BOOT)  # fmt: skip
    digits = 10 * b + rng.normal(0, 2, len(b))
    yes = sigmoid(-2 + 0.8 * b + rng.normal(0, 0.3, len(b)))
    reps = {name: {**screen.screen_readout(v, np.full(len(b), 0.9), b, [src], rec, kind="report", prob=p,
                                           expected_sign=1, n_boot=N_BOOT),
                   "partial_rank": screen.partial_rank(v, b, [src])}
            for name, v, p in (("conf_stated", digits, False), ("p_commit", yes, True))}  # fmt: skip
    bins = screen.bins_ok(b)
    out = screen.contract({"abstain": act, **reps}, "abstain", ["conf_stated", "p_commit"], "conf_stated", None, {},
                          bins)  # fmt: skip
    assert out["rung_type"] == "coherent rung" and out["report_choice"] == "conf_stated"
    assert out["rung"]["shared_held"] == [1.0, 4.0] and out["modulator"]["used"] is False
    flat = screen.screen_readout(sigmoid(off), None, b, [src], rec, kind="action", prob=True, expected_sign=1,
                                 n_boot=N_BOOT)  # fmt: skip
    single = screen.contract({"abstain": flat, **reps}, "abstain", ["conf_stated", "p_commit"], "conf_stated", None,
                             {}, bins)  # fmt: skip
    assert single["rung_type"] == "single-readout rung" and single["rung"]["single"] == "conf_stated"
    thin = screen.bins_ok(np.repeat(np.arange(6.0), [80, 30, 30, 30, 80, 80]))
    assert not thin["ok"]
    assert screen.contract({"abstain": act, **reps}, "abstain", ["conf_stated"], "conf_stated", None, {},
                           thin)["rung_type"] == "drop"  # fmt: skip


def test_calibration_and_split_half_reliability():
    rng = np.random.default_rng(0)
    true = rng.uniform(0, 1, 300)
    a, bb = rng.binomial(20, true) / 20, rng.binomial(20, true) / 20
    rel = screen.spearman_brown(a, bb)
    assert rel is not None and 0.8 < rel < 1.0
    cal = screen.calibration(true + rng.normal(0, 0.02, 300), (a + bb) / 2, a, bb)
    assert cal["value"] > 0.9 and not cal["warn"]
    bad = screen.calibration(rng.uniform(0, 1, 300), (a + bb) / 2, a, bb)
    assert bad["warn"]
