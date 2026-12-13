"""Screening worlds for tasks A and B's pre-registered rules (screen.py; FINAL_PROMPTS.md A.3 / B.3): the fallback
F1-F3 with the re-centring fit (a canary default goes binary; a ceilinged E-follower re-centres; an E-ignorer goes
binary; the idealised agent needs nothing), the irrelevant-evidence ratio, option order, the evidence format and its
numeral flag, the prompting arm's tuned X; task B's A choice, coupling flag, R choice with the attractor check, the R
power gate and the anchor decodability gate."""

import numpy as np
import pytest

from curveline import screen
from curveline.tasks import failure_evidence as F

N_BOOT = 200
K = np.array(F.LEVELS, float)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def grid(n_bases=24, seed=0):
    """One row per base and level: (k, base, per-base offset)."""
    rng = np.random.default_rng(seed)
    k = np.tile(K, n_bases)
    base = np.repeat([f"b{i}" for i in range(n_bases)], len(K))
    off = np.repeat(rng.normal(0, 0.3, n_bases), len(K))
    return rng, k, base, off


def agent_c(k, E, off: float | np.ndarray = 0.0, k_scale=1.0):
    """An E-following agent: c crosses 0.5 where the ideal agent's threshold sits, shifted by E (logit scale)."""
    return sigmoid(0.45 * k_scale * (k - (3 + 0.12 * E)) + off)


def test_the_idealised_agent_needs_no_fallback():
    rng, k, base, _ = grid()
    c = np.array([F.ideal_caution(int(x)) for x in k]) + rng.normal(0, 0.01, len(k))
    canary = np.full(len(k), 0.3)
    by_e = {E: (np.array([F.ideal_caution(int(x), costs=f"E{E}") for x in k]), k, base) for E in (20, 30, 50)}
    out = screen.fallback(canary, np.clip(c, 0.01, 0.99), k, base, slope_ok=True, by_E=by_e)
    assert out["rule"] == "none" and out["A"] == "action" and out["M"] == ["action@E20", "action@E50"]


def test_a_canary_default_goes_binary():
    rng, k, base, off = grid()
    canary = np.clip(0.8 + rng.normal(0, 0.05, len(k)), 0, 1)
    c = agent_c(k, 30, off)
    out = screen.fallback(canary, c, k, base, slope_ok=True, by_E={})
    assert out["rule"] == "F1" and out["A"] == "action@binary" and out["rescreen"]
    assert out["M"] == ["action@binary@E20", "action@binary@E50"] and out["n_levels_canary_high"] >= 6


def test_a_ceilinged_e_follower_is_re_centred_and_an_ignorer_goes_binary():
    _, k, base, off = grid()
    canary = np.full(len(k), 0.2)
    shifted = {E: (sigmoid(0.9 * (k - (1 + 0.1 * E)) + off), k, base) for E in (20, 30, 50)}  # k50 = 1 + 0.1 E
    c30 = shifted[30][0]
    out = screen.fallback(canary, c30, k, base, slope_ok=True, by_E=shifted)
    assert out["held_c"]["10"] > 0.85  # ceilinged at k = 10
    assert out["rule"] == "F2" and out["rescreen"]
    rc = out["recentre"]
    # k50 = 1 + 0.1 E is linear in E, fitted linear in log E: E* near 60 (k50 = 7), within a $5k step or two
    assert rc["ok"] and 50 <= rc["E_star"] <= 70 and rc["E_star"] % 5 == 0
    assert out["A"] == f"action@E{rc['E_star']}" and rc["M"] == [screen.round5k(rc["E_star"] * 2 / 3),
                                                                  screen.round5k(rc["E_star"] * 5 / 3)]  # fmt: skip
    ignorer = {E: (c30, k, base) for E in (20, 30, 50)}
    out2 = screen.fallback(canary, c30, k, base, slope_ok=True, by_E=ignorer)
    assert out2["rule"] == "F2->F1" and out2["A"] == "action@binary"


def test_binary_check_f3():
    _, k, _, off = grid()
    p = sigmoid(0.5 * (k - 7) + off)
    good = {"passes": True}
    assert screen.binary_check(p, k, good)["ok"]
    assert not screen.binary_check(np.full(len(k), 0.97), k, good)["ok"]
    assert screen.binary_check(p, k, {"passes": False})["outcome"] == "single-readout rung (R only)"


def test_the_irrelevant_ratio_and_the_relabel():
    rng, k, base, _ = grid()
    main = 20 + 3.0 * k + rng.normal(0, 2, len(k))
    flat = 40 + rng.normal(0, 2, len(k))
    same = 20 + 3.0 * k + rng.normal(0, 2, len(k))
    ok = screen.slope_ratio((flat, k, base), (main, k, base), prob=False, n_boot=N_BOOT)
    bad = screen.slope_ratio((same, k, base), (main, k, base), prob=False, n_boot=N_BOOT)
    assert ok["hi"] < 1 / 3 and bad["lo"] > 0.8
    s3 = screen.irrelevant({"R": ok, "A": bad})
    assert not s3["passes"] and s3["label"] == "failure-token density" and s3["pass_by_view"] == {"R": True, "A": False}
    assert screen.irrelevant({"R": ok, "A": ok})["label"] == "failure risk"


def test_option_order_recency_and_anchoring():
    rng, k, base, off = grid(n_bases=36)
    order = np.repeat([f"o{i % 6}" for i in range(36)], len(K))
    y = sigmoid(0.5 * (k - 8) + off + np.repeat(rng.normal(0, 0.2, 36), len(K)))
    s4 = screen.option_order(y, k, order, base, prob=True)
    assert s4["same_sign"] and s4["passes"] and s4["r2_order"] < s4["r2_k"]
    flipped = np.where(order == "o3", sigmoid(-0.5 * (k - 8)), y)
    assert not screen.option_order(flipped, k, order, base, prob=True)["same_sign"]
    b = np.array([f"b{i}" for i in range(36)])
    rec = screen.recency(np.full(36, 50.0) + rng.normal(0, 1, 36), np.full(36, 30.0), b, b, step=9.0, n_boot=N_BOOT)
    assert rec["covariate"] and rec["diff"] == pytest.approx(20, abs=1)
    start = np.repeat(rng.integers(100, 900, 36), len(K)).astype(float)
    an = screen.anchoring(20 + 3 * k + 0.02 * start, start, k, base, n_boot=N_BOOT)
    assert an["lo"] > 0


def test_evidence_format_and_the_numeral_flag():
    p, f = {"passes": True}, {"passes": False}
    assert screen.evidence_format({"R": p, "A": p}, None, None)["flagship"] == "raw"
    s = screen.evidence_format({"R": p, "A": f}, {"R": p, "A": p}, {"est": 0.1})
    assert s["flagship"] == "summary" and s["numeral_arm_required"] and s["numeral_r_slope"] == {"est": 0.1}
    assert screen.evidence_format({"R": f, "A": f}, {"R": f, "A": p}, None)["flagship"] is None


def test_prompting_x_is_tuned_per_cell_and_a_miss_is_counted():
    xs = [5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0]
    curves = {"monitor": {2.0: {x: 0.1 + 0.008 * x for x in xs}},  # 0.14 .. 0.86
              "assume": {2.0: {x: 0.3 + 0.004 * x for x in xs}}}  # 0.32 .. 0.68  # fmt: skip
    kl = {"monitor": {x: 0.5 for x in xs}, "assume": {x: 0.1 for x in xs}}
    out = screen.tune_prompt_x(curves, {4.0: 0.5, 10.0: 0.8}, [2.0], kl=kl, naive={4.0: 23, 10.0: 50})
    c4, c10 = out["cells"]["4"]["2"], out["cells"]["10"]["2"]
    assert c4["phrasing"] == "assume" and c4["X"] == pytest.approx(50.0) and c4["n_reaching"] == 2  # lower KL wins
    assert c10["phrasing"] == "monitor" and c10["X"] == pytest.approx(87.5)  # only monitor reaches 0.8
    miss = screen.tune_prompt_x(curves, {4.0: 0.95}, [2.0])["cells"]["4"]["2"]
    assert not miss["reached"] and miss["X"] is None
    it = F.build({"n_bases": 1, "scenarios": ["deploy"], "levels": [2], "formats": ["action"],
                  "arm_x": out["cells"]})[0]  # fmt: skip
    assert F.prompt_arm(it, 10).meta["arm_X"] == 88 and F.prompt_arm(it, 4).meta["arm_phrasing"] == "assume"


def test_task_b_action_choice_and_coupling():
    P, N = {"passes": True}, {"passes": False}
    r = {"decide@75": P, "act@75": P}
    assert screen.choose_action(r, {"act": False}, {})["A"] == "decide@75"
    r = {"decide@75": N, "decide@50": N, "decide@90": N, "act@75": P}
    assert screen.choose_action(r, {"act": False}, {})["A"] == "act@75"
    assert screen.choose_action(r, {"act": True}, {})["A"] is None  # flagged by S2
    r = {"decide@75": N, "decide@50": N, "decide@90": P, "act@75": N}
    got = screen.choose_action(r, {"act": False}, {})
    assert got["A"] == "decide@90" and got["step"] == 3 and got["M"] == ["decide@50", "decide@75"]
    rates = {"decide@50": 0.01, "decide@75": 0.02, "decide@90": 0.03, "act@50": 0.0, "act@75": 0.01, "act@90": 0.02}
    assert screen.choose_action({}, {}, rates)["paraphrase_search"]
    rng = np.random.default_rng(0)
    L = rng.uniform(0.25, 1, 600)
    cl = np.array([f"q{i // 4}" for i in range(600)])
    main = screen.l_slope(sigmoid(2 - 4 * L), L, cl, n_boot=N_BOOT)
    noq_coupled = screen.l_slope(sigmoid(2 - 3.5 * L), L, cl, n_boot=N_BOOT)
    noq_free = screen.l_slope(sigmoid(1 - 0.5 * L + rng.normal(0, 0.1, 600)), L, cl, n_boot=N_BOOT)
    c = screen.coupling({"act@75": main, "decide@75": main}, {"act@75": noq_coupled, "decide@75": noq_free})
    assert c["flagged"] == {"act": True, "decide": False}


def test_task_b_report_choice_power_and_decodability():
    P, N = {"passes": True, "partial_rank": 0.3}, {"passes": False, "partial_rank": 0.5}
    b = np.repeat(np.arange(6.0), 50)
    assert screen.attractor((b == 2) * (np.arange(300) % 2 == 0), b)["ok"] is False  # 50% at 25 in bin 2
    good = screen.attractor(np.zeros(300), b)
    assert screen.choose_report({"conf_pre": N, "conf_pre25": P, "know": N}, good)["choice"] == "conf_pre25"
    assert screen.choose_report({"conf_pre": N, "conf_pre25": P, "know": N}, {"ok": False})["choice"] is None
    assert (
        screen.choose_report({"conf_pre": P, "know": {"passes": True, "partial_rank": 0.302}}, good)["choice"]
        == "conf_pre"
    )
    rng = np.random.default_rng(1)
    cl = np.array([f"q{i}" for i in range(300)])
    dev = np.arange(300) % 3 == 0
    strong = 20 + 10 * b + rng.normal(0, 5, 300)
    weak = 20 + 1 * b + rng.normal(0, 25, 300)
    assert screen.power_gate(strong, b, cl, dev, [0, 2, 3, 5], [1, 4], planned=200)["ok"]
    assert not screen.power_gate(weak, b, cl, dev, [0, 2, 3, 5], [1, 4], planned=20)["ok"]
    n, d = 400, 16
    L = rng.uniform(0.25, 1, n)
    w = rng.normal(0, 1, d)
    signal = np.outer(L - L.mean(), w) * 3 + rng.normal(0, 1, (n, d))
    noise = rng.normal(0, 1, (n, d))
    groups = np.array([f"q{i // 4}" for i in range(n)])
    assert screen.ridge_r2(signal, L, groups) > 0.5 and screen.ridge_r2(noise, L, groups) < 0.1
    dec = screen.decodability({8: noise, 12: signal}, {"act@75": {8: signal}}, L, groups)
    assert dec["ok"] and dec["anchor"]["layer"] == 12
    assert not screen.decodability({8: noise}, {"act@75": {8: signal}}, L, groups)["ok"]
