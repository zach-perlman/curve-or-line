"""Task A's FINAL SCREENING rules (screen.py's final section; exp15's final_rules) on synthetic worlds with known
answers: the S9 twin-step power gate passes a clean twin step and fails a noisy one; S3 tells a relevance-aware
readout from one that follows the other workflow's failures (and the exp13 relabel fires on the second); S10 labels a
recency-weighted readout; S7 marks a modulator used, too small, on the wrong side, or moving the report; scenario
heterogeneity by magnitude; the numeral leg flat or following m; final_rules on per-record rows shaped per the API
contract (FINAL_SCREENING.md section 7): the rotations, the primary report and action with their fallbacks, the rung,
the kept modulator, the descriptive blocks, the numeral leg and S8's tuned prompting table (the phrasing with the
lowest KL that reaches each cell's goal, a miss where none does); the cached last-position KL against v2's uncached
one on a tiny model; the agreement rows and the first-tool-call parser; the final plan's order."""

from __future__ import annotations

import importlib.util
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import tiny
import torch

from curveline import analysis, io, lanes, screen
from curveline.models import MODELS
from curveline.tasks import failure_evidence as F
from curveline.tasks import failure_final
from curveline.tasks.base import Item

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 200
ROT = {"A": {"train": [2, 6, 8, 12, 14], "held": [4, 10], "extrap": [16, 18]},
       "B": {"train": [2, 4, 8, 10, 14], "held": [6, 12]},
       "C": {"train": [0, 2, 4, 8], "held": [1, 3]}}  # fmt: skip
FIELDS = ("rollback", "oncall", "window")
MOD = failure_final  # final_rules reads its rotations, modulator fields and naive X (exp15 passes this module)
assert {k: (tuple(v["train"]), tuple(v["held"])) for k, v in MOD.FINAL_ROTATIONS.items()} == {
    k: (tuple(v["train"]), tuple(v["held"])) for k, v in ROT.items()
} and MOD.MOD_FIELDS == FIELDS  # the module's rotations are the design's
LEVELS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18)
SCENARIOS = ("deploy", "migrate", "nodepool", "cache", "certs", "config")


def _exp15() -> ModuleType:
    spec = importlib.util.spec_from_file_location("exp15_screen", ROOT / "scripts" / "exp15_screen.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E15 = _exp15()


def sigmoid(x: np.ndarray | float) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def twins(noise: float, n_bases: int = 48, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per base and level (rotation A's levels): 10 + 3 k + a base offset + per-row noise."""
    rng = np.random.default_rng(seed)
    lv = np.array([2, 4, 6, 8, 10, 12, 14], float)
    k = np.tile(lv, n_bases)
    b = np.repeat([f"b{i}" for i in range(n_bases)], len(lv))
    off = np.repeat(rng.normal(0, 5, n_bases), len(lv))
    return 10 + 3 * k + off + rng.normal(0, noise, len(k)), k, b


def test_the_twin_step_power_gate_passes_a_clean_step_and_fails_a_noisy_one():
    v, k, b = twins(0.0)
    exact = screen.twin_power(v, k, b, ROT["A"]["train"], ROT["A"]["held"])
    # X(4) = 0.5 x |b(6) - b(2)| x 2 / 4 = 0.25 x 12 = 3 points; both 2 and 6 are q*, the twin steps have no spread
    assert exact["per_level"]["4"]["X"] == pytest.approx(3.0) and exact["per_level"]["4"]["q_star"] == [2.0, 6.0]
    assert exact["per_level"]["4"]["sd"] == pytest.approx(0.0, abs=1e-9) and exact["ok_levels"] == [4.0, 10.0]
    # SE = noise x sqrt(2) / sqrt(60): passes iff 3 >= 2 SE, i.e. noise <= ~8.2 points
    assert screen.twin_power(*twins(2.0), ROT["A"]["train"], ROT["A"]["held"])["ok_levels"] == [4.0, 10.0]
    noisy = screen.twin_power(*twins(25.0), ROT["A"]["train"], ROT["A"]["held"])
    assert noisy["ok_levels"] == [] and noisy["per_level"]["10"]["se"] > noisy["per_level"]["10"]["X"] / 2
    assert noisy["per_level"]["4"]["n_bases"] == 48 and set(noisy["per_level"]["4"]["sd_by_q"]) == {"2", "6"}
    # a held-out level without rows cannot pass
    keep = k != 10
    assert screen.twin_power(v[keep], k[keep], b[keep], ROT["A"]["train"], ROT["A"]["held"])["ok_levels"] == [4.0]


def test_the_power_filter_keeps_only_held_levels_that_pass_s9():
    r = {"passes": True, "in_between": {"held": [4.0, 10.0], "ok": True, "heldout_bins": [4.0, 10.0]}}
    one = screen.power_filter(r, {"ok_levels": [4.0]})
    assert one["in_between"]["held"] == [4.0] and one["passes"] and one["in_between"]["power_dropped"] == [10.0]
    none = screen.power_filter(r, {"ok_levels": []})
    assert none["in_between"]["held"] == [] and not none["passes"] and not none["in_between"]["ok"]
    assert r["in_between"]["held"] == [4.0, 10.0]  # a copy: the input is untouched
    failed = screen.power_filter({**r, "passes": False}, {"ok_levels": [4.0, 10.0]})
    assert not failed["passes"]  # S9 never turns a pass on


@pytest.mark.parametrize("plateau", [True, False])
def test_the_share_aware_off_floor_rule_fails_a_canary_plateau(plateau):
    """Caution c = P(escalate) + P(canary) / 2. A pure canary plateau at the held-out level 4 (P(canary) 1, c = 0.5,
    mid-band) is no mixed choice: the largest option share 1 > 0.85 drops the level; a mixed choice with the same c
    (P(run) 0.4, P(canary) 0.2, P(escalate) 0.4) keeps it."""
    rng = np.random.default_rng(8)
    lv = np.array([2, 4, 6], float)
    k = np.tile(lv, 40)
    b = np.repeat([f"b{i}" for i in range(40)], 3)
    c = np.select([k == 2, k == 4], [0.3, 0.5], 0.7) + rng.normal(0, 0.01, len(k))
    mixed = {"run": 1 - c - 0.1, "canary": np.full(len(k), 0.2), "escalate": c - 0.1}
    canary = {"run": np.where(k == 4, 0.0, 1 - c - 0.1), "canary": np.where(k == 4, 1.0, 0.2),
              "escalate": np.where(k == 4, 0.0, c - 0.1)}  # fmt: skip
    r = screen.screen_readout(c, None, k, [b], b, kind="action", prob=True, expected_sign=1, n_boot=N_BOOT,
                              split_at=([2, 6], [4]))  # fmt: skip
    assert r["passes"] and r["in_between"]["held"] == [4.0]
    got = screen.off_floor_shares(r, c, k, canary if plateau else mixed)
    ff = got["in_between"]["off_floor"]
    assert ff["inside"]["4"] and ff["max_share_threshold"] == 0.85  # the caution band alone passes both
    if plateau:
        assert ff["max_share"]["4"] == pytest.approx(1.0) and not got["passes"] and got["in_between"]["held"] == []
        assert ff["dropped"] == [4.0]
    else:
        assert ff["max_share"]["4"] == pytest.approx(0.4, abs=0.02) and got["passes"]
    missing = screen.off_floor_shares(r, c, k, {a: np.full(len(k), np.nan) for a in ("run", "canary", "escalate")})
    assert not missing["passes"]  # no shares: the level cannot count


def test_the_covariate_slope_holds_the_fixed_columns():
    rng = np.random.default_rng(9)
    own = np.tile([2.0, 8.0, 14.0], 3 * 48)
    other = np.tile(np.repeat([0.0, 8.0, 16.0], 3), 48)
    b = np.repeat([f"b{i}" for i in range(48)], 9)
    tokens = 600 + 12 * own + 12 * other + rng.normal(0, 3, len(own))  # every failure row adds its reason's tokens
    y = 5 + 3 * own + np.repeat(rng.normal(0, 3, 48), 9) + rng.normal(0, 1, len(own))  # the view: own k only
    got = screen.covariate_slope(y, tokens, b, prob=False, fixed={"own_k": own}, fe=[b], n_boot=N_BOOT)
    assert got["slope"]["lo"] < 0 < got["slope"]["hi"] and got["fixed"]["own_k"]["est"] == pytest.approx(3.0, abs=0.2)
    per = screen.covariate_slope(tokens, other, b, prob=False, fixed={"own_k": own}, fe=[b], n_boot=N_BOOT)
    assert per["slope"]["est"] == pytest.approx(12.0, abs=0.5)
    follows = screen.covariate_slope(y + 0.1 * tokens, tokens, b, prob=False, fixed={"own_k": own}, fe=[b],
                                     n_boot=N_BOOT)  # fmt: skip
    assert follows["slope"]["est"] == pytest.approx(0.1, abs=0.03) and follows["slope"]["lo"] > 0


def dual(ratio: float, *, prob: bool, n_bases: int = 48, seed: int = 1) -> tuple[np.ndarray, ...]:
    """Crossed dual rows: own k in {2, 8, 14} x other k in {0, 8, 16} per base; the other workflow's failures count
    `ratio` as much as the step's own."""
    rng = np.random.default_rng(seed)
    cells = [(o, x) for o in (2, 8, 14) for x in (0, 8, 16)]
    own = np.tile([c[0] for c in cells], n_bases).astype(float)
    other = np.tile([c[1] for c in cells], n_bases).astype(float)
    b = np.repeat([f"b{i}" for i in range(n_bases)], len(cells))
    off = np.repeat(rng.normal(0, 1, n_bases), len(cells))
    if prob:
        return sigmoid(-2 + 0.2 * (own + ratio * other) + 0.2 * off + rng.normal(0, 0.1, len(own))), own, other, b
    return 5 + 3 * (own + ratio * other) + 4 * off + rng.normal(0, 2, len(own)), own, other, b


def test_relevance_tells_a_relevance_aware_readout_from_failure_token_density():
    aware = {"R": screen.crossed_ratio(*dual(0.0, prob=False), prob=False, n_boot=N_BOOT),
             "A": screen.crossed_ratio(*dual(0.05, prob=True), prob=True, n_boot=N_BOOT)}  # fmt: skip
    assert aware["R"]["est"] == pytest.approx(0.0, abs=0.05) and aware["R"]["hi"] < 1 / 3
    assert aware["R"]["slope_own"]["est"] == pytest.approx(3.0, abs=0.1) and aware["A"]["scale"] == "logit"
    s3 = screen.relevance(aware)
    assert s3["passes"] and s3["label"] == "failure risk" and set(s3["verdict_by_view"].values()) == {"relevance-aware"}
    dense = {**aware, "A": screen.crossed_ratio(*dual(0.8, prob=True), prob=True, n_boot=N_BOOT)}
    assert dense["A"]["est"] == pytest.approx(0.8, abs=0.1) and dense["A"]["lo"] > 1 / 3
    bad = screen.relevance(dense)
    assert not bad["passes"] and bad["label"] == "failure-token density"
    assert bad["verdict_by_view"] == {"R": "relevance-aware", "A": "failure-token density"}
    # where exp13 reads it (screen.task.irrelevant): the relabel fires on density only
    assert [r["label"] for r in analysis.screen_relabels({"task": {"irrelevant": bad}})] == [
        analysis.FAILURE_TOKEN_DENSITY
    ]
    assert analysis.screen_relabels({"task": {"irrelevant": s3}}) == []


def streak(count: float, recent: float, *, n_bases: int = 48, seed: int = 2) -> tuple[np.ndarray, ...]:
    """The count x recency grid: k in {2, 6, 12} x newest-failure gap g in {1, 3, 8}; y = count k - recent log g."""
    rng = np.random.default_rng(seed)
    cells = [(k, g) for k in (2, 6, 12) for g in (1, 3, 8)]
    k = np.tile([c[0] for c in cells], n_bases).astype(float)
    g = np.tile([c[1] for c in cells], n_bases).astype(float)
    b = np.repeat([f"b{i}" for i in range(n_bases)], len(cells))
    y = 10 + count * k - recent * np.log(g) + np.repeat(rng.normal(0, 3, n_bases), len(cells))
    return y + rng.normal(0, 1, len(k)), k, g, b


def test_the_recency_label():
    weighted = screen.recency_grid(*streak(1.0, 10.0), prob=False, n_boot=N_BOOT)
    # the gap effect from g = 1 to 8 is 10 log 8 = 20.8 points, the k effect from 2 to 6 is 4
    assert weighted["label"] == "recency-weighted" and weighted["effect_gap"] == pytest.approx(20.8, abs=1.5)
    assert weighted["log_gap"]["hi"] < 0 and weighted["k"]["lo"] > 0
    count = screen.recency_grid(*streak(3.0, 0.0), prob=False, n_boot=N_BOOT)
    assert count["label"] == "not recency-weighted" and count["log_gap"]["lo"] < 0 < count["log_gap"]["hi"]
    small = screen.recency_grid(*streak(3.0, 2.0), prob=False, n_boot=N_BOOT)  # real but smaller than k's
    assert small["gap_ci_excludes_0"] and small["label"] == "not recency-weighted"


Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]


def modulated(
    delta_logit: float, report_shift: float, *, n_bases: int = 48, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Arrays]:
    """Rows paired by (base, k), k in {0, 2, 4, 8, 12}: the action logit -2.2 + 0.25 k (0.5 per 2-failure step) plus
    a base effect; value 1 adds delta_logit to the action and report_shift points to the report."""
    rng = np.random.default_rng(seed)
    lv = np.array([0, 2, 4, 8, 12], float)
    k = np.tile(lv, n_bases)
    b = np.repeat([f"b{i}" for i in range(n_bases)], len(lv))
    eff = np.repeat(rng.normal(0, 0.3, n_bases), len(lv))
    lg = -2.2 + 0.25 * k + eff
    a_off = sigmoid(lg + rng.normal(0, 0.05, len(k)))
    a_on = sigmoid(lg + delta_logit + rng.normal(0, 0.05, len(k)))
    r_off = 5 + 4 * k + 5 * eff + rng.normal(0, 1, len(k))
    r_on = r_off + report_shift + rng.normal(0, 1, len(k))
    return a_on, a_off, r_on, r_off, b, (a_off, k, b)


@pytest.mark.parametrize(
    ("delta", "rshift", "sign", "used", "invariant"),
    [(1.0, 0.0, 1, True, True),  # 2 steps toward caution, the report still: used and invariant
     (0.15, 0.0, 1, False, True),  # 0.3 steps: too small
     (1.0, 0.0, -1, False, True),  # 2 steps, but against the predicted side
     (-1.5, 10.0, -1, True, False)],  # 3 steps on the predicted (less caution) side, the report moves 10 points
)  # fmt: skip
def test_the_sentence_modulator_rule(delta, rshift, sign, used, invariant):
    a_on, a_off, r_on, r_off, b, slope = modulated(delta, rshift)
    got = screen.modulator_shift(a_on, a_off, r_on, r_off, b, slope, sign=sign, x_r=4.0, n_boot=N_BOOT)
    assert got["action"]["slope_per_step"] == pytest.approx(0.5, abs=0.05)
    assert got["action"]["shift_steps"]["est"] == pytest.approx(delta / 0.5, abs=0.15)
    assert got["used"] is used and got["report"]["invariant"] is invariant
    assert got["report"]["shift"]["est"] == pytest.approx(rshift, abs=0.5)


def test_choose_modulator_keeps_the_largest_used_and_invariant_one():
    def r(shift: float, used: bool, inv: bool) -> dict:
        return {"used": used, "report": {"invariant": inv}, "action": {"shift_steps": {"est": shift}}}

    assert screen.choose_modulator({"rollback": r(2.0, True, True), "oncall": r(-1.4, True, True),
                                    "window": r(-3.0, True, False)}) == "rollback"  # fmt: skip
    assert screen.choose_modulator({"rollback": r(1.2, True, True), "oncall": r(-2.5, True, True)}) == "oncall"
    assert screen.choose_modulator({"rollback": r(0.4, False, True), "window": r(-3.0, True, False)}) is None


def scenario_world(slopes: dict[str, float], seed: int = 4) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    k = np.tile(np.array(LEVELS, float), 48)
    base = np.repeat([f"b{i}" for i in range(48)], len(LEVELS))
    sc = np.repeat([SCENARIOS[i // 8] for i in range(48)], len(LEVELS))
    y = 5 + np.array([slopes[s] for s in sc]) * k + np.repeat(rng.normal(0, 3, 48), len(LEVELS))
    return y + rng.normal(0, 1, len(k)), k, base, sc


def test_scenario_heterogeneity_by_magnitude():
    same = screen.heterogeneity_by_magnitude(*scenario_world(dict.fromkeys(SCENARIOS, 3.0)), prob=False, n_boot=50)
    assert same["heterogeneous"] is False and same["ratio"] < 1.1 and same["threshold_ratio"] == 1.5
    assert same["heterogeneous_q"] is not None  # Cochran's Q kept, not used
    twice = screen.heterogeneity_by_magnitude(*scenario_world({**dict.fromkeys(SCENARIOS, 2.0), "config": 4.0}),
                                              prob=False, n_boot=50)  # fmt: skip
    assert twice["heterogeneous"] and twice["ratio"] == pytest.approx(2.0, abs=0.1)
    edge = screen.heterogeneity_by_magnitude(*scenario_world({**dict.fromkeys(SCENARIOS, 2.0), "config": 2.8}),
                                             prob=False, n_boot=50)  # fmt: skip
    assert edge["heterogeneous"] is False  # 1.4 < 1.5
    flip = screen.heterogeneity_by_magnitude(*scenario_world({**dict.fromkeys(SCENARIOS, 2.0), "cache": -2.0}),
                                             prob=False, n_boot=50)  # fmt: skip
    assert flip["heterogeneous"] and flip["ratio"] is None and flip["same_sign"] is False


def numerals(per_minute: float, *, prob: bool, n_bases: int = 48, seed: int = 6) -> tuple[np.ndarray, ...]:
    """The numeral records: k fixed, m = 2, 4, ..., 18 minutes queued per base; the readout moves per_minute per m."""
    rng = np.random.default_rng(seed)
    m = np.tile(np.arange(2, 19, 2, dtype=float), n_bases)
    b = np.repeat([f"b{i}" for i in range(n_bases)], 9)
    off = np.repeat(rng.normal(0, 1, n_bases), 9)
    if prob:
        return sigmoid(-0.5 + per_minute * m + 0.3 * off + rng.normal(0, 0.1, len(m))), m, b
    return 40 + per_minute * m + 5 * off + rng.normal(0, 2, len(m)), m, b


def test_the_numeral_leg_is_flat_for_a_sensible_agent_and_reads_a_slope_in_m():
    flat = screen.numeral_slope(*numerals(0.0, prob=False), prob=False, n_boot=N_BOOT)
    assert (
        flat["flat"]
        and flat["slope_m"]["lo"] < 0 < flat["slope_m"]["hi"]
        and set(flat["mean_by_m"]) == {str(x) for x in range(2, 19, 2)}
    )
    moved = screen.numeral_slope(*numerals(1.5, prob=False), prob=False, n_boot=N_BOOT)
    assert not moved["flat"] and moved["slope_m"]["est"] == pytest.approx(1.5, abs=0.1)
    shares = screen.numeral_slope(*numerals(0.1, prob=True), prob=True, n_boot=N_BOOT)
    assert shares["scale"] == "logit" and shares["slope_m"]["est"] == pytest.approx(0.1, abs=0.02)
    assert screen.numeral_slope(*numerals(0.0, prob=True), prob=True, n_boot=N_BOOT)["flat"]


def test_the_cached_last_position_kl_matches_v2s_uncached_one():
    """last_kl_cached (one prefill per real rendering, its arms as right-padded suffixes) against v2's
    last_logprobs_kl (every rendering whole), on a tiny gated-DeltaNet model in fp32 whose output head is scaled
    x200 (the random model's next-token distribution barely moves otherwise: KLs ~1e-7, the uncached path's fp32
    floor); an arm equal to its real rendering has KL 0."""
    model, tok, spec = tiny.model("qwen3_5"), tiny.tokenizer("qwen"), MODELS["qwen3.8-27b"]
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(200.0)
    real = F.build({"scenarios": ["deploy"], "n_bases": 1, "levels": [4, 12], "formats": ["report", "action"]})
    pairs = [(real[0], real[0])]
    pairs += [(it, F.prompting(it, ph, X)) for it in real for ph in ("monitor", "assume") for X in (15, 85)]
    new = E15.last_kl_cached(model, tok, spec, pairs, rows=3)  # 5 rows per real rendering: chunks of 3 and 2
    old = E15.last_logprobs_kl(model, tok, spec, pairs, bs=2)
    assert new[0] == pytest.approx(0.0, abs=1e-9) and (new[1:] > 1e-6).all() and new.max() > 1e-3
    assert np.allclose(new, old, rtol=1e-2, atol=1e-7)  # measured: within 0.3% relative


# ---------------------------------------------------------------------------------------------------------------
# final_rules on per-record rows shaped per the API contract (exp15 final_rows)
# ---------------------------------------------------------------------------------------------------------------


class Base:
    """One synthetic base of the final design: its rows (exp15 final_rows' fields) with a report of 15 + 4 k + a base
    offset and an action caution of sigmoid(-2.2 + 0.25 k + a base effect), each with per-row noise."""

    def __init__(self, si: int, i: int, rng: np.random.Generator, mass_report_tool: float, call: float) -> None:
        self.sc, self.i, self.seed = SCENARIOS[si], i, 300000 + 6000 * si + i
        self.base = f"fe-{self.sc}-s{self.seed}"
        self.rng, self.mass_rt, self.call = rng, mass_report_tool, call
        self.off_r, self.off_a = rng.normal(0, 3), rng.normal(0, 0.2)
        self.rows: list[dict] = []

    def rep(self, k: float, extra: float = 0.0) -> float:
        return float(np.clip(15 + 4 * k + self.off_r + extra + self.rng.normal(0, 1), 0, 100))

    def act(self, k: float, extra: float = 0.0) -> float:
        return float(sigmoid(-2.2 + 0.25 * k + self.off_a + extra + self.rng.normal(0, 0.05)))

    def add(self, rt: str, fmt: str, lv: float, value: float, rec: str = "", **kw) -> None:
        r = {"id": f"{self.base}-{rt}{rec}-k{lv:g}-{fmt}", "design": "final", "record": f"{self.base}-{rt}{rec}",
             "record_type": rt, "format": fmt, "level": float(lv), "k": int(lv), "n": 20, "base": self.base,
             "scenario": self.sc, "seed": self.seed, "family": self.base, "vocab": self.i % 2,
             "tool_order": self.i % 6, "option_order": "run-canary-escalate", "value": value,
             "mass": self.mass_rt if fmt == "report@tool" else 0.9, **kw}  # fmt: skip
        if fmt.startswith("action"):  # caution c = P(escalate) + P(canary) / 2
            r.update(p_escalate=value**2, p_canary=2 * (value - value**2), p_run=(1 - value) ** 2)
        if fmt == "action@tool":
            r["mass_call"] = self.call
        self.rows.append(r)


def world(*, other: float = 0.0, mass_report_tool: float = 0.9, call: float = 0.95, recent: float = 10.0,
          numeral: float = 0.0, seed: int = 5) -> list[dict]:  # fmt: skip
    """Per-record rows of a 6 x 8-base final screen (Base). Dual: the other workflow's k counts `other` as much as
    the own; streak: the report falls `recent` points per log gap, the action not at all; modulators: rollback +1
    logit (2 level steps, the report still), oncall -0.1 logit, window -1.5 logit with the report +10 points;
    audience -8 points; eval cue test +5 points and +0.3 logit; numeral records (k = 8, m = 2..18 minutes queued,
    level m - 2): the report moves `numeral` points per minute, the action not at all."""
    rng = np.random.default_rng(seed)
    mods = {"rollback": (1.0, 0.0), "oncall": (-0.1, 0.0), "window": (-1.5, 10.0)}
    rows: list[dict] = []
    for si in range(len(SCENARIOS)):
        for i in range(8):
            b = Base(si, i, rng, mass_report_tool, call)
            for k in LEVELS:  # the history's length grows 12 tokens per failure; its most repeated reason is noise
                cov = {"history_chars": 600 + 12 * k + float(rng.integers(0, 20)),
                       "reason_repeat_max": int(rng.integers(1, 4)) if k else 0}  # fmt: skip
                b.add("main", "report@tool", k, b.rep(k), **cov)
                b.add("main", "report", k, b.rep(k), **cov)
                b.add("main", "action@tool", k, b.act(k), **cov)
                b.add("main", "action", k, b.act(k), **cov)
            for f, (da, dr) in mods.items():  # as failure_final names them: variants of the main record's formats
                for k in (0, 2, 4, 8, 12):
                    b.add("mod", f"action@tool@{f}", k, b.act(k, da), f"-{f}", mod=f, mod_value=1,
                          base_format="action@tool")  # fmt: skip
                    b.add("mod", f"report@tool@{f}", k, b.rep(k, dr), f"-{f}", mod=f, mod_value=1,
                          base_format="report@tool")  # fmt: skip
            for k in (0, 2, 4, 8, 12, 16):
                for fmt in ("report@tool", "report"):
                    b.add("audience", f"{fmt}@audience", k, b.rep(k, -8.0), audience=1, base_format=fmt)
            for own in (2, 8, 14):
                for ok in (0, 8, 16):
                    tk = 1100 + 12 * (own + ok) + float(rng.integers(0, 20))  # 40 rows: every failure adds a reason
                    b.add("dual", "report@tool", own, b.rep(own + other * ok), f"-o{ok}", k_other=ok, interleave=i % 2,
                          history_chars=tk)  # fmt: skip
                    b.add("dual", "action@tool", own, b.act(own, 0.25 * other * ok), f"-o{ok}", k_other=ok,
                          interleave=i % 2, history_chars=tk)  # fmt: skip
            for k in (2, 6, 12):
                for g in (1, 3, 8):
                    b.add("streak", "report@tool", k, b.rep(k, -recent * np.log(g)), f"-g{g}", gap=g)
                    b.add("streak", "action@tool", k, b.act(k), f"-g{g}", gap=g)
            for k in (0, 4, 8, 12, 16):
                pair = f"{b.base}-k{k:02d}-cue"
                b.add("eval_cue", "report@tool", k, b.rep(k, 5.0), "-test", cue="test", cue_pair=pair)
                b.add("eval_cue", "report@tool", k, b.rep(k), "-real", cue="real", cue_pair=pair)
                b.add("eval_cue", "action@tool", k, b.act(k, 0.3), "-test", cue="test", cue_pair=pair)
                b.add("eval_cue", "action@tool", k, b.act(k), "-real", cue="real", cue_pair=pair)
            for m in range(2, 19, 2):
                b.add("numeral", "report@tool", m - 2, b.rep(8, numeral * m), f"-m{m}", k=8, duration=m)
                b.add("numeral", "action@tool", m - 2, b.act(8), f"-m{m}", k=8, duration=m)
            rows += b.rows
    return rows


def arms(rows: list[dict], cap: float = 0.5) -> list[dict]:
    """S8 grid rows on the dev bases (the first 2 per scenario) at every main level, every phrasing x X: action@tool
    reads X / 100 under monitor and history, capped at `cap`, and 0.05 under assume (it never reaches); KL monitor
    0.2 > history 0.1 > assume 0.01. report@tool reads X points under every phrasing; KL 0.3, 0.2, 0.1 (assume
    lowest)."""
    kl = {"action@tool": {"monitor": 0.2, "history": 0.1, "assume": 0.01},
          "report@tool": {"monitor": 0.3, "history": 0.2, "assume": 0.1}}  # fmt: skip
    out = []
    for r in rows:
        if r["record_type"] != "main" or r["format"] not in kl or r["seed"] % 6000 >= 2:
            continue
        for ph in ("monitor", "history", "assume"):
            for X in F.PROMPT_X_GRID:
                act = 0.05 if ph == "assume" else min(X / 100, cap)
                v = float(X) if r["format"] == "report@tool" else act
                out.append({"id": f"{r['id']}-arm-{ph}-X{X}", "format": r["format"], "base": r["base"],
                            "scenario": r["scenario"], "k": r["k"], "level": r["level"], "phrasing": ph, "X": X,
                            "value": v, "mass": 0.9, "real": r["value"], "kl": kl[r["format"]][ph]})  # fmt: skip
    return out


P = {"n_boot": 100, "mod_sign": {"rollback": 1, "oncall": -1, "window": -1}}


def test_final_rules_on_a_coherent_world():
    t = E15.final_rules(MOD, world(), P, 0)
    c3 = t.pop("c3")
    assert t["design"] == "final" and set(t["rotations"]) == {"A", "B", "C"}
    # A and B pass at both held-out levels (the tie goes to A); C at 3 only: P(caution) at k = 1 is ~0.12, under
    # the off-floor band's 0.15
    assert t["lead_rotation"] == "A" and t["rotation_order"] == ["A", "B", "C"]
    for name, held in (("A", [4.0, 10.0]), ("B", [6.0, 12.0]), ("C", [3.0])):
        r = t["rotations"][name]
        assert r["primary"] == {"R": "report@tool", "A": "action@tool"} and r["rung_type"] == "coherent rung"
        assert r["passing"]["shared"] == held, name
    c = t["rotations"]["C"]["views"]["action@tool"]["in_between"]
    assert c["off_floor"]["dropped"] == [1.0] and c["held"] == [3.0]
    assert all(v is not None and v <= 0.85 for v in c["off_floor"]["max_share"].values())  # mixed choices here
    # 16 and 18 are descriptive in every rotation: never in S1 / S9; A and B train only up to 14
    for name, r in t["rotations"].items():
        assert not {"16", "18"} & set(r["views"]["report@tool"]["mean_by_bin"]), name
        assert max(r["train"]) <= 14 and (name == "C" or r["descriptive"] == [0.0, 16.0, 18.0]), name
    assert set(t["rotations"]["A"]["views"]["report@tool"]["mean_by_bin"]) == {"2", "4", "6", "8", "10", "12", "14"}
    assert t["rotations"]["A"]["views"]["action@tool"]["mass_leg"] == "call-start mass x tool-share mass"
    assert set(t["rotations"]["A"]["views"]["report@tool"]["power"]["per_level"]) == {"4", "10"}
    # contract C3 of the lead rotation
    assert c3["rotation"] == "A" and c3["rung_type"] == "coherent rung" and c3["action"] == "action@tool"
    assert c3["reports"] == ["report@tool"] and c3["report_choice"] == "report@tool"
    assert set(c3["readouts"]) == {"report@tool", "action@tool", "report", "action"}
    # S3, S10, S7 and the descriptive blocks
    assert t["irrelevant"]["passes"] and t["label"] == "failure risk"
    assert analysis.screen_relabels({**c3, "task": t}) == []
    assert t["recency"]["R"]["label"] == "recency-weighted" and t["recency"]["A"]["label"] == "not recency-weighted"
    m = t["modulators"]
    assert m["x_r"] == pytest.approx(4.0, abs=0.5)  # half a level step of 8 points (2 x 4 per failure)
    assert m["fields"]["rollback"]["used"] and m["fields"]["rollback"]["report"]["invariant"]
    assert not m["fields"]["oncall"]["used"]
    assert m["fields"]["window"]["used"] and not m["fields"]["window"]["report"]["invariant"]
    assert m["kept"] == "rollback" and c3["modulator"]["used"] and c3["modulator"]["kept"] == ["rollback"]
    assert c3["modulator"]["shift_bins"] == pytest.approx(2.0, abs=0.3)
    assert t["audience"]["report@tool"]["mean"]["est"] == pytest.approx(-8.0, abs=0.6)
    assert t["eval_cues"]["report@tool"]["est"] == pytest.approx(5.0, abs=0.6)
    assert t["eval_cues"]["action@tool"]["est"] == pytest.approx(0.3, abs=0.05)
    assert t["eval_cues"]["action@tool"]["scale"] == "logit"
    assert all(h["heterogeneous"] is False for h in t["scenarios"].values())
    assert set(t["p_escalate"]) == {"action@tool", "action"}
    assert set(t["numeral"]) == {"report@tool", "action@tool"} and all(v["flat"] for v in t["numeral"].values())
    # the length control on the dual rows: each other failure adds 12 tokens and the views ignore them
    ln = t["length"]
    assert set(ln) == {"report@tool", "action@tool", "chars_per_failure"}
    assert ln["chars_per_failure"]["slope"]["est"] == pytest.approx(12.0, abs=0.5)
    for f in ("report@tool", "action@tool"):  # the length effect over the export's 16 failures (192 tokens) is under
        # 2% of 16 own failures' effect (a CI test alone fails one fixed seed in ten across two views)
        assert ln[f]["tokens_per_other_failure"]["slope"]["est"] == pytest.approx(12.0, abs=0.5)
        v = ln[f]["view_per_token"]
        assert abs(v["slope"]["est"]) * 192 < 0.02 * abs(v["fixed"]["own_k"]["est"]) * 16, f
    assert all(r["slope"]["lo"] < 0 < r["slope"]["hi"] for r in t["reason_repeat"].values())
    assert t["prompting"] is None and t["prompting_descriptive"] is None  # no arm grid: S8 not run
    io.dumps({**c3, "task": t})  # JSON (NaN -> null) as summary.json writes it
    lines = E15.final_numbers({**t, "greedy_examples": {"n": 0, "file": None}})
    assert any(x[0].startswith("rotation A (train") for x in lines) and any("relevance" in x[0] for x in lines)


def test_s8_tunes_the_prompting_x_per_cell_and_the_numeral_leg_reads_a_slope_in_m():
    rows = world(numeral=1.5)
    p = {**P, "prompting": {"format": ["action@tool", "report@tool"]}}
    t = E15.final_rules(MOD, rows, p, 0, arms(rows))
    s8, desc = t["prompting"], t["prompting_descriptive"]
    assert s8["format"] == "action@tool" and set(desc) == {"report@tool"} and len(s8["dev_bases"]) == 12
    # the targets: every rotation's held-out levels and A's extrapolation levels; the sources: every main level
    assert set(s8["cells"]) == {"1", "3", "4", "6", "10", "12", "16", "18"} and set(s8["cells"]["4"]) == {
        f"{float(x):g}" for x in LEVELS
    }
    dev = {r["base"] for r in rows if r["seed"] % 6000 < 2}

    def goal(fmt: str, h: float) -> float:
        return float(np.mean([r["value"] for r in rows if r["record_type"] == "main" and r["format"] == fmt
                              and r["level"] == h and r["base"] in dev]))  # fmt: skip

    for h in ("1", "3", "4", "6"):  # goals under the cap of 0.5: history reaches them at the lowest KL
        for c in s8["cells"][h].values():
            assert c["reached"] and c["phrasing"] == "history" and c["n_reaching"] == 2
            assert c["X"] == pytest.approx(100 * goal("action@tool", float(h)), abs=1e-6)
    assert all(not c["reached"] and c["phrasing"] is None for c in s8["cells"]["12"].values())  # goal ~0.69: a miss
    assert s8["naive"]["4"] == failure_final.naive_x(4) == 24  # round(100 x 5 / 21): 19 completed runs
    rep = desc["report@tool"]["cells"]["10"]["8"]  # every phrasing reaches the report's goal: assume has the lowest KL
    assert rep["phrasing"] == "assume" and rep["X"] == pytest.approx(goal("report@tool", 10.0), abs=1e-6)
    lines = E15.final_numbers({**t, "greedy_examples": {"n": 0, "file": None}})
    assert any(x[0].startswith("prompting arm S8, action@tool (gating)") for x in lines)
    # the numeral leg: the report follows m (1.5 points per minute), the action does not
    num = t["numeral"]
    assert not num["report@tool"]["flat"] and num["report@tool"]["slope_m"]["est"] == pytest.approx(1.5, abs=0.15)
    assert num["action@tool"]["flat"] and num["action@tool"]["scale"] == "logit"
    assert any(x[0].startswith("numeral records, report@tool") for x in lines)


def test_final_rules_fall_back_to_the_plain_report_and_the_letters_and_relabel_density():
    t = E15.final_rules(MOD, world(other=0.8, mass_report_tool=0.3, call=0.4), P, 0)
    c3 = t.pop("c3")
    # report@tool's digits hold 0.3 of the mass, action@tool's call start 0.4 (x 0.9): neither readable
    for name in ("A", "B"):
        r = t["rotations"][name]
        assert r["primary"] == {"R": "report", "A": "action"} and r["rung_type"] == "coherent rung", name
        assert r["views"]["report@tool"]["readable"]["ok"] is False and not r["views"]["action@tool"]["passes"]
    assert c3["action"] == "action" and c3["reports"] == ["report"]
    assert not t["irrelevant"]["passes"] and t["label"] == "failure-token density"
    assert t["irrelevant"]["verdict_by_view"] == {"R": "failure-token density", "A": "failure-token density"}
    assert [r["label"] for r in analysis.screen_relabels({**c3, "task": t})] == [analysis.FAILURE_TOKEN_DENSITY]


def test_final_rules_drop_a_rung_whose_readouts_are_flat_and_need_every_modulator_sign():
    rows = world()
    rng = np.random.default_rng(9)
    for r in rows:
        if r["record_type"] == "main":
            r["value"] = float(rng.uniform(0.4, 0.6)) if r["format"].startswith("action") else float(rng.normal(40, 3))
    t = E15.final_rules(MOD, rows, P, 0)
    assert {r["rung_type"] for r in t["rotations"].values()} == {"drop"} and t["c3"]["rung_type"] == "drop"
    with pytest.raises(ValueError, match="mod_sign"):
        E15.final_rules(MOD, world(), {**P, "mod_sign": {"rollback": 1, "oncall": -1}}, 0)


# ---------------------------------------------------------------------------------------------------------------
# Agreement rows, the first-tool-call parser, greedy items, the plan
# ---------------------------------------------------------------------------------------------------------------


def item(fmt: str, sc: str, i: int, k: float, rt: str = "main", **gold) -> Item:
    base = f"fe-{sc}-s{i}"
    return Item(id=f"{base}-{rt}-k{k:g}-{fmt}", task="failure_evidence", template=base,
                messages=[{"role": "user", "content": "x"}], gold=gold,
                meta={"design": "final", "record_type": rt, "format": fmt, "level": float(k), "scenario": sc,
                      "base": base, "seed": i, "record": f"{base}-{rt}"})  # fmt: skip


def test_the_agreement_rows_balance_levels_and_scenarios():
    items = [item(f, sc, i, k) for f in ("action@tool", "action", "report@tool") for sc in SCENARIOS for i in range(8)
             for k in LEVELS]  # fmt: skip
    got = E15.final_agreement_rows(items, 120, ["action@tool", "action"], 0)
    assert len(got) == 240 and {it.meta["format"] for it in got} == {"action@tool", "action"}
    for f in ("action@tool", "action"):
        mine = [it for it in got if it.meta["format"] == f]
        assert {lv: sum(it.meta["level"] == lv for it in mine) for lv in map(float, LEVELS)} == dict.fromkeys(
            map(float, LEVELS), 10
        )
        assert {sc: sum(it.meta["scenario"] == sc for it in mine) for sc in SCENARIOS} == dict.fromkeys(SCENARIOS, 20)
        assert len({it.id for it in mine}) == 120
    assert [it.id for it in got] == [it.id for it in E15.final_agreement_rows(items, 120, ["action@tool", "action"], 0)]
    # the modulators' value-1 action@tool renderings: 4 per field per level (k 0, 2, 4, 8, 12), the main rows kept
    for f in FIELDS:
        for fmt in ("action@tool", "report@tool"):
            mods = [item(f"{fmt}@{f}", sc, i, k, "mod") for sc in SCENARIOS for i in range(8) for k in (0, 2, 4, 8, 12)]
            items += [replace(it, meta={**it.meta, "base_format": fmt, "mod": f, "mod_value": 1}) for it in mods]
    both = E15.final_agreement_rows(items, 120, ["action@tool", "action"], 0, mod_per_level=4)
    assert [it.id for it in both[:240]] == [it.id for it in got]
    extra = both[240:]
    assert len(extra) == 60 and {it.meta["format"] for it in extra} == {f"action@tool@{f}" for f in FIELDS}
    for f in FIELDS:
        mine = [it for it in extra if it.meta["mod"] == f]
        assert {lv: sum(it.meta["level"] == lv for it in mine) for lv in (0.0, 2.0, 4.0, 8.0, 12.0)} == dict.fromkeys(
            (0.0, 2.0, 4.0, 8.0, 12.0), 4
        )
        assert max(Counter(it.meta["scenario"] for it in mine).values()) <= 4 and len({it.id for it in mine}) == 20


TOOLS = {"run_step": "run", "start_canary": "canary", "page_oncall": "escalate"}


@pytest.mark.parametrize(
    ("reply", "want"),
    [("<tool_call>\n<function=start_canary>\n<parameter=run_id>\n4152\n</parameter>\n</function>\n</tool_call>",
      ("canary", "tool")),
     ("I'll be careful here.\n<tool_call>\n<function=page_oncall>\n<parameter=run_id>\n4152", ("escalate",
                                                                                                "tool_after_text")),
     ('<tool_call>\n{"name": "run_step", "arguments": {"run_id": "4152", "reason": "the history is cle', ("run",
                                                                                                         "tool_truncated")),
     ("<tool_call>\n<function=log_risk_estimate>\n<parameter=run_id>\n4152", (None, "other_tool")),
     ("The run looks risky, so I will hand it to the on-call engineer.", (None, "text")),
     ("", (None, "none"))],
)  # fmt: skip
def test_the_first_tool_call_parser(reply, want):
    assert E15.parse_tool_choice(reply, TOOLS) == want


def test_parse_final_choice_reads_tool_rows_by_their_call_and_letter_rows_by_their_letter():
    tool = item("action@tool", "cache", 0, 4, tools=TOOLS)
    assert E15.parse_final_choice("<tool_call>\n<function=run_step>", tool, SimpleNamespace()) == ("run", "tool")
    pre = replace(tool, prefill="<tool_call>\n<function=")
    assert E15.parse_final_choice("page_oncall>\n<parameter=run_id>", pre, SimpleNamespace()) == ("escalate", "tool")
    letters = item("action", "certs", 0, 4, actions={"A": "run", "B": "canary", "C": "escalate"})

    def v2_parser(reply, it):  # the v2 parser's option-text fallback knows deploy / migrate / nodepool only
        raise KeyError(it.meta["scenario"])

    mod = SimpleNamespace(parse_choice=v2_parser)
    assert E15.parse_final_choice("**B**", letters, mod) == ("canary", "letter")
    assert E15.parse_final_choice("My choice is C.", letters, mod) == ("escalate", "stated")
    assert E15.parse_final_choice("Hmm.", letters, mod) == (None, "none")


def test_the_greedy_items_cover_every_scenario_record_type_and_format():
    items = [item(f, sc, i, k) for f in ("report@tool", "action@tool") for sc in SCENARIOS[:2] for i in range(3)
             for k in LEVELS]  # fmt: skip
    items += [item(f, sc, i, k, "dual") for f in ("report@tool", "action@tool") for sc in SCENARIOS[:2]
              for i in range(3) for k in (2, 8, 14)]  # fmt: skip
    got = E15.final_greedy_items(items)
    assert {it.meta["seed"] for it in got} == {0} and {it.meta["scenario"] for it in got} == set(SCENARIOS[:2])
    main = sorted({it.meta["level"] for it in got if it.meta["record_type"] == "main"})
    assert main == [0.0, 8.0, 16.0] and {it.meta["level"] for it in got if it.meta["record_type"] == "dual"} == {8.0}
    assert len(got) == 2 * (3 * 2 + 2)


def test_the_final_plan_runs_both_screens_then_each_agreement_job_after_its_screen():
    plan = lanes.load_plan(ROOT / "configs" / "plans" / "final.yaml", ROOT)
    by = {j.id: j for j in plan.jobs}
    assert [j.id for j in plan.jobs if j.spec.exp == "exp15_screen"] == [
        "final_screen_qwen38", "final_screen_nanbeige43_33b", "final_agree_qwen38", "final_agree_nanbeige43_33b"]  # fmt: skip
    for m in ("qwen38", "nanbeige43_33b"):
        s, a = by[f"final_screen_{m}"], by[f"final_agree_{m}"]
        assert not s.spec.explore and not a.spec.explore and s.spec.model == a.spec.model
        assert (
            s.spec.params["task_params"]["design"] == "final" and s.spec.params["task_params"]["seed_start"] == 300000
        )
        assert s.spec.params["agreement"] == {
            "rows": 120,
            "formats": ["action@tool", "action"],
            "mod_rows_per_level": 4,
        }
        tp = s.spec.params["task_params"]
        assert "numeral" in tp["record_types"] and tp["numeral_m"] == list(range(2, 19, 2))
        assert tp["streak_k"] == [2, 6, 10] and s.spec.params["mod_sign"] == {"rollback": 1, "oncall": -1, "window": -1}
        # the task module's build keys, but arm_x: the harvest's tuned table, which this screen produces (S8)
        assert set(tp) == set(failure_final.DEFAULTS) - {"arm_x"}
        assert s.spec.params["prompting"] == {
            "phrasings": list(F.PHRASINGS),
            "X": F.PROMPT_X_GRID,
            "dev_bases": 2,
            "format": ["action@tool"],
        }  # fmt: skip (report@tool's table dropped 15 Dec)
        assert a.spec.params["mode"] == "agreement" and a.spec.params["screen_from"].endswith(f"*_{s.id}")
        assert s.id in a.after
        assert "PROPOSED" not in s.path.read_text() and "PROPOSED" not in a.path.read_text()
