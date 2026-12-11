"""curveline.controls: line vs prompting on the same damage rows, the KL the line needs to match prompting, the
random_pc null at affine's budget, and the dial-vs-switch overdispersion test (CPU, synthetic data)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from curveline import analysis, controls

N_ROWS = 40
LAMS = [0.25, 0.5, 0.75, 1.0]


def _res(n: int = N_ROWS, noise: float = 0.02, seed: int = 0) -> tuple[dict, dict]:
    """A one-target (level 2, target behaviour 0.5) steer result: unsteered rows read 0.2; affine reads 0.2 + 0.3 lam
    with collateral KL 0.1 lam on the task and neutral sets and 0.3 lam on QA (task-axis KL 0.2 lam); prompting reads
    0.44 with collateral KL 0.05 on task and neutral and none on QA (no QA prompt carries its words); random_pc_k reads
    0.2 + 0.1 (k + 1) lam / 3 at affine's collateral KL."""
    rng = np.random.default_rng(seed)
    arms, lams, vals, ktask, kcoll = [], [], [], [], []

    def add(arm: str, lam: float, v: float, kt: float, kc: tuple[float, float, float]) -> None:
        arms.append(arm)
        lams.append(lam)
        vals.append(v + noise * rng.standard_normal(n))
        ktask.append(np.full(n, kt))
        kcoll.append(kc)

    add("unsteered", 0.0, 0.2, 0.0, (0.0, 0.0, 0.0))
    add("prompting", math.nan, 0.44, 0.03, (0.05, 0.05, math.nan))
    for lam in LAMS:
        add("affine", lam, 0.2 + 0.3 * lam, 0.2 * lam, (0.1 * lam, 0.1 * lam, 0.3 * lam))
        for k in range(3):
            add(f"random_pc_{k}", lam, 0.2 + 0.1 * (k + 1) * lam / 3, 0.2 * lam, (0.1 * lam, 0.1 * lam, 0.3 * lam))
    C = len(arms)
    res = {
        "arm": np.array(arms),
        "lam": np.array(lams, float),
        "target": np.full(C, 2.0),
        "value": np.stack(vals),
        "kl_task": np.stack(ktask),
        "kl_neutral": np.zeros((C, 4)),
        "kl_coll_task": np.array([np.full(n, kc[0]) for kc in kcoll]),
        "kl_coll_neutral": np.array([np.full(4, kc[1]) for kc in kcoll]),
        "kl_coll_qa": np.array([np.full(4, kc[2]) for kc in kcoll]),
        "template": np.array([f"t{i % 10}" for i in range(n)]),
        "level": np.full(n, 1.0),
    }
    res["value0"] = res["value"][0].copy()
    table = analysis.behaviour(np.array([0.2, 0.5, 0.8]), np.array([1.0, 2.0, 3.0]), None)
    res["error"] = np.abs(res["value"] - 0.5)
    return analysis.headline(res, "bias", table), table


def test_line_and_prompting_are_compared_on_the_damage_sets_both_have():
    """Prompting has no QA collateral rows: on the shared sets (task, neutral) the line is read at prompting's own KL
    there (lambda 0.5), not at the all-set axis's lambda 0.3 the dial's own (b) uses."""
    held, _ = _res()
    assert controls.shared_sets(held) == ["task", "neutral"]
    dial_aff = analysis.at_budget(held, "affine", 0.05, "collateral")
    assert dial_aff["lam"][2.0] == pytest.approx(0.3)  # all sets: 0.1667 lam = prompting's 0.05
    out = controls.vs_prompting_same_rows(held, sesoi=0.05, n_boot=200, seed=0)
    assert out["sets"] == ["task", "neutral"] and out["left_out"] == ["qa"] and out["axis"] == "collateral:task+neutral"
    assert out["budget"] == pytest.approx(0.05) and out["affine_lam"][2.0] == pytest.approx(0.5)
    # prompting 0.44 vs the line at lambda 0.5 (0.35): prompting is nearer the target 0.5 by 0.09 > the margin
    assert out["estimate"] == pytest.approx(0.06 - 0.15, abs=0.02) and out["answer"] == "prompting beats steering"
    assert set(out["per_target"]) == {"2"}


def test_the_kl_the_line_needs_to_match_prompting_is_interpolated_along_lambda():
    """The line's bias 0.3 - 0.3 lam reaches prompting's 0.06 at lambda 0.8: collateral KL 0.8 x 0.1667, task-axis KL
    0.16, shared-set KL 0.08 (1.6 x prompting's 0.05); the readout shift (0.24) is reached at the same lambda."""
    held, _ = _res(noise=0.0)
    out = controls.kl_to_match_prompting(held)
    assert out["axes"] == ["collateral", "task", "collateral:task+neutral"]
    for block in (out["per_target"]["2"], out["pooled"]):
        s = block["score"]
        assert s["reached"] and s["lam"] == pytest.approx(0.8) and not s["already_unsteered"]
        assert s["kl"]["collateral"] == pytest.approx(0.8 * 0.5 / 3) and s["kl"]["task"] == pytest.approx(0.16)
        assert s["ratio_to_prompting"]["collateral:task+neutral"] == pytest.approx(1.6)
        assert block["shift"]["lam"] == pytest.approx(0.8)
    held2, _ = _res(noise=0.0)
    held2["value"][1] = 0.499  # prompting nearly on target: the line never gets there within its grid
    held2 = analysis.headline(held2, "bias", analysis.behaviour(np.array([0.2, 0.5, 0.8]), np.array([1.0, 2, 3]), None))
    miss = controls.kl_to_match_prompting(held2)["per_target"]["2"]["score"]
    assert miss["reached"] is False or miss["lam"] == pytest.approx(1.0, abs=0.01)


def test_a_conditions_bias_score_reads_each_source_level_apart():
    """condition_score under bias (analysis.score's rule): rows from source level 1 land 0.2 below the target and rows
    from level 3 0.2 above; per source level the score is 0.2, where one pooled mean would read 0."""
    held = {"signed": np.array([[-0.2, 0.2, -0.2, 0.2, np.nan]]), "level": np.array([1.0, 3.0, 1.0, 3.0, 3.0])}
    assert controls.condition_score(held, 0, "bias") == pytest.approx(0.2)
    assert controls.condition_score({"signed": held["signed"]}, 0, "bias") == pytest.approx(0.0)
    assert controls.condition_score(held, 0, "twin") == pytest.approx(0.2)
    assert math.isnan(controls.condition_score({"signed": np.full((1, 3), np.nan)}, 0, "bias"))


def test_random_pc_is_the_median_direction_at_affines_budget():
    held, _ = _res()
    assert controls.pc_dirs(held) == ["random_pc_0", "random_pc_1", "random_pc_2"]
    m = controls.random_pc_at(held, 0.05, "collateral")
    assert m is not None and m["median_direction"] == 1 and m["lam"][2.0] == pytest.approx(0.3)
    rep = controls.random_pc_report(held, {"collateral": {"anchor": 0.05}}, "anchor", sesoi=0.02, patching=None,
                                    n_boot=200, seed=0)  # fmt: skip
    c = rep["by_axis"]["collateral"]["random_pc_vs_affine"]
    assert c["verdict"] == "affine beats random_pc" and "random_vs_affine" not in rep["by_axis"]["collateral"]
    none = controls.random_pc_report({**held, "arm": np.where(np.char.startswith(held["arm"], "random_pc"), "x",
                                                                held["arm"])}, {}, "anchor", sesoi=0.02,
                                     patching=None, n_boot=50, seed=0)  # fmt: skip
    assert "note" in none


def test_a_failed_controls_part_reads_failed_in_the_gate_note():
    """exp13_block records a part that raised as {"error": ...}; the gate note printed its absent answer as "None".
    It reads "failed: <error>", also for the parts whose lines appear only with results (steered generation,
    cross-talk)."""
    err = {"error": "KeyError: 'kl_coll_task'"}
    names = ("vs_prompting_same_rows", "kl_to_match_prompting", "random_pc", "read_write", "switch_test",
             "steered_generation", "crosstalk")  # fmt: skip
    lines = controls.note_lines(dict.fromkeys(names, err), "anchor")
    assert len(lines) == len(names) and all(v == "failed: KeyError: 'kl_coll_task'" for _, v in lines)
    ok = controls.note_lines({"vs_prompting_same_rows": {"note": "no prompting or no affine arm"}}, "anchor")
    assert ok[0][1].startswith("no prompting or no affine arm") and len(ok) == 5


def _items(rates: np.ndarray, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).binomial(n, rates) / n


def test_overdispersion_tells_a_per_item_dial_from_a_per_item_switch():
    """Known truths, 100 items x 8 replies, 20 seeds each: one shared rate 0.4 reads graded (binomial) almost always;
    40% of items always and 60% never reads switch every time; item rates spread Beta(4, 6) (heterogeneous, graded)
    never read switch. Population rate 0.4 in all three."""
    n, items = 8, 100
    lab = {"shared": [], "switch": [], "beta": []}
    for s in range(20):
        g = np.random.default_rng(100 + s)
        cases = {"shared": np.full(items, 0.4), "switch": (g.random(items) < 0.4).astype(float),
                 "beta": g.beta(4, 6, items)}  # fmt: skip
        for k, p in cases.items():
            lab[k].append(controls.overdispersion(_items(p, n, s) * n, n)["label"])
    assert lab["switch"].count("switch") == 20
    assert lab["shared"].count("switch") == 0 and lab["shared"].count("graded") == 20
    assert lab["beta"].count("switch") == 0
    sw = controls.overdispersion(_items((np.arange(100) < 40).astype(float), n, 0) * n, n)
    assert sw["rho"] > 0.9 and sw["share_at_0_or_n"] == 1.0 and sw["share_at_0_or_n_binomial"] < 0.05
    assert controls.overdispersion(np.zeros(10), n)["label"] == "degenerate"
    assert controls.overdispersion([1, 2], n)["label"] == "undetermined"


def test_switch_test_labels_conditions_and_says_whether_the_population_is_on_target():
    """A switch whose population rate sits on the target gets the 'population on target' label: the case a
    population metric cannot see; a graded condition stays graded; names without a level have no target."""
    n = 8
    sw = _items((np.arange(100) < 40).astype(float), n, 1)
    gr = _items(np.full(100, 0.4), n, 1)
    out = controls.switch_test({"affine|2": {"rate": sw.tolist()}, "curve|2": {"rate": gr.tolist()},
                                "affine|5": {"rate": sw.tolist()}, "unsteered": {"rate": gr.tolist()}}, n,
                               targets={"2": 0.4, "5": 0.9}, margins={"2": 0.05, "5": 0.05})  # fmt: skip
    c = out["conditions"]
    assert c["affine|2"]["label"] == controls.SWITCH_ON and c["affine|2"]["population_on_target"] is True
    assert c["curve|2"]["label"] == controls.GRADED
    assert c["affine|5"]["label"] == controls.SWITCH and c["affine|5"]["population_on_target"] is False
    assert c["unsteered"]["target"] is None and c["unsteered"]["label"] == controls.GRADED
