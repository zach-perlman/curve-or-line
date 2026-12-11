"""The headline metric (twin per-row error, population bias), the collateral damage axis, the in-rung sensitivity
and oracle-closes gates, full strength, the two-axis agreement and the leave-one-level-out curve test, on synthetic
steer results; and collateral KL through steer_eval on a tiny model."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import tiny
import torch

from curveline import analysis, passes, pipeline, steer
from curveline.prompts import Row
from curveline.readouts import Readout

X = 0.1  # the margin (half the behaviour step between neighbouring levels)
TARGETS = (1.0, 4.0)
GRID = {0.5: 0.1, 1.0: 0.2}  # lambda -> KL on every axis (task, neutral, collateral)


def _res(arms: dict[str, Any], *, n: int = 240, sd: float = 8 * X, seed: int = 0, grid: dict = GRID) -> dict:
    """A steer result: per (target, row) twin readouts spread with SD `sd` around the level's behaviour; each arm's
    value at each lambda = arms[arm](lam, twin, rng); "error" is the "row" metric (|value - table mean|)."""
    rng = np.random.default_rng(seed)
    b = {1.0: 0.0, 4.0: 0.8}
    z = rng.standard_normal(n)  # a row's own offset, shared by its twins (the same transcript at both targets)
    twin = np.stack([b[h] + sd * z + 0.05 * X * rng.standard_normal(n) for h in TARGETS])
    v0 = 0.4 + sd * z
    conds = []
    for t, h in enumerate(TARGETS):
        conds.append(("unsteered", 0.0, h, v0, 0.0))
        conds += [(arm, lam, h, f(lam, twin[t], rng), kl) for arm, f in arms.items() for lam, kl in grid.items()]
    arm, lam, target, value, kl = zip(*conds, strict=True)
    value = np.array(value)
    table = {"levels": list(TARGETS), "mean": [b[h] for h in TARGETS], "sd": [sd, sd], "n": [n, n]}
    err = np.abs(value - np.array([b[h] for h in target])[:, None])
    klm = np.outer(kl, np.ones(n))
    return {"arm": np.array(arm), "lam": np.array(lam), "target": np.array(target), "value": value, "error": err,
            "kl_task": klm, "kl_neutral": np.outer(kl, np.ones(20)), "template": np.array([f"t{i % 40}" for i in range(n)]),
            "value0": v0, "row": np.arange(n), "level": np.zeros(n), "twin": twin, "twin_target": np.array(TARGETS),
            "table": table}  # fmt: skip


def on(shift: float, jitter: float = 0.02 * X) -> Any:
    """An arm that lands at its twin + shift (lambda 1; half way at 0.5), with a little per-row jitter."""
    return lambda lam, twin, rng: twin + lam * shift + jitter * rng.standard_normal(len(twin))


def _analyse(res: dict, metric: str, **kw: Any) -> dict:
    h = analysis.headline(res, metric, res["table"])
    return analysis.analyse_arms(h, budgets={"b": 0.2}, sesoi=X, table=res["table"], n_boot=500, axis="task", **kw)


def test_the_twin_metric_sees_a_biased_line_the_old_metric_misses():
    """Within-level SD 8X, the line biased by 2X: per-row twin errors call it ("curve better"); the "row" metric's
    paired difference is ~0.2X (folded normal) and reads "line enough" (its secondary)."""
    res = _res({"affine": on(2 * X), "curve": on(0.0), "oracle": on(0.0)})
    a = _analyse(res, "twin")
    e = a["by_budget"]["b"]
    c = e["comparisons"]["affine_vs_curve"]
    assert a["metric"] == "twin" and c["metric"] == "twin" and c["verdict"] == "curve better"
    assert c["estimate"] == pytest.approx(2 * X, rel=0.05)
    old = e["secondary_row_metric"]["affine_vs_curve"]
    assert old["verdict"] == "line enough" and abs(old["estimate"]) < 0.5 * X
    assert e["arms"]["affine"]["signed"]["mean"] == pytest.approx(2 * X, rel=0.05)
    assert e["arms"]["affine"]["error_row"]["metric"].startswith("secondary")
    assert all(d["affine_vs_curve"]["verdict"] == "curve better" for d in e["per_level"].values())
    h = analysis.headline(res, "twin", res["table"])
    np.testing.assert_allclose(h["error"], np.abs(h["value"] - h["goal"]))
    np.testing.assert_allclose(h["error_row"], res["error"])
    with pytest.raises(ValueError, match="twin readouts"):
        analysis.headline({k: v for k, v in res.items() if k != "twin"}, "twin", res["table"])


def test_population_bias_decides_for_confidence_and_refusal():
    """A shifted population mean (2X) is "curve better" on the bias metric; unshifted arms are "line enough"."""

    def mean_at(shift: float) -> Any:  # rows spread as the real ones, the population mean moved by `shift`
        return lambda lam, twin, rng: twin + lam * shift

    kw = {"sd": 2 * X, "n": 400}  # the bias's own noise is sd / sqrt(n): the bias metric needs n for its margin
    a = _analyse(_res({"affine": mean_at(2 * X), "curve": mean_at(0.0), "oracle": mean_at(0.0)}, **kw), "bias")
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "curve better" and c["stat"].startswith("population bias")
    assert c["estimate"] == pytest.approx(2 * X, abs=0.5 * X)
    assert a["by_budget"]["b"]["arms"]["affine"]["error"]["method"] == "bootstrap (population bias)"
    same = _analyse(_res({"affine": mean_at(0.0), "curve": mean_at(0.0), "oracle": mean_at(0.0)}, **kw), "bias")
    assert same["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"


def test_the_bias_metric_scores_each_source_level_apart():
    """Rows steered to a target come from source levels below and above it. A line short from both sides (1.6X below
    the target for rows from below, 1.6X above for rows from above) has a population mean ~0 at the target: pooled per
    target, the bias read it "line enough" against an on-target curve and passed the line-hits-target gate (bug-hunt
    probe 2). Per (target, source level) cell it is 1.6X off: "curve better", and the gate fails. Without source
    levels there is one cell per target (the pooled statistic)."""
    n = 400
    src = np.where(np.arange(n) % 2, 3.0, 6.0)
    side = np.where(src < 4.5, -1.0, 1.0)

    def short(lam: float, twin: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return twin + lam * side * 1.6 * X

    def exact(lam: float, twin: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return twin.copy()

    res = _res({"affine": short, "curve": exact, "oracle": exact}, n=n, sd=2 * X)
    res["level"] = src
    m = analysis.arms_at(analysis.headline(res, "bias", res["table"]), None, lam=1.0)
    c = analysis.compare_metric(m["affine"], m["curve"], X, n_boot=400, seed=0)
    assert c["verdict"] == "curve better" and c["n_cells"] == 4 and c["stat"].startswith("population bias: mean over")
    assert c["estimate"] == pytest.approx(1.6 * X, abs=0.3 * X)
    assert analysis.score(m["affine"]) == pytest.approx(1.6 * X, abs=0.3 * X)
    assert analysis.hits_target(m, "affine", "oracle", X, n_boot=400, seed=0)["ok"] is False
    assert float(np.nanmean(analysis.paired_values(m["affine"], m["curve"]))) == pytest.approx(c["estimate"])
    pooled = {a: {**v, "level": None} for a, v in m.items()}  # no source levels: one cell per target, they cancel
    assert analysis.compare_metric(pooled["affine"], pooled["curve"], X, n_boot=400, seed=0)["verdict"] == "line enough"
    assert analysis.hits_target(pooled, "affine", "oracle", X, n_boot=400, seed=0)["ok"] is True


def test_the_sensitivity_check_declares_a_blind_metric():
    """snap reading no worse than the oracle blinds the rung: "metric blind", per level and pooled; a working check
    lets the verdict stand; strict + a missing snap: check missing. The mis-aimed line reading no worse than affine
    (a line that cannot resolve a level step, as near the end of a curved code) is reported under line_aim, with what
    it measures, and never blinds the rung."""
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0), "snap_lo": on(2 * X), "snap_hi": on(2 * X),
            "misaimed": on(-2 * X)}  # fmt: skip
    a = _analyse(_res(good), "twin", checks=True)
    e = a["by_budget"]["b"]
    assert e["sensitivity"]["pooled"]["ok"] and e["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    assert e["sensitivity"]["pooled"]["pairs"]["snap_vs_oracle"]["lo"] > 0
    assert set(e["sensitivity"]["pooled"]["pairs"]) == {"snap_vs_oracle"}
    aim = e["sensitivity"]["pooled"]["line_aim"]["misaimed_vs_affine"]
    assert aim["ok"] and aim["measures"] == analysis.LINE_AIM_LABEL
    blind = _analyse(_res({**good, "snap_lo": on(0.0), "snap_hi": on(0.0)}), "twin", checks=True)
    eb = blind["by_budget"]["b"]
    assert eb["sensitivity"]["pooled"]["ok"] is False
    assert eb["comparisons"]["affine_vs_curve"]["verdict"] == analysis.BLIND
    assert all(d["affine_vs_curve"]["verdict"] == analysis.BLIND for d in eb["per_level"].values())
    aimless = _analyse(_res({**good, "misaimed": on(0.0)}), "twin", checks=True)  # the line can't tell the levels
    ea = aimless["by_budget"]["b"]
    sens = ea["sensitivity"]["pooled"]
    assert sens["ok"] and sens["line_aim"]["misaimed_vs_affine"]["ok"] is False
    assert ea["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    assert all(d["affine_vs_curve"]["verdict"] == "line enough" for d in ea["per_level"].values())
    off = _analyse(_res(good), "twin")  # checks off (exp01, the pick): nothing changes
    assert "sensitivity" not in off["by_budget"]["b"]
    kw = {"checks": True, "strict": True, "in_between": dict.fromkeys(TARGETS, True)}  # every other check present
    no_aim = _analyse(_res({k: v for k, v in good.items() if k != "misaimed"}), "twin", **kw)
    assert no_aim["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"  # descriptive only
    no_snap = {k: v for k, v in good.items() if k not in ("snap_lo", "snap_hi")}
    strict = _analyse(_res(no_snap), "twin", **kw)
    assert strict["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "undetermined: check missing"


def test_an_oracle_that_does_not_close_the_gap_at_matched_damage_is_too_local():
    """The oracle moves the readout only at lambda 1 (the pre-check passes there), not at the budget's lambda 0.5:
    at that matched damage the edit is too local."""

    def late(lam: float, twin: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return twin if lam == 1.0 else 0.4 + 8 * X * rng.standard_normal(len(twin))

    res = _res({"affine": on(0.0), "curve": on(0.0), "oracle": late})
    h = analysis.headline(res, "twin", res["table"])
    a = analysis.analyse_arms(h, budgets={"b": 0.11}, sesoi=X, table=res["table"], n_boot=500, axis="task", checks=True)
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["precheck"]["ok"] and c["oracle_closes"]["ok"] is False and c["verdict"] == "edit too local"


def test_the_collateral_axis_reads_its_own_kl():
    """Budgets on the collateral axis read the lambda where the mean over the three sets reaches them; the task
    axis reads kl_task. Full strength is lambda 1 whatever the KL."""
    res = _res({"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0)})
    C, n = len(res["arm"]), len(res["row"])
    lam = res["lam"].astype(float)
    res["kl_coll_task"] = np.outer(0.1 * lam, np.ones(n))  # 0.05 at lambda 0.5, 0.1 at 1
    res["kl_coll_task"][:, ::2] = np.nan  # task rows off the collateral subset
    res["kl_coll_neutral"] = np.outer(0.2 * lam, np.ones(5))
    res["kl_coll_qa"] = np.outer(np.full(C, np.nan), np.ones(3))  # e.g. the prompting arm on QA: left out
    c = int(np.flatnonzero((res["arm"] == "affine") & (lam == 1.0))[0])
    assert analysis._kl_axis(res, c, "collateral") == pytest.approx((0.1 + 0.2) / 2)
    m = analysis.arms_at(res, 0.1125, "collateral")  # half way between lambda 0.5 (0.075) and 1 (0.15)
    assert m["affine"]["lam"][1.0] == pytest.approx(0.75) and m["affine"]["status"][1.0] == "interpolated"
    assert analysis.arms_at(res, 0.1125, "task")["affine"]["lam"][1.0] == pytest.approx(0.5625)  # 0.1 .. 0.2
    a = analysis.analyse_arms(analysis.headline(res, "twin", res["table"]), budgets={"b": 0.1125}, sesoi=X,
                              table=res["table"], n_boot=300, axis="collateral", full=True)  # fmt: skip
    full = a["by_budget"]["full_strength"]
    assert full["arms"]["affine"]["lam"] == {1.0: 1.0, 4.0: 1.0}
    assert full["comparisons"]["affine_vs_curve"]["kl"].startswith("full strength")


def test_subset_cuts_every_per_condition_array_including_collateral_kl():
    """subset cuts every array with the condition count as first dimension; per-row arrays stay whole even when
    rows = conditions. A fixed column list would leave the extrapolation level and the per-level pre-check reading
    other conditions' collateral KL (kl_coll_*) and headline()'s signed deviations."""
    arms, lams, tg = [], [], []
    for h in (2.0, 8.0):
        arms += ["unsteered", "affine", "affine"]
        lams += [0.0, 0.5, 1.0]
        tg += [h, h, h]
    C = len(arms)
    n = C  # rows = conditions: a per-row array must not be mistaken for a per-condition one
    coll = np.array([0, 0.01, 0.02, 0, 1.0, 2.0])  # collateral KL: target 8 far above target 2
    res = {"arm": np.array(arms), "lam": np.array(lams), "target": np.array(tg), "value": np.outer(coll, np.ones(n)),
           "error": np.zeros((C, n)), "kl_task": np.zeros((C, n)), "kl_neutral": np.zeros((C, 2)),
           "acc_qa": np.zeros((C, 0)), "template": np.array([f"t{i}" for i in range(n)]), "row": np.arange(n),
           "level": np.arange(n, dtype=float), "value0": np.arange(n, dtype=float),
           "kl_coll_task": np.outer(coll, np.ones(n)), "kl_coll_neutral": np.outer(coll, np.ones(2)),
           "kl_coll_qa": np.outer(coll, np.ones(1)), "twin": np.zeros((2, n)), "twin_target": np.array([2.0, 8.0]),
           "layer": 3}  # fmt: skip
    ext = analysis.subset(res, [8.0])
    assert len(ext["arm"]) == 3 and all(len(ext[f"kl_coll_{s}"]) == 3 for s in analysis.COLLATERAL_SETS)
    assert [analysis._kl_axis(ext, c, "collateral") for c in range(3)] == [0.0, 1.0, 2.0]
    m = analysis.at_budget(ext, "affine", 1.5, "collateral")  # not "capped" at lambda 1 by target 2's KL
    assert m["status"] == {8.0: "interpolated"} and m["lam"][8.0] == pytest.approx(0.75)
    for k in ("template", "row", "level", "value0", "twin", "twin_target"):
        np.testing.assert_array_equal(ext[k], res[k])
    h = analysis.headline(res, "twin", {"levels": [2.0, 8.0], "mean": [0, 0], "sd": [0, 0], "n": [1, 1]})
    sub = analysis.subset(h, [8.0])  # headline()'s goal / signed / error_row follow their conditions
    np.testing.assert_allclose(sub["signed"], h["signed"][3:])
    np.testing.assert_allclose(sub["goal"], h["goal"][3:])


def _patch(monkeypatch, metric: str, line_shift: float, seed: int = 0) -> dict:
    """passes.patching with scripted readouts (the edits themselves are not run): rows with large own offsets o (SD 1)
    around b* = 2; the line lands on each row's twin + line_shift, the off-line swap on its twin, the random steps
    where the line does (plus a little noise)."""
    rng = np.random.default_rng(seed)
    n, J = 80, 2
    o = rng.standard_normal(n)
    twin = 2.0 + o
    lv = np.repeat([1.0, 3.0, 4.0, 6.0, 7.0], 20)
    fit = analysis.fit_arms(rng.standard_normal((100, 64)) + np.outer(lv, np.eye(64)[0]), lv, None, k_pca=3)

    def measure(model: Any, tok: Any, rows: Any, **_: Any) -> dict[str, np.ndarray]:
        return {"value": 5.0 + o}

    def measure_many(model: Any, tok: Any, rows: Any, fn_ofs: Any, **_: Any) -> list[dict[str, np.ndarray]]:
        nulls = len(passes.PATCH_NULLS) * J  # the random steps of every null (the gating two and inside_pc8)
        per = [twin + line_shift, twin] + [twin + line_shift + 0.01 * rng.standard_normal(n) for _ in range(nulls)]
        assert len(fn_ofs) == len(per)
        return [{"value": v} for v in per]

    monkeypatch.setattr(passes, "measure", measure)
    monkeypatch.setattr(passes, "measure_many", measure_many)
    table = {"levels": [2.0], "mean": [2.0], "sd": [1.0], "n": [n]}
    rows: Any = list(range(n))
    return passes.patching(None, None, layer=0, fit=fit, rows=rows, ros=cast(Any, None), targets=[2.0],
                           target_acts={2.0: np.zeros(64)}, table=table, floor=0.1, n_random=J, n_boot=500,
                           clusters=np.arange(n), metric=metric, goal=twin[None] if metric == "twin" else None)  # fmt: skip


def test_the_patch_test_is_scored_by_the_headline_metric(monkeypatch):
    """Sufficiency is scored by the headline metric, not the "row" metric (per-row |readout - b*| against the
    behaviour table). Rows spread widely around b* (their own offsets): the swap closes a 0.5 miss of every row's
    twin that the per-row distance to b* barely sees. Scored by the twin (budgets, lists) the off-line part beats
    random; the "row" metric, a labelled secondary, does not; the population bias (confidence, refusal) sees it too."""
    twin = _patch(monkeypatch, "twin", 0.5)
    s, old = twin["sufficiency"], twin["sufficiency_row"]
    assert twin["metric"] == "twin" and s["metric"] == passes.PATCH_METRIC["twin"] and twin["beyond_random"]
    assert s["offline"]["mean"] == pytest.approx(0.5) and s["offline_minus_random_inside"]["lo"] > 0.1
    assert old["role"].startswith("secondary") and old["beyond_random"] is False
    assert old["offline_minus_random_inside"]["lo"] < 0.1
    bias = _patch(monkeypatch, "bias", 0.5)
    sb = bias["sufficiency"]
    assert bias["beyond_random"] and sb["offline"]["method"] == "bootstrap (population bias)"
    assert sb["offline"]["mean"] == pytest.approx(0.5, abs=0.15) and "sufficiency_row" in bias
    none = _patch(monkeypatch, "twin", 0.0)  # nothing for the swap to fix: no sufficiency on either metric
    assert not none["beyond_random"] and abs(none["sufficiency"]["offline"]["mean"]) < 1e-9
    row = _patch(monkeypatch, "row", 0.5)  # exp01's metric: the "row" block is the gating one, no secondary
    assert "sufficiency_row" not in row and row["sufficiency"]["metric"] == passes.PATCH_METRIC["row"]
    with pytest.raises(ValueError, match="goal"):  # the twin metric without the rows' twins
        passes.patching(None, None, layer=0, fit=[], rows=[], ros=[], targets=[2.0], target_acts={}, table={},
                        floor=0.1, metric="twin")  # fmt: skip


def test_axes_must_agree():
    res = _res({"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0)})
    h = analysis.headline(res, "twin", res["table"])
    kw = {"sesoi": X, "table": res["table"], "n_boot": 300}
    a = analysis.analyse_arms(h, budgets={"b": 0.2}, axis="task", **kw)
    b = analysis.analyse_arms(h, budgets={"b": 0.2}, axis="task", **kw)
    assert analysis.combine_axes(a, b)["disagree"] == 0
    assert a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    b["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] = "curve better"
    out = analysis.combine_axes(a, b)
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert out["disagree"] == 1 and c["verdict"] == analysis.AXES_DISAGREE and c["axis_verdict"] == "line enough"
    assert c["by_axis"] == {"collateral": "line enough", "task": "curve better"}


def _with_prompting(res: dict, shift: float, seed: int = 1) -> dict:
    """res plus a prompting arm (one condition per target, lambda nan, the budget's KL) landing at its twin + shift."""
    rng = np.random.default_rng(seed)
    out = dict(res)
    rows = [res["twin"][t] + shift + 0.02 * X * rng.standard_normal(len(res["row"])) for t in range(len(TARGETS))]
    b = dict(zip(res["table"]["levels"], res["table"]["mean"], strict=True))
    err = [np.abs(v - b[h]) for v, h in zip(rows, TARGETS, strict=True)]
    for key, add in (("arm", ["prompting"] * 2), ("lam", [np.nan] * 2), ("target", list(TARGETS)), ("value", rows),
                     ("error", err), ("kl_task", [np.full(len(res["row"]), 0.2)] * 2),
                     ("kl_neutral", [np.full(20, 0.2)] * 2)):  # fmt: skip
        out[key] = np.concatenate([np.asarray(res[key]), np.asarray(add, dtype=np.asarray(res[key]).dtype)])
    return out


def _dial(res: dict, metric: str = "twin", **kw: Any) -> dict:
    h = analysis.headline(res, metric, res["table"])
    return analysis.dial(analysis.arms_at(h, 0.2, "task"), sesoi=X, margins=dict.fromkeys(TARGETS, X), n_boot=400,
                         seed=0, **kw)  # fmt: skip


def test_the_dial_asks_whether_the_line_hits_each_held_out_target():
    """The headline: a line on its twins hits both targets (the unsteered rows, 4X off, miss); a line biased by 2X
    misses (the known-bad arm); unsteered rows already on target make a hit vacuous; prompting 2X off loses to steering;
    the same test on the population bias for confidence and refusal."""
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0)}
    d = _dial(_with_prompting(_res(good), 2 * X))
    hit = d["hits_target"]
    assert hit["answer"] == analysis.HITS and d["answer"].startswith("dial:")
    assert all(r["answer"] == analysis.HITS and r["unsteered"]["answer"] == analysis.MISS
               for r in hit["per_level"].values())  # fmt: skip
    one = hit["per_level"]["1"]
    assert one["affine"]["answer"] == analysis.HIT and one["margin"] == X and one["known_bad"] == {"snap": None,
                                                                                                    "misaimed": None}  # fmt: skip
    assert one["affine"]["per_source"]["0"]["n"] == 240 and one["affine"]["within_margin_share"]["mean"] == 1.0
    assert d["vs_prompting"]["answer"] == "steering beats prompting" and d["vs_prompting"]["estimate"] > X
    assert d["vs_oracle"]["within_margin"] and abs(d["vs_oracle"]["mean"]) < 0.1 * X
    biased = _dial(_res({**good, "affine": on(2 * X)}))
    assert biased["hits_target"]["answer"] == analysis.MISSES and biased["answer"].startswith("no dial")
    assert not biased["vs_oracle"]["within_margin"] and biased["vs_prompting"]["answer"].startswith("n/a")
    flat = _res(good)  # the unsteered rows read their twins already: nothing for the line to do
    for t, h in enumerate(TARGETS):
        flat["value"][(flat["arm"] == "unsteered") & (flat["target"] == h)] = flat["twin"][t]
    already = _dial(flat)
    assert {r["answer"] for r in already["hits_target"]["per_level"].values()} == {analysis.ALREADY}
    assert already["hits_target"]["answer"] == "undetermined"
    kw = {"sd": 2 * X, "n": 400}  # the population bias (confidence, refusal): the same test on mean(value - b*)
    mean_at = {s: (lambda lam, twin, rng, s=s: twin + lam * s) for s in (0.0, 2 * X)}
    pop = _dial(_res({"affine": mean_at[0.0], "oracle": mean_at[0.0]}, **kw), "bias")
    assert pop["hits_target"]["answer"] == analysis.HITS
    off = _dial(_res({"affine": mean_at[2 * X], "oracle": mean_at[0.0]}, **kw), "bias")
    assert off["hits_target"]["answer"] == analysis.MISSES


def test_dial_a_needs_every_source_level_on_its_own_goal():
    """Rows steered to a target come from training levels below and above it; a line that moves them only part way
    leaves the two halves short on opposite sides, and one pooled mean of their signed deviations is ~0 (a pooled test
    calls it a hit). Per source level: a miss. Snap and the misaimed line (aimed at the neighbouring level) must not
    hit, else the dial is blind; a deviation on the margin itself is underpowered, never a miss; a level without an
    in-between target reports no dial; a source level below min_rows is left out."""
    n = 240
    src = np.where(np.arange(n) % 2, 3.0, 6.0)  # every other row from below / above the target
    side = np.where(src < 4.5, -1.0, 1.0)

    def part(lam: float, twin: np.ndarray, rng: np.random.Generator) -> np.ndarray:  # 2.4X short of the twin
        return twin + side * 2.4 * X + 0.02 * X * rng.standard_normal(len(twin))

    bad = {"snap_lo": on(-2 * X), "snap_hi": on(2 * X), "misaimed": on(-2 * X)}
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0), **bad}

    def res_of(arms: dict, **kw: Any) -> dict:
        r = _res(arms, n=n)
        r["level"] = kw.get("level", src)
        return r

    kw = {"in_between": dict.fromkeys(TARGETS, True), "strict": True}
    ok = _dial(res_of(good), **kw)["hits_target"]
    assert ok["answer"] == analysis.HITS and ok["per_level"]["1"]["known_bad"] == {"snap": "miss", "misaimed": "miss"}
    assert set(ok["per_level"]["1"]["affine"]["per_source"]) == {"3", "6"}
    half = _dial(res_of({**good, "affine": part}), **kw)["hits_target"]
    lv1 = half["per_level"]["1"]["affine"]
    assert half["answer"] == analysis.MISSES and lv1["answer"] == analysis.MISS
    assert {r["answer"] for r in lv1["per_source"].values()} == {analysis.MISS}
    assert lv1["pooled_over_sources"]["hits"] and abs(lv1["pooled_over_sources"]["mean"]) < 0.1 * X  # the pooled test
    assert lv1["within_margin_share"]["mean"] == 0.0 and lv1["miss_level"] == pytest.approx(1 - 0.10 / 4)
    blind = _dial(res_of({**good, "snap_lo": on(0.0), "snap_hi": on(0.0)}), **kw)
    assert blind["hits_target"]["answer"] == analysis.DIAL_BLIND and blind["answer"].startswith("dial blind")
    edge = _dial(res_of({**good, "affine": on(X)}), **kw)["hits_target"]  # mean deviation on the margin itself
    assert edge["answer"] == "undetermined" and edge["per_level"]["4"]["answer"] == analysis.UNDERPOWERED
    assert edge["per_level"]["4"]["affine"]["answer"] == analysis.UNDETERMINED
    no_bad = _dial(res_of({k: v for k, v in good.items() if k not in bad}), **kw)["hits_target"]
    assert no_bad["answer"] == "undetermined" and no_bad["per_level"]["1"]["answer"] == analysis.CHECK_MISSING
    flat = _dial(res_of(good), in_between={1.0: False, 4.0: True})
    assert flat["hits_target"]["per_level"]["1"]["answer"] == analysis.NO_BETWEEN
    assert "affine" not in flat["hits_target"]["per_level"]["1"] and flat["answer"].startswith("no dial reported")
    assert _dial(res_of(good), in_between={4.0: True}, strict=True)["hits_target"]["per_level"]["1"]["answer"] == (
        analysis.BETWEEN_MISSING)  # fmt: skip
    few = _dial(res_of(good, level=np.where(np.arange(n) < 5, 0.0, src)), **kw)["hits_target"]  # 5 rows from level 0
    assert few["answer"] == analysis.HITS and few["per_level"]["1"]["affine"]["per_source"]["0"]["n"] == 5
    assert few["per_level"]["1"]["affine"]["per_source"]["0"]["answer"].startswith("left out")


def test_dial_a_names_the_source_levels_it_leaves_out():
    """A source level under dial_min_rows stays out of the hit (the pre-registered rule) but is named in the level's
    answer and listed in left_out (bug-hunt probe 1: 9 rows from source 1, 10X off, silently dropped out of a hit);
    the level is undetermined only when no source level has enough rows."""
    n = 240
    src = np.where(np.arange(n) % 2, 3.0, 6.0)
    src[:9] = 1.0  # 9 rows from source level 1, 10X off the target
    off = np.where(src == 1.0, 10 * X, 0.0)
    arms = {"affine": lambda lam, twin, rng: twin + lam * off, "oracle": on(0.0), "snap_lo": on(-2 * X),
            "snap_hi": on(2 * X), "misaimed": on(-2 * X)}  # fmt: skip
    res = _res(arms, n=n)
    res["level"] = src
    kw = {"in_between": dict.fromkeys(TARGETS, True), "strict": True}
    d = _dial(res, **kw)["hits_target"]
    lv = d["per_level"]["1"]
    assert lv["answer"] == f"{analysis.HITS} (source 1 left out: < 10 rows)" and analysis.is_hits(lv["answer"])
    assert lv["left_out"] == lv["affine"]["left_out"] == ["1"] and lv["affine"]["n_tested"] == 2
    assert d["answer"] == analysis.HITS and d["left_out"] == {"1": ["1"], "4": ["1"]}
    two = res | {"level": np.where(np.arange(n) < 9, 1.0, np.where(np.arange(n) < 18, 0.0, src))}
    assert _dial(two, **kw)["hits_target"]["per_level"]["4"]["answer"].endswith("(sources 0, 1 left out: < 10 rows)")
    assert _dial(res, min_rows=5, **kw)["hits_target"]["per_level"]["1"]["answer"] == analysis.MISSES  # tested: a miss
    none = _dial(res, min_rows=n, **kw)["hits_target"]  # no source level has 240 rows
    assert none["per_level"]["1"]["answer"] == analysis.NO_SOURCE and none["answer"] == "undetermined"
    assert none["per_level"]["1"]["left_out"] == ["1", "3", "6"]


def test_the_unsteered_rows_must_miss_at_every_source_level_where_the_line_hits():
    """The unsteered rows must miss at each source level where the line hits, not just at one (bug-hunt probe 1):
    rows from source level 6 already on their twins make the hit there vacuous (already on it), although the rows from
    source level 3 miss; rows from 6 on the margin itself leave the level undetermined (not shown off the target)."""
    n = 240
    src = np.where(np.arange(n) % 2, 3.0, 6.0)
    good = {"affine": on(0.0), "oracle": on(0.0), "snap_lo": on(-2 * X), "snap_hi": on(2 * X), "misaimed": on(-2 * X)}
    kw = {"in_between": dict.fromkeys(TARGETS, True), "strict": True}

    def unsteered_from_6(shift: float) -> dict:
        r = _res(good, n=n)
        r["level"] = src
        for t, h in enumerate(TARGETS):
            c = int(np.flatnonzero((r["arm"] == "unsteered") & (r["target"] == h))[0])
            r["value"][c, src == 6.0] = r["twin"][t, src == 6.0] + shift
        return _dial(r, **kw)["hits_target"]

    base = _res(good, n=n) | {"level": src}
    assert _dial(base, **kw)["hits_target"]["per_level"]["1"]["unsteered_where_line_hits"] == {"3": "miss", "6": "miss"}
    on_6 = unsteered_from_6(0.0)
    lv = on_6["per_level"]["1"]
    assert lv["unsteered"]["answer"] == analysis.MISS  # the arm misses (at source level 3), as the old rule read
    assert lv["unsteered_where_line_hits"] == {"3": "miss", "6": "hit"} and lv["answer"] == analysis.ALREADY
    assert on_6["answer"] == "undetermined"
    edge = unsteered_from_6(X)["per_level"]["1"]
    assert edge["unsteered_where_line_hits"]["6"] == analysis.UNDETERMINED and edge["answer"] == analysis.NOT_OFF


def test_the_budget_dial_reads_each_twin_family_and_the_k_cut_siblings():
    """Budget: the N-family keeps calls made and rewrites the budget, the k-family keeps N and cuts the transcript.
    Scored against its k-cut siblings (N kept), a line that lands on the k-family's rewrite twins but 2X off their
    siblings sets the stated number, not calls left; landing on both reads calls left."""
    n = 240
    fam = np.where(np.arange(n) % 2, "k", "N")
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0), "snap_lo": on(-2 * X), "snap_hi": on(2 * X),
            "misaimed": on(-2 * X)}  # fmt: skip

    def with_siblings(offset: float) -> dict:
        r = _res(good, n=n)
        r["family"] = fam
        r["sibling"] = np.where(fam == "k", r["twin"] + offset, np.nan)
        r["sibling_target"] = np.array(TARGETS)
        return r

    number = _dial(with_siblings(2 * X))
    fams = number["by_family"]
    assert set(fams) == {"N", "k", "k_sibling", "calls_left"} and number["hits_target"]["answer"] == analysis.HITS
    assert fams["N"]["hits_target"]["answer"] == fams["k"]["hits_target"]["answer"] == analysis.HITS
    assert fams["k_sibling"]["hits_target"]["answer"] == analysis.MISSES
    assert fams["k_sibling"]["hits_target"]["per_level"]["1"]["affine"]["per_source"]["0"]["n"] == n // 2
    assert fams["calls_left"]["answer"] == analysis.STATED_NUMBER
    assert fams["calls_left"]["per_level"]["4"]["answer"] == analysis.STATED_NUMBER
    assert _dial(with_siblings(0.0))["by_family"]["calls_left"]["answer"] == analysis.CALLS_LEFT
    both = analysis.combine_dial({"collateral": number, "task": _dial(with_siblings(0.0))})
    assert both["by_family"]["calls_left"]["answer"] == analysis.AXES_DISAGREE
    assert both["by_family"]["k"]["hits_target"]["answer"] == analysis.HITS
    plain = _res(good, n=n)  # one family (lists, or no families): no family block
    plain["family"] = np.full(n, "K")
    assert "by_family" not in _dial(plain)


def test_the_dial_stands_only_where_the_axes_agree_and_the_explanation_reads_the_verdicts():
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0)}
    a, b = _dial(_res(good)), _dial(_res({**good, "affine": on(2 * X)}))
    same = analysis.combine_dial({"collateral": a, "task": a})
    assert same["answer"] == a["answer"] and same["hits_target"]["by_axis"] == {"collateral": analysis.HITS,
                                                                                "task": analysis.HITS}  # fmt: skip
    mixed = analysis.combine_dial({"collateral": a, "task": b})
    assert mixed["hits_target"]["answer"] == analysis.AXES_DISAGREE and mixed["answer"].startswith("dial undetermined")
    assert {r["answer"] for r in mixed["hits_target"]["per_level"].values()} == {analysis.AXES_DISAGREE}

    def reading(verdict: str, dial: str = "no dial: x", disc: str | None = None) -> str:
        entry = {"comparisons": {"affine_vs_curve": {"verdict": verdict}}, "per_level": {}}
        return analysis.explanation(entry, dial, patch_passed=True, discreteness=disc)["reading"]

    assert reading("line enough", "dial: the line sets every held-out level").startswith("not needed")
    assert reading("curve better").startswith("curvature") and reading("edit too local").startswith("weak edit")
    assert reading("no in-between target").startswith("switch-like")
    assert reading("undetermined", disc="discrete-like").startswith("switch-like")
    assert reading("both miss the target").startswith("unexplained")

    def with_dial(oracle: str, verdict: str = "curve better") -> str:  # the oracle misses where the line does
        lv = {"answer": analysis.MISSES, "affine": {"answer": analysis.MISS}, "oracle": {"answer": oracle}}
        entry = {"comparisons": {"affine_vs_curve": {"verdict": verdict}}, "per_level": {}}
        dial = {"hits_target": {"per_level": {"2": lv, "5": {"answer": analysis.HITS, "affine": {"answer": "hit"}}}}}
        return analysis.explanation(entry, "no dial: x", patch_passed=True, discreteness=None, dial=dial)["reading"]

    assert with_dial(analysis.MISS).startswith("weak edit at this damage")
    assert with_dial(analysis.HIT).startswith("curvature")  # the oracle lands: the curve explains the line's miss
    # an undetermined oracle is not a miss (SPEC: the oracle "misses"): the verdicts explain it, never a weak edit
    assert with_dial(analysis.UNDETERMINED).startswith("curvature")  # bug-hunt probe 2
    assert with_dial(analysis.UNDETERMINED, "line enough").startswith("unexplained")


def _sampled_analysis(c: dict) -> dict:
    """One axis's analysis at budget "anchor" with the primary pair `c` pooled and at level 1 (copies)."""
    return {"metric": "bias", "strict": True, "by_budget": {"anchor": {
        "comparisons": {"affine_vs_curve": dict(c)}, "per_level": {"1": {"affine_vs_curve": dict(c)}},
        "shuffled_check": {"ok": True}}}}  # fmt: skip


def test_a_sampled_json_without_arms_is_no_check():
    """exp12 writes {"note": "not a proxy"} when params.sampled is set but the readout is not a first-token proxy;
    sampled_override raised KeyError 'arms' on the primary axis and marked the other axis "sampled check not run"
    (bug-hunt probe 4). Now it is no check: nothing changes, on either axis, required or not."""
    c = {"verdict": "line enough", "precheck": {"ok": True}, "in_between": True, "steerability": {"steerable": True},
         "hits_target": {"ok": True}}  # fmt: skip
    smp = {"note": "not a proxy", "budget_name": "anchor", "axis": "collateral"}
    for ax in ("collateral", "task"):
        a = _sampled_analysis(c)
        out = analysis.sampled_override(a, smp, "anchor", n_boot=100, seed=0, required=True, axis=ax)
        assert out["applied"] is False and "missing" not in out and "not a proxy" in out["note"]
        e = a["by_budget"]["anchor"]
        assert e["comparisons"]["affine_vs_curve"] == c and e["per_level"]["1"]["affine_vs_curve"] == c


def test_a_sampled_verdict_keeps_the_gates_fields():
    """A sampled verdict replaces the verdict and its decision fields only: kl, the pre-check, the in-between test,
    line hits target and steerability stay (they were cleared with the rest), and the proxy's own decision fields
    go (kept under "proxy")."""
    n = 60
    same = list(0.5 + 0.01 * np.random.default_rng(0).standard_normal(n))  # affine and curve sample alike
    smp = {"calibrated": False, "rows": [f"r{i}" for i in range(n)], "clusters": [f"c{i}" for i in range(n)],
           "target": {"1.0": 0.5}, "margins": {"1.0": 0.1}, "margin": 0.1, "axis": "collateral",
           "budget_name": "anchor", "arms": {f"{a}|1": {"rate": same} for a in ("affine", "curve")}}  # fmt: skip
    gates = {"kl": "matched", "precheck": {"ok": True}, "in_between": True, "steerability": {"steerable": True},
             "hits_target": {"ok": True}, "oracle_closes": {"ok": True}, "sensitivity": {"ok": True}}  # fmt: skip
    proxy = {"verdict": "curve better", "raw_verdict": "curve better", "estimate": 0.5, "ci90_t": [0.4, 0.6],
             "ci_method": "union", "p_superior": 0.001}  # fmt: skip
    a = _sampled_analysis({**proxy, **gates})
    assert analysis.sampled_override(a, smp, "anchor", n_boot=300, seed=0, axis="collateral")["applied"]
    for c in (a["by_budget"]["anchor"]["comparisons"]["affine_vs_curve"],
              a["by_budget"]["anchor"]["per_level"]["1"]["affine_vs_curve"]):  # fmt: skip
        assert c["verdict"] == "line enough" and c["decided_by"] == "sampled" and c["raw_verdict"] == "line enough"
        assert {k: c[k] for k in gates} == gates
        assert "ci90_t" not in c and c["p_superior"] > 0.5 and c["proxy"]["ci90_t"] == [0.4, 0.6]
        assert c["proxy"]["verdict"] == "curve better" and c["sesoi"] == 0.1


def test_the_dial_reads_a_at_full_strength_and_b_c_at_matched_damage():
    """The dial's roles by strength (dial_split): (a) at lambda 1 leads; the same line truncated at the matched
    damage (half way: 2X short of every twin, the oracle too) is reported as (a@matched) with the matched reading
    "weak edit at this damage"; (b) line vs prompting at matched damage on every axis, standing where the axes
    agree; (c) at both strengths."""
    good = {"affine": on(0.0), "curve": on(0.0), "oracle": on(0.0)}

    def part(lam: float, twin: np.ndarray, rng: np.random.Generator) -> np.ndarray:  # lambda 1: on, 0.5: 2X short
        return twin - (1 - lam) * 4 * X + 0.02 * X * rng.standard_normal(len(twin))

    short = {"affine": part, "curve": part, "oracle": part}

    def at(res: dict, budget: float | None) -> dict:
        h = analysis.headline(res, "twin", res["table"])
        m = analysis.arms_at(h, None, lam=1.0) if budget is None else analysis.arms_at(h, budget, "task")
        return analysis.dial(m, sesoi=X, margins=dict.fromkeys(TARGETS, X), n_boot=400, seed=0)

    res = _with_prompting(_res(good), 2 * X)
    trunc = _with_prompting(_res(short), 2 * X)
    d = analysis.dial_split(at(trunc, None), {"collateral": at(trunc, 0.1001), "task": at(trunc, 0.1001)})
    assert d["hits_target"]["answer"] == analysis.HITS and d["answer"].startswith("dial:")
    assert "line vs prompting at matched damage" in d["answer"] and d["hits_target"]["strength"].startswith("lambda 1")
    assert d["matched"]["hits_target"]["answer"] == analysis.MISSES and d["matched"]["axes"] == ["collateral", "task"]
    assert d["vs_oracle_full"]["within_margin"] and d["vs_oracle"]["by_axis"] == {"collateral": True, "task": True}
    assert set(d["vs_prompting"]["by_axis"]) == {"collateral", "task"}
    entry = {"comparisons": {"affine_vs_curve": {"verdict": "line enough"}}, "per_level": {}}
    e = analysis.explanation(entry, d["answer"], patch_passed=True, discreteness=None, dial=d, full=entry)
    assert e["reading"].startswith("not needed") and e["matched_reading"].startswith("weak edit at this damage")
    for lv in d["matched"]["hits_target"]["per_level"].values():  # the oracle undetermined, not a miss: unclear
        lv["oracle"]["answer"] = analysis.UNDETERMINED
    e = analysis.explanation(entry, d["answer"], patch_passed=True, discreteness=None, dial=d, full=entry)
    assert e["matched_reading"] == analysis.ORACLE_UNCLEAR
    assert d["vs_prompting"]["answer"] == "steering and prompting equivalent"  # both 2X off at the matched damage
    mixed = analysis.dial_split(at(trunc, None), {"collateral": at(trunc, 0.1001), "task": at(trunc, 0.2)})
    assert mixed["vs_prompting"]["by_axis"] == {"collateral": "steering and prompting equivalent",
                                                "task": "steering beats prompting"}  # fmt: skip
    assert mixed["vs_prompting"]["answer"] == analysis.AXES_DISAGREE and "axes disagree" in mixed["answer"]
    assert at(res, 0.2)["hits_target"]["answer"] == analysis.HITS  # the untruncated line hits at matched damage too


def _planted(bend: float, seed: int = 0, n: int = 40, levels: int = 6, d: int = 12) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    u, v = np.eye(d)[0], np.eye(d)[1]
    q = np.repeat(np.arange(levels, dtype=float), n)
    X_ = np.outer(q, u) + bend * np.outer((q - (levels - 1) / 2) ** 2, v) + 0.5 * rng.standard_normal((len(q), d))
    return X_, q, np.arange(len(q))


def test_leave_one_level_out_rewards_a_real_curve_not_noise():
    arc = analysis.loo_curve(*_planted(0.5), k_pca=3, n_boot=60)
    line = analysis.loo_curve(*_planted(0.0), k_pca=3, n_boot=60)
    assert arc["left_out"] == [1.0, 2.0, 3.0, 4.0] and arc["relative_gain"] > 0.5 and arc["lo"] > 0
    assert line["relative_gain"] < 0.2 and line["lo"] < 0  # a spline through noise does not predict better
    assert line["resampled_within_levels"] is True  # one row per cluster: each cluster sits in one level
    acts, q, _ = _planted(0.5)
    spanning = analysis.loo_curve(acts, q, np.arange(len(q)) % 40, k_pca=3, n_boot=10)  # clusters span levels
    assert spanning["resampled_within_levels"] is False  # the cross-fit halves follow the clusters
    assert spanning["relative_gain"] == pytest.approx(arc["relative_gain"], abs=0.02)
    insample = analysis.loo_curve(*_planted(0.0), k_pca=3, n_boot=10, fit_kw={"curve": "insample"})
    assert insample["fit"]["curve"] == "insample" and line["fit"] == {"direction": "slope", "curve": "crossfit",
                                                                      "pc_space": "raw"}  # fmt: skip
    assert "skipped" in analysis.loo_curve(*_planted(0.5, levels=3), k_pca=3, n_boot=10)


def test_steer_eval_measures_collateral_kl(monkeypatch):
    """steer_eval with a Collateral: kl_coll_task / neutral / qa per condition, zero for the unsteered rows, the
    task set equal to continuation_kl after the readout token, nan off the task subset; the random arm calibrates on
    the collateral axis too."""
    tok = tiny.tokenizer("qwen")
    model = tiny.model("qwen3_5")
    g = torch.Generator().manual_seed(0)

    def ids(k: int) -> list[int]:
        return torch.randint(20, tiny.VOCAB, (k,), generator=g).tolist()

    rows = [Row(f"r{i}", f"it{i}", f"t{i % 2}", "decision", float(i % 4), ids(12 + i), -1) for i in range(8)]
    neutral = [Row(f"n{i}", f"n{i}", "c", "decision", float("nan"), ids(10 + i), -1) for i in range(4)]
    qa = [Row(f"q{i}", f"q{i}", "qa", "decision", 0.0, ids(9 + i), -1) for i in range(3)]
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    fit = analysis.fit_arms(acts, np.array([r.level for r in rows]), None, k_pca=2)
    end: list[int] = []
    coll = passes.Collateral([0, 2, 5], passes.replies(model, tok, [rows[i] for i in (0, 2, 5)], tokens=3, end=end),
                             [1, 3], passes.replies(model, tok, [neutral[1], neutral[3]], tokens=3, end=end),
                             [0], passes.replies(model, tok, [qa[0]], tokens=3, end=end))  # fmt: skip
    ro = Readout("p_call", {"call": [21, 22, 23]})
    table = {"levels": [0.0, 3.0], "mean": [0.1, 0.4], "sd": [0, 0], "n": [1, 1]}
    res = passes.steer_eval(model, tok, layer=1, fit=fit, rows=rows, ros=[ro] * 8, neutral=neutral, targets=[1.0],
                            arms=["affine", "random"], lams=[0.5, 1.0], table=table, qa=qa,
                            qa_gold=[{20}, {21}, {22}], random_lams=[4.0], budgets=[0.01], collateral=coll,
                            calib_rows=2)  # fmt: skip
    C = len(res["arm"])
    assert res["kl_coll_task"].shape == (C, 8) and res["kl_coll_neutral"].shape == (C, 2)
    assert res["kl_coll_qa"].shape == (C, 1)
    u = int(np.flatnonzero(res["arm"] == "unsteered")[0])
    assert np.all(res["kl_coll_task"][u][[0, 2, 5]] == 0) and np.isnan(res["kl_coll_task"][u][1])
    c = int(np.flatnonzero((res["arm"] == "affine") & (res["lam"] == 1.0))[0])
    fn = steer.arm_fn(fit, "affine", 1.0, 1.0)
    want = passes.continuation_kl(model, tok, [rows[i] for i in (0, 2, 5)], coll.task_conts, [lambda i: fn], layer=1)
    np.testing.assert_allclose(res["kl_coll_task"][c][[0, 2, 5]], want[0]["rest"], rtol=1e-5, atol=1e-9)
    assert (res["kl_coll_task"][c][[0, 2, 5]] > 0).all() and (res["kl_coll_neutral"][c] > 0).all()
    assert analysis._kl_axis(res, c, "collateral") > 0
    assert coll.forwards_per_condition() == {"rows": 6, "tokens": 24}


def test_the_misaimed_arm_aims_at_the_snap_neighbour():
    acts = np.random.default_rng(0).standard_normal((60, 8))
    fit = analysis.fit_arms(acts + np.repeat([0.0, 2.0, 3.0, 5.0, 6.0], 12)[:, None], np.repeat([0.0, 2, 3, 5, 6], 12),
                            None, k_pca=2)  # fmt: skip
    assert pipeline.misaimed_level(fit, 4.0) == 3.0  # nearer of 3 and 5 (a tie: the lower)
    assert pipeline.misaimed_level(fit, 1.0) == 0.0 and pipeline.misaimed_level(fit, 1.6) == 2.0
    assert pipeline.misaimed_level(fit, 4.0, {4.0: "snap_hi"}) == 5.0  # the pick's dev-chosen neighbour wins
    assert pipeline.misaimed_level(fit, 7.0) == 6.0  # beyond the range: the end pair, nearer end


def test_the_patch_tests_bias_sufficiency_scores_each_source_level_apart():
    """passes._bias_sufficiency under the bias metric, per (target, source level) cell as analysis.score: the line
    leaves rows from source 1 1.6X below b* and rows from source 3 1.6X above (a pooled mean of ~0), the swap lands
    them on b*. Per cell the off-line part closes 1.6X; pooled per target (no sources) it reads ~0."""
    n = 200
    src = np.where(np.arange(n) % 2, 3.0, 1.0)
    line = np.where(src == 1.0, -1.6 * X, 1.6 * X)
    zero = np.zeros(n)
    dev = [{"s0": 4 * X + zero, "line": line, "swap": zero, **{w: [line.copy()] for w in passes.PATCH_NULLS}}]
    cl = np.arange(n)
    cells = passes._bias_sufficiency(dev, cl, None, n_boot=200, seed=0, sources=src)
    assert cells["offline"]["mean"] == pytest.approx(1.6 * X) and cells["offline"]["lo"] > X
    assert cells["offline_minus_random_inside"]["mean"] == pytest.approx(1.6 * X)
    pooled = passes._bias_sufficiency(dev, cl, None, n_boot=200, seed=0)
    assert abs(pooled["offline"]["mean"]) < 1e-9
