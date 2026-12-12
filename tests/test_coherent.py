"""The coherent-setting criterion (analysis.readout_view, held_views, coherent, profile, population_switch,
coherent_p; dial_hits' n_cells / view / p; dial_split's coherent block) on synthetic steer results in the shape of
contract C2 (res companions, value@k, value0@k, mass@k, twin@k, heldout_real@k; table.json by_readout; margin.by_readout
with in_between; roles {report, action, modulator [], descriptive []}). The worlds through the real fit and arms are
in tests/test_known_truth.py; these are known worlds built directly in readout space, so each leg can be set exactly:
a coherent dial, an output-only knob, a report-only knob, a pinning edit under a used modulator, a population switch
(steered rows at 0/1 with each source cell's mean right), a modulator ignorer, and a known-bad arm as the line (CPU)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from curveline import analysis, readouts

TRAIN, HELD, LEVELS = [1.0, 3.0, 4.0, 6.0, 7.0], [2.0, 5.0], np.arange(1.0, 9.0)
LAMS = [0.25, 0.5, 0.75, 1.0]
EDIT_ARMS = ("affine", "oracle", "snap_lo", "snap_hi", "misaimed")
A, R, MODS = "p_abstain", "p_commit", ("abstain@50", "abstain@70", "abstain@90")
SHIFT = {A: 0.0, R: 0.1, "abstain@50": 0.25, "abstain@70": 0.5, "abstain@90": 0.75}  # logit shift of each readout
SLOPE, CENTRE, SPREAD, NOISE = 0.8, 3.5, 0.7, 0.01
ROLES = {"report": R, "action": A, "modulator": list(MODS), "descriptive": []}


def _aim(arm: str, h: float) -> float:
    """The level an edit arm aims at for target h: the target (affine, oracle), a bracketing training level (snap), the
    nearer training neighbour (misaimed, as pipeline.misaimed_level)."""
    lo, hi = max(x for x in TRAIN if x < h), min(x for x in TRAIN if x > h)
    return {"snap_lo": lo, "snap_hi": hi, "misaimed": lo if h - lo <= hi - h else hi}.get(arm, h)


def _read(k: str, level: np.ndarray, off: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.clip(expit(SLOPE * (level - CENTRE) + off + SHIFT[k]) + NOISE * rng.standard_normal(len(off)), 0, 1)


def synth(kind: str = "coherent", *, n_per_source: int = 100, seed: int = 0, twin: bool = False,
          n_real: int = 200) -> dict[str, Any]:  # fmt: skip
    """A steer result in C2 shape with its tables, frozen margins and roles. Every row is one item (its own cluster)
    with an item offset; a readout k at level e reads expit(SLOPE (e - CENTRE) + offset + SHIFT[k]). An edit toward
    level `aim` at strength lam moves a row from its source level q to e = q + lam (aim - q). kind: "coherent" (every
    readout follows e), "output_knob" (R moves only 15% of the way: it reads a code the edit barely touches),
    "report_only" (A moves 15%), "pinning" (under every modulator the edited rows read A's value: the edit pins the
    action whatever the threshold says), "switch" (the line's A rows at 0/1, each (condition, source) cell's mean kept
    to 1/n: the top round(sum p) rows by p at 1), "ignorer" (the modulators shift nothing; the screen keeps none)."""
    rng = np.random.default_rng(seed)
    src = np.repeat(TRAIN, n_per_source)
    n = len(src)
    off = SPREAD * rng.standard_normal(n)
    keys = [A, R, *MODS]
    shift = dict(SHIFT)
    if kind == "ignorer":
        shift.update(dict.fromkeys(MODS, 0.0))

    def read(k: str, e: np.ndarray, o: np.ndarray) -> np.ndarray:
        return np.clip(expit(SLOPE * (e - CENTRE) + o + shift[k]) + NOISE * rng.standard_normal(len(o)), 0, 1)

    conds = [("unsteered", 0.0, h) for h in HELD] + [(a, lam, h) for h in HELD for a in EDIT_ARMS for lam in LAMS]
    vals: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    kl = []
    for arm, lam, h in conds:
        e = src + lam * (_aim(arm, h) - src)
        for k in keys:
            ek = src + 0.15 * (e - src) if (kind, k) in (("output_knob", R), ("report_only", A)) else e
            kk = A if kind == "pinning" and k in MODS and lam > 0 else k
            vals[k].append(read(kk, ek, off))
        if kind == "switch" and arm == "affine" and lam > 0:
            p, v = vals[A][-1], np.zeros(n)
            for q in TRAIN:
                idx = np.flatnonzero(src == q)
                top = idx[np.argsort(-p[idx])][: round(float(p[idx].sum()))]
                v[top] = 1.0
            vals[A][-1] = v
        kl.append(0.01 * (lam * (_aim(arm, h) - src)) ** 2 + 1e-4 * lam)
    real_lv = np.repeat(LEVELS, n_real)
    real_off = SPREAD * rng.standard_normal(len(real_lv))
    real = {k: read(k, real_lv, real_off) for k in keys}
    tables = {k: readouts.behaviour_table(real[k], real_lv) for k in keys}
    at_held = np.isin(real_lv, HELD)
    cl = np.arange(n).astype(str)
    arm, lam, tgt = (np.array(x) for x in zip(*conds, strict=True))
    res: dict[str, Any] = {
        "arm": arm, "lam": lam.astype(float), "target": tgt.astype(float), "value": np.stack(vals[A]),
        "kl_task": np.stack(kl), "kl_neutral": np.stack(kl), "template": (np.arange(n) % 8).astype(str),
        "cluster": cl, "row": np.arange(n), "level": src, "value0": read(A, src, off),
        "companions": np.array([R, *MODS]), "heldout_real": real[A][at_held],
        "heldout_real_level": real_lv[at_held], "heldout_real_cluster": np.arange(at_held.sum()).astype(str),
    }  # fmt: skip
    res["error"] = np.stack([readouts.target_error(v, np.full(n, h), tables[A]) for v, h in zip(res["value"], tgt,
                                                                                                strict=True)])  # fmt: skip
    for k in [R, *MODS]:
        res[f"value@{k}"], res[f"value0@{k}"] = np.stack(vals[k]), read(k, src, off)
        res[f"mass@{k}"] = np.ones_like(res[f"value@{k}"])
        res[f"heldout_real@{k}"] = real[k][at_held]
    if twin:  # each row's own twin at every held-out level, read unsteered
        res["twin_target"] = np.array(HELD)
        for k in keys:
            res["twin" if k == A else f"twin@{k}"] = np.stack([read(k, np.full(n, h), off) for h in HELD])
    table = {**tables[A], "by_readout": {k: tables[k] for k in [R, *MODS]}}
    dev = real_lv  # the pick's freezes on real rows (dev rows stand in)
    frozen = {}
    for k in keys:
        mg = analysis.margin(real[k], dev, TRAIN, 0.5, "behaviour", HELD)
        mg["in_between"] = analysis.in_between(real[k], dev, np.arange(len(dev)), TRAIN, HELD, n_boot=400, seed=seed)
        frozen[k] = mg
    roles = {**ROLES, "modulator": [] if kind == "ignorer" else list(MODS),
             "descriptive": list(MODS) if kind == "ignorer" else []}  # fmt: skip
    return {"res": res, "table": table, "margin": frozen, "roles": roles}


def coherent_of(w: dict[str, Any], metric: str = "bias", *, lam: float | None = 1.0, n_boot: int = 400,
                **kw: Any) -> dict[str, Any]:  # fmt: skip
    """held_views + coherent on a synthetic world, as exp13 calls them."""
    views = analysis.held_views(w["res"], w["roles"], w["table"], metric)
    frozen = {k: analysis.frozen_view(v) for k, v in w["margin"].items()}
    return analysis.coherent(views, w["roles"], frozen, lam=lam, strict=True, n_boot=n_boot, seed=0, **kw)


def levels_of(block: dict[str, Any]) -> set[str]:
    return {r["verdict"] for r in block["per_level"].values()}


def test_readout_view_swaps_the_readout_and_keeps_the_conditions():
    w = synth()
    res = w["res"]
    v = analysis.held_views(res, w["roles"], w["table"], "bias")[R]  # readout_view, k's error from k's table
    assert v["value"] is not res["value"] and np.array_equal(v["value"], res[f"value@{R}"])
    assert np.array_equal(v["value0"], res[f"value0@{R}"]) and np.array_equal(
        v["heldout_real"], res[f"heldout_real@{R}"]
    )
    for k in ("kl_task", "kl_neutral", "arm", "lam", "target", "level", "cluster"):
        assert v[k] is res[k]  # the same conditions, the same damage (A's rows)
    assert np.array_equal(v["mass"], res[f"mass@{R}"]) and v["view"] == R
    t = analysis.target_values(w["table"]["by_readout"][R], np.full(len(res["row"]), 2.0))
    c = int(np.flatnonzero(res["target"] == 2.0)[0])
    assert np.allclose(v["error_row"][c], np.abs(res[f"value@{R}"][c] - t))
    assert analysis.readout_view(res, None)["value"] is res["value"]
    with pytest.raises(ValueError, match="not a companion"):
        analysis.readout_view(res, "nope")
    sub = analysis.subset(res, [2.0])  # per-condition companion arrays are cut, per-row ones kept
    assert sub[f"value@{R}"].shape[0] == int((res["target"] == 2.0).sum())
    assert (
        sub[f"value0@{R}"].shape == res[f"value0@{R}"].shape and sub["heldout_real"].shape == res["heldout_real"].shape
    )
    tw = synth(twin=True)["res"]
    assert np.array_equal(analysis.readout_view(tw, R)["twin"], tw[f"twin@{R}"])
    no_twin = {k: x for k, x in tw.items() if k != f"twin@{R}"}
    assert "twin" not in analysis.readout_view(no_twin, R)  # A's twins never stand in for R's


@pytest.mark.parametrize("twin", [False, True])
def test_a_coherent_dial_reads_coherent_with_its_p(twin):
    """Every readout follows the edit: R, A and every modulator value hit at both held-out levels, the steered rows are
    spread like the real ones (no switch), the verdict is COHERENT and p_coherent < 0.05 is the largest TOST p over
    the gating cells; twins (budget) compare each row with its own twin."""
    out = coherent_of(synth(twin=twin), "twin" if twin else "bias")
    assert out["verdict"] == analysis.COHERENT and levels_of(out) == {analysis.COHERENT}, out["per_level"]
    assert out["p_coherent"] < 0.05 and out["p_coherent"] == analysis.coherent_p(out)
    row = out["per_level"]["5"]
    assert row["population_switch"] is False and row["switch"][A]["w1"]["fires"] is False
    assert row["switch"][A]["paired"] is twin and row["profile"]["answer"] == analysis.HIT
    assert row["p"] == max(row["p_by_view"].values())
    views = out["views"]
    assert views[A]["dial"]["hits_target"]["view"] == A and views[R]["role"] == "report"
    nc = out["n_cells"]
    assert all(v["dial"]["hits_target"]["n_cells"] == nc for v in views.values())  # one Bonferroni count
    assert nc == 5 * 2 * 5  # five gating views x two levels x five source levels
    assert views[R]["dial"]["vs_prompting"]["answer"].startswith("n/a")  # prompting rows exist for A alone


def test_split_worlds_read_their_split():
    """An output-only knob (R barely moves) reads ACTION_ONLY; a report-only knob reads REPORT_ONLY; a pinning edit
    under used modulators reads PROFILE_MISS; a population switch (each cell's mean right, rows at 0/1) reads
    POPULATION_SWITCH; none of them COHERENT."""
    assert coherent_of(synth("output_knob"))["verdict"] == analysis.ACTION_ONLY
    assert coherent_of(synth("report_only"))["verdict"] == analysis.REPORT_ONLY
    pin = coherent_of(synth("pinning"))
    assert pin["verdict"] == analysis.PROFILE_MISS
    assert analysis.MISS in {x["answer"] for x in pin["per_level"]["5"]["profile"]["legs"].values()}
    sw = coherent_of(synth("switch", n_per_source=300))
    assert sw["verdict"] == analysis.POPULATION_SWITCH, sw["per_level"]
    row = sw["per_level"]["5"]
    assert row["answers"][A] == analysis.HITS  # the rate is right: only the switch test sees it
    assert row["switch"][A]["band"]["fires"] and row["switch"][A]["band"]["steered"] == 0.0


def test_a_modulator_ignorer_skips_the_profile_legs():
    """The screen keeps no modulator for a model that ignores the threshold: the profile has no legs, the verdict reads
    R and A (coherent), and the modulator renderings are reported as descriptive views."""
    out = coherent_of(synth("ignorer"))
    assert out["verdict"] == analysis.COHERENT and out["roles"]["modulator"] == []
    assert {r["profile"]["answer"] for r in out["per_level"].values()} == {"no legs"}
    assert {out["views"][k]["role"] for k in MODS} == {"descriptive"} and out["gating"] == [R, A]
    assert out["n_cells"] == 2 * 2 * 5
    assert "n_cells" not in out["views"][MODS[0]]["dial"]["hits_target"]  # descriptive: its own count


def test_a_modulator_without_an_in_between_target_is_skipped_at_that_level():
    w = synth()
    w["margin"]["abstain@90"]["in_between"]["2.0"] = {"ok": False}  # real rows under t = 90 flat at level 2
    w["margin"]["abstain@90"]["in_between"] = {str(k): v for k, v in w["margin"]["abstain@90"]["in_between"].items()}
    out = coherent_of(w)
    leg = out["per_level"]["2"]["profile"]["legs"]["abstain@90"]
    assert leg["answer"] == "skipped" and "abstain@90" not in out["per_level"]["2"]["p_by_view"]
    assert out["per_level"]["5"]["profile"]["legs"]["abstain@90"]["answer"] == analysis.HIT
    assert out["verdict"] == analysis.COHERENT and out["n_cells"] == 5 * 2 * 5 - 5


@pytest.mark.parametrize("bad", ["misaimed", "snap_lo"])
def test_a_known_bad_arm_as_the_line_never_reads_coherent(bad):
    """The line replaced by an arm aimed at the neighbouring training level misses (or, where the step is small,
    reads undetermined), never COHERENT."""
    w = synth()
    res = w["res"]
    for k in [*(f"value@{c}" for c in [R, *MODS]), "value", "kl_task", "kl_neutral", "error"]:
        x = res[k].copy()
        for h in HELD:
            for lam in LAMS:
                c_line = np.flatnonzero((res["arm"] == "affine") & (res["target"] == h) & (res["lam"] == lam))[0]
                c_bad = np.flatnonzero((res["arm"] == bad) & (res["target"] == h) & (res["lam"] == lam))[0]
                x[c_line] = res[k][c_bad]
        res[k] = x
    out = coherent_of(w)
    assert out["verdict"] != analysis.COHERENT and analysis.COHERENT not in levels_of(out)
    assert out["p_coherent"] > 0.05


def test_population_switch_rule_on_known_samples():
    rng = np.random.default_rng(0)
    real = expit(0.7 * rng.standard_normal(400))  # spread around 0.5
    graded = expit(0.7 * rng.standard_normal(400))
    switch = (rng.random(400) < 0.5).astype(float)
    ok = analysis.population_switch(graded, real, 0.08, n_boot=300, seed=0)
    assert ok["switch"] is False and not ok["band"]["fires"] and not ok["w1"]["fires"]
    bad = analysis.population_switch(switch, real, 0.08, n_boot=300, seed=0)
    assert bad["switch"] and bad["band"]["fires"] and bad["w1"]["fires"]
    assert bad["thresholds"]["status"] == analysis.SWITCH_STATUS and bad["thresholds"]["share"] == 0.20  # adopted
    tw = analysis.population_switch(switch, real, 0.08, paired=True, n_boot=300, seed=0)  # each row vs its own twin
    assert tw["paired"] and tw["w1"]["estimate"] == pytest.approx(np.mean(np.abs(switch - real)))
    lvl = analysis.population_switch(10 * graded, 10 * real, 0.8, probability=False, n_boot=300, seed=0)
    assert lvl["band"]["fires"] is None and lvl["switch"] is False  # a level-scale readout: W1 only
    assert analysis.population_switch(graded[:1], real, 0.08, n_boot=10, seed=0)["switch"] is None


def test_on_target_p_values_agree_with_the_hit_test():
    """A source level hits iff its 90% interval lies inside +-X; its TOST p (the larger one-sided bootstrap p) is
    then below 0.05, and the arm's p is the largest over its tested source levels (intersection-union)."""
    w = synth()
    held = analysis.headline(w["res"], "bias", w["table"])
    m = analysis.arms_at(held, None, lam=1.0)
    for arm in ("affine", "misaimed", "unsteered"):
        got = analysis.on_target(m[arm], 5.0, 0.06, n_boot=400, seed=0)
        for r in got["per_source"].values():
            assert (r["answer"] == analysis.HIT) == (r["p"] < 0.05) or abs(r["p"] - 0.05) < 0.01
            assert r["p"] == max(r["p_lower"], r["p_upper"])
        assert got["p"] == max(r["p"] for r in got["per_source"].values())
    d = analysis.dial_hits(m, sesoi=0.06, n_boot=400, seed=0, n_cells=40, view=A)
    assert d["view"] == A and d["n_cells"] == 40 and d["p"] == max(r["p"] for r in d["per_level"].values())
    assert d["per_level"]["5"]["affine"]["miss_level"] == 1 - 0.10 / 40


def test_dial_split_leads_with_the_coherent_block_and_is_unchanged_without_it():
    w = synth()
    held = analysis.headline(w["res"], "bias", w["table"])
    frozen = {k: analysis.frozen_view(v) for k, v in w["margin"].items()}
    kw = {"sesoi": frozen[A]["sesoi"], "margins": frozen[A]["margins"], "in_between": frozen[A]["in_between"],
          "strict": True, "n_boot": 300, "seed": 0}  # fmt: skip
    full = analysis.dial(analysis.arms_at(held, None, lam=1.0), **kw)
    budget = 0.01
    matched = {"task": analysis.dial(analysis.arms_at(held, budget, "task"), **kw)}
    old = analysis.dial_split(full, matched)
    assert "coherent" not in old and old["answer"].startswith("dial:")
    views = analysis.held_views(w["res"], w["roles"], w["table"], "bias")
    cf = analysis.coherent(views, w["roles"], frozen, strict=True, n_boot=300, seed=0)
    cm = {ax: analysis.coherent(views, w["roles"], frozen, lam=None, budget=budget, axis=ax, strict=True, n_boot=300,
                                seed=0) for ax in ("task", "neutral")}  # fmt: skip
    new = analysis.dial_split(full, matched, views={"full": cf, "matched": cm})
    assert new["answer"].startswith(f"COHERENT: {analysis.COHERENT}") and new["coherent"]["verdict"] == cf["verdict"]
    assert new["coherent"]["matched"]["by_axis"] == {ax: b["verdict"] for ax, b in cm.items()}
    assert "matched damage" in cm["task"]["strength"] and new["hits_target"] == old["hits_target"]


def test_single_readout_rung_and_pooled_verdicts():
    out = coherent_of({**synth(), "roles": {"report": None, "action": A, "modulator": [], "descriptive": [R]}})
    assert out["verdict"] == analysis.SINGLE.format(role="action") and out["gating"] == [A]
    assert analysis.pooled_coherent([analysis.COHERENT, analysis.COHERENT]) == analysis.COHERENT
    assert analysis.pooled_coherent([analysis.ACTION_ONLY] * 2) == analysis.ACTION_ONLY
    mixed = analysis.pooled_coherent([analysis.COHERENT, analysis.ACTION_ONLY])
    assert mixed.startswith("undetermined") and analysis.ACTION_ONLY in mixed
    assert analysis.pooled_coherent(["undetermined: p_commit"] * 2).startswith("undetermined")
    assert analysis.coherent_p({"per_level": {"2": {"p": 0.01}, "5": {"p": None}}}) == 1.0


def _exp13() -> Any:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "exp13_analyze.py"
    spec = importlib.util.spec_from_file_location("exp13_analyze", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E13 = _exp13()


def test_exp13_reads_the_roles_and_leads_its_gate_note_with_the_coherent_verdict():
    """exp13 takes the roles and per-readout margins (C2) from the steer summary (else the pick's chosen_layer.json),
    reads the coherent criterion at lambda 1 and at the primary budget on every axis, and its gate note leads with the
    COHERENT line; a run without roles or companions reads the action alone (no coherent block, the old lead)."""
    w = synth()
    by = {k: v for k, v in w["margin"].items() if k != A}
    s12 = {"margin": {**w["margin"][A], "by_readout": by}, "roles": w["roles"]}
    sesoi = float(w["margin"][A]["value"])
    coh = E13.coherent_inputs(s12, w["res"], w["table"], sesoi, strict=True)
    assert coh is not None and set(coh["frozen"]) == {A, R, *MODS} and coh["frozen"][A]["sesoi"] == sesoi
    assert E13.coherent_inputs({**s12, "roles": None}, w["res"], w["table"], sesoi, strict=True) is None
    solo = {k: v for k, v in w["res"].items() if k != "companions"}
    with pytest.raises(ValueError, match="read none"):  # roles name companions the steer run did not read
        E13.coherent_inputs(s12, solo, w["table"], sesoi, strict=True)
    assert E13.coherent_inputs(s12, solo, w["table"], sesoi, strict=False) is None
    one = {**s12, "roles": {"report": None, "action": A, "modulator": [], "descriptive": []}}
    single = E13.coherent_inputs(one, solo, w["table"], sesoi, strict=True)  # a single-readout rung: no companions
    assert single is not None and set(single["frozen"]) == {A}
    gone = {**s12, "roles": {**w["roles"], "descriptive": ["conf_stated"]}}
    with pytest.raises(ValueError, match="conf_stated"):
        E13.coherent_inputs(gone, w["res"], w["table"], sesoi, strict=True)
    loose = E13.coherent_inputs(gone, w["res"], w["table"], sesoi, strict=False)
    assert loose is not None and loose["roles"]["descriptive"] == [] and "conf_stated" in loose["notes"][0]
    with pytest.raises(ValueError, match="not the steer run's readout"):
        E13.coherent_inputs({**s12, "readout": "p_refuse"}, w["res"], w["table"], sesoi, strict=True)
    held = analysis.headline(w["res"], "bias", w["table"])
    fz = coh["frozen"][A]
    kw = {"sesoi": sesoi, "margins": fz["margins"], "in_between": fz["in_between"], "table": w["table"],
          "period": None, "n_boot": 300, "seed": 0}  # fmt: skip
    a = {"by_budget": {"anchor": {"comparisons": {}, "per_level": {}}}}
    budgets = {"task": {"anchor": 0.01}, "neutral": {"anchor": 0.01}}
    args = (held, a, kw, budgets, "anchor")
    flags = {"sampled": {}, "patch_passed": False, "disc": None, "strict": True, "min_rows": 10}
    dial, expl = E13.dial_report(*args, **flags, coherent=coh)
    c = dial["coherent"]
    assert c["verdict"] == analysis.COHERENT and set(c["matched"]["by_axis"]) == {"task", "neutral"}
    assert dial["answer"].startswith("COHERENT: ") and expl["reading"].startswith("not needed")
    lines = E13.dial_lines(dial, expl, "anchor")
    assert lines[0][0].startswith("COHERENT (dial.coherent)") and lines[0][1].startswith(analysis.COHERENT)
    assert lines[1][0].startswith("COHERENT at matched damage") and any(
        x[0].startswith(f"view {R} (report)") for x in lines
    )
    old, _ = E13.dial_report(*args, **flags)
    assert "coherent" not in old and E13.dial_lines(old, expl, "anchor")[0][0].startswith("DIAL (a), full strength")


def test_per_row_c2_arrays_are_never_cut_and_error_at_k_is_the_views_error():
    """WS3's C2: value@k, mass@k, error@k are [C, n] and cut by subset; value0@k [n], twin@k [T, n], companions [K]
    and every heldout_real* array [m] (level, cluster, row, stratum) are per row and never cut, even when their length
    equals C. readout_view takes k's error@k when the steer run wrote it (never A's); held_views fills a missing one
    from k's table."""
    C, n = 6, 4
    shapes = {"value@r": (C, n), "mass@r": (C, n), "error@r": (C, n), "value0@r": (C,), "twin@r": (C, n),
              "companions": (C,), "heldout_real": (C,), "heldout_real@r": (C,), "heldout_real_level": (C,),
              "heldout_real_cluster": (C,), "heldout_real_row": (C,), "heldout_real_stratum": (C,), "kl_task": (C, n)}  # fmt: skip
    cut = {k for k, sh in shapes.items() if analysis.per_condition(k, np.zeros(sh), C)}
    assert cut == {"value@r", "mass@r", "error@r", "kl_task"}
    w = synth()
    res = w["res"]
    res[f"error@{R}"] = np.full_like(res[f"value@{R}"], 0.123)
    assert np.all(analysis.readout_view(res, R)["error"] == 0.123)
    assert np.isnan(analysis.readout_view(res, MODS[0])["error"]).all()  # no error@k: never A's error
    views = analysis.held_views(res, w["roles"], w["table"], "bias")
    assert np.all(views[R]["error_row"] == 0.123) and np.isfinite(views[MODS[0]]["error_row"]).all()
    assert set(analysis.ANCHOR_ARMS) <= set(analysis.ARMS)


def _with_anchor_arms(res: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """res plus src's affine and oracle conditions renamed affine@anchor / oracle@anchor (the same rows)."""
    C, take = len(res["arm"]), np.isin(src["arm"], ["affine", "oracle"])
    out = dict(res)
    for k, v in res.items():
        if analysis.per_condition(k, v, C):
            out[k] = np.concatenate([v, np.asarray(src[k])[take]])
    out["arm"] = np.concatenate([res["arm"], np.char.add(src["arm"][take].astype(str), "@anchor")])
    return out


def test_a_split_that_vanishes_under_the_anchor_only_edit_is_flagged():
    """Design section 0: the anchor-only edits (affine@anchor, oracle@anchor) are read beside the coherent verdict; an
    output knob under the full edit whose anchor-only edit sets the report too is flagged as an artefact of
    format-specific suffix tokens, and the verdict stays the full edit's."""
    knob, coh = synth("output_knob"), synth("coherent")  # the same items and offsets (one seed)
    res = _with_anchor_arms(knob["res"], coh["res"])
    views = analysis.held_views(res, knob["roles"], knob["table"], "bias")
    frozen = {k: analysis.frozen_view(v) for k, v in knob["margin"].items()}
    kw: dict[str, Any] = {"strict": True, "n_boot": 300, "seed": 0}
    full = analysis.coherent(views, knob["roles"], frozen, **kw)
    anchor = analysis.coherent(views, knob["roles"], frozen, anchor=True, **kw)
    assert full["verdict"] == analysis.ACTION_ONLY and anchor["verdict"] == analysis.COHERENT
    got = analysis.anchor_reading(full, anchor)
    assert got["flag"] == analysis.ANCHOR_ARTEFACT
    assert {r["flag"] for r in got["per_level"].values()} == {analysis.ANCHOR_ARTEFACT}
    plain = analysis.coherent(analysis.held_views(knob["res"], knob["roles"], knob["table"], "bias"), knob["roles"],
                              frozen, anchor=True, **kw)  # fmt: skip
    assert plain["verdict"] is None and "affine@anchor" in plain["note"]
    split = analysis.dial_split(
        {"hits_target": {}}, {"task": {}}, views={"full": full, "matched": {}, "anchor": anchor}
    )
    assert split["coherent"]["verdict"] == analysis.ACTION_ONLY and split["coherent"]["anchor"]["flag"]
