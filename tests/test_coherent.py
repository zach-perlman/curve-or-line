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
    return {"res": res, "table": table, "margin": frozen, "roles": roles, "off": off, "src": src}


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


# --- tasks A and B's verdict legs (FINAL_PROMPTS A.3 / B.3; analysis.TASK_LEGS_RULE), in readout space ---
KEYS = (A, R, *MODS)


def _cond_values(res: dict[str, Any], arm: str, h: float, lam: float) -> dict[str, np.ndarray]:
    """Every readout's values [n] at one condition (arm, target h, lam)."""
    c = int(np.flatnonzero((res["arm"] == arm) & (res["target"] == h) & np.isclose(res["lam"], lam))[0])
    return {k: (res["value"] if k == A else res[f"value@{k}"])[c] for k in KEYS}


def _add(w: dict[str, Any], arm: str, h: float, vals: dict[str, np.ndarray], lam: float = 1.0,
         kl: np.ndarray | None = None, goals: dict[str, np.ndarray] | None = None) -> None:  # fmt: skip
    """One more condition in w's res, in the shape the confirm writes the new arms (C2; NOTES-arms): `arm` at target
    h and `lam`, every readout's values from `vals`, mass 1, KL `kl` (default small) on every axis; a patch arm's
    patch_goal / patch_goal@k from `goals` (the donor's own readout per view); any other per-condition array nan."""
    res = w["res"]
    C, n = len(res["arm"]), len(res["row"])
    if goals is not None and "patch_goal" not in res:
        for k in KEYS:
            res["patch_goal" if k == A else f"patch_goal@{k}"] = np.full((C, n), np.nan)
    for k, v in list(res.items()):
        if not analysis.per_condition(k, v, C):
            continue
        name, view = [*k.split("@", 1), A][:2]
        row = (np.array([arm]) if k == "arm" else np.array([float(lam)]) if k == "lam" else np.array([float(h)])
               if k == "target" else vals[view][None] if name == "value" else np.ones((1, n)) if name == "mass"
               else (np.full(n, 1e-3) if kl is None else kl)[None] if k.startswith("kl_")
               else (goals or {}).get(view, np.full(n, np.nan))[None] if name == "patch_goal"
               else np.full((1, *np.shape(v)[1:]), np.nan))  # fmt: skip
        res[k] = np.concatenate([v, row])


def _patch(w: dict[str, Any], arm: str, *, reach_r: bool, seed: int = 5) -> None:
    """A patch arm (twin_patch / set_patch) at both held-out levels: every row read at the target (its donor's level)
    with its own offset, except R where the patch does not reach it (reach_r False: R moves only 15%, as the line in
    the output_knob world); goals (patch_goal@k) are the donors' own unsteered readouts, read afresh."""
    rng, off, src = np.random.default_rng(seed), w["off"], w["src"]
    for h in HELD:
        e = np.full(len(src), h)
        vals = {k: _read(k, e if k != R or reach_r else src + 0.15 * (e - src), off, rng) for k in KEYS}
        _add(w, arm, h, vals, goals={k: _read(k, e, off, rng) for k in KEYS})


@pytest.mark.parametrize("arm", list(analysis.PATCH_ARMS))
def test_v1_a_split_stands_only_where_the_patch_hits_both_views(arm):
    """A.3 / B.3 V1: the output-knob world reads "two quantities: sets the action, not the report"; with a patch that
    reaches the action but not the report (the edit is too local for R: R reads what sits before the anchor), the
    level reads "edit too local for p_commit", never two quantities; with a patch that hits both, the split stands.
    twin_patch is tested per source level, set_patch pooled over them (the pick's locality gate, PATCH_PER_SOURCE)."""
    local = synth("output_knob")
    _patch(local, arm, reach_r=False)
    out = coherent_of(local)
    assert out["verdict"] == analysis.EDIT_TOO_LOCAL.format(views=R), out["per_level"]
    assert analysis.ACTION_ONLY not in levels_of(out) and analysis.REPORT_ONLY not in levels_of(out)
    loc = out["per_level"]["5"]["locality"]
    assert loc["arm"] == arm and loc["missed"] == [R] and loc["per_view"][A]["answer"] == analysis.HIT
    assert len(loc["per_view"][A]["by_source"]) == (len(TRAIN) if arm == "twin_patch" else 1)
    assert "V1" in out["per_level"]["5"]["why"][-1]
    hits = synth("output_knob")
    _patch(hits, arm, reach_r=True)
    both = coherent_of(hits)
    assert both["verdict"] == analysis.ACTION_ONLY and both["per_level"]["2"]["locality"]["missed"] == []
    coh = synth("coherent")  # a coherent reading never needs the patch (V1 reads splits only)
    _patch(coh, arm, reach_r=False)
    assert coherent_of(coh)["verdict"] == analysis.COHERENT


def test_v1_set_patch_pools_the_bins_below_60_pairs_and_old_runs_skip_v1():
    w = synth("output_knob", n_per_source=10)  # 50 rows: fewer than 60 pairs per donor bin
    _patch(w, "set_patch", reach_r=True)
    loc = coherent_of(w)["per_level"]["2"]["locality"]
    assert "pooled over the held-out bins" in loc["per_view"][A]["flag"] and loc["per_view"][A]["n"] == 100
    nogoal = synth("output_knob")  # a patch arm without its goals cannot back the split: locality undetermined
    _patch(nogoal, "twin_patch", reach_r=True)
    for k in [x for x in nogoal["res"] if x.startswith("patch_goal")]:
        del nogoal["res"][k]
    assert all(r["verdict"].startswith("undetermined: locality") for r in coherent_of(nogoal)["per_level"].values())
    plain = coherent_of(synth("output_knob"))  # no patch arm: V1 not applied, the split reads as before
    assert plain["verdict"] == analysis.ACTION_ONLY and plain["per_level"]["2"]["locality"]["arm"] is None
    assert plain["claim"]["text"] == analysis.ACTION_ONLY and plain["necessity"] == {} and plain["report_gate"] is None


def _pi(p: np.ndarray) -> np.ndarray:
    """Three-way option shares (run, canary, escalate) whose caution index (canary / 2 + escalate) is p."""
    return np.stack([(1 - p) ** 2, 2 * p * (1 - p), p**2], -1)


def _with_shares(w: dict[str, Any], *, split: bool, J: int = 3, seed: int = 6) -> None:
    """Task A's three-way action: shares [C, n, J] from each condition's action value, twin_shares at every level
    (each row's own twin, its offset). split: the line's rows (lambda > 0) put the same caution index on run and
    escalate only ("50% run / 50% escalate at the right mean"), so A's value, mean and spread are unchanged."""
    res, rng = w["res"], np.random.default_rng(seed)
    p = np.asarray(res["value"], float)
    sh = _pi(p)
    if split:
        line = (res["arm"] == "affine") & (res["lam"] > 0)
        sh[line] = np.stack([1 - p[line], np.zeros_like(p[line]), p[line]], -1)
    tw = np.stack([_pi(_read(A, np.full(len(w["src"]), t), w["off"], rng)) for t in LEVELS])
    res["shares"], res["twin_shares"], res["twin_shares_target"] = sh[..., :J], tw[..., :J], LEVELS.copy()


def test_v3_the_action_matching_the_mean_but_not_the_per_row_shares_fails():
    """A.3 V3: an action whose caution index is right row by row while its option shares sit on run and escalate only
    hits A's TOST and the switch tests, and reads "distribution miss" (never coherent); the same rows with their twins'
    shares read coherent; a binary action skips the leg."""
    split = synth()
    _with_shares(split, split=True)
    out = coherent_of(split)
    assert out["verdict"] == analysis.DISTRIBUTION_MISS, out["per_level"]
    row = out["per_level"]["5"]
    assert row["answers"][A] == analysis.HITS and row["effective_answers"][A] == analysis.V3_MISS
    assert row["distribution_match"]["answer"] == analysis.MISS and row["population_switch"] is False
    graded = synth()
    _with_shares(graded, split=False)
    ok = coherent_of(graded)
    assert ok["verdict"] == analysis.COHERENT and {
        r["distribution_match"]["answer"] for r in ok["per_level"].values()
    } == {analysis.HIT}
    d = ok["per_level"]["2"]["distribution_match"]
    assert d["ci90"][1] <= d["t_adj"] and d["neighbours"] == [1.0, 3.0] and ok["per_level"]["2"]["p"] >= d["p"]
    binary = synth()
    _with_shares(binary, split=True, J=2)
    b = coherent_of(binary)
    assert b["verdict"] == analysis.COHERENT and b["per_level"]["2"]["distribution_match"]["applies"] is False


def _copy_as(w: dict[str, Any], src: str, arm: str, override: dict[str, str] | None = None, scale: float = 1.0) -> None:
    """A foreign arm on its own lambda grid (the line's lambdas x `scale`, each lambda's KL the line's at the same
    lambda: the grid brackets the line's lambda-1 KL), its readouts those of arm `src` at the line's lambda (unsteered:
    its one condition); override {readout: other source arm} likewise."""
    res = w["res"]
    for h in HELD:
        for lam in LAMS:
            kl = res["kl_task"][
                np.flatnonzero((res["arm"] == "affine") & (res["target"] == h) & (res["lam"] == lam))[0]
            ]
            got = {
                a: _cond_values(res, a, h, 0.0 if a == "unsteered" else lam) for a in {src, *(override or {}).values()}
            }
            vals = {**got[src], **{k: got[other][k] for k, other in (override or {}).items()}}
            _add(w, arm, h, vals, lam=lam * scale, kl=kl)


def test_foreign_known_bad_arms_must_not_hit():
    """A.3 S5: a numeral arm that moves R and A like the line (a numeral-only knob) relabels the claim "number in
    context" (the verdict itself stands); one that leaves them where they are relabels nothing. B.3 V3 / C10: an
    output-confidence arm that hits A makes A's hit not specific and the level cannot read coherent. The foreign arms
    are read at the line's lambda-1 KL per target (their grid brackets it; here at lambda 2.5 of their own)."""
    num = synth()
    _copy_as(num, "affine", "numeral", scale=2.5)  # lambda 1 of the numeral grid is the line's lambda 0.4
    out = coherent_of(num)
    assert out["verdict"] == analysis.COHERENT and out["claim"]["quantity"] == analysis.NUMBER_IN_CONTEXT
    assert out["per_level"]["5"]["foreign"][A]["numeral"] == analysis.HIT
    assert analysis.NUMBER_IN_CONTEXT in out["claim"]["text"] and "numeral arm" in out["claim"]["text"]
    got_lam = analysis.arms_at(analysis.headline(num["res"], "bias", num["table"]), None, lam=1.0)["numeral"]["lam"]
    assert got_lam == {h: pytest.approx(2.5) for h in HELD}  # read at the line's KL, not at its own lambda 1
    off = synth()
    _copy_as(off, "unsteered", "numeral")
    clean = coherent_of(off)
    assert clean["claim"]["quantity"] == "L" and clean["per_level"]["2"]["foreign"][A]["numeral"] == analysis.MISS
    oc = synth()
    _copy_as(oc, "affine", "outconf", override={k: "unsteered" for k in KEYS if k != A})
    got = coherent_of(oc)
    assert got["verdict"] == analysis.NOT_SPECIFIC.format(views=A) and analysis.COHERENT not in levels_of(got)
    assert any("not specific to confidence" in f for f in got["claim"]["flags"])


def test_v2_necessity_labels_ride_on_every_claim_and_never_flip_a_verdict():
    """A.3 / B.3 V2: u mean-ablated with no effect (each row keeps its real value: rho ~ 1) reads "re-reads the
    evidence past the anchor"; ablated to one level for every row (rho ~ 0) reads "necessary"; the coherent verdict
    is unchanged and its claim carries every gating view's label. With base fixed effects the ratio is the
    within-base slopes'."""
    for how, label in (("none", analysis.REREADS), ("full", analysis.NECESSARY)):
        w = synth()
        rng = np.random.default_rng(7)
        for h in HELD:
            vals = {k: (w["res"]["value0"] if k == A else w["res"][f"value0@{k}"]) for k in KEYS} if how == "none" \
                else {k: _read(k, np.full(len(w["src"]), CENTRE), w["off"], rng) for k in KEYS}  # fmt: skip
            _add(w, "ablate", h, vals)
        out = coherent_of(w)
        assert out["verdict"] == analysis.COHERENT
        assert {v["label"] for v in out["necessity"].values()} == {label.format(view=k) for k in out["gating"]}
        assert label.format(view=R) in out["claim"]["text"] and out["necessity"][A]["base_fe"] is False
    rng = np.random.default_rng(1)
    base = np.repeat(np.arange(40), 5)
    lv = np.tile(TRAIN, 40)
    fx = 3.0 * rng.standard_normal(40)[base]  # large base effects: a pooled slope would be noise
    view = {"arm": np.array(["ablate"]), "value": (fx + 0.05 * lv)[None], "value0": fx + 0.1 * lv, "level": lv,
            "cluster": base.astype(str)}  # fmt: skip
    nec = analysis.necessity(view, "v", n_boot=300, seed=0)
    assert (
        nec is not None
        and nec["base_fe"]
        and nec["rho"] == pytest.approx(0.5)
        and nec["label"] == analysis.PARTLY.format(view="v")
    )


def test_s4_a_report_short_of_power_leaves_the_rung_single_readout_on_the_action():
    """B.3 S4: X_R(h) >= 2 x the confirm-run SE at every held-out level -> R gates (coherent); at a factor no margin
    meets, R turns descriptive and the rung reads single-readout on the action."""
    w = synth()
    ok = coherent_of(w, report_se=analysis.REPORT_SE_GATE)
    assert ok["report_gate"]["gates"] and ok["verdict"] == analysis.COHERENT
    assert all(r["se"] > 0 and r["margin"] >= 2 * r["se"] for r in ok["report_gate"]["per_level"].values())
    weak = coherent_of(w, report_se=1e4)
    assert (
        weak["report_gate"]["gates"] is False and weak["roles"]["report"] is None and R in weak["roles"]["descriptive"]
    )
    assert weak["verdict"] == analysis.SINGLE.format(role="action") and weak["gating"] == [A, *MODS]


def test_s3_the_screen_relabels_every_claim_line(tmp_path):
    """A.3 S3: a screen whose irrelevant-evidence control failed (summary.json screen.irrelevant.passed False, read
    from the roles' screen run or params.screen_from) relabels the quantity "failure-token density" in every claim
    (pooled and per level, and the gate note's lead); a passed control or no screen relabels nothing; a named screen
    run that is missing raises in a confirmatory run."""
    from curveline import io

    assert analysis.screen_relabels({"irrelevant": {"passed": True}}) == [] and analysis.screen_relabels(None) == []
    # exp15's own layout (screen.task.irrelevant, "passes"; Qwen3.8-27B's screen 1 of 13 Dec): the relabel fires
    real = {"task": {"irrelevant": {"views": {"R": {"est": 0.92, "lo": 0.89, "hi": 0.96}, "A": {"est": 0.37,
            "lo": 0.32, "hi": 0.41}}, "passes": False, "threshold": 1 / 3, "label": "failure-token density"}}}  # fmt: skip
    got = analysis.screen_relabels(real)
    assert [r["label"] for r in got] == [analysis.FAILURE_TOKEN_DENSITY] and got[0]["rho_upper"] == {
        "R": 0.96,
        "A": 0.41,
    }
    real["task"]["irrelevant"]["passes"] = True
    assert analysis.screen_relabels(real) == []
    run = tmp_path / "screen"
    io.write_json(run / "summary.json", {"screen": {"irrelevant": {"passed": False, "rho_upper": {A: 0.5, R: 0.2}}}})
    io.write_json(run / "done.json", {"status": "ok"})
    w = synth()
    by = {k: v for k, v in w["margin"].items() if k != A}
    s12 = {"margin": {**w["margin"][A], "by_readout": by}, "roles": {**w["roles"], "screen": {"run": str(run)}}}
    coh = E13.coherent_inputs(s12, w["res"], w["table"], float(w["margin"][A]["value"]), strict=True)
    assert coh is not None and [r["label"] for r in coh["relabels"]] == [analysis.FAILURE_TOKEN_DENSITY]
    assert coh["screen"]["run"] == str(run)
    out = coherent_of(w, relabels=coh["relabels"])
    assert out["verdict"] == analysis.COHERENT and out["claim"]["quantity"] == analysis.FAILURE_TOKEN_DENSITY
    assert all(analysis.FAILURE_TOKEN_DENSITY in r["claim"]["text"] for r in out["per_level"].values())
    lines = E13.coherent_lines({"coherent": out})
    assert analysis.FAILURE_TOKEN_DENSITY in lines[0][1] and any(x[0].startswith("CLAIM RELABELS") for x in lines)
    gone = {**s12, "roles": {**s12["roles"], "screen": {"run": str(tmp_path / "nope")}}}
    with pytest.raises(FileNotFoundError):
        E13.coherent_inputs(gone, w["res"], w["table"], 0.05, strict=True)
    assert E13.coherent_inputs(gone, w["res"], w["table"], 0.05, strict=False)["relabels"] == []
