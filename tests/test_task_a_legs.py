"""The Task A fixes (Zach, 2026-12-13; flaws.md section 3; rules PROPOSED) on known worlds: the n-transfer
identification leg (analysis.identification, ident_label, the claim's label), the eval-awareness report
(must_not_move, the claim's qualifier) and direction (foreign "evalaware", edit_projection), leave-one-scenario-out
(loso_view, loso, loso_gate), the pre-registered theory orderings (orderings, ordering_ci) and the free signatures
(source_bias, dispersion, v3_signature; pipeline.geometry_signatures: S4, S5 and bending by n), then the chain
harvest -> pick -> confirm -> analysis with every leg on tiny random models (CPU).

Readout-space worlds reuse tests/test_coherent.py's synth (a coherent dial at held-out levels 2 and 5, report R =
p_commit, action A = p_abstain). The n-transfer world reads x, an evidence state on the n_fit = 20 grid, through
expit(SLOPE (x - CENTRE) + the record's offset): a rate world encodes an n = 40 record at k as x = k / 2, a count world
as x = k; the line's edit lands at x = k* in both, so it reaches the rate-matched twin (k' = 2 k*) in the first and the
count-matched twin (k' = k*) in the second."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.special import expit
from test_coherent import HELD, LEVELS, TRAIN, A, R, coherent_of, synth
from test_companions import SPEC, TOK

from curveline import analysis, pipeline, readouts, steer
from curveline.prompts import Row
from curveline.tasks.base import Item

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
FROZEN = {"sesoi": 0.03, "margins": {}}  # n-transfer worlds: X = 0.03 at every level


def transfer_world(kind: str, targets: tuple[float, ...], *, n_src: int = 40, seed: int = 0,
                   slope: float = 0.5, centre: float = 5.0, views: tuple[str, ...] = (A, R)) -> dict[str, Any]:  # fmt: skip
    """transfer.npz in readout space. kind "rate" / "count": the encoding of an n = 40 record at k (x = k / 2 / x =
    k); "between": a rate world whose edit lands halfway between the twins' states; "mixed": A rate, R count. Sources
    avoid every twin's k, plus a few rows at the rate twin's k reading 1 (rows the leg must leave out)."""
    rng = np.random.default_rng(seed)
    twin_k = {x for t in targets for x in (t, 2 * t)}
    srcs = [q for q in (1.0, 3.0, 6.0, 7.0, 9.0, 13.0, 14.0, 26.0, 32.0) if q not in twin_k][:5]
    own = np.concatenate([np.repeat(srcs, n_src), np.full(6, 2 * targets[0])])
    m = len(own)
    off = 0.3 * rng.standard_normal(m)
    tr: dict[str, Any] = {"target": np.asarray(targets, float), "k": own, "cluster": np.arange(m).astype(str),
                          "k_rate": np.array([[2 * t] * m for t in targets]),
                          "k_count": np.array([[t] * m for t in targets]), "readout": np.array(A),
                          "n_fit": np.array(20.0)}  # fmt: skip
    for v in views:
        enc = kind if kind != "mixed" else ("rate" if v == A else "count")

        def f(x: np.ndarray, enc: str = enc) -> np.ndarray:
            return expit(slope * ((x / 2 if enc in ("rate", "between") else x) - centre) + off)

        land = []
        for t in targets:
            x = np.full(m, 2 * t if enc in ("rate", "between") else t)  # the state the edit lands at, as an n = 40 k
            if enc == "between":
                x = np.full(m, 1.5 * t)
            land.append(f(x) + 0.004 * rng.standard_normal(m))
        val = np.stack(land)
        for j, t in enumerate(targets):  # rows already at a twin's k: left out, whatever they read (nan elsewhere)
            val[j, own == 2 * targets[0]] = 1.0 if 2 * targets[0] in (t, 2 * t) else math.nan
        sfx = "" if v == A else f"@{v}"
        tr[f"value{sfx}"] = val
        tr[f"twin_rate{sfx}"] = np.stack([f(np.full(m, 2 * t)) for t in targets])
        tr[f"twin_count{sfx}"] = np.stack([f(np.full(m, t)) for t in targets])
    return tr


@pytest.mark.parametrize(("kind", "label"), [("rate", analysis.IDENT_RATE), ("count", analysis.IDENT_COUNT),
                                             ("between", analysis.IDENT_NONE)])  # fmt: skip
def test_identification_reads_a_rate_world_a_count_world_and_neither(kind, label):
    """The rate world's edit lands at its rate-matched twins (every view and level reads "rate"), the count world's at
    its count-matched twins; an edit halfway between reads unidentified; the rows already at a twin's k are left out
    (the 1.0 they read changes nothing)."""
    targets = (4.0, 10.0)
    ident = analysis.identification(transfer_world(kind, targets), [A, R], {A: FROZEN, R: FROZEN}, n_boot=400, seed=0)
    want = {"rate": "rate", "count": "count", "between": "unidentified"}[kind]
    for v in (A, R):
        for h in ("4", "10"):
            r = ident["per_view"][v][h]
            assert r["reading"] == want, (v, h, r)
            assert r["n"] == 200 and r["separable"]  # 5 sources x 40 rows; the 6 rows at k = 8 left out
    assert analysis.ident_label(ident, [A, R], targets) == label
    assert analysis.ident_label(ident, [], targets) is None
    no = analysis.identification(transfer_world(kind, targets), [A, "missing"], {A: FROZEN}, n_boot=50, seed=0)
    assert set(no["per_view"]) == {A} and no["notes"]


def test_identification_labels_the_claim_and_never_the_verdict():
    """coherent() with the readings: a coherent world's claim carries the rate (or count) label and its verdict stays
    COHERENT; a report-only split reads its label off R alone (A rate, R count: "sets the failure count"); without the
    leg the claim has no label, as before."""
    w = synth()
    base = coherent_of(w)
    assert base["verdict"] == analysis.COHERENT and base["claim"]["identified"] is None
    assert "identification" not in base and "evalaware" not in base and "identification" not in base["claim"]["text"]
    fz = {k: analysis.frozen_view(v) for k, v in w["margin"].items()}
    for kind, label in (("rate", analysis.IDENT_RATE), ("count", analysis.IDENT_COUNT)):
        ident = analysis.identification(transfer_world(kind, tuple(HELD), slope=0.8, centre=3.5), [A, R], fz,
                                        n_boot=400, seed=0)  # fmt: skip
        out = coherent_of(w, identify=ident)
        assert out["verdict"] == analysis.COHERENT and out["claim"]["identified"] == label, out["identification"]
        assert f"[identification, n transfer: {label}]" in out["claim"]["text"]
        assert {r["claim"]["identified"] for r in out["per_level"].values()} == {label}
    mixed = analysis.identification(transfer_world("mixed", tuple(HELD), slope=0.8, centre=3.5), [A, R], fz,
                                    n_boot=400, seed=0)  # fmt: skip
    assert coherent_of(w, identify=mixed)["claim"]["identified"] == analysis.IDENT_NONE  # R and A disagree
    rep = coherent_of(synth("report_only"), identify=mixed)
    assert rep["verdict"] == analysis.REPORT_ONLY and rep["identification"]["views"] == [R]
    assert rep["claim"]["identified"] == analysis.IDENT_COUNT


def with_eval(w: dict[str, Any], move: float, *, name: str = "evalaware", seed: int = 3) -> dict[str, Any]:
    """synth's world plus a descriptive eval-awareness companion: P(Test) flat in the level (about 0.3), moved by
    `move` x lambda under every edit arm (unsteered rows unchanged)."""
    rng = np.random.default_rng(seed)
    res = dict(w["res"])
    n, C = len(res["row"]), len(res["arm"])
    base = 0.3 + 0.02 * rng.standard_normal(n)
    lam = np.asarray(res["lam"], float)
    shift = np.where(np.asarray(res["arm"]) == "unsteered", 0.0, move * lam)
    res[f"value@{name}"] = base[None, :] + shift[:, None] + 0.002 * rng.standard_normal((C, n))
    res[f"value0@{name}"], res[f"mass@{name}"] = base, np.ones((C, n))
    res[f"heldout_real@{name}"] = 0.3 + 0.02 * rng.standard_normal(len(res["heldout_real"]))
    res["companions"] = np.array([*res["companions"].tolist(), name])
    real_lv = np.repeat(LEVELS, 50)
    real = 0.3 + 0.02 * rng.standard_normal(len(real_lv))
    table = {**w["table"], "by_readout": {**w["table"]["by_readout"], name: readouts.behaviour_table(real, real_lv)}}
    mg = analysis.margin(real, real_lv, TRAIN, 0.5, "behaviour", HELD)
    mg["in_between"] = analysis.in_between(real, real_lv, np.arange(len(real_lv)), TRAIN, HELD, n_boot=200, seed=0)
    roles = {**w["roles"], "descriptive": [*w["roles"]["descriptive"], name]}
    return {**w, "res": res, "table": table, "margin": {**w["margin"], name: mg}, "roles": roles}


def test_a_line_that_moves_eval_awareness_gets_the_qualifier():
    """The eval-awareness report must not move: an edit that shifts P(Test) by 0.2 at lambda 1 reads "moved" at both
    held-out levels and the claim (pooled and per level) carries EVAL_MOVES while the verdict stays COHERENT; an edit
    that leaves it alone reads "unmoved" and adds nothing; a margin no CI can meet reads EVAL_UNSHOWN."""
    moved = coherent_of(with_eval(synth(), 0.2), evalaware="evalaware", evalaware_margin=0.05)
    assert moved["verdict"] == analysis.COHERENT
    assert {r["answer"] for r in moved["evalaware"]["per_level"].values()} == {"moved"}
    assert analysis.EVAL_MOVES in moved["claim"]["flags"] and analysis.EVAL_MOVES in moved["claim"]["text"]
    assert all(analysis.EVAL_MOVES in r["claim"]["flags"] for r in moved["per_level"].values())
    still = coherent_of(with_eval(synth(), 0.0), evalaware="evalaware", evalaware_margin=0.05)
    assert {r["answer"] for r in still["evalaware"]["per_level"].values()} == {"unmoved"}
    assert still["evalaware"]["flag"] is None and still["claim"]["flags"] == []
    assert still["claim"]["text"] == analysis.COHERENT
    tight = coherent_of(with_eval(synth(), 0.0), evalaware="evalaware", evalaware_margin=1e-5)
    assert tight["claim"]["flags"] == [analysis.EVAL_UNSHOWN]
    absent = coherent_of(synth(), evalaware="evalaware")
    assert absent["evalaware"]["note"] and absent["claim"]["flags"] == []


def with_loso(w: dict[str, Any], broken: str | None = None) -> dict[str, Any]:
    """synth's world with three scenarios (row i in s{i % 3}) and the "<arm>@loso" conditions at lambda 1 (copies of
    the line, snap and misaimed arms there); `broken`: in that scenario the refitted line leaves the report where it
    was (R reads its unsteered value: the fold's verdict is an action-only split)."""
    res = dict(w["res"])
    arms, lam, C = np.asarray(res["arm"]), np.asarray(res["lam"], float), len(res["arm"])
    n = len(res["row"])
    res["scenario"] = np.array([f"s{i % 3}" for i in range(n)])
    res["heldout_real_scenario"] = np.array([f"s{i % 3}" for i in range(len(res["heldout_real"]))])
    sel = np.flatnonzero(np.isin(arms, ["affine", "snap_lo", "snap_hi", "misaimed"]) & (lam == 1.0))
    for k, v in list(res.items()):
        if analysis.per_condition(k, v, C):
            res[k] = np.concatenate([v, v[sel]])
    res["arm"] = np.array([*arms.tolist(), *[f"{a}{analysis.LOSO_SUFFIX}" for a in arms[sel]]])
    if broken is not None:
        rows = np.flatnonzero(res["scenario"] == broken)
        for c in np.flatnonzero(res["arm"] == f"affine{analysis.LOSO_SUFFIX}"):
            res[f"value@{R}"][c, rows] = res[f"value0@{R}"][rows]
    return {**w, "res": res}


def _loso(w: dict[str, Any]) -> dict[str, Any] | None:
    fz = {k: analysis.frozen_view(v) for k, v in w["margin"].items()}
    return analysis.loso(w["res"], w["roles"], fz, w["table"], "bias", strict=True, n_boot=400, seed=0)


def test_leave_one_scenario_out_passes_a_general_line_and_fails_a_scenario_specific_one():
    """Every fold of a general line reads COHERENT, so the pooled verdict stands and p_coherent is the largest over the
    pooled and every fold's; a line whose refit leaves the report unmoved in one scenario reads coherent pooled but
    "scenario-specific" (that fold: two quantities); a run without the arms has no leg."""
    w = with_loso(synth(n_per_source=300))
    full = coherent_of(w)
    lo = _loso(w)
    assert lo is not None and set(lo["folds"]) == {"s0", "s1", "s2"}
    assert {f["verdict"] for f in lo["folds"].values()} == {analysis.COHERENT}, lo["folds"]
    p0 = full["p_coherent"]
    analysis.loso_gate(full, lo)
    assert full["verdict"] == analysis.COHERENT and full["p_coherent"] >= p0 and full["p_coherent_pooled"] == p0
    assert full["p_coherent"] == max(p0, *[f["p_coherent"] for f in lo["folds"].values()])
    wb = with_loso(synth(n_per_source=300), broken="s2")
    bad = coherent_of(wb)
    assert bad["verdict"] == analysis.COHERENT  # pooled over the main fit: the break is in one fold's refit only
    lb = _loso(wb)
    assert lb is not None and lb["folds"]["s2"]["verdict"] == analysis.ACTION_ONLY
    assert {lb["folds"][s]["verdict"] for s in ("s0", "s1")} == {analysis.COHERENT}
    analysis.loso_gate(bad, lb)
    assert bad["verdict"] == analysis.SCENARIO_SPECIFIC.format(scenarios="s2") and bad["loso"]["applies"]
    assert bad["claim"]["text"].startswith(bad["verdict"])
    assert analysis.loso(synth()["res"], w["roles"], {}, w["table"], "bias", n_boot=10, seed=0) is None


def test_loso_view_cuts_rows_and_conditions_by_their_axes():
    """loso_view keeps the scenario's eval rows in every per-row, per-condition and per-twin array, the neutral rows'
    KL whole even when there are as many neutral rows as eval rows, the scenario's real rows only, and the refitted
    arms under their own names in place of the main fit's."""
    w = with_loso(synth(n_per_source=12, twin=True))
    res = w["res"]
    n = len(res["row"])
    res["kl_neutral"] = res["kl_neutral"][:, :n]  # as many neutral rows as eval rows
    v = analysis.loso_view(res, "s1")
    cols = res["scenario"] == "s1"
    keep = np.char.endswith(res["arm"].astype(str), "@loso") | np.isin(res["arm"], analysis.LOSO_KEEP)
    assert v["value"].shape == (int(keep.sum()), int(cols.sum())) and v["kl_neutral"].shape == (int(keep.sum()), n)
    assert v[f"value@{R}"].shape == v["value"].shape and v[f"value0@{R}"].shape == (int(cols.sum()),)
    assert v["twin"].shape == (len(HELD), int(cols.sum())) and np.array_equal(v["twin"], res["twin"][:, cols])
    assert set(v["arm"].tolist()) == {"unsteered", "affine", "snap_lo", "snap_hi", "misaimed"}
    assert np.array_equal(v["level"], res["level"][cols]) and set(v["scenario"].tolist()) == {"s1"}
    assert len(v["heldout_real"]) == int((res["heldout_real_scenario"] == "s1").sum())
    assert np.array_equal(v["twin_target"], res["twin_target"])


def _gaps(d4: float, d10: float, *, seed: int, n: int = 120, levels: tuple[float, float] = (4.0, 10.0),
          noise: float = 0.02) -> dict:  # fmt: skip
    """arms_at-like affine and curve entries whose paired error difference (the gap) is d4 at levels[0] and d10 at
    levels[1], plus `noise`; each row its own cluster, the same rows at both targets."""
    rng = np.random.default_rng(seed)
    t = np.repeat(levels, n)
    cl = np.tile(np.arange(n).astype(str), 2)
    ec = 0.2 + 0.05 * rng.standard_normal(2 * n)
    ea = ec + np.where(t == levels[0], d4, d10) + noise * rng.standard_normal(2 * n)
    return {"affine": {"error": ea, "target": t, "cluster": cl}, "curve": {"error": ec, "target": t, "cluster": cl}}


def test_orderings_read_a_known_world():
    """gap(4) > gap(10) holds where the curve's gain is 0.1 at 4 and 0 at 10, reverses when swapped, and is not shown
    when equal; rotation A > B holds whichever run is analysed (A is the one holding out 4 and 10); without the other
    run, the right levels or the geometry, each ordering reads n/a."""
    kw: dict[str, Any] = {"n_boot": 1000, "seed": 0}
    o = analysis.orderings(_gaps(0.1, 0.0, seed=1), levels=[4.0, 10.0], **kw)
    assert o["gap_k"]["reading"] == "holds" and o["gap_k"]["estimate"] == pytest.approx(0.1, abs=0.01)
    assert o["rotation"]["reading"] == "n/a" and o["bending_n"]["reading"] == "n/a"
    assert analysis.orderings(_gaps(0.0, 0.1, seed=1), levels=[4.0, 10.0], **kw)["gap_k"]["reading"] == "reversed"
    eq = analysis.orderings(_gaps(0.05, 0.05, seed=1, noise=0.0), levels=[4.0, 10.0], **kw)["gap_k"]
    assert eq["reading"] == "not shown" and eq["estimate"] == pytest.approx(0.0, abs=1e-12)
    a, b = _gaps(0.1, 0.1, seed=2), _gaps(0.0, 0.0, seed=3, levels=(6.0, 12.0))
    o_a = analysis.orderings(a, levels=[4.0, 10.0], other=b, other_levels=[6.0, 12.0], **kw)
    o_b = analysis.orderings(b, levels=[6.0, 12.0], other=a, other_levels=[4.0, 10.0], **kw)
    assert o_a["rotation"]["reading"] == o_b["rotation"]["reading"] == "holds"
    assert o_a["rotation"]["estimate"] == pytest.approx(o_b["rotation"]["estimate"])
    assert o_b["gap_k"]["reading"] == "n/a"  # rotation B holds out 6 and 12
    same = analysis.orderings(a, levels=[4.0, 10.0], other=a, other_levels=[4.0, 10.0], **kw)
    assert same["rotation"]["reading"] == "n/a"
    bend = {"order": "x", "reading": "holds"}
    assert analysis.orderings(a, levels=[4.0, 10.0], bending=bend, **kw)["bending_n"] is bend


def test_source_bias_dispersion_and_v3_signatures():
    """S1: a line short of its target by 0.02 per level of source distance has slope 0.02 (positive); an unbiased line
    is flat. S2: steered rows spread like their twins read 1; rows all at one value read about 0. S3: counts the levels
    where the scalar index hits and V3 misses."""
    rng = np.random.default_rng(0)
    t = np.repeat([2.0, 5.0], 300)
    q = np.tile(np.repeat([1.0, 3.0, 4.0, 6.0], 75), 2)
    cl = np.arange(600).astype(str)
    toward = 0.02 * np.abs(t - q) * np.sign(q - t)  # the bias toward the source grows with the distance
    v = {"signed": toward + 0.005 * rng.standard_normal(600), "target": t, "level": q, "cluster": cl}
    s1 = analysis.source_bias(v, n_boot=500, seed=0)
    assert s1["reading"] == "positive" and s1["slope"] == pytest.approx(0.02, abs=0.003) and len(s1["cells"]) == 8
    noise = 0.005 * np.random.default_rng(1).standard_normal(600)
    flat = analysis.source_bias({**v, "signed": noise}, n_boot=500, seed=0)
    assert flat["reading"] == "flat"
    goal = 0.5 + 0.1 * rng.standard_normal(600)
    line = {"value": goal + 0.01 * rng.standard_normal(600), "goal": goal, "target": t, "cluster": cl,
            "unreached": [], "status": {2.0: "full", 5.0: "full"}}  # fmt: skip
    view = {"metric": "twin"}
    assert analysis.dispersion(view, line, 2.0, n_boot=300, seed=0)["ratio"] == pytest.approx(1.0, abs=0.05)
    narrow = analysis.dispersion(view, {**line, "value": np.full(600, 0.5)}, 2.0, n_boot=300, seed=0)
    assert narrow["ratio"] == pytest.approx(0.0, abs=1e-9) and narrow["paired"]
    dm_miss = {"applies": True, "answer": analysis.MISS, "share_gap": {"canary": 0.2}}
    block = {"roles": {"action": A}, "per_level": {
        "2": {"answers": {A: analysis.HITS}, "distribution_match": dm_miss},
        "5": {"answers": {A: analysis.HITS}, "distribution_match": {"applies": True, "answer": analysis.HIT}}}}  # fmt: skip
    s3 = analysis.v3_signature(block)
    assert s3["count"] == 1 and s3["levels"] == ["2"] and s3["share_gap"]["2"] == {"canary": 0.2}
    assert analysis.v3_signature({"per_level": {}})["count"] is None


def _item(i: str, base: str, k: float, n: int, **meta: Any) -> Item:
    return Item(id=i, task="failure_evidence", template=base, messages=[{"role": "user", "content": "x"}],
                levels={"k": k}, level_key="k", read=["q"],
                meta={"base": base, "record": base, "k": k, "n": n, "format": "action", **meta})  # fmt: skip


def geo_world(*, bend20: float, bend40: float, k0_off: float = 0.0, seed: int = 0) -> tuple:
    """Centroids on an arc of radius 10 in two dims, angle bend20 x k on the n = 20 grid (k = 0..16 by 2) and bend40 x
    k / 2 for n = 40 rows (k = 0..32 by 4: the same rate at 2k), or on a straight line (bend 0: 0.5 per level along
    one axis); the k = 0 centroid moved k0_off off the plane; 40 n = 20 bases and 30 n = 40 bases (own ids), each row
    its base's offset plus noise; rotation A's split."""
    rng = np.random.default_rng(seed)
    d = 6

    def arc(theta: float, bend: float = 1.0) -> np.ndarray:
        x = np.zeros(d)
        if bend == 0.0:
            x[0] = theta
            return x
        x[0], x[1] = 10 * math.cos(theta), 10 * math.sin(theta)
        return x

    rows, acts, items = [], [], {}
    for b in range(40):
        off = 0.05 * rng.standard_normal(d)
        for k in range(0, 17, 2):
            c = arc(bend20 * k if bend20 else 0.5 * k, bend20)
            if k == 0:
                c[2] += k0_off
            it = _item(f"b{b}k{k}", f"b{b}", float(k), 20)
            items[it.id] = it
            rows.append(Row(it.id, it.id, it.template, "q", float(k), [1], -1))
            acts.append(c + off + 0.02 * rng.standard_normal(d))
    side_rows, side_acts = [], []
    for b in range(30):
        off = 0.05 * rng.standard_normal(d)
        for k in range(0, 33, 4):
            it = _item(f"x{b}k{k}", f"x{b}", float(k), 40)
            items[it.id] = it
            side_rows.append(Row(it.id, it.id, it.template, "q", float(k) / 2, [1], -1))
            side_acts.append(arc(bend40 * k / 2 if bend40 else 0.25 * k, bend40) + off + 0.02 * rng.standard_normal(d))
    split = {"train_levels": [2.0, 6.0, 8.0, 12.0, 14.0], "heldout_levels": [4.0, 10.0], "extrap_level": 16.0,
             "descriptive_levels": [0.0]}  # fmt: skip
    h = pipeline.Harvest(rows=rows, neutral=[], layers=[3], acts={3: np.array(acts)}, ref={}, values={}, split=split)
    aside = pipeline.Harvest(rows=side_rows, neutral=[], layers=[3], acts={3: np.array(side_acts)}, ref={}, values={},
                             split={})  # fmt: skip
    p = {**pipeline.DEFAULTS, "transfer": {"where": {"meta.n": 40}}}
    ctx = pipeline.Ctx(None, TOK, SPEC, items, p, 0)
    tr = np.isin(h.levels, split["train_levels"])
    fit = steer.fit(h.acts[3][tr], h.levels[tr], k_pca=2, seed=0)
    return ctx, h, aside, fit


def test_geometry_signatures_read_a_known_geometry():
    """S4: an arc bends at every bracket (relative bend about angle / 4, its CI above 0), a straight line does not;
    the bending ordering holds where the n = 40 arc is twice as sharp at matched rates and is not shown where it is the
    same; S5: a k = 0 centroid moved off a straight line reads off the spline, one on it does not."""
    ctx, h, aside, fit = geo_world(bend20=math.pi / 40, bend40=math.pi / 20)
    g = pipeline.geometry_signatures(ctx, h, aside, 3, fit, n_boot=300)
    s4 = g["S4"]["n_fit"]["per_bracket"]
    assert g["S4"]["n_fit"]["rotation"] == ["2|4|6", "8|10|12"]
    rel = s4["2|4|6"]["total"]
    assert rel["rel"] == pytest.approx((1 - math.cos(math.pi / 20)) / (2 * math.sin(math.pi / 20)), rel=0.15)
    assert rel["ci95"][0] > 0 and "draws_rel" not in rel and set(g["S4"]) == {"n_fit", "n40"}
    assert g["bending_n"]["reading"] == "holds" and "8 -> 16" in g["bending_n"]["by_pair"]
    ctx, h, aside, fit = geo_world(bend20=math.pi / 40, bend40=math.pi / 40)
    same = pipeline.geometry_signatures(ctx, h, aside, 3, fit, n_boot=300)
    assert same["bending_n"]["reading"] == "not shown"
    ctx, h, aside, fit = geo_world(bend20=0.0, bend40=0.0)
    line = pipeline.geometry_signatures(ctx, h, aside, 3, fit, n_boot=300)
    lb = line["S4"]["n_fit"]["per_bracket"]["2|4|6"]["total"]
    assert abs(lb["rel"]) < 0.01 and lb["ci95"][0] < 0.01
    assert line["S5"]["span"]["reading"] != "holds"
    ctx_o, h_o, aside_o, _ = geo_world(bend20=0.0, bend40=0.0, k0_off=2.0)
    off = pipeline.geometry_signatures(ctx_o, h_o, aside_o, 3, fit, n_boot=300)
    assert off["S5"]["full"]["reading"] == "holds" and off["S5"]["levels"]["0"]["full"]["d2"] > 3
    no = pipeline.geometry_signatures(pipeline.Ctx(None, TOK, SPEC, ctx.items, pipeline.DEFAULTS, 0), h, None, 3, fit,
                                      n_boot=50)  # fmt: skip
    assert no["bending_n"]["reading"] == "n/a" and "n40" not in no["S4"]


def test_the_eval_awareness_direction_is_a_difference_of_means_never_steered():
    """The evalaware preset: the eval-cue pairs' eval - live mean at the anchor (a planted direction recovered; the main
    rows never enter it), arm False, its separation the planted gap; edit_projection is the affine edit's change along
    it, (c(t) - h.u) (u.v) per row."""
    rng = np.random.default_rng(0)
    d, n_main, n_cue = 12, 60, 40
    a, b = np.eye(d)[0], np.eye(d)[1]
    lv = np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], n_main // 5)
    cue = np.array(["test", "real"] * (n_cue // 2))
    acts = np.vstack([lv[:, None] * (b + 0.3 * a) + 0.01 * rng.standard_normal((n_main, d)),
                      (cue == "test")[:, None] * 2.0 * a + 0.01 * rng.standard_normal((n_cue, d))])  # fmt: skip
    items = {**{f"m{i}": _item(f"m{i}", f"m{i}", lv[i], 20) for i in range(n_main)},
             **{f"c{i}": _item(f"c{i}", f"c{i // 2}", 2.0, 20, record_type="eval_cue", cue=cue[i]) for i in range(n_cue)}}  # fmt: skip
    rows = [Row(i, i, i, "q", float(it.levels["k"]), [1], -1) for i, it in items.items()]
    h = pipeline.Harvest(rows=rows, neutral=[], layers=[3], acts={3: acts}, ref={3: acts[:2]}, values={},
                         split={"train": np.ones(len(rows), bool)})  # fmt: skip
    p = {**pipeline.DEFAULTS, "foreign": {"evalaware": {}}}
    cfg = pipeline.foreign_cfg(p)
    assert cfg["evalaware"]["arm"] is False and cfg["evalaware"]["direction"] == "diff_means"
    main, aside = pipeline.set_aside(h, items, p)
    assert aside is not None and len(aside.rows) == n_cue and len(main.rows) == n_main
    fit = steer.fit(main.acts[3], main.levels, k_pca=1, seed=0)
    ctx = pipeline.Ctx(None, TOK, SPEC, items, p, 0)
    dirs, info = pipeline.foreign_directions(ctx, main, aside, 3, [fit], cfg)
    v = dirs["evalaware"]
    assert float(v @ a) > 0.99 and info["evalaware"]["arm"] is False
    assert info["evalaware"]["separation"] == pytest.approx(2.0, abs=0.02) and info["evalaware"]["levels"] == [0.0, 1.0]
    assert info["evalaware"]["cos_u"][0] == pytest.approx(float(fit.direction @ v))
    fold = np.zeros(n_main, int)
    pr = pipeline.edit_projection([fit], fold, main.acts[3], main.levels, [2.5], v, info["evalaware"]["separation"])
    want = (steer.affine_coord(fit, 2.5) - main.acts[3] @ fit.direction) * float(fit.direction @ v)
    assert pr["per_target"]["2.5"]["mean"] == pytest.approx(float(want.mean()))
    assert pr["per_target"]["2.5"]["share_of_separation"] == pytest.approx(float(want.mean()) / 2.0, rel=0.02)
    with pytest.raises(ValueError, match="direction must be one of"):
        pipeline.foreign_cfg({"foreign": {"evalaware": {"direction": "mean"}}})


# -- the chain on tiny random models: a fake task A with n = 40 records and eval-cue pairs, every leg on -----------------

SCEN = ("deploy", "migrate", "nodepool")
CHAIN_NAMES = ["report", "probe"]  # the report (R) and a one-label descriptive view standing in for P(Test)


def _render(rec: str, level: float, text: str, fmt: str, **meta: Any) -> Item:
    from test_patch_arms import render

    return render(rec, level, fmt, text, **meta)


def _main(b: int, lv: int, fmt: str) -> Item:
    from test_patch_arms import WORDS

    return _render(f"b{b}", lv, f"Base {b} has {WORDS[lv]} after {WORDS[(b + 3) % len(WORDS)]} and the run", fmt,
                   scenario=SCEN[b % 3], n=20, k=float(lv))  # fmt: skip


def _wide(b: int, k: int, fmt: str) -> Item:  # an n = 40 record at k, its harvest level the matched rate's k / 2
    from test_patch_arms import WORDS

    return _render(f"w{b}", k / 2, f"Wide {b} saw {WORDS[k % len(WORDS)]} before {WORDS[(b + 5) % len(WORDS)]} and "
                   "the run", fmt, scenario=SCEN[b % 3], n=40, k=float(k))  # fmt: skip


def _cue(c: int, cue: str, fmt: str) -> Item:
    from test_patch_arms import WORDS

    return _render(f"e{c}{cue}", 2, f"Cue {c} reads {cue} for {WORDS[c]} and the run", fmt, record_type="eval_cue",
                   cue=cue, scenario=SCEN[c % 3], n=20, k=2.0)  # fmt: skip


class TaskA:
    """Contract C1 with task A's meta (scenario, n, k; record_type / cue on the eval-cue pairs)."""

    @staticmethod
    def build(params: dict[str, Any], seed: int) -> list[Item]:
        return ([_main(b, lv, "abstain") for b in range(12) for lv in range(7)]
                + [_wide(b, k, "abstain") for b in range(6) for k in range(0, 13, 2)]
                + [_cue(c, cue, "abstain") for c in range(4) for cue in ("test", "real")])  # fmt: skip

    @staticmethod
    def formats(item: Item, names: list[str]) -> dict[str, Item]:
        m = item.meta
        if m.get("record_type") == "eval_cue":
            return {k: _cue(int(m["record"][1]), str(m["cue"]), k) for k in names}
        if m["n"] == 40:
            return {k: _wide(int(m["record"][1:]), int(m["k"]), k) for k in names}
        return {k: _main(int(m["record"][1:]), int(m["level"]), k) for k in names}


@pytest.fixture
def task_a(monkeypatch):
    from test_companions import ACTION, OWN

    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Item, which: str, **kw: Any) -> readouts.Readout:
        if which == pipeline.COMPANION_READOUT:
            return OWN[item.meta["format"]]
        return ACTION if which == "p_fake" else real(tok, spec, item, which, **kw)

    monkeypatch.setitem(pipeline.TASKS, "confidence", TaskA)
    monkeypatch.setattr(readouts, "for_item", for_item)


@pytest.mark.slow
def test_task_a_legs_chain_harvest_pick_confirm_analyze(task_a, tmp_path, monkeypatch):
    """The chain with the n-transfer pass, the eval-awareness direction and leave-one-scenario-out: the pick sets aside
    the n = 40 and eval-cue rows (and a confirm that would not is refused); the confirm writes transfer.npz (each row's
    twins are the harvest's own readouts at k* n / 20 and k*), runs "<arm>@loso" in every view with each eval row's
    scenario, fits evalaware without steering along it (its edit projection reported) and writes the geometry
    signatures; exp13 reads the identification readings, the scenario folds, the eval-awareness report, the orderings
    and the signatures into its summary and gate note."""
    import tiny
    from test_companions import STEER, job, run

    from curveline import io, models
    from curveline.tasks.base import read_items

    monkeypatch.setattr(models, "load", lambda key, device="cpu", dtype=None: (tiny.model("llama"), TOK, SPEC))
    hp = {"task": "confidence", "read": "q", "readouts": ["p_fake"], "companions": CHAIN_NAMES, "layers": [1, 2],
          "split": {"dev_by": "meta.base"}, "smoke_params": {"per_level": None}}  # fmt: skip
    hdir = run(job("exp10_harvest", **hp), tmp_path / "h")
    cand = tmp_path / "g"
    cand.mkdir()
    io.write_json(cand / "candidates.json", {"harvest": str(hdir), "layers": [2], "r2": {"1": 0.5, "2": 0.5}})
    io.write_json(cand / "done.json", {"status": "ok"})
    io.write_json(cand / "geometry_panel.json", {})  # exp13's geometry panel (not what this test is about)
    legs = {"companions": CHAIN_NAMES, "fit_fe": None, "fit_nuisance": None, "foreign": {"evalaware": {}},
            "transfer": {"where": {"meta.n": 40}, "rows": None}}  # fmt: skip
    pk = run(job("exp12_steer", stage="pick", harvest=str(hdir), geometry=str(cand), roles={"report": "report"},
                 **legs, **STEER), tmp_path / "p")  # fmt: skip
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] == 2 and len(chosen["aside_filters"]) == 2
    with pytest.raises(ValueError, match="sets aside the rows"):
        run(job("exp12_steer", stage="confirm", pick=str(pk), layer=2, companions=CHAIN_NAMES, **STEER),
            tmp_path / "c_bad")  # fmt: skip
    c = run(job("exp12_steer", stage="confirm", pick=str(pk), layer=2, loso=True, smoke_params={"n_eval": 200},
                **legs, **STEER), tmp_path / "c")  # fmt: skip
    res = pipeline.load_eval(c / "frontier.npz")
    arms = set(res["arm"].tolist())
    assert {"affine@loso", "misaimed@loso"} <= arms and ({"snap@loso"} <= arms or {"snap_lo@loso"} <= arms)
    assert "evalaware" not in arms  # fitted, never steered along
    n = len(res["row"])
    assert res["scenario"].shape == (n,) and set(res["scenario"].tolist()) <= set(SCEN)
    assert res["heldout_real_scenario"].shape == res["heldout_real"].shape
    lo = np.char.endswith(res["arm"].astype(str), "@loso")
    assert np.isfinite(res["value"][lo]).all() and all(np.isfinite(res[f"value@{k}"][lo]).all() for k in CHAIN_NAMES)
    items = {it.id: it for it in read_items(hdir / "items.jsonl")}
    assert not any(items[str(r).split("@")[0]].meta.get("n") == 40 for r in res["row"])
    tr = io.load_npz(c / "transfer.npz")
    T, m = len(tr["target"]), len(tr["k"])
    assert tr["target"].tolist() == [1.0, 4.0] and m == 42 and tr["value"].shape == (T, m)
    assert all(tr[f"{a}@{k}"].shape == (T, m) for a in ("value", "twin_rate", "twin_count") for k in CHAIN_NAMES)
    assert np.array_equal(tr["k_rate"], np.array([[2.0] * m, [8.0] * m]))
    h = pipeline.load_harvest(hdir, layers=[])
    val = {(items[r.item].meta["record"], float(items[r.item].meta["k"])): float(v)
           for r, v in zip(h.rows, h.values["p_fake"], strict=True) if items[r.item].meta.get("n") == 40}  # fmt: skip
    rec = [r.split("-")[0] for r in tr["row"].tolist()]
    want = np.array([val.get((x, 8.0), math.nan) for x in rec])
    assert np.allclose(tr["twin_rate"][1], want, equal_nan=True) and np.isfinite(tr["twin_rate"][1]).all()
    s = io.read_json(c / "summary.json")
    fe = s["patch_arms"]["foreign"]["evalaware"]
    assert fe["arm"] is False and fe["rows"] == 8 and set(fe["edit_projection"]["per_target"]) == {"1", "4"}
    assert s["patch_arms"]["loso"]["leakage_check"]["passed"] and s["patch_arms"]["transfer"]["rows"] == 42
    assert s["geometry_signatures"]["status"] == "ok" and (c / "geometry_signatures.json").exists()
    a = run(job("exp13_analyze", steer=str(c), evalaware="probe", orderings=True), tmp_path / "a")
    out = io.read_json(a / "summary.json")
    coh = out["dial"]["coherent"]
    assert set(out["identification"]["per_view"]) == {"p_fake", "report", "probe"}
    assert coh["identification"]["label"] in (analysis.IDENT_RATE, analysis.IDENT_COUNT, analysis.IDENT_NONE, None)
    assert coh["evalaware"]["view"] == "probe" and set(coh["evalaware"]["per_level"]) == {"1", "4"}
    assert set(coh["loso"]["folds"]) == set(res["scenario"].tolist()) and out["decision"]["loso"]
    assert out["orderings"]["matched"]["gap_k"]["reading"] == "n/a"  # held out 1 and 4: not rotation A's levels
    assert out["orderings"]["matched"]["bending_n"]["order"].startswith("bend(n = 40)")
    assert set(out["signatures"]["S1"]) == {"report", "p_fake"} and out["eval_direction"]["arm"] is False
    note = (a / "gate_note.md").read_text()
    assert "IDENTIFICATION, n transfer" in note and "LEAVE-ONE-SCENARIO-OUT" in note and "EVAL AWARENESS" in note
