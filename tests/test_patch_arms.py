"""Anchor locality, necessity and foreign-direction arms (FINAL_PROMPTS A.3 S5 / S6 / V1 / V2, B.3 S7 / V1 / V2,
B.4 C10): twin_patch / set_patch (the full residual from the anchor replaced by a donor row's), the mean-ablation of u
(ablate) and the foreign directions (numeral, outconf), exact on the cached and whole-prompt paths in fp32; a twin
patch at the last layer reproduces the twin's readouts; the pick's locality gate stops a pick whose patches miss, and
no confirm runs from it; set_patch's donors and the foreign controls' rows are set aside from the main harvest, and a
foreign direction is fitted on its control rows only; the confirm's arrays in contract C2's shape. Tiny random models
on CPU.

The task contracts are faked: TwinTask renders record b (meta.record, shared by every level and format) at level L
(meta.level) in each format (meta.format), the same text from the anchor (the last character of " pending") to the end
at every level, so twins align from the anchor; set-patch items carry meta.question, meta.order and meta.foilset."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import tiny
import torch
from test_cache_passes import both, close
from test_companions import ACTION, INSTR, NAMES, OWN, SPEC, STEER, SYSTEM, TOK, job, run

from curveline import io, models, passes, pipeline, prompts, readouts, steer
from curveline.prompts import Row
from curveline.tasks.base import Item, read_items

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
WORDS = ["Paris", "Mars", "Venus", "Earth", "Mercury", "France", "budget", "planets", "tool", "calls", "order"]
LEVELS = 7  # 0..6: held out 1 and 4 (split every 3, offset 1)
LAST = 2  # the tiny Llama's last block


def render(rec: str, level: float, fmt: str, text: str, **meta: Any) -> Item:
    """One rendering (contract C1): system + text ending " pending" (the anchor: its last character), then the
    format's own instruction."""
    q = f"{text} is pending"
    return Item(id=f"{rec}-L{int(level)}-{fmt}", task="confidence", template=rec,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{q}\n\n{INSTR[fmt]}"}],
                levels={"L": float(level), **meta.pop("levels", {})}, level_key="L", read=["q"],
                meta={"format": fmt, "record": rec, "level": float(level), "base": rec,
                      "anchors": {"q": {"msg": 1, "start": len(q) - 1, "end": len(q)}}, **meta})  # fmt: skip


def twin(b: int, level: int, fmt: str) -> Item:
    return render(f"b{b}", level, fmt, f"Base {b} has {WORDS[level]} after {WORDS[(b + 3) % len(WORDS)]} and the run")


def control(c: int, m: int, fmt: str) -> Item:  # the numeral control: level 2, its own number m
    return render(f"c{c}m{m}", 2, fmt, f"Control {c} lasts {WORDS[m]} minutes and the run", control="numeral",
                  levels={"m": float(m)}, cbase=c)  # fmt: skip


class TwinTask:
    """Contract C1 for twins: build() gives the action's rendering of every (record, level), formats() the others."""

    @staticmethod
    def build(params: dict[str, Any], seed: int) -> list[Item]:
        main = [twin(b, lv, "abstain") for b in range(int(params.get("bases", 12))) for lv in range(LEVELS)]
        return main + [control(c, m, "abstain") for c in range(int(params.get("controls", 0))) for m in range(4)]

    @staticmethod
    def formats(item: Item, names: list[str]) -> dict[str, Item]:
        r, lv = item.meta["record"], int(item.meta["level"])
        if item.meta.get("control"):
            return {k: control(int(item.meta["cbase"]), int(item.levels["m"]), k) for k in names}
        return {k: twin(int(r[1:]), lv, k) for k in names}


@pytest.fixture
def tiny_models(monkeypatch):
    def load(key: str, device: str = "cpu", dtype: str | None = None) -> tuple[Any, Any, Any]:
        return tiny.model("llama"), TOK, replace(models.MODELS[key], revision="test")

    monkeypatch.setattr(models, "load", load)


@pytest.fixture
def fake(monkeypatch):
    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Item, which: str, **kw: Any) -> readouts.Readout:
        if which == pipeline.COMPANION_READOUT:
            return OWN[item.meta["format"]]
        return ACTION if which == "p_fake" else real(tok, spec, item, which, **kw)

    monkeypatch.setitem(pipeline.TASKS, "confidence", TwinTask)
    monkeypatch.setattr(readouts, "for_item", for_item)


def params(**kw: Any) -> dict[str, Any]:
    return {**pipeline.DEFAULTS, "task": "confidence", "read": "q", "readouts": ["p_fake"], "readout": "p_fake",
            "companions": list(NAMES), "layers": [1, LAST], "n_neutral": 4, "neutral_positions": 2, "bs": 8,
            "n_boot": 200, "fit_fe": None, "fit_nuisance": None,
            "split": {**pipeline.DEFAULTS["split"], "dev_by": "meta.base"}, **kw}  # fmt: skip


def harvest(**kw: Any) -> tuple[pipeline.Ctx, pipeline.Harvest]:
    items = TwinTask.build({"bases": 6}, 0)
    ctx = pipeline.Ctx(tiny.model("llama"), TOK, SPEC, {it.id: it for it in items}, params(**kw), 0)
    return ctx, pipeline.build_harvest(ctx, items)


def test_patch_arms_are_exact_on_cached_and_whole_prompt_paths(fake, monkeypatch):
    """twin_patch, ablate and a foreign direction through steer_eval on both paths in fp32 (task rows and every
    companion): values, masses, errors, task KL and goals agree to fp32 rounding; a patch reads nan where a row has no
    donor, its neutral and QA numbers are nan, its goals are the donors' harvested readouts; ablate is one edit for
    every target; the foreign arm is calibrated over the random grid."""
    ctx, h = harvest()
    idx = np.flatnonzero(h.split["train"])
    idx = idx[np.isin(h.ids[idx], [r.id for r in h.rows if ctx.items[r.item].meta["record"] in ("b0", "b1")])]
    fit = steer.fit(h.acts[1][h.split["train"]], h.levels[h.split["train"]], k_pca=2, seed=0)
    targets = [1.0, 4.0]
    cfg = pipeline.patch_cfg({"patch": "twin_patch"})
    assert cfg is not None
    short = [i for i in np.flatnonzero(h.levels == 4.0) if ctx.items[h.rows[i].item].meta["record"] == "b1"]
    pool = h.take(np.setdiff1d(np.arange(len(h.rows)), short))  # b1 has no twin at level 4: its rows read nan there
    pe, info = pipeline.patch_arm(ctx, h, pool, idx, targets, 1, NAMES, cfg)
    ab, _ = pipeline.ablate_arm(ctx, h, [fit], np.zeros(len(idx), int), idx, 1, NAMES, {"rows": 8})
    assert info["pairs"] == {"1": len(idx), "4": len(idx) // 2} and info["memory"]["stored"] > 0
    rows = [h.rows[i] for i in idx]
    comps = pipeline.companion_set(ctx, h, idx, NAMES)
    u = torch.randn(fit.mean.shape[0], generator=torch.Generator().manual_seed(5)).numpy()
    kw: dict[str, Any] = dict(
        layer=1, fit=fit, rows=rows, ros=prompts.readouts_of(TOK, SPEC, ctx.items, rows, "p_fake"),
        neutral=[h.neutral[i] for i in h.decision()], targets=targets, arms=["affine"], lams=[0.5, 1.0],
        table=pipeline.table_of(ctx, h), bs=4, budgets=[0.05], random_lams=[2.0], companions=comps,
        companion_arms=(*passes.COMPANION_ARMS, "numeral"), patches={"twin_patch": pe, "ablate": {None: ab}},
        foreign={"numeral": u / np.linalg.norm(u)})  # fmt: skip
    new, old = both(monkeypatch, lambda: passes.steer_eval(ctx.model, TOK, **kw))
    assert new["arm"].tolist() == old["arm"].tolist() and {"twin_patch", "ablate", "numeral"} <= set(new["arm"])
    C, n = len(new["arm"]), len(rows)
    for key in ("value", "error", "kl_task", "patch_goal", *[f"{a}@{k}" for a in ("value", "mass", "error",
                                                                              "patch_goal") for k in NAMES]):  # fmt: skip
        assert new[key].shape == (C, n) and close(new[key], old[key], 1e-5), key
    tp = new["arm"] == "twin_patch"
    at4 = tp & (new["target"] == 4.0)
    b1 = np.array([ctx.items[r.item].meta["record"] == "b1" for r in rows])
    for k in [None, *NAMES]:
        v = new["value" if k is None else f"value@{k}"]
        assert np.isfinite(v[tp & (new["target"] == 1.0)]).all() and np.isnan(v[at4][:, b1]).all()
        assert np.isfinite(v[at4][:, ~b1]).all()
        g = new["patch_goal" if k is None else f"patch_goal@{k}"]
        assert np.isnan(g[~tp & (new["arm"] != "ablate")]).all() and np.isnan(g[new["arm"] == "ablate"]).all()
        src = h.values["p_fake"] if k is None else h.comp_values[f"value@{k}"]
        want = {(ctx.items[r.item].meta["record"], float(r.level)): float(src[j]) for j, r in enumerate(h.rows)}
        recs = [ctx.items[r.item].meta["record"] for r in rows]
        exp = np.array([want.get((rc, 1.0), math.nan) for rc in recs])
        assert np.allclose(g[tp & (new["target"] == 1.0)][0], exp)  # the donor's own harvested readout
    assert np.isnan(new["kl_neutral"][tp]).all() and np.isnan(new["acc_qa"][tp]).all()
    ab_rows = new["arm"] == "ablate"
    assert ab_rows.sum() == 2 and np.array_equal(new["value"][ab_rows][0], new["value"][ab_rows][1])
    assert float(np.abs(new["value"][ab_rows][0] - new["value0"]).max()) > 1e-4  # the ablation moves the readout
    assert len(set(new["lam"][new["arm"] == "numeral"].tolist())) >= 2 and np.isfinite(new["value@report"][
        new["arm"] == "numeral"]).all()  # fmt: skip


def test_twin_patch_at_the_last_layer_reproduces_the_twins_readouts(fake):
    """Identity: at the last block every later computation of the last position reads only the patched residual, so
    the patched rows read their twins' own readouts in every view; a row patched with its own residual reads its
    unsteered readout; at an earlier layer the suffix re-reads the source's evidence and the patch need not land."""
    ctx, h = harvest()
    idx = np.flatnonzero(h.split["train"])[:12]
    cfg = pipeline.patch_cfg({"patch": {"arm": "twin_patch"}})
    assert cfg is not None
    pairs = pipeline.patch_pairs(ctx, h, h, idx, [1.0, 4.0], cfg)
    assert len(pairs) == 2 * len(idx)
    self_pairs = [(a, int(i), float(h.levels[i])) for a, i in enumerate(idx)]
    moved = []
    for k in [None, *NAMES]:
        rows, edits, goal, _ = pipeline.donor_edits(ctx, h, h, idx, pairs, k, LAST)
        got = passes.patch_pass(ctx.model, TOK, rows, edits, ros=pipeline._view_ros(ctx, h, k, rows), layer=LAST)
        assert np.allclose(got["value"], goal, atol=1e-5), k
        rows, edits, goal, _ = pipeline.donor_edits(ctx, h, h, idx, self_pairs, k, 1)
        got = passes.patch_pass(ctx.model, TOK, rows, edits, ros=pipeline._view_ros(ctx, h, k, rows), layer=1)
        own = h.values["p_fake"] if k is None else h.comp_values[f"value@{k}"]
        assert np.allclose(got["value"], own[idx], atol=1e-5) and np.allclose(got["kl"], 0, atol=1e-7), k
        rows, edits, goal, _ = pipeline.donor_edits(ctx, h, h, idx, pairs, k, 0)
        got = passes.patch_pass(ctx.model, TOK, rows, edits, ros=pipeline._view_ros(ctx, h, k, rows), layer=0)
        moved.append(float(np.abs(got["value"] - goal).max()))
    assert max(moved) > 1e-4  # an early-layer patch is not the twin: later layers re-read the evidence
    other = pipeline.Harvest(rows=[Row("x", h.rows[0].item, "t", "q", 1.0, [*h.rows[0].ids[:-1], 5], -3)],
                             neutral=[], layers=[], acts={}, ref={}, values={"p_fake": np.zeros(1)}, split={})  # fmt: skip
    with pytest.raises(ValueError, match="token-identical"):  # a "donor" whose tokens after the anchor differ
        pipeline.donor_edits(ctx, h, other, idx, [(0, 0, 1.0)], None, 1)


def _set_items() -> dict[str, Item]:
    out = {}
    for q in range(4):
        for order in (0, 1):
            for fs in ("H", "M"):
                it = render(f"q{q}o{order}{fs}", 0.0, "abstain", f"Question {q} with set {fs} and order {order}",
                            question=f"q{q}", order=order, foilset=fs)  # fmt: skip
                out[it.id] = it
    return out


def test_set_patch_donors_and_controls_are_set_aside(fake):
    """set_patch's donors (meta.foilset M) and a foreign control's rows leave the main harvest (set_aside: no fit,
    steered row or margin sees them); each H row's donor is its own question and order's M row, the target the
    donor's level, kept only if it lies at least min_shift away; params without these keys change nothing."""
    items = _set_items()
    levels = {f"q{q}o{o}{fs}": float(q + (2 if fs == "M" and q != 3 else 0)) for q in range(4) for o in (0, 1)
              for fs in "HM"}  # fmt: skip
    rows = [Row(f"{i}@q", i, i, "q", levels[it.meta["record"]], [1, 2, 3], -2) for i, it in items.items()]
    h = pipeline.Harvest(rows=rows, neutral=[], layers=[], acts={}, ref={}, values={"p_fake": np.arange(len(rows)) / 10},
                         split={"train": np.ones(len(rows), bool)})  # fmt: skip
    p = {**params(), "patch": "set_patch"}
    main, aside = pipeline.set_aside(h, items, p)
    assert aside is not None and {items[r.item].meta["foilset"] for r in main.rows} == {"H"}
    assert {items[r.item].meta["foilset"] for r in aside.rows} == {"M"} and len(main.split["train"]) == 8
    same, none = pipeline.set_aside(h, items, params())
    assert same is h and none is None  # no patch, no foreign: the harvest unchanged
    ctx = pipeline.Ctx(None, TOK, SPEC, items, p, 0)
    cfg = pipeline.patch_cfg(p)
    assert cfg is not None
    pool = pipeline.donor_pool(main, aside, items, cfg)
    pairs = pipeline.patch_pairs(ctx, main, pool, np.arange(len(main.rows)), None, cfg)
    for a, j, t in pairs:
        src, don = items[main.rows[a].item].meta, items[pool.rows[j].item].meta
        assert (src["question"], src["order"]) == (don["question"], don["order"]) and don["foilset"] == "M"
        assert t == pool.levels[j] and abs(t - main.levels[a]) >= 1
    assert len(pairs) == 6  # q3's M rows sit at their H rows' level: no pair
    assert pipeline.patch_pairs(ctx, main, pool, np.arange(len(main.rows)), [2.0], cfg) == [
        x for x in pairs if x[2] == 2.0]  # fmt: skip
    pf = {**params(), "foreign": {"numeral": {"where": {"meta.foilset": "M"}, "level": "level"}}}
    m2, a2 = pipeline.set_aside(h, items, pf)
    assert a2 is not None and len(a2.rows) == len(m2.rows) == 8
    with pytest.raises(ValueError, match="unknown keys"):
        pipeline.patch_cfg({"patch": {"arm": "set_patch", "matchh": []}})
    with pytest.raises(ValueError, match="needs `where`"):
        pipeline.foreign_cfg({"foreign": {"numeral": {"level": "level"}}})


def test_foreign_rows_direction_is_fitted_on_its_control_rows_only():
    """A kind-"rows" foreign direction is the slope of its control rows' centroids on their own level: a direction
    planted in the control rows is recovered, and the main rows (a different planted direction, set aside from them)
    leave it unchanged."""
    rng = np.random.default_rng(0)
    d, n_main, n_ctrl = 16, 40, 24
    a, b = np.eye(d)[0], np.eye(d)[1]
    m = np.repeat(np.arange(4.0), n_ctrl // 4)
    lv = rng.integers(0, 5, n_main).astype(float)
    acts = np.vstack([lv[:, None] * b + 0.01 * rng.standard_normal((n_main, d)),
                      m[:, None] * a + 0.01 * rng.standard_normal((n_ctrl, d))])  # fmt: skip
    items = {**{f"x{i}": render(f"x{i}", lv[i], "abstain", "Main") for i in range(n_main)},
             **{f"c{i}": render(f"c{i}", 2.0, "abstain", "Ctrl", control="numeral", levels={"m": m[i]})
                for i in range(n_ctrl)}}  # fmt: skip
    ids = list(items)
    rows = [Row(i, i, i, "q", items[i].levels["L"], [1], -1) for i in ids]
    h = pipeline.Harvest(rows=rows, neutral=[], layers=[3], acts={3: acts}, ref={3: acts[:2]}, values={},
                         split={"train": np.ones(len(rows), bool)})  # fmt: skip
    p = {**params(), "foreign": {"numeral": {"where": {"meta.control": "numeral"}, "level": "levels.m"}}}
    ctx = pipeline.Ctx(None, TOK, SPEC, items, p, 0)
    main, aside = pipeline.set_aside(h, items, p)
    assert aside is not None and len(main.rows) == n_main and len(aside.rows) == n_ctrl
    fit = steer.fit(main.acts[3], main.levels, k_pca=1, seed=0)
    dirs, info = pipeline.foreign_directions(ctx, main, aside, 3, [fit], pipeline.foreign_cfg(p))
    u = dirs["numeral"]
    assert abs(float(u @ a)) > 0.99 and abs(float(u @ b)) < 0.05 and info["numeral"]["rows"] == n_ctrl
    assert info["numeral"]["levels"] == [0.0, 1.0, 2.0, 3.0] and abs(info["numeral"]["cos_u"][0]) < 0.05
    shaken = pipeline.Harvest(rows=main.rows, neutral=[], layers=[3], acts={3: main.acts[3][::-1].copy()},
                              ref={}, values={}, split=main.split)  # fmt: skip
    again, _ = pipeline.foreign_directions(ctx, shaken, aside, 3, [fit], pipeline.foreign_cfg(p))
    assert np.array_equal(again["numeral"], u)  # the main rows never enter its fit


def test_locality_gate_stops_the_pick_and_the_confirm_runs_the_arms_in_c2_shape(fake, tiny_models, tmp_path):
    """The chain: a harvest with twins and numeral control rows; a pick whose candidate layer is the last block passes
    the locality gate (its patches are the twins' readouts) and freezes it; the confirm runs twin_patch, ablate and the
    numeral arm in contract C2's shape (value@k, mass@k, error@k, patch_goal(@k) [C, n]) with locality.json; a pick
    whose only layer misses (a margin no patch can meet) stops with "edit too local (anchor)" and no confirm runs."""
    hp = {"task": "confidence", "task_params": {"bases": 12, "controls": 4}, "read": "q", "readouts": ["p_fake"],
          "companions": NAMES, "layers": [1, LAST], "split": {"dev_by": "meta.base"},
          "smoke_params": {"per_level": None}}  # fmt: skip
    hdir = run(job("exp10_harvest", **hp), tmp_path / "h")
    cand = tmp_path / "g"
    cand.mkdir()
    io.write_json(cand / "candidates.json", {"harvest": str(hdir), "layers": [LAST], "r2": {"1": 0.5, "2": 0.5}})
    io.write_json(cand / "done.json", {"status": "ok"})
    ctrl = {"numeral": {"where": {"meta.control": "numeral"}, "level": "levels.m"}}
    extra = {"roles": {"report": "report"}, "companions": NAMES, "fit_fe": None, "fit_nuisance": None,
             "patch": {"arm": "twin_patch", "min_rows": 2}, "foreign": ctrl}  # fmt: skip
    pk = run(job("exp12_steer", stage="pick", harvest=str(hdir), geometry=str(cand), **extra, **STEER), tmp_path / "p")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] == LAST and "stopped" not in chosen
    loc = io.read_json(pk / "pick.json")["per_layer"][str(LAST)]["locality"]
    assert loc["passed"] and set(loc["views"]) == {"p_fake", "report"} and loc["n_pairs"] > 0
    assert all(x["answer"] == "hit" for v in loc["views"].values() for x in v["per_level"].values())
    c = run(job("exp12_steer", stage="confirm", pick=str(pk), layer=LAST, ablate=True, **{
        k: v for k, v in extra.items() if k != "roles"}, **STEER), tmp_path / "c")  # fmt: skip
    res = pipeline.load_eval(c / "frontier.npz")
    C, n = len(res["arm"]), len(res["row"])
    assert {"twin_patch", "ablate", "numeral"} <= set(res["arm"].tolist())
    assert res["patch_goal"].shape == (C, n)
    for k in NAMES:
        assert all(res[f"{a}@{k}"].shape == (C, n) for a in ("value", "mass", "error", "patch_goal"))
        assert np.isfinite(res[f"value@{k}"][res["arm"] == "twin_patch"]).all()
    s = io.read_json(c / "summary.json")
    assert (
        set(s["patch_arms"]) == {"patch", "ablate", "foreign"} and s["patch_arms"]["foreign"]["numeral"]["rows"] == 16
    )
    assert s["locality"]["file"] == "locality.json" and io.read_json(c / "locality.json")["passed"]
    items = {it.id: it for it in read_items(hdir / "items.jsonl")}
    assert len(items) == 12 * LEVELS + 16 and not any(
        items[str(r).split("@")[0]].meta.get("control") for r in res["row"]
    )
    io.write_json(cand / "candidates.json", {"harvest": str(hdir), "layers": [1], "r2": {"1": 0.5}})
    spec = job("exp12_steer", stage="pick", harvest=str(hdir), geometry=str(cand), **extra, **STEER)
    spec = spec.model_copy(update={"sesoi": {"half_gap": 1e-12}})  # margins no patch can meet
    stop = run(spec, tmp_path / "stop")
    st = io.read_json(stop / "chosen_layer.json")
    assert (
        st["layer"] is None and st["stopped"].startswith(pipeline.EDIT_TOO_LOCAL) and not st["locality"]["1"]["passed"]
    )
    with pytest.raises(ValueError, match="edit too local"):
        run(job("exp12_steer", stage="confirm", pick=str(stop), layer=1, **STEER), tmp_path / "c_stop")
