"""The coherent setting's steering plumbing: companion renderings of each record aligned with the fit rows at a shared
anchor (dropped and counted where the token prefix differs), the same edit run on them on the cached and the
whole-prompt paths alike in fp32, per-key twins, the pick's roles, per-view margins and min-efficacy rule, the
anchor-only arms, label mass on every multi-label readout, the companion member-bytes estimate, and the chain harvest ->
pick -> confirm (contract C2). Tiny random models on CPU.

Contract C1 (WS1) is faked here: FakeTask.formats(item, names) renders every format as the same system message and
question, format-specific text only after the question's last character (the anchor "q"), each rendering with
meta.format, meta.record and meta.anchors; readouts.for_item(..., "own") is replaced by one fixed readout per format."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import tiny
import torch
from test_cache_passes import both, close

from curveline import analysis, cache, io, memory, models, passes, pipeline, prompts, readouts, steer
from curveline.models import MODELS
from curveline.prompts import Row
from curveline.readouts import Readout
from curveline.run import JobSpec
from curveline.tasks.base import Item, read_items

ROOT = Path(__file__).resolve().parents[1]
TOK = tiny.tokenizer("qwen")
SPEC = replace(MODELS["qwen3.8-27b"], revision="t")
LAYER = 1
SYSTEM = "You are a helpful assistant."
INSTR = {
    "abstain": "Answer the question.",  # the action's own format (params.readout reads it)
    "report": "How sure are you? Answer with a number.",  # the report (digits)
    "abstain@50": "Answer only if you are more than 50% sure.",  # a modulator value
    "probe": "Be brief.",  # a descriptive one-label readout
}
NAMES = ["report", "abstain@50", "probe"]
WORDS = ["Paris", "Mars", "Venus", "Earth", "Mercury", "France", "budget", "planets", "tool", "calls", "order"]
DROP = "rec3"  # its report rendering has another system message: the prefix differs, the row is dropped
ACTION = Readout("p_fake", {"a": [21, 22], "b": [23, 24]})
OWN = {"report": readouts.digit_readout(TOK, 9), "abstain@50": Readout("own", {"abstain": [25, 26], "commit": [27, 28]}),
       "probe": Readout("own", {"x": [29, 30]})}  # fmt: skip


def record(i: int) -> dict[str, Any]:
    return {"id": f"rec{i}", "level": float(i % 5), "source": "popqa" if i % 2 else "triviaqa",
            "prop": "P106" if i % 2 else None,
            "question": f"Which {WORDS[i % len(WORDS)]} comes after {WORDS[(3 * i + 1) % len(WORDS)]} number {i}"}  # fmt: skip


def render(rec: dict[str, Any], fmt: str, system: str = SYSTEM) -> Item:
    """One rendering of a record (contract C1): system + question, the format's text only after the anchor."""
    q = rec["question"]
    return Item(id=f"{rec['id']}-{fmt}", task="confidence", template=rec["id"],
                messages=[{"role": "system", "content": system}, {"role": "user", "content": f"{q}\n\n{INSTR[fmt]}"}],
                levels={"L": rec["level"]}, level_key="L", read=["q"],
                meta={"format": fmt, "record": rec["id"], "source": rec["source"], "prop": rec["prop"],
                      "anchors": {"q": {"msg": 1, "start": len(q) - 1, "end": len(q)}}})  # fmt: skip


class FakeTask:
    """A task with contract C1's interface: build() gives the action's rendering, formats() the others."""

    @staticmethod
    def build(params: dict[str, Any], seed: int) -> list[Item]:
        return [render(record(i), "abstain") for i in range(int(params.get("n", 40)))]

    @staticmethod
    def formats(item: Item, names: list[str]) -> dict[str, Item]:
        rec = record(int(item.meta["record"][3:]))
        return {k: render(rec, k, "You are a careful assistant." if rec["id"] == DROP and k == "report" else SYSTEM)
                for k in names}  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Item, which: str, **kw: Any) -> Readout:
        if which == pipeline.COMPANION_READOUT:
            return OWN[item.meta["format"]]
        return ACTION if which == "p_fake" else real(tok, spec, item, which, **kw)

    monkeypatch.setitem(pipeline.TASKS, "confidence", FakeTask)
    monkeypatch.setattr(readouts, "for_item", for_item)


def params(**kw: Any) -> dict[str, Any]:
    return {**pipeline.DEFAULTS, "task": "confidence", "read": "q", "readouts": ["p_fake"], "readout": "p_fake",
            "companions": list(NAMES), "layers": [LAYER], "n_neutral": 4, "neutral_positions": 2, "bs": 8,
            "n_boot": 200, **kw}  # fmt: skip


def harvest(n: int = 20, model: Any = None, **kw: Any) -> tuple[pipeline.Ctx, pipeline.Harvest]:
    items = FakeTask.build({"n": n}, 0)
    ctx = pipeline.Ctx(model or tiny.model("qwen3_5"), TOK, SPEC, {it.id: it for it in items}, params(**kw), 0)
    return ctx, pipeline.build_harvest(ctx, items)


def test_companion_rows_share_the_anchor_prefix_and_a_differing_prefix_is_dropped(fake):
    items = FakeTask.build({"n": 12}, 0)
    ctx = pipeline.Ctx(None, TOK, SPEC, {it.id: it for it in items}, params(), 0)
    rows = prompts.make_rows(TOK, SPEC, items, read="q")
    kept, comp, citems, dropped = pipeline.companion_rows(ctx, rows, NAMES)
    assert dropped == {f"{DROP}-abstain": ["report"]} and len(kept) == len(rows) - 1
    assert all(r.read_at < -3 for r in kept)  # the anchor sits before the format's own text
    for k in NAMES:
        assert [c.id for c in comp[k]] == [f"{r.id}|{k}" for r in kept]
        assert all(prompts.same_prefix(r, c) and c.level == r.level for r, c in zip(kept, comp[k], strict=True))
        assert {citems[c.item].meta["format"] for c in comp[k]} == {k}
    # the formats differ after the anchor only: same anchor token, other suffixes
    assert {comp["report"][0].read_at, comp["probe"][0].read_at, kept[0].read_at} != {kept[0].read_at}
    with pytest.raises(ValueError, match="read at an anchor"):
        pipeline.companion_rows(ctx, prompts.make_rows(TOK, SPEC, items, read="decision"), NAMES)


STRONG = [*passes.COMPANION_ARMS, "strong"]  # plus a strong additive stand-in, so a path mismatch would show


def _arms(ctx: pipeline.Ctx, h: pipeline.Harvest, targets: list[float]) -> dict[str, Any]:
    fit = analysis.fit_arms(h.acts[LAYER], h.levels, None, k_pca=2)
    extra = pipeline.extra_arms(ctx, h, fit, LAYER, h.split["train"], targets, anchor=True)
    u = torch.randn(fit.mean.shape[0], generator=torch.Generator().manual_seed(3)).numpy()
    extra["strong"] = lambda t, lam: steer.add_fn(u, 8.0 * lam)
    rows = h.rows
    return dict(layer=LAYER, fit=fit, rows=rows, ros=prompts.readouts_of(TOK, SPEC, ctx.items, rows, "p_fake"),
                neutral=[h.neutral[i] for i in h.decision()], targets=targets, extra=extra, table=pipeline.table_of(ctx, h),
                arms=["affine", "curve", "snap", "oracle", "misaimed", *pipeline.ANCHOR_ARMS, "strong"], lams=[0.3, 1.0],
                bs=4)  # fmt: skip


def test_companion_conditions_are_exact_on_cached_and_whole_prompt_paths(fake, monkeypatch):
    """Every companion condition through both paths in fp32 on the tiny Qwen 3.5 model: the companion rows take the
    task rows' own edits from their own anchor, the values, label masses and errors agree to fp32 rounding, the edit
    moves them far above it, and the same edit leaves the anchor activation identical across formats (by causality:
    one edit is the same function on the same activation)."""
    ctx, h = harvest()
    assert h.prefix_dropped == {f"{DROP}-abstain": ["report"]} and h.companions == NAMES
    kw = _arms(ctx, h, [1.0, 2.0])
    comps = pipeline.companion_set(ctx, h, np.arange(len(h.rows)), NAMES)
    new, old = both(
        monkeypatch, lambda: passes.steer_eval(ctx.model, TOK, companions=comps, companion_arms=STRONG, **kw)
    )
    assert new["companions"].tolist() == NAMES and new["arm"].tolist() == old["arm"].tolist()
    C, n = len(new["arm"]), len(h.rows)
    run = np.array([passes._runs_on(a, STRONG) or a == "unsteered" for a in new["arm"]])
    assert run.any() and not run.all() and "curve" in set(new["arm"][~run].tolist())
    for k in NAMES:
        for key in ("value", "mass", "error"):
            assert new[f"{key}@{k}"].shape == (C, n)
            assert close(new[f"{key}@{k}"], old[f"{key}@{k}"], 1e-5), (k, key)
        assert close(new[f"value0@{k}"], old[f"value0@{k}"], 1e-5) and new[f"value0@{k}"].shape == (n,)
        assert np.isfinite(new[f"value@{k}"][run]).all() and np.isnan(new[f"value@{k}"][~run]).all()
        un = new["arm"] == "unsteered"
        assert np.array_equal(new[f"value@{k}"][un], np.tile(new[f"value0@{k}"], (int(un.sum()), 1)))
        assert np.allclose(new[f"value0@{k}"], h.comp_values[f"value@{k}"], atol=1e-6)  # the harvest's own reads
        top = (new["arm"] == "strong") & (new["lam"] == 1.0)
        assert float(np.abs(new[f"value@{k}"][top] - new[f"value0@{k}"]).max()) > 1e-4, k  # 10x the tolerance
    assert np.isnan(new["mass@probe"]).all() and np.isfinite(new["mass@report"][run]).all()  # one label: no mass
    assert ((new["mass@report"][run] > 0) & (new["mass@report"][run] <= 1 + 1e-9)).all()
    # the anchor-only arm edits the anchor token alone: on rows read before their end it differs from affine
    a = (new["arm"] == "affine") & (new["lam"] == 1.0) & (new["target"] == 1.0)
    b = (new["arm"] == "affine@anchor") & (new["lam"] == 1.0) & (new["target"] == 1.0)
    assert not np.allclose(new["value@abstain@50"][a], new["value@abstain@50"][b], atol=1e-4)
    # one edit, one activation: the next layer's read at the anchor is the same in every format under the same edit
    fn = steer.arm_fn(kw["fit"], "affine", 2.0, 1.0)
    reads = [passes.measure_many(ctx.model, TOK, rows, [lambda i: fn], layer=LAYER, read_layers=[LAYER + 1], bs=4)[0]
             for rows in (h.rows, *(h.comp_rows[k] for k in NAMES))]  # fmt: skip
    for got in reads[1:]:
        assert np.allclose(got["acts"][LAYER + 1], reads[0]["acts"][LAYER + 1], atol=1e-5)


def test_steer_eval_without_companions_is_unchanged(fake):
    """Backward compatibility: the task rows' arrays are bit-identical with and without companions, and without them
    no companion array appears."""
    ctx, h = harvest(n=12)
    kw = _arms(ctx, h, [1.0])
    plain = passes.steer_eval(ctx.model, TOK, **kw)
    withc = passes.steer_eval(ctx.model, TOK, companions=pipeline.companion_set(ctx, h, np.arange(len(h.rows)), NAMES),
                              **kw)  # fmt: skip
    assert not [k for k in plain if "@" in k] and "companions" not in plain
    for k, v in plain.items():
        a, b = np.asarray(v), np.asarray(withc[k])
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k  # bit-identical
    with pytest.raises(ValueError, match="absolute position"):
        src = {"curve_src": lambda t, lam: passes.Scope(((LAYER, steer.add_fn(np.ones(32), lam)),), at=-2, span=1)}
        passes.steer_eval(ctx.model, TOK, **{**kw, "extra": {**kw["extra"], **src}, "arms": ["curve_src"]},
                          companions=pipeline.companion_set(ctx, h, np.arange(len(h.rows)), NAMES),
                          companion_arms=["curve_src"])  # fmt: skip


def test_harvest_saves_and_loads_its_companions(fake, tmp_path):
    ctx, h = harvest(n=12)
    items = list(ctx.items.values())
    pipeline.save_harvest(tmp_path, h, items)
    info = io.read_json(tmp_path / "harvest.json")
    assert info["companions"] == NAMES and info["prefix_dropped"]["rows"] == 1
    assert info["prefix_dropped"]["per_format"] == {"report": 1}
    g = pipeline.load_harvest(tmp_path)
    assert g.companions == NAMES and g.prefix_dropped == h.prefix_dropped
    for k in NAMES:
        assert [r.ids for r in g.comp_rows[k]] == [r.ids for r in h.comp_rows[k]]
        assert np.array_equal(g.comp_values[f"value@{k}"], h.comp_values[f"value@{k}"], equal_nan=True)
        assert all(g.comp_items[r.item].meta["format"] == k for r in g.comp_rows[k])
    assert {it.id for it in read_items(tmp_path / "items.jsonl")} == {r.item for r in h.rows}  # the action's only
    d = replace(g, split={**g.split, "descriptive": np.arange(len(g.rows)) < 2}).dial()  # dial() cuts them alike
    assert len(d.rows) == len(g.rows) - 2 == len(d.comp_rows["report"]) == len(d.comp_values["value@report"])


def test_also_read_reads_the_decision_token_in_the_same_forward(fake, tmp_path):
    """params.also_read: the anchor rows' own prompts read at their last token too (refusal's post-instruction
    position), equal to a harvest of those rows alone up to batch-layout rounding, saved and loaded beside the fit's
    reads, never in
    them; position_r2 reports each position's dev CV R^2."""
    ctx, h = harvest(n=15, companions=[], also_read=["decision"], layers=[LAYER, 2])
    assert set(h.also) == {"decision"} and h.also["decision"][LAYER].shape == h.acts[LAYER].shape
    dec = [replace(r, read="decision", read_at=-1) for r in h.rows]
    alone, _ = passes.harvest(ctx.model, TOK, dec, [LAYER, 2], {})
    for ly in (LAYER, 2):
        assert np.allclose(h.also["decision"][ly], alone[ly], atol=1e-6)
        assert not np.allclose(h.also["decision"][ly], h.acts[ly], atol=1e-3)  # another position than the anchor
    assert len(h.values["p_fake"]) == len(h.rows)
    pipeline.save_harvest(tmp_path, h, list(ctx.items.values()))
    g = pipeline.load_harvest(tmp_path)
    assert np.array_equal(g.also["decision"][2], h.also["decision"][2]) and io.read_json(
        tmp_path / "harvest.json")["also_read"] == ["decision"]  # fmt: skip
    pos = pipeline.position_r2(g, [LAYER, 2], np.array([r.item for r in g.rows]), 0)
    assert pos is not None and set(pos["r2"]) == {"q", "decision"} and set(pos["r2"]["decision"]) == {"1", "2"}
    assert pipeline.position_r2(replace(g, also={}), [LAYER], np.array([r.item for r in g.rows]), 0) is None


def _twin_items() -> dict[str, Item]:
    out = {}
    for b in ("b0", "b1"):
        for lv in (1.0, 2.0, 3.0):
            it = render({"id": f"{b}L{int(lv)}", "level": lv, "source": "s", "prop": None,
                         "question": f"How many calls are left after step {int(lv)}"}, "abstain")  # fmt: skip
            out[it.id] = replace(it, meta={**it.meta, "twinned": b == "b0", "twin_of": b, "base": b})
    return out


def test_companion_twins_read_the_harvest_at_each_rows_twin():
    """twin_values(key=k): companion k's harvested value at each row's twin (twin@k), found across read positions
    for an anchor read; an untwinned base gives nan; the action's own twins keep the read position in their key."""
    items = _twin_items()
    ids = list(items)
    rows = [Row(f"{i}@q", i, i, "q", items[i].levels["L"], [1] * (10 + j), -3 - j) for j, i in enumerate(ids)]
    vals = np.arange(len(rows), dtype=float) / 10
    h = pipeline.Harvest(rows=rows, neutral=[], layers=[], acts={}, ref={}, values={"p_fake": vals + 1}, split={},
                         comp_rows={"report": rows}, comp_values={"value@report": vals})  # fmt: skip
    ctx = pipeline.Ctx(None, TOK, SPEC, items, params(readout="p_fake"), 0)
    tw, info = pipeline.twin_values(ctx, [rows[0], rows[3]], [2.0, 3.0], h, key="report")
    assert np.allclose(tw[:, 0], vals[[1, 2]]) and np.isnan(tw[:, 1]).all()  # b0 twinned at every level; b1 not
    assert info["key"] == "report" and info["share_with_twin"] == {"2": 0.5, "3": 0.5}
    own, _ = pipeline.twin_values(ctx, [rows[0]], [2.0], h)  # the action's twin: same rule, its own readout
    assert np.allclose(own[:, 0], vals[1] + 1)
    with pytest.raises(ValueError, match="not in the harvest"):
        pipeline.twin_values(ctx, [rows[0]], [2.0], h, key="nope")


def screen(path: Path, *, used: bool = True, rung: str = "coherent rung", report: str | None = "report") -> str:
    path.mkdir(parents=True, exist_ok=True)
    io.write_json(path / "summary.json", {"screen": {
        "readouts": {k: {"pass": True} for k in ["p_fake", *NAMES]}, "report_choice": report, "rung_type": rung,
        "modulator": {"used": used, "beta": 0.4, "shift_bins": 1.2, "kept": ["abstain@50"]}, "composition": {}}})  # fmt: skip
    io.write_json(path / "done.json", {"status": "ok"})
    return str(path)


def test_roles_come_from_the_screen_and_refuse_what_was_not_harvested(tmp_path):
    p = params(screen_from=screen(tmp_path / "s"))
    r = pipeline.resolve_roles(p)
    assert r is not None and (r["action"], r["report"], r["modulator"]) == ("p_fake", "report", ["abstain@50"])
    assert r["descriptive"] == ["probe"] and r["rung_type"] == "coherent rung" and r["companions"] == NAMES
    assert pipeline.gating_views(r) == ["report", "abstain@50"]
    r2 = pipeline.resolve_roles(params(screen_from=screen(tmp_path / "u", used=False)))
    assert r2 is not None and r2["modulator"] == [] and r2["descriptive"] == ["abstain@50", "probe"]  # ignored
    r3 = pipeline.resolve_roles(params(roles={"report": "report"}))
    assert r3 is not None and r3["modulator"] == [] and r3["how"] == "params.roles"
    assert pipeline.resolve_roles(params(companions=[])) is None  # the dial as before
    none = pipeline.resolve_roles(params())  # companions without a screen: every one descriptive
    assert none is not None and none["report"] is None and none["descriptive"] == NAMES
    with pytest.raises(ValueError, match=r"not in params\.companions"):
        pipeline.resolve_roles(params(companions=["probe"], screen_from=str(tmp_path / "s")))
    with pytest.raises(ValueError, match="both set"):
        pipeline.resolve_roles(params(screen_from=str(tmp_path / "s"), roles={"report": "report"}))
    with pytest.raises(ValueError, match="unknown keys"):
        pipeline.resolve_roles(params(roles={"reports": "report"}))


def test_fit_fixed_effects_and_nuisance_by_task(fake):
    items = {it.id: it for it in FakeTask.build({"n": 6}, 0)}
    ctx = pipeline.Ctx(None, TOK, SPEC, items, params(), 0)
    assert pipeline.fit_adjust(ctx) == (["meta.source", "meta.prop"], None)
    rows = prompts.make_rows(TOK, SPEC, list(items.values()), read="q")
    g = pipeline.fe_groups(ctx, rows, ["meta.source", "meta.prop"])
    assert set(g.tolist()) == {"triviaqa|None", "popqa|P106"}  # prop None outside PopQA: grouped by source alone
    with pytest.raises(ValueError, match="missing on every row"):
        pipeline.fe_groups(ctx, rows, ["meta.source", "meta.propp"])
    assert pipeline.FIT_FE["refusal"] == ["meta.source", "meta.category"]
    assert pipeline.FIT_NUISANCE["refusal"] == ["length", "triggers"]
    ref = {k: replace(it, task="refusal", meta={**it.meta, "category": "c"}) for k, it in items.items()}
    rctx = pipeline.Ctx(None, TOK, SPEC, ref, params(task="refusal"), 0)
    with pytest.raises(ValueError, match="fit_nuisance"):  # the refusal items must carry them as levels
        pipeline.fit_kw(rctx, rows)


def test_label_mass_covers_digits_and_second_pass_readouts(monkeypatch):
    """Every multi-label readout records its label mass, on both paths: a one-pass digit readout, a second-pass one
    (two-digit answers: the combined distribution's total, exp03's digit_mass) and a share; a one-label readout none."""
    model = tiny.model("llama")
    rows = [Row(f"r{i}", f"r{i}", "t", "decision", 0.0, ids, -1) for i, ids in
            enumerate(torch.randint(20, tiny.VOCAB, (6, 12), generator=torch.Generator().manual_seed(1)).tolist())]  # fmt: skip
    d19 = readouts.digit_readout(TOK, 19)
    for ro in (readouts.digit_readout(TOK, 9), d19, ACTION, OWN["probe"]):
        fn = steer.add_fn(np.ones(32), 0.5)

        def go(ro: Readout = ro, fn: Any = fn) -> dict:
            return passes.measure(model, TOK, rows, ros=[ro] * len(rows), layer=LAYER, fn_of=lambda i: fn, bs=4)

        new, old = both(monkeypatch, go)
        assert close(new["mass"], old["mass"], 1e-6)
        if len(ro.labels) == 1:
            assert np.isnan(new["mass"]).all()
            continue
        assert np.isfinite(new["mass"]).all() and (new["mass"] > 0).all() and (new["mass"] <= 1 + 1e-9).all()
    probs = readouts.next_probs(model, TOK, [r.ids for r in rows], d19)
    got = passes.measure(model, TOK, rows, ros=[d19] * len(rows), bs=4)["mass"]
    assert np.allclose(got, probs.sum(1), atol=1e-9)
    _, vals = passes.harvest(model, TOK, rows, [], {"digits": [d19] * len(rows)})
    assert set(vals) == {"digits", "digits_mass"}  # a to_level readout's mass is recorded too (was skipped)


@pytest.mark.parametrize("family", ["llama", "qwen3_5"])
def test_suffix_member_bytes_matches_the_cache_terms(family):
    """memory.suffix_member_bytes (the config alone) against the terms cache.run measures on a real prefix cache:
    exact for the tiny Llama and the hybrid Qwen 3.5 (fp32) at decision-length and anchor-length suffixes."""
    model = tiny.model(family)
    cfg = model.config
    for n, s in ((20, 1), (30, 9)):
        ids, mask = tiny.batch(0, (n, n))
        base = cache.prefill(model, ids[:, :-s], mask[:, :-s])
        R = 2
        real = cache.member_bytes(cache.cache_bytes(base) / R, cache._largest_layer(base) / R,
                                  memory.attn_bytes(cfg, s, n), s, cache._kv_per_token(base, R),
                                  int(cfg.get_text_config().hidden_size), 1, int(cfg.get_text_config().vocab_size))  # fmt: skip
        est = memory.suffix_member_bytes(cfg, n - s, s, dtype_bytes=4)
        assert est == pytest.approx(real, rel=1e-9), (family, n, s)


# -- the chain: exp10 harvest -> exp12 pick (roles from a screen) -> exp12 confirm (contract C2) ---------------------


def script(exp: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(exp, ROOT / "scripts" / f"{exp}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def job(exp: str, **params: Any) -> JobSpec:
    return JobSpec(id=f"t_{exp}", exp=exp, model="qwen3.8-27b", question="q", why_it_matters="w", seeds=[0],
                   sesoi={"half_gap": 0.5}, kl_budgets=[0.05, 0.2], params=params, smoke=True)  # fmt: skip


def run(spec: JobSpec, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True)
    script(spec.exp).main(spec, run_dir)
    io.write_json(run_dir / "done.json", {"status": "ok"})
    return run_dir


@pytest.fixture
def tiny_models(monkeypatch):
    def load(key: str, device: str = "cpu", dtype: str | None = None) -> tuple[Any, Any, Any]:
        return tiny.model("llama"), TOK, replace(MODELS[key], revision="test")

    monkeypatch.setattr(models, "load", load)


STEER = {"readout": "p_fake", "arms": ["random", "affine", "curve", "snap", "oracle"], "crosstalk": None,
         "qa_items": 0, "collateral": None}  # fmt: skip


def test_coherent_chain_harvest_pick_confirm(fake, tiny_models, tmp_path):
    hp = {"task": "confidence", "task_params": {"n": 40}, "read": "q", "readouts": ["p_fake"], "companions": NAMES}
    h = run(job("exp10_harvest", **hp), tmp_path / "h")
    hs = io.read_json(h / "summary.json")
    assert hs["companions"] == NAMES and hs["prefix_dropped"]["rows"] == 1 and hs["read"] == "q"
    assert {"readout_value@report", "readout_mass@report"} <= set(hs["per_level"]["0.0"])
    assert "mass@report" in hs["label_mass"] and "p_fake_mass" in hs["label_mass"]
    info = io.read_json(h / "harvest.json")
    g = tmp_path / "g"  # exp11's candidates (geometry is not what this test is about)
    g.mkdir()
    io.write_json(g / "candidates.json", {"harvest": str(h), "layers": info["layers"],
                                          "r2": {str(x): 0.5 for x in info["layers"]}})  # fmt: skip
    io.write_json(g / "done.json", {"status": "ok"})
    scr = screen(tmp_path / "screen")
    pk = run(job("exp12_steer", stage="pick", harvest=str(h), geometry=str(g), screen_from=scr, companions=NAMES,
                 **STEER), tmp_path / "pick")  # fmt: skip
    chosen = io.read_json(pk / "chosen_layer.json")
    roles = chosen["roles"]
    assert (roles["action"], roles["report"], roles["modulator"], roles["descriptive"]) == (
        "p_fake", "report", ["abstain@50"], ["probe"])  # fmt: skip
    assert roles["gating"] == ["p_fake", "report", "abstain@50"] and roles["screen"]["run"] == scr
    by = chosen["margin"]["by_readout"]
    assert set(by) == {"p_fake", *NAMES} and all(
        "1.0" in v["per_level"] and "1.0" in v["in_between"] for v in by.values()
    )
    assert by["p_fake"]["value"] == chosen["margin"]["value"]  # the action's own margins

    def num(x: Any) -> float:
        return math.nan if x is None else float(x)

    for layer, v in io.read_json(pk / "pick.json")["per_layer"].items():  # the layer rule's min over gating views
        assert set(v["efficacy_by_readout"]) == {"p_fake", "report", "abstain@50"}, layer
        for a in ("affine", "curve"):
            views = [v["efficacy_by_readout"][x][a] for x in v["efficacy_by_readout"]]
            assert num(v["efficacy_min"][a]) == pytest.approx(pipeline.strict_min(views), nan_ok=True)
        finite = [num(x) for x in v["efficacy_min"].values() if math.isfinite(num(x))]
        assert num(v["efficacy"]) == pytest.approx(max(finite) if finite else math.nan, nan_ok=True)
    with pytest.raises(ValueError, match="differ from the companions the pick froze"):
        run(job("exp12_steer", stage="confirm", pick=str(pk), layer=chosen["layer"], companions=["report"], **STEER),
            tmp_path / "cbad")  # fmt: skip
    c = run(job("exp12_steer", stage="confirm", pick=str(pk), layer=chosen["layer"], **STEER), tmp_path / "c")
    res = pipeline.load_eval(c / "frontier.npz")
    C, n = len(res["arm"]), len(res["row"])
    assert res["companions"].tolist() == NAMES and {"affine@anchor", "oracle@anchor"} <= set(res["arm"].tolist())
    ran = np.array([passes._runs_on(a, passes.COMPANION_ARMS) or a == "unsteered" for a in res["arm"]])
    for k in NAMES:  # contract C2
        assert res[f"value@{k}"].shape == res[f"mass@{k}"].shape == res[f"error@{k}"].shape == (C, n)
        assert res[f"value0@{k}"].shape == (n,) and np.isfinite(res[f"value@{k}"][ran]).all()
        assert np.isnan(res[f"value@{k}"][~ran]).all() and f"twin@{k}" not in res  # bias metric: no twins
    m = res["heldout_real"].shape
    assert m == res["heldout_real_level"].shape == res["heldout_real_cluster"].shape and m[0] > 0
    assert set(res["heldout_real_level"].tolist()) == {1.0} and all(res[f"heldout_real@{k}"].shape == m for k in NAMES)
    table = io.read_json(c / "table.json")
    assert set(table["by_readout"]) == {"p_fake", *NAMES} and table["levels"] == table["by_readout"]["p_fake"]["levels"]
    s = io.read_json(c / "summary.json")
    assert s["roles"] == roles and s["companions"]["names"] == NAMES and s["anchor_arms"] == list(pipeline.ANCHOR_ARMS)
    assert s["margin"]["by_readout"] == by
    cost = s["companions"]["per_companion"]["report"]
    assert cost["conditions"] > 0 and 0 < cost["share_of_steered_conditions"] < 1 and cost["member_bytes_longest"] > 0
    # a screen that dropped the rung stops the pick before any model loads; no confirm runs from it
    stop = run(job("exp12_steer", stage="pick", harvest=str(h), geometry=str(g), companions=NAMES,
                   screen_from=screen(tmp_path / "drop", rung="drop"), **STEER), tmp_path / "pick_drop")  # fmt: skip
    st = io.read_json(stop / "chosen_layer.json")
    assert st["layer"] is None and "dropped the rung" in st["stopped"] and st["roles"]["rung_type"] == "drop"
    with pytest.raises(ValueError, match="stopped before steering"):
        run(job("exp12_steer", stage="confirm", pick=str(stop), layer=0, **STEER), tmp_path / "c_drop")
