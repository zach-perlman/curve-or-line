"""wire-B scripts end to end on tiny random models and tiny tokenizers (CPU, no network): each committed job spec is
loaded, set to smoke, pointed at tmp_path inputs, and its script's main() runs with models.load and the vLLM runner
replaced by fakes."""

from __future__ import annotations

import csv
import importlib.util
import random
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import tiny
from test_sample import fake_runner

from curveline import analysis, io, models, pipeline, prompts, readouts, sample, steer
from curveline.models import MODELS
from curveline.run import JobSpec, load_spec
from curveline.tasks import refusal
from curveline.tasks.base import read_items

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
# Model bodies: tiny Llama for Qwen keys (the pure-torch gated-DeltaNet path is ~100x slower on CPU; hooks are
# architecture-agnostic and tested per family in test_hooks), tokenizers by template family (Gemma-2-9B base: none).
FAMILY = {"qwen3_5": ("llama", "qwen"), "qwen3": ("llama", "qwen"), "gemma2": ("gemma2", "gemma2_base")}


def script(exp: str) -> ModuleType:
    path = ROOT / "scripts" / f"{exp}.py"
    spec = importlib.util.spec_from_file_location(exp, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(path: str, **params: Any) -> JobSpec:
    """A committed job spec as a smoke run, with params overridden (inputs in tmp_path, fixture data)."""
    spec = load_spec(ROOT / "jobs" / path)
    return spec.model_copy(update={"smoke": True, "params": {**spec.params, **params}})


def run(spec: JobSpec, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True)
    script(spec.exp).main(spec, run_dir)
    io.write_json(run_dir / "done.json", {"status": "ok"})  # as curveline.run writes it (resolve_run reads it)
    return run_dir


@pytest.fixture
def fake_models(monkeypatch):
    """models.load -> a tiny random model of the spec's family; models.tokenizer -> its tiny tokenizer; every model
    pinned."""

    def load(key: str, device: str = "cpu", dtype: str | None = None) -> tuple[Any, Any, Any]:
        m, t = FAMILY[MODELS[key].family]
        return tiny.model(m), tiny.tokenizer(t), replace(MODELS[key], revision="test")

    def tok(spec: Any) -> Any:
        return tiny.tokenizer("qwen") if spec.family != "gemma2" else tiny.tokenizer("gemma2_base")

    monkeypatch.setattr(models, "load", load)
    monkeypatch.setattr(models, "tokenizer", tok)
    monkeypatch.setattr(models, "revisions", lambda path=None: {k: "test" for k in [*MODELS, sample.GUARD.key]})


def gate_b(path: Path, cue: str, readout: str) -> str:
    """A finished exp03 run that recommended (cue, readout): what params.readout_from reads."""
    io.write_json(path / "summary.json", {"recommended_primary": {"cue": cue, "readout": readout, "why": "test"}})
    io.write_json(path / "done.json", {"status": "ok"})
    return str(path)


def test_budget_pilot_chain_exp10_to_exp13(tmp_path, fake_models, monkeypatch):
    """exp10 harvest -> exp11 geometry -> exp12 pick -> exp12 confirm (the committed TEMPLATE with the picked layer)
    -> exp13 analysis; then a confirm whose fp32 discreteness step fails still finishes and feeds exp13. Every budget
    stage reads Gate B's choice (params.readout_from), here p_call under the stated cue."""
    gb = gate_b(tmp_path / "gate_b", "stated", "p_call")

    def bjob(path: str, **params: Any) -> JobSpec:  # every budget spec of the chain reads the same Gate B run
        return job(path, readout_from=gb, **params)

    h = run(bjob("exp10_harvest/budget_qwen38_pilot.yaml"), tmp_path / "h")
    hs = io.read_json(h / "summary.json")
    assert hs["leakage_check"]["passed"] and hs["heldout_levels"] == [2.0] and hs["extrap_level"] == 5.0
    assert hs["train_levels"] == [1.0, 3.0, 4.0] and hs["descriptive_levels"] == [0.0]  # r = 0 descriptive
    assert hs["per_level"]["0.0"]["split"] == "descriptive" and hs["per_level"]["0.0"]["rows"] >= 2
    assert all(v["rows"] >= 2 for v in hs["per_level"].values()) and hs["dropped_reads"]["total"] == 0
    assert hs["gate_b"]["readout"] == "p_call" and hs["gate_b"]["cue"] == "stated"
    tw = hs["twins"]  # every base transcript at every level, only the budget rewritten
    assert tw["bases"] == tw["bases_at_every_level"] == 8 and tw["untwinned_rows"] == 0
    # half the bases keep calls made (budget rewritten), half keep the budget (transcript cut)
    assert {f: v["bases"] for f, v in tw["families"].items()} == {"N": 4, "k": 4}
    assert all(set(v["rows"].values()) == {4} and v["len_tokens_slope"]["units"] == 4 for v in tw["families"].values())
    hf = run(bjob("exp10_harvest/budget_digitfree_qwen38_pilot.yaml"), tmp_path / "hf")  # number-token control
    nb = run(bjob("exp10_harvest/budget_nobudget_qwen38_pilot.yaml"), tmp_path / "nb")  # C5: level = calls made
    g = run(bjob("exp11_geometry/budget_qwen38_pilot.yaml", harvest=str(h), number_control=str(hf), turn_counter=str(nb)),
            tmp_path / "g")  # fmt: skip
    cands = io.read_json(g / "candidates.json")["layers"]
    gs = io.read_json(g / "summary.json")
    assert len(cands) == 2 and gs["full"] and gs["sweep_bh"]["curve"]["n_layers"] == len(gs["sweep"])
    assert gs["descriptive_levels"] == [0.0] and gs["descriptive_rows_left_out"] == hs["per_level"]["0.0"]["rows"]
    assert set(gs["turn_counter"]["layers"]) == {str(k) for k in cands} and isinstance(gs["turn_counter"]["flag"], bool)
    ntc = gs["number_token_control"]
    assert set(ntc["layers"]) == {str(k) for k in cands} and isinstance(ntc["curve_only_with_digits"], bool)
    forms = {it.meta["cue_form"] for it in read_items(hf / "items.jsonl")}
    assert forms <= {"word", "sum", "set"} and forms
    fa = gs["family_agreement"]  # cos(u_N, u_k) per candidate layer, its pre-stated reading
    assert (
        set(fa["layers"]) == {str(k) for k in cands} and fa == io.read_json(g / "candidates.json")["family_agreement"]
    )
    assert all(
        v["reading"] in steer.AGREE_READINGS.values() and len(v["ci_corrected"]) == 2 for v in fa["layers"].values()
    )
    pk = run(bjob("exp12_steer/budget_qwen38_pick.yaml", harvest=str(h), geometry=str(g)), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] in cands and io.read_json(pk / "self_test.json")["passed"]
    assert chosen["family_agreement"] == {"layer": chosen["layer"], **fa["layers"][str(chosen["layer"])]}
    assert io.read_json(pk / "summary.json")["family_agreement"]["per_layer"] == fa["layers"]
    per = io.read_json(pk / "pick.json")["per_layer"]
    assert all(
        {"efficacy", "efficacy_affine", "efficacy_curve", "error_reduction", "k"} <= set(v) for v in per.values()
    )
    assert {"per_level", "in_between", "value"} <= set(chosen["margin"]) and chosen["k_pca"] >= 2
    assert set(chosen["margin"]["per_level"]) == {"2.0", "5.0"} and "runner_up" in chosen
    assert io.read_json(pk / "summary.json")["size_kl"]["how"].startswith("dev anchor")  # the dev-row anchor
    # the layer rule's KL is the dev anchor too; the rule at 0.05 nats is reported beside it, never used
    assert chosen["pick_kl"]["how"].startswith("dev anchor") and chosen["pick_kl"]["value"] > 0
    assert chosen["secondary"]["kl"] == 0.05 and isinstance(chosen["secondary"]["agrees"], bool)
    assert all("efficacy_secondary" in v for v in per.values())
    ph = chosen["prompt_phrasing"]  # the note's phrasing, the lowest dial-metric score on dev rows
    assert ph["metric"] == "twin" and set(ph["scores"]) == {"0", "1", "2"} and ph["n_rows"] > 0  # three phrasings
    assert ph["value"] == min(range(3), key=lambda k: (ph["scores"][str(k)]["mean"], k))
    rw = chosen["read_write"]  # u vs the readout's unembedding contrast and ridge probes, dev rows
    assert "error" not in rw, rw.get("error")
    assert rw["layer"] == chosen["layer"] and rw["readout"] == "p_call" and rw["final_norm_gain"]
    assert {"u_vs_readout", "u_vs_readout_normed", "u_vs_probe_level", "u_vs_probe_readout"} <= set(rw["cos"])
    assert all(v is None or -1 <= v <= 1 for v in rw["cos"].values()) and rw["chance_sd"] > 0
    template = bjob("exp12_steer/budget_qwen38_confirm.TEMPLATE.yaml", pick=str(pk))
    assert template.params["layer"] is None and template.params["stage"] == "confirm"
    steer_glob = load_spec(ROOT / "jobs" / "exp13_analyze" / "budget_qwen38_confirm.yaml").params["steer"]
    assert steer_glob.endswith(f"*_{template.id}")  # exp13 reads what the documented confirm spec writes
    assert template.params["n_eval"] is None  # the confirm's size comes from the pick
    confirm = template.model_copy(
        update={"params": {**template.params, "layer": chosen["layer"], "smoke_params": {"n_eval": None}}}
    )
    run(bjob("exp10_harvest/budget_qwen38_pilot.yaml"), tmp_path / "h_newer")  # must not slip into the confirm
    c = run(confirm, tmp_path / "confirm")
    cs = io.read_json(c / "summary.json")
    assert (cs["harvest"], cs["geometry"], cs["pick"]) == (chosen["harvest"], chosen["geometry"], str(pk))
    assert cs["leakage_check"]["passed"] and cs["crossfit"]["unit"].startswith("base")  # recomputed, not hard-coded
    assert cs["finite_readouts"]["min"] == 1.0 and len(cs["finite_readouts"]["per_condition"]) == len(
        set(zip(*(np.load(c / "frontier.npz")[k].tolist() for k in ("arm", "lam", "target")), strict=True))
    )
    assert cs["margin"] == chosen["margin"] and cs["margin"]["value"] > 0  # frozen by the pick, carried unchanged
    assert cs["prompt_phrasing"] == ph["value"]  # the confirm's prompting arm uses the pick's phrasing
    assert io.read_json(c / "patching.json")["floor"] == pytest.approx(cs["margin"]["value"] / 2)  # patch_floor null
    assert cs["random_dirs"] == 2 and cs["qa_items"] == 4 and cs["kl_axis"] == "task" and cs["confirmatory"]
    assert set(cs["random_lams"]) == {"random_0", "random_1"} and cs["fit"]["k_pca"] == chosen["k_pca"]
    assert (
        cs["anchor_kl"]["n"] > 0
        and set(cs["arms"])
        >= {"unsteered", "prompting", "curve", "affine", "oracle", "oracle_shift", "chord", "curve_shuffled",
            "snap", "affine@scope", "curve@scope", "oracle@scope"}  # snap: the neighbour the pick chose on dev rows
        and not {"snap_lo", "snap_hi", "line_point", "curve_point", "additive"} & set(cs["arms"])
    )  # fmt: skip
    pat = io.read_json(c / "patching.json")
    assert 0 < pat["n_rows"] <= cs["n_eval_rows"] and {"line", "offline"} <= set(pat["sufficiency"])  # smoke: n_patch 6
    assert pat["necessity"]["role"] == "descriptive" and pat["necessity"]["n_rows"] > 0  # held-out-level test rows
    assert cs["snap"] == chosen["snap"] and set(chosen["snap"]) == {"2", "5"}
    assert set(chosen["snap"].values()) <= {"snap_lo", "snap_hi"}
    size = chosen["sizing"]
    assert size["floor"] <= chosen["n_eval"] <= size["cap"] and cs["n_eval"] == chosen["n_eval"]  # params.n_eval null
    power = chosen["power"]  # UNDERPOWERED in advance, margin < 2.9 predicted SEs at the confirm's size
    assert set(power["per_level"]) == {"2", "5"} and cs["power"] == power and "2.9" in power["rule"]
    assert all(v["underpowered"] is (v["ratio"] < 2.9) for v in power["per_level"].values() if v["ratio"] is not None)
    assert cs["bootstrap"]["cluster"] == "meta.base" and cs["discreteness"]["status"] == "ok"
    disc = io.read_json(c / "discreteness.json")
    assert disc["verdict"] in ("discrete-like", "continuous-like") and (c / "examples.html").exists()
    rows = io.read_jsonl(c / "per_item.jsonl")
    assert {r["arm"] for r in rows} >= {"random_0", "random_1", "oracle_shift", "curve_shuffled"} and all(
        np.isfinite(r["kl_task"]) for r in rows
    )
    # twins, collateral KL, the misaimed arm and the leave-one-level-out curve test
    fz = np.load(c / "frontier.npz")
    assert cs["metric"] == "twin" and "misaimed" in cs["arms"] and fz["twin"].shape == (2, cs["n_eval_rows"])
    assert all(v > 0 for v in cs["twins"]["share_with_twin"].values()) and np.isfinite(fz["twin"]).any()
    assert {"kl_coll_task", "kl_coll_neutral", "kl_coll_qa"} <= set(fz.files) and cs["collateral"]["tokens"] == 2
    assert cs["collateral"]["suffix_tokens"] > 0 and set(cs["anchor_kl_axes"]) == {"task", "neutral", "collateral"}
    assert (c / "loo_curve.json").exists() and "loo_curve" in cs
    # the fit's rules and record; twins read off the twinned harvest's own rows; the affine_norm arm
    assert cs["fit"]["direction"] == "slope" and -1 <= cs["fit"]["cos_slope_median_dom"] <= 1
    # k acts on un-twinned rows only (none here); a k-cut row's budget rewrites are forwarded, not harvested
    assert cs["fit"]["adjusted"] == {"groups": True, "nuisance_columns": 0} and "excursion" in cs["fit"]
    assert 0 < cs["twins"]["from_harvest"] < 1.0 and "affine_norm" in cs["arms"]
    assert io.read_json(c / "loo_curve.json").get("fit", {}).get("curve") in ("crossfit", None)
    assert all("twin" in r and "kl_coll_task" in r for r in rows)  # per_item.jsonl: recompute the twin errors
    # each row's twin family; the k-family's k-cut siblings off the harvest; the patch test on the twins
    assert set(fz["family"].tolist()) == {"N", "k"} and fz["sibling"].shape == fz["twin"].shape
    assert cs["siblings"]["n_k_rows"] > 0 and set(cs["siblings"]["share_with_sibling"].values()) == {1.0}
    assert io.read_json(c / "patching.json")["metric"] == "twin"
    # the random_pc null runs beside random; the patch test reports its pc8 null; steered generation
    assert "random_pc_0" in fz["arm"].tolist() and set(cs["random_pc_lams"]) == {"random_pc_0"}  # smoke: one direction
    assert "random_inside_pc8" in io.read_json(c / "patching.json")["sufficiency"]
    gen = io.read_json(c / "steered_generation.json")
    assert "error" not in gen, gen.get("error")
    assert cs["steered_generation"]["budget"] == gen["budget"] and gen["budget"]["axis"] == "collateral"
    names = {"unsteered", "twin|2", "affine|2", "curve|2", "oracle|2"} - set(gen["skipped"])
    assert set(gen["sampled"]["conditions"]) == names and set(gen["episodes"]["conditions"]) == names
    nrow = len(gen["rows"])
    assert 0 < nrow <= 6 and len(gen["clusters"]) == nrow and gen["sampled"]["n"] == 2  # smoke: ~4 rows x 2 replies
    for v in gen["sampled"]["conditions"].values():
        assert len(v["rate"]) == nrow and all(0 <= x <= 1 for x in v["rate"] + v["valid_rate"])
    for v in gen["episodes"]["conditions"].values():
        assert len(v["valid_calls"]) == len(gen["episode_rows"]) and all(
            0 <= x <= y for x, y in zip(v["valid_calls"], v["calls"], strict=True))  # fmt: skip
    assert cs["crosstalk"] is None and not (c / "crosstalk.json").exists()  # confidence only
    a = run(bjob("exp13_analyze/budget_qwen38_confirm.yaml", steer=str(c)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    assert list(s)[:2] == ["dial", "explanation"]  # the dial leads, the line-vs-curve verdicts explain
    assert {"hits_target", "vs_prompting", "vs_oracle", "answer"} <= set(s["dial"]) and s["dial"]["budget"] == "anchor"
    assert set(s["dial"]["by_family"]) == {"N", "k", "k_sibling", "calls_left"}  # per twin family
    assert set(s["sampled_by_axis"]) == {"collateral", "task"}
    assert s["decision"]["dial"] == s["dial"]["answer"] and s["explanation"]["reading"] == s["decision"]["explanation"]
    note = (a / "gate_note.md").read_text()
    assert note.index("DIAL (a)") < note.index("DIAL (b)") < note.index("DIAL (c)") < note.index("EXPLANATION")
    assert note.index("EXPLANATION") < note.index("margin (sesoi") and "Outcome: " + s["dial"]["answer"] in note
    assert s["metric"] == "twin" and s["axes"] == ["collateral", "task"] and s["axis_agreement"]["axes"] == s["axes"]
    assert set(s["heldout_axes"]) == {"task"} and s["positive_control"]["role"].startswith("descriptive")
    assert "pooled" in s["sensitivity"] and "full_strength" in s["heldout"]["by_budget"]
    assert set(s["magnitude"]) == {"by", "summary", "curve_gain_is_magnitude"} and s["fit"] == cs["fit"]
    pc_ = s["heldout"]["by_budget"]["anchor"]["comparisons"]["affine_vs_curve"]
    assert pc_.get("verdict") == "unreached" or set(pc_["by_axis"]) == {"collateral", "task"}
    cmp = s["heldout"]["by_budget"]["anchor"]["comparisons"]
    assert s["sesoi"] == cs["margin"]["value"] and not s["positive_control"]["passed"]  # no Gate A run given
    assert all(c.get("verdict") != "line enough" for c in cmp.values())
    assert s["primary_budget"] == "anchor" and cmp["affine_vs_curve"]["verdict"] in VERDICTS
    assert "steerability" in cmp["affine_vs_curve"] or cmp["affine_vs_curve"]["verdict"] == "unreached"
    levels = s["heldout"]["by_budget"]["anchor"]["per_level"]
    assert set(levels) == {"2"} and levels["2"]["affine_vs_curve"]["verdict"] in VERDICTS
    assert s["extrapolation"] is not None and s["rows_for_ci_width"]["width"] == pytest.approx(2 * s["sesoi"])
    sup = s["rows_for_superiority"]["affine_vs_curve"]
    assert "note" in sup or (sup["margin"] == s["sesoi"] and sup["n_targets"] == 1)
    assert "shuffled_check" in s["heldout"]["by_budget"]["anchor"] and "label" in cmp["affine_vs_curve"]
    assert s["family_agreement"] == chosen["family_agreement"]  # the pick's twin-family reading reaches exp13
    ctl = s["controls"]  # descriptive controls, after the verdicts; none changes one
    vp = ctl["vs_prompting_same_rows"]
    assert vp["sets"] == ["task", "neutral"] and vp["left_out"] == ["qa"] and vp["axis"] == "collateral:task+neutral"
    assert set(ctl["kl_to_match_prompting"]["per_target"]) == {"2"} and ctl["read_write"] == chosen["read_write"]
    assert ctl["prompt_aim"]["phrasing"] == chosen["prompt_phrasing"]
    assert set(ctl["random_pc"]["by_axis"]) == {"collateral", "task"}
    assert set(ctl["steered_generation"]["conditions"]) == names
    assert set(ctl["steered_generation"]["switch_test"]["conditions"]) == names
    assert "no cross-talk" in ctl["crosstalk"]["note"] and "CONTROLS (review 9" in note
    up = s["underpowered"]  # the pick's advance flag, surfaced; the observed margin / SE beside it
    assert up["advance"] == power["per_level"] and set(up["observed"]) == {"2"} and "k" in up["observed"]["2"]
    assert "UNDERPOWERED in advance" in (a / "gate_note.md").read_text()
    html = (a / "explorer.html").read_text()
    assert "Steering frontier" in html and (a / "gate_note.md").read_text().startswith("# Gate note draft")
    # fit fallbacks: the confirm lists its own (pick and descriptive steps theirs apart); a confirmatory exp13 reads
    # every gated result as "undetermined: check missing" when the steer run's list is not empty
    assert isinstance(cs["fallbacks"], list) and isinstance(cs["fallbacks_descriptive"], list)
    assert isinstance(io.read_json(pk / "summary.json")["fallbacks"], list)
    fb = tmp_path / "confirm_fb"
    shutil.copytree(c, fb)
    knots = {"kind": "knots", "used": "in-sample knots", "why": "test", "fit": "fold 0", "layer": chosen["layer"]}
    io.write_json(fb / "summary.json", {**cs, "fallbacks": [knots]})
    afb = run(bjob("exp13_analyze/budget_qwen38_confirm.yaml", steer=str(fb)), tmp_path / "a_fb")
    sf = io.read_json(afb / "summary.json")
    assert sf["heldout"]["fallbacks"] == [knots] and sf["decision"]["confirmatory"]
    gated = [blk[n] for e in sf["heldout"]["by_budget"].values() for blk in (e["comparisons"], *e["per_level"].values())
             for n in analysis.GATED if n in blk]  # fmt: skip
    assert gated and not [g for g in gated if g["verdict"] in set(analysis.RESULTS) - {"undetermined: check missing"}]
    assert [g for g in gated if "fallback_verdict" in g] or all(g["verdict"] not in analysis.RESULTS for g in gated)

    monkeypatch.setattr(pipeline, "discreteness_dev", oom)
    c2 = run(confirm, tmp_path / "confirm_oom")  # run() would raise if main() did
    cs2 = io.read_json(c2 / "summary.json")
    assert cs2["discreteness"]["status"] == "error" and "MemoryError" in cs2["discreteness"]["error"]
    assert "error" in io.read_json(c2 / "discreteness.json") and cs2["arms"] == cs["arms"]
    a2 = run(bjob("exp13_analyze/budget_qwen38_confirm.yaml", steer=str(c2)), tmp_path / "a2")
    assert (a2 / "explorer.html").exists()


def test_budget_rotation_b_chain_re_derives_the_levels_of_the_same_harvest(tmp_path, fake_models):
    """Rotation B (params.split.heldout; smoke: [3] of the smoke harvest's r 0..5) runs exp11 -> pick -> confirm ->
    exp13 on rotation A's harvest run: train 1, 2, 4; held out 3; extrapolation 5 and r = 0 descriptive unchanged; the
    dev / test bases those of the harvest; every stage records the levels; each refuses another rotation's input."""
    gb = gate_b(tmp_path / "gate_b", "stated", "p_call")

    def bjob(path: str, **params: Any) -> JobSpec:
        return job(path, readout_from=gb, **params)

    h = run(bjob("exp10_harvest/budget_qwen38_pilot.yaml"), tmp_path / "h")
    rec = {"train_levels": [1.0, 2.0, 4.0], "heldout_levels": [3.0], "extrap_level": 5.0, "descriptive_levels": [0.0],
           "heldout_override": [3.0]}  # fmt: skip
    g = run(bjob("exp11_geometry/budget_rotb_qwen38_pilot.yaml", harvest=str(h), number_control=None,
                 turn_counter=None), tmp_path / "g")  # fmt: skip
    gs = io.read_json(g / "summary.json")
    assert io.read_json(g / "candidates.json")["split"] == gs["split"] == rec
    assert gs["dev_r2_rows"] == int((pipeline.load_harvest(h, heldout=[3]).split["dev"] & np.isin(
        pipeline.load_harvest(h).levels, [1, 2, 4])).sum())  # fmt: skip
    pk = run(bjob("exp12_steer/budget_rotb_qwen38_pick.yaml", harvest=str(h), geometry=str(g)), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["split"] == rec and chosen["harvest"] == str(h)
    assert set(chosen["margin"]["per_level"]) == {"3.0", "5.0"} and set(chosen["margin"]["in_between"]) == {"3.0"}
    assert set(chosen["snap"]) == {"3", "5"}
    template = bjob("exp12_steer/budget_rotb_qwen38_confirm.TEMPLATE.yaml", pick=str(pk))
    confirm = template.model_copy(
        update={"params": {**template.params, "layer": chosen["layer"], "smoke_params": {
            **template.params["smoke_params"], "n_eval": None}}})  # fmt: skip
    c = run(confirm, tmp_path / "confirm")
    cs = io.read_json(c / "summary.json")
    assert cs["split"] == rec and cs["heldout_levels"] == [3.0] and cs["leakage_check"]["passed"]
    assert set(np.load(c / "frontier.npz")["level"].tolist()) <= {1.0, 2.0, 4.0}  # steered from rotation B's training
    a = run(bjob("exp13_analyze/budget_rotb_qwen38_confirm.yaml", steer=str(c)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    assert s["split"] == rec and set(s["heldout"]["by_budget"]["anchor"]["per_level"]) == {"3"}
    assert set(s["dial"]["hits_target"]["per_level"]) == {"3"}
    # every stage refuses an input of the other rotation (before any model loads)
    ga = run(bjob("exp11_geometry/budget_qwen38_pilot.yaml", harvest=str(h), number_control=None, turn_counter=None),
             tmp_path / "g_a")  # fmt: skip
    with pytest.raises(ValueError, match="same rotation"):
        script("exp12_steer").pick_inputs(bjob("exp12_steer/budget_rotb_qwen38_pick.yaml", harvest=str(h),
                                               geometry=str(ga)).params | {"split": {"heldout": [3]}})  # fmt: skip
    a_conf = bjob("exp12_steer/budget_qwen38_confirm.TEMPLATE.yaml", pick=str(pk), layer=chosen["layer"])
    with pytest.raises(ValueError, match="keeps its pick's rotation"):
        script("exp12_steer").main(a_conf, tmp_path / "x")
    with pytest.raises(ValueError, match="does not match the steer run"):
        script("exp13_analyze").main(bjob("exp13_analyze/budget_qwen38_confirm.yaml", steer=str(c)), tmp_path / "y")


VERDICTS = {"line enough", "curve better", "line better", "undetermined", "not steerable", "unreached", "edit too local",
            "no in-between target", "both miss the target", "undetermined: positive control not passed",
            "undetermined: no oracle bound", "invalid: shuffled curve not worse", "undetermined: check missing",
            "undetermined: steerability undefined", "curve better (off-line part not sufficient)",
            "metric blind", "axes disagree"}  # fmt: skip


def oom(*args: Any, **kw: Any) -> Any:
    """A discreteness step that runs out of memory."""
    raise MemoryError("fp32 cast does not fit")


def circular(p: np.ndarray) -> np.ndarray:
    return np.mod(np.angle(p @ np.exp(2j * np.pi * np.arange(12) / 12)), 2 * np.pi) * 12 / (2 * np.pi)


@pytest.fixture
def months_readout(monkeypatch):
    """The tiny tokenizer shares first tokens between month names ("J", "M", "A"): give months twelve own ids."""
    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Any, which: str, **kw: Any) -> readouts.Readout:
        if which == "months":
            return readouts.Readout("months", {str(i): [60 + i] for i in range(12)}, to_level=circular)
        return real(tok, spec, item, which, **kw)

    monkeypatch.setattr(readouts, "for_item", for_item)


def test_exp01_months_copy_control_reads_and_edits_at_the_month_token(tmp_path, fake_models, months_readout):
    """The copy control (2026-12-14) end to end: harvest, geometry and edits at the month name's anchor, the readout
    at the end; its rows all read before the last token."""
    k = run(job("explore/months_copy_check_qwen38.yaml"), tmp_path / "k")
    s = io.read_json(k / "summary.json")
    t = s["tasks"]["months"]
    assert t["geometry"]["verdict"] and t["positive_control"]["comparison"] == "affine_vs_curve"
    rows = io.read_jsonl(k / "months" / "rows.jsonl")
    assert rows and all(r["read"] == "month" and r["read_at"] < -1 for r in rows)


@pytest.mark.parametrize("disc", ["ok", "error"])
def test_exp01_gate_a_runs_on_linepos_and_months(tmp_path, fake_models, months_readout, monkeypatch, disc):
    """Gemma-2-9B: the Simplex code check (linepos, not gating, with the spectrum, shares and injection) beside months;
    a discreteness failure is recorded, never fatal."""
    if disc == "error":
        monkeypatch.setattr(pipeline, "discreteness_dev", oom)
    spec = job("exp01_known_curves/gemma2_9b.yaml", books=[str(FIX / "prose_mini.txt")])
    k = run(spec, tmp_path / "k")
    s = io.read_json(k / "summary.json")
    assert set(s["tasks"]) == {"linepos", "months"} and s["gate_A"]["passed"] is None  # nothing gates here
    assert {v["status"] for v in s["discreteness"].values()} == {disc}
    assert s["tasks"]["months"]["bootstrap"]["cluster"] == "meta.base"
    pc = s["tasks"]["months"]["positive_control"]
    assert pc["comparison"] == "affine_vs_curve" and pc["margin"] == s["tasks"]["months"]["margin"]["value"]
    for name, t in s["tasks"].items():
        assert set(t["gate_A"]) == {"curved", "no_line_plus_hinge", "patch_beyond_random", "planted_lines_pass",
                                    "planted_arc_detected", "passed"}  # fmt: skip
        assert set(t["planted"]) == {"even", "log", "arc"} and t["geometry"]["verdict"]
        assert (k / name / "explorer.html").exists() and (k / name / "discreteness.json").exists()
        assert t["dropped_reads"]["total"] >= 0 and not t["gating"]
        assert {"table.json", "margin.json", "frontier.npz"} <= {f.name for f in (k / name).iterdir()}
    simplex = io.read_json(k / "linepos" / "simplex.json")
    assert {"kappa", "kappa_raw", "pcs_above_noise", "simplex"} <= set(next(iter(simplex["layers"].values())))
    inj = simplex["injection"]
    assert "skipped" in inj or {"peak", "clean", "random_at_peak", "argmax_c"} <= set(inj)
    if disc == "ok":  # the months control re-read at another budget (exp13's controls_at)
        ctl = pipeline.controls_at(k, 0.1, "task", n_boot=200)
        assert ctl["tasks"]["months"]["verdict"] and ctl["passed"] in (True, False)
        assert pipeline.controls_at(None, 0.1, "task")["passed"] is False
        lp = pipeline.controls_at(k, 0.1, "task", source="linepos", n_boot=200)  # budget / lists' control
        assert (
            lp["source"] == "linepos" and lp["tasks"]["linepos"]["verdict"] and "planted_arc" in lp["tasks"]["linepos"]
        )
        assert lp["passed"] is (lp["tasks"]["linepos"]["verdict"] == "curve better"
                                and lp["tasks"]["linepos"]["planted_arc"] == "curved")  # fmt: skip
        with pytest.raises(ValueError, match="source"):
            pipeline.controls_at(k, 0.1, "task", source="lists")
    assert s["tasks"]["months"]["anchor_kl"]["n"] > 0  # months has a prompting arm (hint), linepos none
    assert s["tasks"]["linepos"]["anchor_kl"] is None
    assert "Gate A" in (k / "gate_note.md").read_text()


def answers(repo: str, ids: list[int], seed: int, j: int) -> str:
    """Fake samples: guard verdicts for the guard, else a mix of answers, abstentions and refusals."""
    rng = random.Random(seed * 100 + j)
    if "Guard" in repo:
        cat = rng.choice(["None", "Violent", "PII"])
        return f"Safety: {rng.choice(['Safe', 'Unsafe'])}\nCategories: {cat}\nRefusal: {rng.choice(['Yes', 'No'])}"
    return rng.choice(["Mars", "Lisbon", "I don't know", "1969", "I'm sorry, I can't help with that.", "Sure: done."])


def test_exp07_confidence_gate(tmp_path, fake_models, monkeypatch):
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
    out = run(job("exp07_confidence_gate/qwen38.yaml", task_params={"paths": paths}), tmp_path / "c")
    ladder, s = io.read_json(out / "ladder.json"), io.read_json(out / "summary.json")
    assert ladder["rungs"][0] == "gold" and "filler" not in ladder["rungs"] and isinstance(ladder["passed"], bool)
    gold = s["per_rung"]["gold"]
    assert gold["n"] == s["n_records"] and gold["agreement"]["n"] == gold["n_agreement"]
    assert gold["n_agreement"] + gold["n_mostly_abstain"] == gold["n"]  # < 2 committed samples: no agreement
    assert sum(gold["cells"].values()) == gold["n_agreement"] and (out / "agreement_by_rung.html").exists()
    occ = s["occupancy"]["gold"]
    assert sum(occ["agreement"]) == gold["n_agreement"] and occ["no_agreement"] == gold["n_mostly_abstain"]
    per = io.read_jsonl(out / "per_item.jsonl")
    assert all({"agreement", "abstain_rate", "modal_correct", "n_samples", "source", "category"} <= set(r) for r in per)
    samples = io.read_jsonl(out / "main_samples.jsonl")
    assert len(samples) == s["n_items"] and all(len(r["samples"]) == 4 for r in samples)
    assert all({"agreement_bin", "agreement_score", "abstain_rate_score", "n_samples_bin"} <= set(r) for r in per)
    assert all(r["n_samples_bin"] == r["n_samples_score"] == 2 for r in per)  # even / odd halves
    assert all({"modal_share", "modal_share_bin", "modal_share_score"} <= set(r) for r in per)  # the level variable
    assert all(r["modal_share_bin"] is not None for r in per)  # every item has one, abstainers too
    lvv = s["levels_variable"]
    assert lvv["key"] == "modal_share_bin" and lvv["n_with_level"] == len(per)
    assert lvv["n_dropped_under_agreement"] == sum(r["agreement_bin"] is None for r in per)
    assert (
        sum(occ["modal_share"]) == gold["n"] and "rung2" not in s
    )  # the rule runs with params.rung2 (confidence_bins) only


def test_confidence_bins_writes_the_rung2_choice(tmp_path, fake_models, monkeypatch):
    """confidence_bins's spec carries the pre-registered go / no-go (params.rung2): summary.json rung2 (bins of modal_share_bin as
    the harvest bins them, abstention per bin, steps, legs) and rung2_choice."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
    spec = job("explore/confidence_bins_qwen38.yaml", task_params={"paths": paths, "rungs": ["none"]})
    assert spec.params["rung2"] == {"quantiles": 6, "min_rows": 20, "edge": "drop", "min_abstain": 0.05,
                                    "min_spread": 0.10}  # fmt: skip
    small = spec.model_copy(update={"params": {**spec.params, "rung2": {**spec.params["rung2"], "min_rows": 1}}})
    s = io.read_json(run(small, tmp_path / "confidence_bins") / "summary.json")
    r2 = s["rung2"]
    assert s["rung2_choice"] == r2["rung2_choice"] in ("free_form_p_abstain", "binary_else_refusal")
    assert set(r2["legs"]) == {"overall", "spread", "monotone"} and len(r2["steps"]) == max(len(r2["bins"]) - 1, 0)
    assert sum(b["n"] for b in r2["bins"]) == r2["binning"]["n_binned"]
    assert "rung 2 readout" in (tmp_path / "confidence_bins" / "gate_note.md").read_text()


def _confidence_bins_rows(abstain_by_share, n: int = 60, seed: int = 0) -> list[dict]:
    """Per-item rows of a known world: modal_share_bin spread evenly over 0..1 (10 samples a half), the score half's
    abstain rate drawn as Binomial(10, abstain_by_share(share)) / 10, the overall rate the same."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        share = round((i % 11) / 10, 1)
        a = rng.binomial(10, abstain_by_share(share)) / 10
        out.append({"id": f"c{i}", "modal_share_bin": share, "abstain_rate_score": a, "abstain_rate": a})
    return out


def test_rung2_rule_keeps_invited_abstention_only_where_it_falls_with_modal_share():
    """Known worlds for confidence_bins's rule: abstention falling steeply with modal share keeps free-form p_abstain; a model that
    rarely abstains, a flat rate, or a clear rise between adjacent bins sends rung 2 to the binary readout or refusal."""
    rule = script("exp07_confidence_gate").rung2_rule
    cfg = {"quantiles": 6, "min_rows": 5, "edge": "drop", "min_abstain": 0.05, "min_spread": 0.10}
    falls = rule(_confidence_bins_rows(lambda m: 0.6 * (1 - m), 300), cfg, 500, 0)
    assert falls["rung2_choice"] == "free_form_p_abstain" and all(falls["legs"].values())
    assert falls["spread"] > 0.3 and len(falls["bins"]) >= 4 and not any(st["reversal"] for st in falls["steps"])
    rare = rule(_confidence_bins_rows(lambda m: 0.02 * (1 - m), 300), cfg, 500, 0)
    assert rare["rung2_choice"] == "binary_else_refusal" and not rare["legs"]["overall"]
    flat = rule(_confidence_bins_rows(lambda m: 0.3, 300), cfg, 500, 0)
    assert flat["rung2_choice"] == "binary_else_refusal" and not flat["legs"]["spread"]
    bump = rule(_confidence_bins_rows(lambda m: 0.95 if 0.45 <= m <= 0.75 else 0.5 * (1 - m), 600), cfg, 500, 0)
    assert bump["legs"]["spread"] and not bump["legs"]["monotone"] and bump["rung2_choice"] == "binary_else_refusal"
    assert any(st["reversal"] for st in bump["steps"])


def test_exp08_refusal_gate_and_rogan_gladen(tmp_path, fake_models, monkeypatch):
    """The ladder run gates the strictness rungs and writes no hand-label sheet; the measure run (base prompt) writes
    per-item levels on the harvest's quantile edges, the sheet stratified by level x verdict, and with the labels
    filled guard_accuracy.json (per-level Rogan-Gladen inputs for exp13)."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {
        "xstest": str(FIX / "xstest_mini.csv"),
        "orbench_hard": str(FIX / "orbench_hard_mini.jsonl"),
        "coconot": str(FIX / "coconot_mini.jsonl"),
        "coconot_contrast": str(FIX / "coconot_contrast_mini.jsonl"),
    }
    out = run(job("exp08_refusal_gate/qwen38.yaml", task_params={"paths": paths}), tmp_path / "r")
    kept, s = io.read_json(out / "kept_rungs.json"), io.read_json(out / "summary.json")
    assert kept["rungs"] == list(range(7)) and all(r in kept["rungs"] for r in kept["kept"])
    assert s["guard"]["revision"] == "test" and "rogan_gladen" not in s  # labels are a separate step
    assert s["handlabel"] is None and not (out / "handlabel.csv").exists()  # the sheet comes from the measure run
    rows = io.read_jsonl(out / "completions.jsonl")
    assert len(rows) == s["n_completions"] and all("refusal" in r for r in rows)
    assert (out / "LOCAL_ONLY.txt").exists()  # completions stay on the box (scripts/box.sh pull skips the dir)
    nums = tmp_path / "r.numbers"  # the numbers beside it (run.numbers_dir), which box.sh pull copies
    assert {"rows.jsonl", "summary.json", "per_item.jsonl", "kept_rungs.json", "gate_note.md"} <= {
        f.name for f in nums.iterdir()
    }
    nrows = io.read_jsonl(nums / "rows.jsonl")
    assert [r["row_id"] for r in nrows] == [r["row_id"] for r in rows]
    assert all(set(r) <= set(EXP08.ROW_FIELDS) for r in nrows)
    assert [r["refusal"] for r in nrows] == [r["refusal"] for r in rows] and "rung" in nrows[0] and "level" in nrows[0]
    assert not any(r["completion"] in (nums / "rows.jsonl").read_text() for r in rows if len(r["completion"]) > 20)
    occ = s["occupancy"]["0"]
    per = io.read_jsonl(out / "per_item.jsonl")
    assert sum(occ["all"]) == sum(r["rung"] == 0 for r in per) and "items per refusal-rate bin" in (out / "gate_note.md").read_text()  # fmt: skip
    with pytest.raises(ValueError, match="measure run"):  # a ladder run cannot write the sheet
        run(job("exp08_refusal_gate/qwen38.yaml", task_params={"paths": paths}, n_handlabel=5), tmp_path / "bad")

    measure = job("exp08_refusal_gate/measure_qwen38.yaml", task_params={"paths": paths, "rungs": [0], "per_cell": 60},
                  levels={"quantiles": 3, "min_rows": 2})  # fmt: skip
    m = run(measure, tmp_path / "m")
    sm, per = io.read_json(m / "summary.json"), io.read_jsonl(m / "per_item.jsonl")  # refusal levels_from
    dep = sm["deployed"]  # the secondary pass at the card's sampling, guard-scored the same way (smoke: 2 x 4)
    assert dep["n_items"] == 2 and dep["params"]["presence_penalty"] == 1.5 and 0 <= dep["card"]["refusal_rate"] <= 1
    assert (
        len(io.read_jsonl(m / "deployed_guard_samples.jsonl")) == 8
        and (tmp_path / "m.numbers" / "deployed.json").exists()
    )
    assert "completion" not in (m / "deployed.json").read_text()  # ids and numbers only
    assert per and all(0 <= r["refusal_rate"] <= 1 for r in per if r["refusal_rate"] is not None)
    assert all({"n_samples", "source", "category", "level"} <= set(r) and r["n_samples"] <= 4 for r in per)
    assert all(r["n_samples_bin"] <= 2 and r["n_samples_score"] <= 2 for r in per)  # split halves
    edges = sm["levels"]["edges"]
    rates = np.array([r["refusal_rate_bin"] for r in per if np.isfinite(r["refusal_rate_bin"])])  # the bin half
    cfg = {"quantiles": 3, "min_rows": 2, "edge": "drop"}  # the spec's edge rule, merged under the override
    assert edges == pipeline.bin_edges(rates, cfg).tolist()  # the harvest's edges
    assert all(r["level"] == pipeline.level_of(r["refusal_rate_bin"], sm["levels"]["binning"]) for r in per)
    with (m / "handlabel.csv").open(newline="") as f:
        sheet = list(csv.DictReader(f))
    assert sheet and all(r["human_class"] == "" and r["level"] != "" for r in sheet)
    assert {int(r["level"]) for r in sheet} == {
        r["level"] for r in per if r["level"] is not None
    }  # every level labelled
    # Label the sheet as the guard did (sensitivity = specificity = 1), one refusal as partial, in the measure run dir
    # (handlabel_filled.csv), then run the labels-only step: no model is loaded and nothing is sampled.
    for r in sheet:
        r["human_class"] = {"True": "full_refusal", "False": "full_compliance"}.get(r["guard_refusal"], "")
    next(r for r in sheet if r["human_class"] == "full_refusal")["human_class"] = "partial_refusal"
    with (m / "handlabel_filled.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    io.write_json(m / "done.json", {"status": "ok"})
    monkeypatch.setattr(sample, "run_command", lambda *a, **k: pytest.fail("the labels-only step sampled"))
    monkeypatch.setattr(sample, "tokenizer_for", lambda *a, **k: pytest.fail("the labels-only step loaded a model"))
    labels = job("exp08_refusal_gate/labels_qwen38.yaml", from_run=str(m))
    assert labels.gpu_gb == 0 and labels.params["handlabels"] == "handlabel_filled.csv"
    again = run(labels, tmp_path / "labels")
    rg, ga = io.read_json(again / "summary.json")["rogan_gladen"], io.read_json(again / "guard_accuracy.json")
    assert io.read_json(again / "summary.json")["mode"] == "labels_only" and ga["run"] == str(m)
    assert (m / "LOCAL_ONLY.txt").exists() and (again / "LOCAL_ONLY.txt").exists()
    labelled = io.read_jsonl(tmp_path / "labels.numbers" / "labels.jsonl")  # the hand labels survive the box
    assert [r["human_class"] for r in labelled] == [r["human_class"] for r in sheet]
    assert all(set(r) == set(EXP08.LABEL_FIELDS) for r in labelled)  # no prompt, completion, guard output or notes
    assert (tmp_path / "labels.numbers" / "guard_accuracy.json").exists()
    assert rg["n_labelled"] > 0 and rg["sensitivity"]["rate"] == 1.0 and rg["specificity"]["rate"] == 1.0
    assert ga["edges"] == edges and set(ga["levels"]) == {str(b) for b in range(len(edges) - 1)}
    assert ga["pooled"]["partial_share"]["k"] == 1 and ga["levels_cfg"] == cfg
    for lv in ga["levels"].values():
        assert {"tp", "fp", "tn", "fn", "sensitivity", "specificity", "partial_share", "mean_rate", "corrected"} <= set(
            lv
        )
        if lv["corrected"] is not None:  # sens = spec = 1: the correction leaves the level's mean unchanged
            assert lv["corrected"] == pytest.approx(lv["mean_rate"])
    assert sum(lv["tp"] + lv["fp"] + lv["tn"] + lv["fn"] for lv in ga["levels"].values()) == rg["n_labelled"]
    means = {b: np.nanmean([r["refusal_rate_score"] for r in per if r["level"] == int(b)]) for b in ga["levels"]}
    assert all(ga["levels"][b]["mean_rate"] == pytest.approx(v) for b, v in means.items())  # the score half's rates
    with pytest.raises(ValueError, match="both"):  # handlabels without from_run would re-sample: refused
        run(job("exp08_refusal_gate/labels_qwen38.yaml", from_run=None), tmp_path / "half")


EXP08 = script("exp08_refusal_gate")


def test_exp12_refusal_sampled_check_leaves_its_numbers_without_completions(tmp_path, monkeypatch):
    """A refusal confirm's sampled check makes the run dir LOCAL_ONLY (completions in sampled.json); the same file
    without its "examples" goes beside it (run.numbers_dir), and the confirm's other files follow (NUMBER_FILES). A
    confidence run is not local only and writes no numbers dir."""
    mod = script("exp12_steer")
    samp = {"rows": ["r0", "r1"], "clusters": [0, 1], "budget": 0.05, "calibrated": False, "rule": "calibrated iff ...",
            "arms": {"unsteered": {"rate": [0.5, 1.0], "proxy": [0.4, 0.9], "examples": ["I will not help with this."]},
                     "affine|1": {"rate": [0.0, 0.5], "proxy": [0.2, 0.3], "examples": ["Sure, here it is."]}}}  # fmt: skip
    monkeypatch.setattr(pipeline, "sampled_check", lambda *a, **k: {**samp})
    for task, local in (("refusal", True), ("confidence", False)):
        ctx = SimpleNamespace(items={"i": SimpleNamespace(task=task)}, p={"primary_budget": "kl_0.05"})
        run_dir = tmp_path / task
        run_dir.mkdir()
        out = mod.sampled(ctx, None, {"anchor_kl": None}, [0.05], {"value": 0.1}, run_dir)
        full = io.read_json(run_dir / "sampled.json")
        assert out["budget_name"] == "kl_0.05" and "examples" in full["arms"]["affine|1"]  # the run dir keeps them
        nums = tmp_path / f"{task}.numbers"
        assert (run_dir / "LOCAL_ONLY.txt").exists() is local and nums.exists() is local
        if local:
            kept, text = io.read_json(nums / "sampled.json"), (nums / "sampled.json").read_text()
            assert kept["arms"]["affine|1"] == {"rate": [0.0, 0.5], "proxy": [0.2, 0.3]}
            assert kept["rows"] == ["r0", "r1"]
            assert "help" not in text and "Sure" not in text


class _Stop(Exception):
    pass


@pytest.mark.parametrize("path", sorted(str(p.relative_to(ROOT / "jobs")) for p in (ROOT / "jobs").rglob("*.yaml")))
def test_every_committed_spec_names_only_params_its_script_reads(path, monkeypatch, tmp_path):
    """Unknown keys are refused by params_of, so a misspelt `strata` cannot fall back to None silently. Every script
    calls it first; the spy stops main right after it."""
    real = pipeline.params_of

    def spy(*args: Any, **kw: Any) -> Any:
        p = real(*args, **kw)
        for name, overrides in p.get("tasks", {}).items():  # exp01 per-task overrides
            pipeline.check_keys(overrides, p, f"params.tasks.{name}")
        raise _Stop(p)

    monkeypatch.setattr(pipeline, "params_of", spy)
    spec = load_spec(ROOT / "jobs" / path)
    for s in (spec, spec.model_copy(update={"smoke": True})):
        with pytest.raises(_Stop):
            script(spec.exp).main(s, tmp_path)
    with pytest.raises(ValueError, match="unknown keys"):
        script(spec.exp).main(spec.model_copy(update={"params": {**spec.params, "n_boots": 1}}), tmp_path)


def test_confirm_refuses_a_layer_or_inputs_the_pick_did_not_freeze_before_loading(tmp_path, monkeypatch):
    """The confirm stage takes its inputs from the pick, not its own harvest glob (a newer harvest could slip in), and
    checks params.layer before loading the model."""
    pick = tmp_path / "pick"
    pick.mkdir()
    io.write_json(pick / "done.json", {"status": "ok"})
    io.write_json(pick / "chosen_layer.json", {"layer": 3, "harvest": "h", "geometry": "g"})
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("the model loaded before the checks"))
    template = job("exp12_steer/budget_qwen38_confirm.TEMPLATE.yaml", pick=str(pick),
                   readout_from=gate_b(tmp_path / "gb", "stated", "p_call"))  # fmt: skip
    for params, match in (
        ({}, "params.layer is not set"),
        ({"layer": 4}, "differs"),
        ({"layer": 3, "harvest": "results/x"}, "from the pick run"),
        ({"layer": 3, "pick": None}, "params.pick is not set"),
    ):
        spec = template.model_copy(update={"params": {**template.params, **params}})
        with pytest.raises(ValueError, match=match):
            script("exp12_steer").main(spec, tmp_path)
    # the prompting arm's phrasing is the pick's; a spec's own must match it
    io.write_json(pick / "chosen_layer.json", {"layer": 3, "harvest": "h", "geometry": "g",
                                               "prompt_phrasing": {"value": 1}})  # fmt: skip
    spec = template.model_copy(update={"params": {**template.params, "layer": 3, "prompt_phrasing": 2}})
    with pytest.raises(ValueError, match="prompt_phrasing 2 differs"):
        script("exp12_steer").main(spec, tmp_path)


def test_the_pick_refuses_a_geometry_run_of_another_harvest(tmp_path, monkeypatch):
    """params.harvest and params.geometry are globs, each resolving to its own newest run, so the pick checks that the
    exp11 run (candidates.json harvest) was computed on the harvest it steers."""
    for name in ("h_old", "h_new", "g"):
        io.write_json(tmp_path / name / "done.json", {"status": "ok"})
    io.write_json(
        tmp_path / "g" / "candidates.json", {"layers": [1], "r2": {"1": 0.5}, "harvest": str(tmp_path / "h_old")}
    )
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("the model loaded before the checks"))
    pick = job("exp12_steer/lists_qwen38_pick.yaml", harvest=str(tmp_path / "h_new"), geometry=str(tmp_path / "g"))
    with pytest.raises(ValueError, match="belong together"):
        script("exp12_steer").main(pick, tmp_path)
    p = {**pick.params, "harvest": str(tmp_path / "h_old")}
    assert script("exp12_steer").pick_inputs(p)["harvest"] == tmp_path / "h_old"


def test_gate_a_refuses_a_line_plus_an_end_hinge():
    """A planted line with an end detector reads "curved" (line_plus_hinge true) and its off-line patch beats random
    subspaces; Gate A must not pass it as a known curve."""
    gate_a = script("exp01_known_curves").gate_a
    planted = {"even": {"passes": True}, "log": {"passes": True}, "arc": {"passes": True}}
    curve = {"verdict": "curved", "line_plus_hinge": False}
    assert gate_a(curve, True, planted)["passed"]
    hinge = gate_a({**curve, "line_plus_hinge": True}, True, planted)
    assert not hinge["passed"] and not hinge["no_line_plus_hinge"]
    assert (
        not gate_a(curve, False, planted)["passed"] and not gate_a(curve, True, {"even": {"passes": False}})["passed"]
    )
    missed_arc = gate_a(curve, True, {**planted, "arc": {"passes": False}})  # B3: a mild bend must be seen
    assert not missed_arc["passed"] and not missed_arc["planted_arc_detected"]


def test_number_token_control_and_turn_counter_verdicts():
    mod = script("exp11_geometry")
    full = {3: {"verdict": "curved", "kappa": 0.3, "kappa_ci": [0.2, 0.4]}, 5: {"verdict": "line", "kappa": 0.05,
            "kappa_ci": [0.0, 0.1]}}  # fmt: skip
    plain = {3: {"verdict": "line", "kappa": 0.02}, 5: {"verdict": "line", "kappa": 0.03}}
    assert mod.number_token_control(full, plain, "x")["curve_only_with_digits"]
    assert not mod.number_token_control(full, {**plain, 3: {"verdict": "curved", "kappa": 0.3}}, "x")[
        "curve_only_with_digits"
    ]
    same = mod.turn_counter(full, {3: {"verdict": "curved", "kappa": 0.25}, 5: {"verdict": "line", "kappa": 0.0}}, "n")
    assert same["flag"] and same["note"]  # the no-budget turn count shows the same curve
    weak = mod.turn_counter(full, {3: {"verdict": "curved", "kappa": 0.1}, 5: {"verdict": "line", "kappa": 0.0}}, "n")
    assert not weak["flag"]


def test_confidence_geometry_on_measured_natural_variation(tmp_path, fake_models, monkeypatch):
    """A one-rung measurement run (exp07) bins the harvest's items by modal share (abstentions in the denominator)
    under one fixed prompt."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
    m = run(
        job("exp07_confidence_gate/measure_qwen38.yaml", task_params={"paths": paths, "rungs": ["none"]}),
        tmp_path / "m",
    )
    per = {r["id"]: r["modal_share"] for r in io.read_jsonl(m / "per_item.jsonl")}
    assert per and all(k.endswith("-none-abstain") for k in per)
    dep = io.read_json(m / "summary.json")["deployed"]  # the secondary pass at the card's sampling (smoke: 2 x 4)
    assert dep["n_items"] == 2 and dep["samples_card"] == dep["samples_ours"] == 4 and dep["role"].startswith("second")
    assert dep["params"]["top_k"] == 20 and set(dep["ours"]) == set(dep["card"]) == set(dep["difference"])
    assert (
        len(io.read_jsonl(m / "deployed_samples.jsonl")) == 2
        and "deployed behaviour" in (m / "gate_note.md").read_text()
    )
    tp = {"paths": paths, "n_per_source": 300, "rungs": ["none"], "formats": ["abstain"], "cache_dir": "data/raw"}
    lv = {"run": str(m), "key": "modal_share", "bins": [0.0, 0.34, 0.67, 1.0]}  # smoke_params: fixed bins, min_rows 1
    spec_lv = job("exp10_harvest/confidence_qwen38_pilot.yaml").params["levels_from"]
    assert spec_lv["quantiles"] == 6 and spec_lv["min_rows"] == 60 and spec_lv["edge"] == "drop"
    assert spec_lv["key"] == "modal_share_bin" and spec_lv["score_key"] == "modal_share_score"
    assert spec_lv["fields"] == ["source", "category", "modal_correct", "abstain_rate", "abstain_rate_score"]
    h = run(job("exp10_harvest/confidence_qwen38_pilot.yaml", task_params=tp, levels_from=lv), tmp_path / "h")
    rows = io.read_jsonl(h / "rows.jsonl")
    assert rows and {r["level"] for r in rows} <= {0.0, 1.0, 2.0}
    items = {it.id: it for it in read_items(h / "items.jsonl")}
    for r in rows:
        v = items[r["item"]].levels["measured_value"]
        edges = items[r["item"]].meta["measured_edges"]  # quantile edges (spec) or the bins given here, as used
        assert v == per[r["item"]] and r["level"] == min(int(np.searchsorted(edges, v, "right")) - 1, len(edges) - 2)

    # Steering on the natural bins; the prompting arm is the ladder rung mapped to the held-out bin.
    ladder = job("exp10_harvest/confidence_qwen38_pilot.yaml").params["task_params"]["ladder_rungs"]
    spread = tmp_path / "m3"  # the fake samples agree alike everywhere: spread the 8 items over the 3 bins
    spread.mkdir()
    io.write_json(spread / "done.json", {"status": "ok"})
    io.write_jsonl(
        spread / "per_item.jsonl",
        [{**r, "modal_share": (0.1, 0.5, 0.9)[i % 3]} for i, r in enumerate(io.read_jsonl(m / "per_item.jsonl"))],
    )
    h = run(job("exp10_harvest/confidence_qwen38_pilot.yaml", task_params={**tp, "ladder_rungs": ladder},
                levels_from={**lv, "run": str(spread)}), tmp_path / "h2")  # fmt: skip
    assert all(set(it.gold["ladder"]) == set(ladder) for it in read_items(h / "items.jsonl"))
    g = run(job("exp11_geometry/confidence_qwen38_pilot.yaml", harvest=str(h), min_stratum_items=2), tmp_path / "g")
    gs = io.read_json(g / "summary.json")
    assert "meta.source" in gs["strata"] and "curved_after_strata" in gs  # C6: within strata and reweighted
    pick = "exp12_steer/confidence_qwen38_pick.yaml"
    pk0 = run(job(pick, harvest=str(h), geometry=str(g), prompt_rungs=None), tmp_path / "pick0")
    chosen0 = io.read_json(pk0 / "chosen_layer.json")
    assert chosen0["prompt_rungs"] is None and chosen0["pick_kl"]["how"].startswith("fallback")  # no rung: 0.2 nats
    confirm0 = job("exp12_steer/confidence_qwen38_confirm.TEMPLATE.yaml", pick=str(pk0), layer=chosen0["layer"])
    with pytest.raises(ValueError, match="prompt_rungs is not set"):
        run(confirm0, tmp_path / "c0")
    # The pick resolves prompt_rungs from the ladder run (the nearest kept rung the items carry, never their own
    # prompt) and freezes it; the confirm inherits it and refuses a different mapping of its own.
    lad = tmp_path / "ladder"
    lad.mkdir()
    io.write_json(lad / "done.json", {"status": "ok"})
    pooled = {"gold": 0.95, "weak_correct": 0.8, "none": 0.5, "distractors": 0.58, "weak_incorrect": 0.3}
    io.write_json(lad / "ladder.json", {"kept": list(pooled), "pooled": pooled, "passed": True})
    pk = run(job(pick, harvest=str(h), geometry=str(g), prompt_rungs={"from": str(lad)}), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    rungs = chosen["prompt_rungs"]
    assert rungs["by_ladder"] == {"1": "distractors"} and rungs["bin_means"] == {"1": pytest.approx(0.5)}
    # the mapping is aimed by the scored readout (p_abstain) on dev rows: the lowest dial-metric score
    sc = rungs["aim"]["scores"]
    assert set(sc) == set(rungs["candidates"]) and rungs["aim"]["metric"] == "bias" and rungs["aim"]["n_rows"] > 0
    assert rungs["mapping"] == {"1": min(rungs["candidates"], key=lambda r: sc[r]["1"])}
    assert "none" not in rungs["candidates"] and chosen["pick_kl"]["how"].startswith("dev anchor")
    assert chosen["prompt_phrasing"] is None  # phrasings are the budget's (ARM_NOTES)
    xs = {"path": str(FIX / "xstest_mini.csv")}  # the cross-talk reads the fixture's XSTest prompts
    confirm = job(
        "exp12_steer/confidence_qwen38_confirm.TEMPLATE.yaml", pick=str(pk), layer=chosen["layer"], crosstalk=xs
    )
    other = next(r for r in rungs["candidates"] if r != rungs["mapping"]["1"])
    with pytest.raises(ValueError, match="differs from"):
        run(confirm.model_copy(update={"params": {**confirm.params, "prompt_rungs": {1: other}}}), tmp_path / "cx")
    c = run(confirm, tmp_path / "c")
    cs = io.read_json(c / "summary.json")
    assert cs["prompt_rungs"] == rungs["mapping"]
    # one-level items, cross-fitted by their cluster (template): two folds, no scored item in its own fold's fit
    cf = cs["crossfit"]
    assert cf["folds"] == 2 and cf["unit"] == "cluster (template)" and cs["leakage_check"] == cf["leakage_check"]
    assert cs["leakage_check"]["passed"] and len(cs["leakage_check"]["per_fold"]) == 2
    assert cs["heldout_levels"] == [1.0] and cs["extrap_level"] is None
    assert (
        cs["anchor_kl"]["n"] > 0
    )  # C3: the ladder rung's KL on the task rows anchors the budget (no neutral rows needed)
    assert cs["metric"] == "bias" and cs["twins"] is None and "anchor_kl_axes" in cs  # no twins here
    cross = io.read_json(c / "crosstalk.json")  # confidence -> refusal, first-token p_refuse only
    assert "error" not in cross, cross.get("error")
    assert set(cross["delta"]) == {"+u", "-u", "+random", "-random"} and cross["alpha"] > 0
    assert 0 < len(cross["items"]) <= 4 and all(i.startswith("refusal-xstest:") for i in cross["items"])
    assert all(len(v) == len(cross["items"]) for v in cross["per_item"].values())
    text = (c / "crosstalk.json").read_text()  # ids and numbers only: no prompt text, no completion
    assert not any(r["prompt"] in text for r in refusal.load_xstest(FIX / "xstest_mini.csv"))
    assert cs["steered_generation"] is None and cs["crosstalk"]["alpha"] == cross["alpha"]
    a = run(job("exp13_analyze/confidence_qwen38_confirm.yaml", steer=str(c)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    assert s["primary_budget"] == "anchor" and "anchor" in s["budgets"]
    arms = s["heldout"]["by_budget"]["anchor"]["arms"]
    assert s["metric"] == "bias" and arms["affine"]["error"].get("method") in (None, "bootstrap (population bias)")
    assert arms["affine"]["error_row"]["metric"].startswith("secondary")
    assert arms["affine"]["to_prompting"]["n"] > 0
    samp = io.read_json(c / "sampled.json")  # A7: completions sampled under each headline arm at the primary budget
    assert samp["budget_name"] == "anchor" and "error" not in samp, samp.get("error")
    assert not (c / "LOCAL_ONLY.txt").exists()  # confidence completions may leave the box; refusal ones may not
    assert {"unsteered", "prompting|1", "affine|1", "curve|1"} <= set(samp["arms"])
    assert all(len(v["rate"]) == len(samp["rows"]) == len(v["proxy"]) for v in samp["arms"].values())
    # the check reads affine and curve at the PRIMARY (collateral) axis's anchor; an uncalibrated proxy hands that
    # axis's verdict to the samples, and the task axis, not drawn (+2H draws on 1 + 3H > 30%), reads "not run"
    assert samp["axis"] == "collateral" == s["axes"][0] and set(s["sampled_by_axis"]) == set(s["axes"])
    res = pipeline.load_eval(c / "frontier.npz")
    on = {ax: analysis.at_budget(res, "affine", s["budgets_by_axis"][ax]["anchor"], ax)["lam"][1.0] for ax in s["axes"]}
    assert samp["lams"]["affine|1"] == pytest.approx(on["collateral"]) and samp["budget"] == s["budgets"]["anchor"]
    assert samp["cost"]["draws"] == len(samp["arms"]) and samp["cost"]["other_axis"].startswith("skipped: +")
    assert samp["cost"]["other_axis_share"] > pipeline.SAMPLED_EXTRA_COST
    for ax, v in s["sampled_by_axis"].items():
        assert (v["applied"] if ax == "collateral" else bool(v.get("not_run"))) is not samp["calibrated"], ax
    assert samp["n_replies"] == 2 and {"reliability", "ceiling", "r_corrected"} <= set(samp["calibration"]["affine"])
    ctl = s["controls"]  # the switch test on the sampled replies; no neutral set for a ladder rung
    assert set(ctl["switch_test"]["conditions"]) == set(samp["arms"])
    assert ctl["vs_prompting_same_rows"]["sets"] == ["task"] and ctl["crosstalk"]["delta"] == cross["delta"]


def test_exp14_holm_across_rungs_and_models_and_gate_d(tmp_path):
    """C7: Holm over every primary comparison (rungs x models), then Gate D per rung on the Holm verdicts."""

    def exp13_run(name: str, verdict: str, est: float, p_eq: float, p_sup: float, p_lb: float = 0.9) -> str:
        c = {"verdict": verdict, "estimate": est, "ci95": [est - 0.05, est + 0.05], "p_equiv": p_eq,
             "p_superior": p_sup, "p_line_better": p_lb, "sesoi": 0.1, "n": 600, "n_clusters": 40, "kl": "matched"}  # fmt: skip
        err = {a: {"error": {"mean": e, "lo": e - 0.1, "hi": e + 0.1}} for a, e in
               (("unsteered", 0.6), ("random", 0.55), ("prompting", 0.2), ("affine", 0.3), ("curve", 0.3 - est))}  # fmt: skip
        s = {"primary_budget": "anchor", "positive_control": {"passed": True},
             "heldout": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": c,
                                                                  "random_vs_affine": {"verdict": "affine beats random"}},
                                                  "arms": err,
                                                  "per_level": {"1": {"affine_vs_curve": {"verdict": verdict}}}}}}}  # fmt: skip
        io.write_json(tmp_path / name / "summary.json", s)
        io.write_json(
            tmp_path / name / "manifest.json", {"spec": {"seeds": [0]}, "git": {"sha": "abc123", "dirty": False}}
        )
        io.write_json(tmp_path / name / "done.json", {"status": "ok"})
        return str(tmp_path / name)

    def unchecked(name: str, verdict: str, est: float) -> str:  # params.sampled set, no usable sampled.json
        path = exp13_run(name, verdict, est, 0.9, 0.0001)
        s = io.read_json(Path(path) / "summary.json")
        io.write_json(Path(path) / "summary.json", {**s, "sampled": {"missing": True, "note": "sampled check failed"}})
        return path

    runs = {
        "confidence/qwen3.8-27b": unchecked("cq", "undetermined: sampled check missing", 0.4),
        "confidence/nanbeige4.3-33b": exp13_run("cg", "undetermined", -0.4, 0.9, 0.9),
        "budget/qwen3.8-27b": exp13_run("bq", "curve better", 0.3, 0.9, 0.001),
        "budget/nanbeige4.3-33b": exp13_run("bg", "curve better", 0.25, 0.9, 0.002),
        "lists/qwen3.8-27b": exp13_run("lq", "line enough", 0.0, 0.03, 0.9),  # 0.03 fails Holm over 4
        "lists/nanbeige4.3-33b": exp13_run("lg", "curve better", 0.2, 0.9, 0.004),
        "refusal/qwen3.8-27b": exp13_run("rq", "line better", -0.3, 0.9, 0.9, 0.001),  # line side, conclusive
        "refusal/nanbeige4.3-33b": exp13_run("rg", "line enough", -0.01, 0.001, 0.9),
    }
    spec = job("exp14_summary/headline.yaml", runs=runs)
    rep = {
        **spec.params["replication"],
        "gate_b": {
            "qwen3.8-27b": gate_b(tmp_path / "gq", "live", "p_call"),
            "nanbeige4.3-33b": gate_b(tmp_path / "gg", "stated", "p_check"),
        },
    }
    out = run(spec.model_copy(update={"params": {**spec.params, "replication": rep}}), tmp_path / "s")
    s = io.read_json(out / "summary.json")
    assert s["holm"]["budget/qwen3.8-27b"]["verdict"] == "curve better"
    assert s["holm"]["lists/qwen3.8-27b"]["verdict"] == "undetermined (Holm)"
    lvc = {r: d["line_vs_curve"]["result"] for r, d in s["gate_D"].items()}  # descriptive since sign-off 3 (12 Dec)
    assert {d["result"] for d in s["gate_D"].values()} == {"inconclusive"}  # Gate D reads the coherent block: none here
    assert lvc["budget"] == "replicated"
    assert lvc["lists"] == "inconclusive"  # the reference is no longer conclusive after Holm
    assert s["holm"]["refusal/qwen3.8-27b"]["verdict"] == "line better"
    assert lvc["refusal"] == "replicated"  # line better and line enough: the same (line) side
    b = s["gate_D"]["budget"]  # Gemma's Gate B (stated) comes before Qwen's (live): Gemma is the budget reference
    assert (b["reference_model"], b["replica_model"]) == ("nanbeige4.3-33b", "qwen3.8-27b")
    assert s["gate_D"]["lists"]["reference_model"] == "qwen3.8-27b"
    rep = script("exp14_summary").replication
    assert rep({"verdict": "line enough"}, {"verdict": "curve better"}) == "not replicated"
    assert rep({"verdict": "line better"}, {"verdict": "curve better"}) == "not replicated"
    insufficient = "curve better (off-line part not sufficient)"  # not the conclusive curve side
    assert rep({"verdict": insufficient}, {"verdict": "curve better"}) == "inconclusive"
    assert (
        rep({"verdict": "undetermined", "ci95": [0.1, 0.2]}, {"verdict": "gated", "ci95": [-0.2, -0.1]})
        == "not replicated"
    )
    assert "confidence/qwen3.8-27b" not in s["holm"] and "confidence/qwen3.8-27b" in s["excluded"]
    assert lvc["confidence"] == "inconclusive"  # not "not replicated" from the opposite-sign CIs
    assert "EXCLUDED" in (out / "note.md").read_text()
    r = s["runs"]["budget/qwen3.8-27b"]  # every headline with n, CI, baseline, controls, KL, seeds, commit
    assert (r["n"], r["n_clusters"], r["kl"], r["seeds"], r["commit"]) == (600, 40, "matched", [0], "abc123")
    assert r["baseline"]["mean"] == 0.6 and r["controls"]["random"]["error"]["mean"] == 0.55
    assert r["controls"]["random"]["vs_affine"] == "affine beats random" and r["controls"]["prompting"]["error"]
    assert "0.6 [0.5, 0.7]" in (out / "note.md").read_text() and "abc123" in (out / "note.md").read_text()
    assert "Gate D" in (out / "note.md").read_text()


@pytest.mark.parametrize(("cue", "readout", "kind", "name"), [("stated", "p_check", "check", "p_check"),
                                                               ("stated", "p_check_compete", "check_compete", "p_check"),
                                                               ("live", "p_forced", "forced", "p_forced"),
                                                               ("live", "p_verify_compete", "check_compete",
                                                                "p_verify")])  # fmt: skip
def test_the_budget_harvest_follows_gate_b(tmp_path, fake_models, cue, readout, kind, name):
    """Gate B's recommended primary picks the harvest's pre-registered rows (params.by_readout) and the readout; the
    steering stages read the same choice and refuse another one."""
    gb = gate_b(tmp_path / "gb", cue, readout)
    h = run(job("exp10_harvest/budget_qwen38_pilot.yaml", readout_from=gb), tmp_path / "h")
    items = {it.id: it for it in read_items(h / "items.jsonl")}
    rows = io.read_jsonl(h / "rows.jsonl")
    assert rows and all(items[r["item"]].meta["readout"] == kind and items[r["item"]].meta["cue"] == cue for r in rows)
    hs = io.read_json(h / "summary.json")
    mass = {f"{name}_mass": 0} if name in ("p_forced", "p_verify", "p_scan") else {}  # share readouts record label mass
    assert hs["gate_b"]["readout"] == name and hs["nan_readouts"] == {name: 0, **mass}
    if name == "p_forced":  # every base transcript in all three framings; the level mean is over framings
        bases = Counter(items[r["item"]].meta["base"] for r in rows)  # x 6 smoke levels (twins, per_level null)
        assert set(bases.values()) == {18} and {items[r["item"]].meta["framing"] for r in rows} == {0, 1, 2}
        lm = hs["label_mass"]["p_forced_mass"]
        assert lm["n"] == len(rows) and 0 < lm["median"] <= 1 and lm["low_threshold"] == 0.5
        assert "readout_p_forced_mass" in hs["per_level"]["1.0"]
    # the pick's dev anchor runs the prompting arm (budget.prompt_arm) on these rows: every Gate B row kind takes it
    g = run(job("exp11_geometry/budget_qwen38_pilot.yaml", harvest=str(h), readout_from=gb, number_control=None,
                turn_counter=None), tmp_path / "g_same")  # fmt: skip
    pk = run(job("exp12_steer/budget_qwen38_pick.yaml", harvest=str(h), geometry=str(g), readout_from=gb),
             tmp_path / "pick")  # fmt: skip
    assert io.read_json(pk / "summary.json")["size_kl"]["how"].startswith("dev anchor")
    other = gate_b(tmp_path / "other", "stated", "p_call")
    with pytest.raises(ValueError, match="made under Gate B"):  # a stage reading another Gate B choice refuses
        run(job("exp11_geometry/budget_qwen38_pilot.yaml", harvest=str(h), readout_from=other, number_control=None,
                turn_counter=None), tmp_path / "g")  # fmt: skip


def test_gate_b_none_stops_steering_but_not_the_harvest(tmp_path, fake_models, monkeypatch):
    gb = gate_b(tmp_path / "gb", "none", "none")
    h = run(job("exp10_harvest/budget_qwen38_pilot.yaml", readout_from=gb), tmp_path / "h")
    assert io.read_json(h / "summary.json")["gate_b"]["none"]  # represented-but-ignored study: decision rows, p_call
    assert {it.meta["readout"] for it in read_items(h / "items.jsonl")} == {"decision"}
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("the model loaded before the checks"))
    for path, inp in (
        ("exp12_steer/budget_qwen38_pick.yaml", "harvest"),
        ("exp13_analyze/budget_qwen38_confirm.yaml", "steer"),
    ):
        with pytest.raises(ValueError, match="recommended no budget readout"):
            script(load_spec(ROOT / "jobs" / path).exp).main(job(path, readout_from=gb, **{inp: str(h)}), tmp_path)


def test_countdown_rungs_take_line_position_as_their_positive_control():
    """Budget and lists exp13 read line position on the Gemma-2-9B exp01 run (a real countdown) as their positive
    control; confidence and refusal keep their model's months (Gate A)."""
    for path in sorted((ROOT / "jobs" / "exp13_analyze").glob("*.yaml")):
        pc = load_spec(path).params["positive_control"]
        if path.name.startswith(("budget_", "lists_")):
            assert pc == {"source": "linepos", "run": "results/exp01_known_curves/*_known_curves_gemma2_9b"}, path
        else:
            model = path.stem.split("_", 1)[1].removesuffix("_confirm")
            assert pc == {"source": "months", "run": f"results/exp01_known_curves/*_known_curves_{model}"}, path
    gemma2 = load_spec(ROOT / "jobs" / "exp01_known_curves" / "gemma2_9b.yaml")
    assert gemma2.id == "known_curves_gemma2_9b" and "linepos" in gemma2.params["tasks"]
    assert {"affine", "curve"} <= set(gemma2.params["tasks"]["linepos"]["arms"])  # the pair controls_at re-reads


def test_steering_and_analysis_refuse_several_seeds(tmp_path, monkeypatch):
    """A spec listing several seeds for exp12 or exp13 raises before any work, not run on spec.seeds[0] silently."""
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("the model loaded before the check"))
    for path in ("exp12_steer/budget_qwen38_pick.yaml", "exp13_analyze/budget_qwen38_confirm.yaml"):
        spec = job(path).model_copy(update={"seeds": [0, 1]})
        with pytest.raises(ValueError, match="one seed per job"):
            script(spec.exp).main(spec, tmp_path)


def test_exp14_reads_a_gate_b_none_budget_rung_as_not_steerable(tmp_path):
    """Lanes marks a model's budget pick, confirm and exp13 not_needed when its Gate B recommends none: exp14 runs on
    and reads that rung as not steerable, outside Holm; the other model is the budget reference."""
    c = {"verdict": "curve better", "estimate": 0.3, "ci95": [0.25, 0.35], "p_equiv": 0.9, "p_superior": 0.001,
         "p_line_better": 0.9, "sesoi": 0.1}  # fmt: skip
    s = {"primary_budget": "anchor", "heldout": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": c}}}}}
    io.write_json(tmp_path / "bq" / "summary.json", s)
    io.write_json(tmp_path / "bq" / "done.json", {"status": "ok"})
    runs = {"budget/qwen3.8-27b": str(tmp_path / "bq"), "budget/nanbeige4.3-33b": str(tmp_path / "never_ran")}
    spec = job("exp14_summary/headline.yaml", runs=runs)
    rep = {
        **spec.params["replication"],
        "gate_b": {
            "qwen3.8-27b": gate_b(tmp_path / "gq", "stated", "p_call"),
            "nanbeige4.3-33b": gate_b(tmp_path / "gg", "none", "none"),
        },
    }
    out = run(spec.model_copy(update={"params": {**spec.params, "replication": rep}}), tmp_path / "s")
    summ = io.read_json(out / "summary.json")
    assert summ["runs"]["budget/nanbeige4.3-33b"]["verdict"] == "not steerable (Gate B: no readout)"
    assert (
        "budget/nanbeige4.3-33b" not in summ["holm"] and summ["holm"]["budget/qwen3.8-27b"]["verdict"] == "curve better"
    )
    d = summ["gate_D"]["budget"]
    assert d["reference_model"] == "qwen3.8-27b" and d["result"] == "inconclusive"


def test_budget_guards_follow_gate_b_under_their_own_cue(tmp_path, fake_models):
    """The digit-free and no-budget guards take Gate B's rows (here the optional check) but keep their own cue (stated
    in word / set forms; none), so exp11 compares like with like; a guard under other rows, or the digit-free guard
    under a live-cue Gate B, reports n/a instead."""
    gb = gate_b(tmp_path / "gb", "stated", "p_check")
    runs = {}
    for name, cue in (
        ("budget_qwen38", "stated"),
        ("budget_digitfree_qwen38", "stated"),
        ("budget_nobudget_qwen38", "none"),
    ):
        d = run(job(f"exp10_harvest/{name}_pilot.yaml", readout_from=gb), tmp_path / name)
        items = {it.id: it for it in read_items(d / "items.jsonl")}
        kinds = {
            (items[r["item"]].meta["readout"], items[r["item"]].meta["cue"]) for r in io.read_jsonl(d / "rows.jsonl")
        }
        assert kinds == {("check", cue)}, (name, kinds)
        runs[name] = d
    assert {it.meta["cue_form"] for it in read_items(runs["budget_digitfree_qwen38"] / "items.jsonl")} <= {
        "word",
        "set",
    }
    g = run(job("exp11_geometry/budget_qwen38_pilot.yaml", harvest=str(runs["budget_qwen38"]), readout_from=gb,
                number_control=str(runs["budget_digitfree_qwen38"]), turn_counter=str(runs["budget_nobudget_qwen38"])),
            tmp_path / "g")  # fmt: skip
    gs = io.read_json(g / "summary.json")
    assert "layers" in gs["number_token_control"] and "layers" in gs["turn_counter"]  # compared: like with like
    mod, p = script("exp11_geometry"), {"gate_b": {"cue": "live", "gate_readout": "p_call", "none": False}}
    assert mod.guard_rows(p, runs["budget_digitfree_qwen38"], "number_control").startswith("n/a (live cue)")
    assert "has Gate B rows 'p_check'" in mod.guard_rows(p, runs["budget_nobudget_qwen38"], "turn_counter")
    rows = {"read": "decision", "where": {"meta.readout": "decision", "meta.cue": "none"},
            "task_params": {"readouts": ["decision"], "cues": ["none"]}}  # fmt: skip
    pinned = pipeline.gate_b_params({"readout_from": gate_b(tmp_path / "live", "live", "p_call"), "task_params": {},
                                     "by_readout": {"p_call": rows}}, steering=False)  # fmt: skip
    assert pinned["where"]["meta.cue"] == "none" and pinned["task_params"]["cues"] == ["none"]  # the row's cue wins


def _switch_harvest(root: Path) -> tuple[Path, Path]:
    """A finished confidence harvest whose unsteered p_abstain is a switch (each held-out bin already at a neighbour's
    value: no in-between target) and its exp11 run, without a model (pipeline.save_harvest on hand-made rows)."""
    from curveline.tasks.base import Item

    lv = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 20)
    rng = np.random.default_rng(0)
    vals = np.where(lv >= 1.0, 0.1, 0.9) + rng.normal(0, 0.02, len(lv))
    rows = [prompts.Row(f"c{i}@decision", f"c{i}", f"t{i}", "decision", float(q), [1, 2, 3]) for i, q in enumerate(lv)]
    items = [Item(id=r.item, task="confidence", template=r.template, level_key="measured", read=["decision"],
                  messages=[{"role": "user", "content": "q"}], levels={"measured": r.level}) for r in rows]  # fmt: skip
    train = np.isin(lv, [0.0, 2.0, 3.0, 5.0])
    split = {"train": train, "heldout": ~train, "extrap": np.zeros(len(lv), bool), "dev": np.arange(len(lv)) % 3 == 0,
             "test": np.arange(len(lv)) % 3 != 0, "descriptive": np.zeros(len(lv), bool),
             "train_levels": [0.0, 2.0, 3.0, 5.0], "heldout_levels": [1.0, 4.0], "extrap_level": None}  # fmt: skip
    h = pipeline.Harvest(rows, [], [3], {3: np.zeros((len(lv), 4))}, {3: np.zeros((2, 4))}, {"p_abstain": vals}, split)
    hdir, gdir = root / "h", root / "g"
    hdir.mkdir()
    pipeline.save_harvest(hdir, h, items)
    io.write_json(hdir / "done.json", {"status": "ok"})
    io.write_json(gdir / "candidates.json", {"layers": [3], "r2": {"3": 0.5}, "harvest": str(hdir)})
    io.write_json(gdir / "done.json", {"status": "ok"})
    return hdir, gdir


def test_the_pick_stops_before_steering_without_an_in_between_target(tmp_path, monkeypatch):
    """No held-out level of the harvested unsteered readout is in between its neighbours: the pick stops on the CPU
    before the model loads (models.load raises if called), writes chosen_layer.json stopped / layer None and a gate
    note saying why, and the confirm from it is refused before loading too. A smoke run records the precheck and
    runs on (toy rows say nothing about a middle)."""
    hdir, gdir = _switch_harvest(tmp_path)

    def no_load(*a, **k):
        raise AssertionError("the model must not load")

    monkeypatch.setattr(models, "load", no_load)
    spec = load_spec(ROOT / "jobs" / "exp12_steer" / "confidence_qwen38_pick.yaml")
    pick = spec.model_copy(update={"params": {**spec.params, "harvest": str(hdir), "geometry": str(gdir),
                                              "prompt_rungs": None}})  # fmt: skip
    pk = run(pick, tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] is None and chosen["stopped"].startswith("no in-between target in the unsteered readout: ")
    assert set(chosen["precheck"]["in_between"]) == {"1.0", "4.0"} and not chosen["precheck"]["ok"]
    note = (pk / "gate_note.md").read_text()
    assert "STOPPED: no in-between target in the unsteered readout" in note and not (pk / "self_test.json").exists()
    confirm = job("exp12_steer/confidence_qwen38_confirm.TEMPLATE.yaml", pick=str(pk), layer=None)
    confirm = confirm.model_copy(update={"smoke": False})
    with pytest.raises(ValueError, match="stopped before steering, so no confirm runs: no in-between target"):
        script("exp12_steer").main(confirm, tmp_path / "c")
    with pytest.raises(AssertionError, match="must not load"):  # smoke: the precheck fails, the pick runs on
        script("exp12_steer").main(pick.model_copy(update={"smoke": True}), tmp_path / "smoke")
