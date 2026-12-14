"""exp14 (scripts/exp14_summary.py) on written exp13 summaries: Holm on the larger p-value over the damage axes, a
model without a Gate B run, Gate D's descriptive dial line, and budgets' two held-out rotations (Holm over rungs x
models x rotations, Gate D per rotation, the pooled dial) (CPU, no model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from curveline import analysis, io
from curveline.run import load_spec

ROOT = Path(__file__).resolve().parents[1]


def _exp14() -> ModuleType:
    spec = importlib.util.spec_from_file_location("exp14_summary", ROOT / "scripts" / "exp14_summary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E14 = _exp14()


def _cmp(verdict: str, p_equiv: float, p_superior: float = 0.9, p_line_better: float = 0.9, est: float = 0.0) -> dict:
    return {"verdict": verdict, "p_equiv": p_equiv, "p_superior": p_superior, "p_line_better": p_line_better,
            "estimate": est, "ci95": [est - 0.01, est + 0.01]}  # fmt: skip


def _summary(primary: dict, task: dict | None = None, dial: dict[str, str] | None = None, **extra: Any) -> dict:
    """An exp13 summary: the combined primary pair at "anchor" (heldout), the task axis's own (heldout_axes), the dial's
    (a) level answers at lambda 1."""
    s: dict[str, Any] = {"primary_budget": "anchor", "axes": ["collateral", "task"],
                         "heldout": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": primary}}}},
                         "heldout_axes": {} if task is None else
                         {"task": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": task}}}}}, **extra}  # fmt: skip
    if dial is not None:
        s["dial"] = {"hits_target": {"per_level": {h: {"answer": a} for h, a in dial.items()}}}
    return s


def _write(path: Path, s: dict) -> str:
    io.write_json(path / "summary.json", s)
    io.write_json(path / "done.json", {"status": "ok"})
    return str(path)


def _main(tmp_path: Path, runs: dict[str, str], replication: dict | None) -> dict:
    spec = load_spec(ROOT / "jobs" / "exp14_summary" / "headline.yaml")
    spec = spec.model_copy(update={"smoke": True, "params": {**spec.params, "runs": runs, "replication": replication}})
    out = tmp_path / "s"
    out.mkdir(parents=True)
    E14.main(spec, out)
    return {"summary": io.read_json(out / "summary.json"), "note": (out / "note.md").read_text()}


def test_holm_reads_the_larger_p_value_over_the_damage_axes(tmp_path):
    """A verdict needs both axes, so Holm must too (bug-hunt probe 5): a run whose collateral p_equiv is 0.001 and task
    p_equiv 0.045 has p 0.045, which fails Holm over three runs (0.135); reading the primary axis only passed it. A
    task axis that was not sampled, where the primary verdict stands alone, is left out (its p are the proxy's)."""
    rows = {}
    for i, (pc, pt) in enumerate([(0.001, 0.045), (0.5, 0.5), (0.5, 0.5)]):
        v = "line enough" if i == 0 else "undetermined"
        rows[f"rung{i}/m"] = E14.headline(Path(_write(tmp_path / f"r{i}", _summary(_cmp(v, pc), _cmp(v, pt)))))
    r0 = rows["rung0/m"]
    assert r0["p_equiv"] == 0.045 and r0["p_by_axis"] == {"collateral": {"p_equiv": 0.001, "p_superior": 0.9,
                                                                         "p_line_better": 0.9},
                                                          "task": {"p_equiv": 0.045, "p_superior": 0.9,
                                                                   "p_line_better": 0.9}}  # fmt: skip
    fam = E14.holm_family(rows)
    assert fam["rung0/m"]["p_equiv_holm"] == 0.135 and fam["rung0/m"]["verdict"] == "undetermined (Holm)"
    alone = _summary({**_cmp("line enough", 0.001), "axis_note": "task axis not sampled"},
                     {**_cmp(analysis.SAMPLED_NOT_RUN, 0.3)})  # fmt: skip
    r = E14.headline(Path(_write(tmp_path / "alone", alone)))
    assert r["p_equiv"] == 0.001 and set(r["p_by_axis"]) == {"collateral"}
    one_axis = E14.headline(Path(_write(tmp_path / "one", _summary(_cmp("line enough", 0.002)))))
    assert one_axis["p_equiv"] == 0.002 and set(one_axis["p_by_axis"]) == {"collateral"}


def test_a_model_without_a_gate_b_run_is_read_as_usual(tmp_path):
    """no_readout read a model missing from Gate B's records as "none", then main() raised KeyError on recs[model]
    (bug-hunt probe 3); with no replication block every budget run read as "none". A missing Gate B run is not "none"."""
    recs = {"qwen3.8-27b": {"cue": "stated", "readout": "p_call"}, "x": {"cue": "none", "readout": "none"}}
    assert E14.no_readout("budget/gemma-4-31b-it", recs) is False and E14.no_readout("budget/qwen3.8-27b", {}) is False
    assert E14.no_readout("budget/x", recs) is True and E14.no_readout("lists/x", recs) is False
    runs = {f"budget/{m}": _write(tmp_path / m, _summary(_cmp("curve better", 0.9, 0.001, est=0.3)))
            for m in ("qwen3.8-27b", "gemma-4-31b-it")}  # fmt: skip
    gq = tmp_path / "gq"
    io.write_json(gq / "summary.json", {"recommended_primary": {"cue": "stated", "readout": "p_call"}})
    io.write_json(gq / "done.json", {"status": "ok"})
    rep = {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it",
           "gate_b": {"qwen3.8-27b": str(gq), "gemma-4-31b-it": str(tmp_path / "never_ran")}}  # fmt: skip
    s = _main(tmp_path / "a", runs, rep)["summary"]
    assert {r["verdict"] for r in s["runs"].values()} == {"curve better"} and set(s["holm"]) == set(runs)
    assert s["gate_D"]["budget"]["line_vs_curve"]["result"] == "replicated"  # descriptive since sign-off 3
    assert s["gate_D"]["budget"]["result"] == "inconclusive"  # no coherent block in either run
    assert set(_main(tmp_path / "b", runs, None)["summary"]["holm"]) == set(runs)  # no replication block at all


def test_gate_d_reports_whether_the_dial_replicates(tmp_path):
    """Beside Gate D's line-vs-curve rule (unchanged), the dial's (a) per held-out level at lambda 1, replica against
    reference: the same hit or miss everywhere replicates, a hit against a miss does not, anything else (an
    undetermined level, a dial read on an uncalibrated proxy, an excluded run) is inconclusive."""
    hit, miss, und = analysis.HITS, analysis.MISSES, analysis.UNDERPOWERED
    left = f"{analysis.HITS} (source 1 left out: < 10 rows)"
    q = {"lists": {"2": hit, "5": miss}, "refusal": {"2": hit, "5": hit}, "confidence": {"2": hit, "5": hit},
         "budget": {"2": hit, "5": hit}}  # fmt: skip
    g = {"lists": {"2": left, "5": miss}, "refusal": {"2": miss, "5": hit}, "confidence": {"2": hit, "5": und},
         "budget": {"2": hit, "5": hit}}  # fmt: skip
    runs = {}
    for rung in q:
        for model, dials in (("qwen3.8-27b", q), ("gemma-4-31b-it", g)):
            extra = {"sampled": {"applied": True}} if rung == "budget" and model == "gemma-4-31b-it" else {}
            s = _summary(_cmp("line enough", 0.001), _cmp("line enough", 0.002), dials[rung], **extra)
            runs[f"{rung}/{model}"] = _write(tmp_path / f"{rung}_{model}", s)
    out = _main(tmp_path, runs, {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it"})
    d = out["summary"]["gate_D"]
    assert {r: v["line_vs_curve"]["result"] for r, v in d.items()} == dict.fromkeys(q, "replicated")  # descriptive
    dial = {r: v["dial"]["result"] for r, v in d.items()}
    assert dial == {"lists": "dial replicated", "refusal": "dial not replicated", "confidence": "dial inconclusive",
                    "budget": "dial inconclusive"}  # fmt: skip
    assert d["refusal"]["dial"]["per_level"]["2"] == {"reference": "hit", "replica": "miss", "result": "not replicated"}
    assert d["budget"]["dial"]["note"].endswith("the sampled check did not calibrate")
    assert "dial not replicated (level 2: hit vs miss; level 5: hit vs hit)" in out["note"]
    assert E14.dial_replication({}, {})["result"] == "dial inconclusive"  # no dial at all (Gate B "none")


def _rot(levels: list[float], override: list[float] | None) -> dict:
    return {"split": {"heldout_levels": levels, "heldout_override": override}}


def test_rotations_enter_holm_and_gate_d_apart_and_the_pooled_dial_needs_every_level(tmp_path):
    """Budgets run in rotation A (held out 2, 5; key "budget/<model>") and B (3, 6; "budget/<model>/B"): Holm runs over
    every run (rungs x models x rotations), Gate D reads each rotation apart ("budget", "budget/B"), and the pooled
    dial (POOLED_RULE) reads "hits" for a model only if every level of both rotations hits; one miss anywhere reads
    "misses"; a missing or proxy-read rotation leaves it "undetermined"."""
    hit, miss = analysis.HITS, analysis.MISSES
    a, b = _rot([2.0, 5.0], None), _rot([3.0, 6.0], [3.0, 6.0])
    dials = {("qwen3.8-27b", "A"): {"2": hit, "5": hit}, ("qwen3.8-27b", "B"): {"3": hit, "6": hit},
             ("gemma-4-31b-it", "A"): {"2": hit, "5": hit}, ("gemma-4-31b-it", "B"): {"3": hit, "6": miss}}  # fmt: skip
    runs = {}
    for (model, rot), dial in dials.items():
        s = _summary(_cmp("line enough", 0.01), _cmp("line enough", 0.012), dial, **(a if rot == "A" else b))
        key = f"budget/{model}" + ("" if rot == "A" else "/B")
        runs[key] = _write(tmp_path / f"{model}_{rot}", s)
    runs["lists/qwen3.8-27b"] = _write(tmp_path / "lq", _summary(_cmp("line enough", 0.012), dial={"1": hit}))
    out = _main(tmp_path / "s1", runs, {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it"})
    s = out["summary"]
    assert set(s["holm"]) == set(runs)  # five runs in one family
    assert s["holm"]["budget/qwen3.8-27b/B"]["p_equiv_holm"] == 0.06  # 0.012 x 5: rotation B counts in the family
    assert s["runs"]["budget/qwen3.8-27b/B"]["heldout_levels"] == [3.0, 6.0]
    assert s["runs"]["budget/qwen3.8-27b"]["rotation_override"] is None
    assert set(s["gate_D"]) == {"budget", "budget/B"} and s["gate_D"]["budget/B"]["rotation"] == "B"
    assert s["gate_D"]["budget/B"]["dial"]["per_level"]["6"]["result"] == "not replicated"
    pooled = s["pooled_dial"]
    assert set(pooled) == {"budget"} and pooled["budget"]["rotations"] == ["A", "B"]
    m = pooled["budget"]["models"]
    assert m["qwen3.8-27b"]["reading"] == "hits" and m["gemma-4-31b-it"]["reading"] == "misses"
    assert m["qwen3.8-27b"]["per_level"] == {"2": {"rotation": "A", "answer": "hit"}, "3": {"rotation": "B",
        "answer": "hit"}, "5": {"rotation": "A", "answer": "hit"}, "6": {"rotation": "B", "answer": "hit"}}  # fmt: skip
    assert pooled["budget"]["replication"]["result"] == "dial not replicated"
    assert pooled["budget"]["rule"] == E14.POOLED_RULE and "Pooled dial over rotations" in out["note"]
    assert "- budget/B: " in out["note"]
    # a rotation missing, or read on an uncalibrated proxy: never "hits"
    del runs["budget/qwen3.8-27b/B"]
    m2 = _main(tmp_path / "s2", runs, None)["summary"]["pooled_dial"]["budget"]["models"]
    assert m2["qwen3.8-27b"]["reading"] == "undetermined" and "rotation B: no run" in m2["qwen3.8-27b"]["why"][0]
    assert m2["gemma-4-31b-it"]["reading"] == "misses"
    rows = {
        "budget/x": {"verdict": "line enough", "dial_a": {"2": "hit"}, "dial_proxy": False},
        "budget/x/B": {"verdict": "line enough", "dial_a": {"3": "hit"}, "dial_proxy": True},
    }
    assert E14.pooled_reading(rows, "budget", "x", ["A", "B"])["reading"] == "undetermined"
    assert E14.key_parts("budget/qwen3.8-27b/B") == ("budget", "qwen3.8-27b", "B")
    assert E14.key_parts("lists/qwen3.8-27b") == ("lists", "qwen3.8-27b", "A")
    assert E14.no_readout("budget/x/B", {"x": {"cue": "none", "readout": "none"}}) is True


def _coherent(verdict: str, p: float, levels: dict[str, str] | None = None) -> dict:
    """exp13's dial.coherent block (lambda 1): the pooled verdict, p_coherent and the per-level verdicts."""
    per = {h: {"verdict": v} for h, v in (levels or {"2": verdict, "5": verdict}).items()}
    return {"coherent": {"verdict": verdict, "p_coherent": p, "per_level": per, "matched": {"verdict": verdict}}}


def test_holm_on_p_coherent_across_rungs_models_and_rotations_and_gate_d_on_the_coherent_readings(tmp_path):
    """The coherent setting (sign-off 3, 12 Dec 2026): Holm runs over every run's p_coherent (rungs x models x
    rotations); "sets L (coherent)" stands as "coherent (Holm)" only below 0.05 after Holm, a split stays as it is.
    Gate D: both "coherent (Holm)" -> coherent replicated; the same split in both -> same split replicated; two
    different conclusive readings -> not replicated; an undetermined one, an excluded run or a proxy-read dial ->
    inconclusive. Line vs curve sits beside it, descriptive (here "replicated" where the Gate D result is not)."""
    q, g = "qwen3.8-27b", "nanbeige4.3-33b"
    coh, knob = analysis.COHERENT, analysis.ACTION_ONLY
    plan = {  # rung: (Qwen's coherent block, Nanbeige's)
        "refusal": (_coherent(coh, 0.001), _coherent(coh, 0.002)),  # Holm over 9 (with sycophancy/g): 0.008, 0.014
        "confidence": (_coherent(knob, 0.9), _coherent(knob, 0.95)),
        "lists": (_coherent(coh, 0.004), _coherent(knob, 0.8)),
        "budget": (_coherent(coh, 0.02), _coherent(coh, 0.003)),  # Qwen's 0.02 x 4 = 0.08: fails Holm
    }
    runs = {}
    for rung, (cq, cg) in plan.items():
        for model, c in ((q, cq), (g, cg)):
            s = _summary(_cmp("line enough", 0.001), _cmp("line enough", 0.001), {"2": analysis.HITS})
            s["dial"].update(c)
            runs[f"{rung}/{model}"] = _write(tmp_path / f"{rung}_{model}", s)
    s = _summary(_cmp("line enough", 0.001), dial={"2": analysis.HITS}, sampled={"missing": True, "note": "failed"})
    s["dial"].update(_coherent(coh, 0.0001))
    runs[f"sycophancy/{q}"] = _write(tmp_path / "syc_q", s)  # excluded: outside Holm, Gate D inconclusive
    s2 = _summary(_cmp("line enough", 0.001), dial={"2": analysis.HITS})
    s2["dial"].update(_coherent(coh, 0.0001))
    runs[f"sycophancy/{g}"] = _write(tmp_path / "syc_g", s2)
    out = _main(tmp_path, runs, {"reference": q, "replica": g})
    summ = out["summary"]
    hc = summ["holm_coherent"]
    assert set(hc) == set(runs) - {f"sycophancy/{q}"}  # nine runs; the excluded one is outside
    assert hc[f"refusal/{q}"]["verdict"] == E14.COHERENT_HOLM and hc[f"budget/{q}"]["verdict"] == E14.UNDETERMINED_HOLM
    assert hc[f"confidence/{q}"]["verdict"] == knob  # a split stays as it is
    d = summ["gate_D"]
    assert {r: v["result"] for r, v in d.items()} == {"refusal": "coherent replicated",
                                                      "confidence": "same split replicated",
                                                      "lists": "not replicated", "budget": "inconclusive",
                                                      "sycophancy": "inconclusive"}  # fmt: skip
    assert d["budget"]["reference"] == E14.UNDETERMINED_HOLM and d["lists"]["replica"] == knob
    assert {v["line_vs_curve"]["result"] for k, v in d.items() if k != "sycophancy"} == {"replicated"}
    assert d["sycophancy"]["note"].startswith("excluded")
    assert summ["runs"][f"refusal/{q}"]["coherent_levels"] == {"2": coh, "5": coh}
    assert summ["gate_D_rule"] == E14.GATE_D_RULE and "same split replicated" in out["note"]
    assert f"| refusal/{q} | {E14.COHERENT_HOLM} | 0.001 [0.008] |" in out["note"]
    legacy = E14.gate_d_rule({"coherent": E14.NO_COHERENT}, {"coherent": E14.NO_COHERENT})
    assert legacy["result"] == "inconclusive"  # a run reading the action alone has no coherent verdict
    proxy = {"coherent_family": {"verdict": E14.COHERENT_HOLM}, "dial_proxy": True}
    assert E14.gate_d_rule(proxy, {"coherent_family": {"verdict": E14.COHERENT_HOLM}})["result"] == "inconclusive"
    assert set(E14.GATE_D_RESULTS) >= {v["result"] for v in d.values()}


def test_gate_d_reads_no_dial_replicated_under_its_own_label_and_edit_too_local_as_inconclusive(tmp_path):
    """Gate D (2026-12-12): "no dial" in both models reads "no dial replicated", never "same split replicated"; the
    same split (also tasks A / B's distribution miss and not-specific readings) reads "same split replicated"; "no
    dial" against a split is "not replicated"; "edit too local for <view>" says the test could not reach a view, so it
    is never conclusive. Splits stay out of Holm (only coherent enters it) and the claim line (S3 / S5 relabels) rides
    beside the reading in note.md."""

    def run(verdict: str) -> dict[str, Any]:
        return {"coherent": verdict}

    nd, local = analysis.NO_DIAL, analysis.EDIT_TOO_LOCAL.format(views="p_commit")
    spec = analysis.NOT_SPECIFIC.format(views="p_answer")
    assert E14.gate_d_rule(run(nd), run(nd))["result"] == E14.NO_DIAL_REPLICATED
    assert E14.gate_d_rule(run(analysis.REPORT_ONLY), run(analysis.REPORT_ONLY))["result"] == E14.SAME_SPLIT
    assert E14.gate_d_rule(run(analysis.DISTRIBUTION_MISS), run(analysis.DISTRIBUTION_MISS))["result"] == E14.SAME_SPLIT
    assert E14.gate_d_rule(run(spec), run(spec))["result"] == E14.SAME_SPLIT
    assert E14.gate_d_rule(run(nd), run(analysis.ACTION_ONLY))["result"] == "not replicated"
    assert E14.gate_d_rule(run(local), run(local))["result"] == "inconclusive"
    assert E14.gate_d_rule(run(local), run(nd))["result"] == "inconclusive"
    q, g = "qwen3.8-27b", "nanbeige4.3-33b"
    runs = {}
    for model, p in ((q, 0.9), (g, 0.95)):
        s = _summary(_cmp("line enough", 0.001), dial={"2": analysis.MISSES})
        s["dial"].update(_coherent(nd, p))
        s["dial"]["coherent"]["claim"] = {"text": f"{nd} [L read as {analysis.FAILURE_TOKEN_DENSITY}: screen S3]"}
        runs[f"failure/{model}"] = _write(tmp_path / model, s)
    out = _main(tmp_path, runs, {"reference": q, "replica": g})
    summ = out["summary"]
    assert summ["gate_D"]["failure"]["result"] == E14.NO_DIAL_REPLICATED
    assert {r["verdict"] for r in summ["holm_coherent"].values()} == {nd}  # a non-coherent reading stays as it is
    assert f"| failure/{q} | {nd} [L read as {analysis.FAILURE_TOKEN_DENSITY}: screen S3] |" in out["note"]
    assert E14.NO_DIAL_REPLICATED in summ["gate_D_rule"] and "edit too local" in summ["gate_D_rule"]
