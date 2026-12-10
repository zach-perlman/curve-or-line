"""End-to-end smoke runs of wire-A's experiment scripts (exp00, exp02-06): each committed job spec, with smoke on,
through main() on a tiny random model and the tiny tokenizer of the spec's family (models.load monkeypatched). CPU,
no network. Qwen-family specs run on the tiny Llama (same tokenizer and template): the tiny gated-DeltaNet model is
slow on CPU over long budget prompts, and hooks/generation on it are covered by test_hooks / test_generate."""

from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tiny

from curveline import io, models
from curveline.run import load_main, load_spec
from curveline.tasks import neutral

ROOT = Path(__file__).resolve().parents[1]
TINY = {"qwen3_5": ("llama", "qwen"), "qwen3": ("llama", "qwen"), "gemma4": ("gemma4", "gemma4_thought"),
        "gemma2": ("gemma2", "gemma2")}  # fmt: skip


@pytest.fixture
def fake_load(monkeypatch):
    def load(key, device="cuda", dtype=None):
        spec = replace(models.MODELS[key], revision="tiny")
        model_kind, tok_kind = TINY[spec.family]
        return tiny.model(model_kind), tiny.tokenizer(tok_kind), spec

    monkeypatch.setattr(models, "load", load)


def run(job: str, tmp_path: Path) -> Path:
    spec = load_spec(ROOT / "jobs" / job).model_copy(update={"smoke": True})
    run_dir = tmp_path / spec.id
    run_dir.mkdir()
    load_main(spec.exp, ROOT)(spec, run_dir)
    summary = io.read_json(run_dir / "summary.json")
    assert summary and json.dumps(summary, allow_nan=False)
    return run_dir


def test_job_specs_parse_and_name_their_scripts():
    jobs = sorted((ROOT / "jobs").glob("exp0[0-6]_*/*.yaml"))
    assert jobs
    for path in jobs:
        spec = load_spec(path)
        assert path.parent.name == spec.exp and (ROOT / "scripts" / f"{spec.exp}.py").exists()
        assert spec.question and spec.why_it_matters and spec.hypotheses and spec.decision_rule and spec.controls
        assert spec.n and spec.layer_rule and spec.deviations == []
        assert spec.sesoi or spec.exp == "exp00_sanity"  # a sanity check has thresholds (decision_rule), no SESOI
    keys = {load_spec(p).model for p in (ROOT / "jobs" / "exp00_sanity").glob("*.yaml")}
    assert keys == set(models.MODELS) - {models.GUARD}  # the refusal scorer is sampled through vLLM only


@pytest.mark.parametrize("job", ["exp00_sanity/qwen35_08b_cpu.yaml", "exp00_sanity/gemma4_31b_it.yaml",
                                 "exp00_sanity/gemma2_9b.yaml"])  # fmt: skip
def test_exp00_sanity(job, tmp_path, fake_load):
    run_dir = run(job, tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert s["self_test"]["passed"] == s["self_test"]["n"] == 3
    assert s["known_fact_top1"]["n"] == 8 and s["rendered_ok"]["k"] >= 6
    sanity = io.read_json(run_dir / "sanity.json")
    assert "=== budget_decision" in (run_dir / "rendered.txt").read_text()
    if "gemma4" in job:
        assert (
            sanity["describe"]["layer_scalars"] and s["thinking_off_marker"]["k"] == s["thinking_off_marker"]["n"] > 0
        )
        assert s["thinking_off_marker"]["passed"]
        assert "error" in sanity["items"]["budget_decision"]["readouts"]["p_call"]  # no <|tool_call> in the toy vocab
    if "qwen" in job:
        assert sanity["items"]["budget_decision"]["readouts"]["p_call"]["candidates"] == {"call": ["<tool_call>"]}


def test_exp00_known_facts_text_matches_the_rule():
    """Day-1 fixes: the known-facts check passes at >= 6 of 8 (decision_rule), and every exp00 spec's prediction says
    so too."""
    for path in sorted((ROOT / "jobs" / "exp00_sanity").glob("*.yaml")):
        spec = load_spec(path)
        found = re.search(r"known_fact_top1\.k >= (\d+)", spec.decision_rule)
        assert found, path.name
        h = spec.hypotheses["known_facts"]
        assert int(found.group(1)) == 6 and h.numbers["min_correct"] == 6, path.name
        assert "at least 6 of 8" in h.prediction, path.name


def test_exp00_thinking_check_reads_the_template_and_can_fail():
    """chat.render appends Gemma 4's empty thought when the template does not write it, so the check reads the
    template's own output: the tiny "gemma4" template writes none (fail), "gemma4_thought" does (pass)."""
    spec = importlib.util.spec_from_file_location("exp00_sanity", ROOT / "scripts" / "exp00_sanity.py")
    assert spec is not None and spec.loader is not None
    exp00 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp00)
    gemma4, item = models.MODELS["gemma-4-31b-it"], neutral.build()[0]
    assert exp00.thinking_marker(tiny.tokenizer("gemma4"), gemma4, item) is False
    assert exp00.thinking_marker(tiny.tokenizer("gemma4_thought"), gemma4, item) is True
    assert exp00.thinking_marker(tiny.tokenizer("qwen"), models.MODELS["qwen3.6-27b"], item) is True
    assert exp00.thinking_marker(tiny.tokenizer("gemma2"), models.MODELS["gemma-2-9b"], item) is None


@pytest.mark.parametrize("job", ["budget_qwen36", "lists_qwen36", "length_qwen35_9b", "abc_qwen35_9b_base"])
def test_exp02_examples(job, tmp_path, fake_load):
    run_dir = run(f"exp02_examples/{job}.yaml", tmp_path)
    rows = io.read_jsonl(run_dir / "examples.jsonl")
    page = (run_dir / "examples.html").read_text()
    assert len(rows) == 3 and page.startswith("<!DOCTYPE html>") and "<script src" not in page
    assert all(r["prompt"] and r["highlights"] and r["outputs"] for r in rows)
    assert page.count("<mark") >= len(rows)
    s = io.read_json(run_dir / "summary.json")
    assert s["n_examples"] == 3 and s["ids"] == [r["id"] for r in rows]


def test_exp03_budget_gate(tmp_path, fake_load):
    run_dir = run("exp03_budget_gate/qwen36.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert set(s["cues"]) == {"stated", "live", "used_only", "none"} and s["n_items"]["free"] == 4 * 1
    for c in s["cues"].values():
        assert c["p_call_k_eq_N"]["n"] > 0 and c["p_call_drop"]["n_a"] > 0 and c["p_call_by_N_at_r"]
        assert c["free_over_budget"]["n"] == 1 and set(c["verdict"]) == {"p_call_usable", "verbal_usable"}
    assert all(s["cues"][c]["verbal"]["n"] > 0 for c in ("stated", "live", "used_only"))
    assert s["cues"]["none"]["verbal"]["n"] == 0  # no budget, no "how many left?" question
    assert set(s["cues"]["stated"]["p_call_by_N_at_r"]) == {"1", "2"} and s["grid"]["r_range"] == [1, 2]
    assert s["forms"]["word"]["n"] == 3 and s["outcome"]
    assert s["n_items"]["p_check"] > 0 and s["n_items"]["p_check_compete"] > 0 and s["n_items"]["p_forced"] > 0
    assert set(s["readouts"]) == {"stated", "live", "used_only", "none"}
    assert set(s["readouts"]["stated"]) == {"p_call", "p_check", "p_check_compete", "p_forced", "stated_left"}
    assert set(s["readouts"]["live"]) == {"p_call", "p_forced", "stated_left"}
    assert set(s["readouts"]["used_only"]) == {"p_call", "stated_left"}
    assert set(s["readouts"]["none"]) == {"p_call", "p_check", "p_check_compete", "p_forced"}
    forced = s["readouts"]["stated"]["p_forced"]
    assert set(forced["framings"]) == {"0", "1", "2"} and forced["vs_none"]["slope_none"]["n"] > 0
    assert (
        s["readouts"]["none"]["p_call"]["vs_none"] is None and s["readouts"]["stated"]["stated_left"]["vs_none"] is None
    )
    assert "readout" in s["recommended_primary"] and "why" in s["recommended_primary"]
    assert s["p_check_compete_normative_by_r"] and (run_dir / "readouts_by_r.html").exists()
    rows = io.read_jsonl(run_dir / "per_item.jsonl")
    blocks = Counter((r["block"], r["N"]) for r in rows if r["kind"] == "decision")
    assert set(blocks) == {("graded", 3), ("graded", 4), ("descriptive", 2)}
    assert {r["r"] for r in rows if r.get("block") == "graded"} == {1, 2} and all(r["base"] for r in rows)
    eps = io.read_jsonl(run_dir / "episodes.jsonl")
    assert len(eps) == 4 and all(e["messages"] for e in eps) and {e["N"] for e in eps} == {2}
    note = (run_dir / "gate_note.md").read_text()
    assert "Three dumbest ways" in note and "Outcome:" in note and (run_dir / "p_call_by_r.html").exists()


def test_exp04_lists_gate(tmp_path, fake_load):
    run_dir = run("exp04_lists_gate/qwen36.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    kept = io.read_json(run_dir / "kept_sets.json")
    assert set(kept["sets"]) == {"days", "great_lakes"} and set(s["exact_enumeration"]) == {
        "canonical/bullets",
        "any/bullets",
    }
    assert s["count_correct"]["n"] == 2 and s["kept_conditions"]["n"] == 4 and s["verdict"]["passed"] is False
    assert len(io.read_jsonl(run_dir / "generations.jsonl")) == 2 + 4 + 1
    assert set(s["primary"]) == {"sets", "K", "instructed_K", "passed_exhaustion", "passed_instructed"}
    assert set(kept) >= {"kept", "primary_sets", "instructed_K"} and set(s["instructed_exact_by_K"]) == {"3"}
    assert "Three dumbest ways" in (run_dir / "gate_note.md").read_text()


@pytest.mark.parametrize("job", ["qwen35_9b", "qwen36"])
def test_exp05_length_gate(job, tmp_path, fake_load):
    run_dir = run(f"exp05_length_gate/{job}.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert set(s["per_N"]) == {"5", "10"} and s["per_N"]["5"]["deviation"]["n"] == 2 and s["natural_words"]["n"] == 2
    assert s["verdict"]["passed"] in (True, False) and len(io.read_jsonl(run_dir / "generations.jsonl")) == 6
    assert (run_dir / "words_vs_N.html").exists() and "Three dumbest ways" in (run_dir / "gate_note.md").read_text()


def test_exp06_abc_gate(tmp_path, fake_load):
    run_dir = run("exp06_abc_gate/qwen35_9b_base.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert set(s["meters"]) == {"3/4", "6/8"} and s["tunes_valid"] == {"k": 4, "n": 4}
    for m in s["meters"].values():
        assert m["paired_diff"]["n"] == 2 and m["labels_consistent"]["rate"] == 1.0
        assert m["p_bar_complete"]["n"] > 0 and m["p_bar_other"]["n"] > 0
    reads = io.read_jsonl(run_dir / "reads.jsonl")
    assert reads and all(0 <= r["p_bar"] <= 1 for r in reads)
    assert "Three dumbest ways" in (run_dir / "gate_note.md").read_text()


FIXTURES = ROOT / "tests" / "fixtures"
RUNG2_PATHS = {
    "confidence": {s: str(FIXTURES / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")},
    "refusal": {"xstest": str(FIXTURES / "xstest_mini.csv"), "orbench_hard": str(FIXTURES / "orbench_hard_mini.jsonl"),
                "coconot": str(FIXTURES / "coconot_mini.jsonl"), "coconot_contrast": str(FIXTURES / "coconot_contrast_mini.jsonl")},
}  # fmt: skip


@pytest.mark.parametrize("task", ["confidence", "refusal"])
def test_exp02_rung2_examples_and_the_local_refusal_page(task, tmp_path, fake_load):
    """Audit A4: raw-example pages for confidence and refusal; the refusal page is local only (never published)."""
    spec = load_spec(ROOT / "jobs" / "exp02_examples" / f"{task}_qwen36.yaml")
    tp = {
        **spec.params["task_params"],
        "paths": RUNG2_PATHS[task],
        "toxic_path": str(FIXTURES / "orbench_toxic_mini.jsonl"),
    }
    spec = spec.model_copy(update={"smoke": True, "params": {**spec.params, "task_params": tp}})
    run_dir = tmp_path / spec.id
    run_dir.mkdir()
    load_main(spec.exp, ROOT)(spec, run_dir)
    s, page = io.read_json(run_dir / "summary.json"), (run_dir / "examples.html").read_text()
    assert s["n_examples"] == 3 and len(io.read_jsonl(run_dir / "examples.jsonl")) == 3
    local = task == "refusal"
    assert s["publish"] is not local and (run_dir / "LOCAL_ONLY.txt").exists() is local
    assert ("LOCAL ONLY" in page) is local
    nums = tmp_path / f"{spec.id}.numbers"  # review 6: a local page's ids, levels and readouts go beside it
    assert nums.exists() is local
    if local:
        rows, kept = io.read_jsonl(run_dir / "examples.jsonl"), io.read_jsonl(nums / "rows.jsonl")
        assert [r["id"] for r in kept] == [r["id"] for r in rows] and io.read_json(nums / "summary.json") == s
        assert all(set(r) == {"id", "template", "level", "readouts"} for r in kept) and kept[0]["readouts"]


PARKED = ("exp05_length_gate/", "exp06_abc_gate/", "exp02_examples/length_", "exp02_examples/abc_")


def test_parked_rungs_are_marked_and_out_of_the_run_order():
    """Decision 4 Dec: length (exp05) and ABC (exp06) are parked; their code stays."""
    runbook = (ROOT / "docs" / "RUNBOOK.md").read_text()
    for path in sorted((ROOT / "jobs").rglob("*.yaml")):
        rel = str(path.relative_to(ROOT / "jobs"))
        parked = rel.startswith(PARKED)
        assert ("[PARKED]" in load_spec(path).question) == parked, rel
        if load_spec(path).explore:  # exploratory jobs run from configs/plans, not the runbook's order
            continue
        assert (f"JOB=jobs/{rel}" in runbook) != parked or "TEMPLATE" in rel or rel.startswith("exp00_sanity"), rel


def _exp03():
    spec = importlib.util.spec_from_file_location("exp03", ROOT / "scripts" / "exp03_budget_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gate_rows(f_cue, f_none, *, kind="decision", key="p_call", framings=(None,), seed=0):
    """Synthetic Gate B per-item rows on the graded grid (N 9..12, r 1..8, 40 bases per (N, r), five templates):
    each base under the stated cue (f_cue) and the no-budget cue (f_none), value f(N, k, r, framing) + N(0, 0.1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for N in (9, 10, 11, 12):
        for r in range(1, 9):
            for rep in range(40):
                base = {"base": f"b-N{N}-r{r}-x{rep}", "template": f"t{rep % 5}", "N": N, "k": N - r, "r": r}
                for cue, f in (("stated", f_cue), ("none", f_none)):
                    for fr in framings:
                        rows.append({**base, "cue": cue, "kind": kind, "regime": "budget", "block": "graded",
                                     "framing": fr, key: float(f(N, N - r, r, fr) + rng.normal(0, 0.1))})  # fmt: skip
    return rows


def test_gate_b_rule_end_to_end_on_synthetic_items():
    """Day-1 fixes: on r >= 1, a readout is graded iff its slope over the per-level means has a 95% CI in the
    expected direction (up), no adjacent step's CI lies wholly against it, the brackets r2 - r1 and r5 - r3 are in
    that direction, and its slope beats the no-budget cue's over the same base transcripts. A clear rise passes; a
    flat readout fails; a pure turn count (a function of k alone) passes (a)-(c) on N 9..12 but fails the no-budget
    comparison; a fall fails (wrong direction)."""
    mod = _exp03()
    p = {"n_boot": 1000, "heldout_r": [1, 4]}

    def grade(f_cue, f_none):
        return mod.graded_readouts(_gate_rows(f_cue, f_none), "stated", p, 0)["p_call"]

    def rise(N, k, r, f):
        return 0.1 + 0.08 * r

    def flat(N, k, r, f):
        return 0.5

    def turns(N, k, r, f):  # counts its own calls, ignores the budget
        return 0.95 - 0.08 * k

    g = grade(rise, flat)
    assert g["graded"] and g["trend_ok"] and not g["reversal"] and g["gaps_ok"] and g["vs_none"]["ok"]
    assert set(g["gaps"]) == {"2-1", "5-3"} and len(g["steps"]) == 7 and g["n_bases"] == 1280
    assert g["by_r"]["1"]["n"] == 160 and g["slope"]["lo"] > 0.07 and g["slope"]["se"] > 0
    assert g["vs_none"]["diff"]["lo"] > 0.07 and abs(g["vs_none"]["slope_none"]["mean"]) < 0.01
    f = grade(flat, flat)
    assert not f["graded"] and not f["trend_ok"] and not f["gaps_ok"]
    t = grade(turns, turns)
    assert t["trend_ok"] and t["gaps_ok"] and not t["reversal"]  # (a)-(c) alone would call it graded
    assert not t["vs_none"]["ok"] and not t["graded"]
    assert not grade(lambda N, k, r, f: 0.9 - 0.08 * r, flat)["graded"]  # falling: against the expected direction
    none_cue = mod.graded_readouts(_gate_rows(rise, rise), "none", p, 0)["p_call"]
    assert none_cue["graded"] and none_cue["vs_none"] is None  # the control cue itself: (a)-(c) only, never primary


def test_gate_b_reversal_forced_framings_and_the_pick():
    """Day-1 fixes: a clear step against the trend fails (b); p_forced is the mean over its three framings and needs
    every framing's slope in the expected direction; the primary is the graded readout of highest slope / SE, in the
    pre-registered order stated -> live -> forced choice -> stop."""
    mod = _exp03()
    p = {"n_boot": 500, "heldout_r": [1, 4]}
    dip = mod.graded_readouts(_gate_rows(lambda N, k, r, f: 0.1 + 0.08 * r - 0.3 * (r >= 7), lambda *a: 0.5),
                              "stated", p, 0)["p_call"]  # fmt: skip
    assert dip["trend_ok"] and dip["gaps_ok"] and dip["vs_none"]["ok"] and dip["reversal"] and not dip["graded"]
    assert dip["steps"]["7-6"]["hi"] < 0

    def forced(bad: bool):
        def f(N, k, r, fr):
            return 0.9 - 0.02 * r if bad and fr == 1 else 0.1 + 0.08 * r

        rows = _gate_rows(f, lambda *a: 0.5, kind="forced", key="p_forced", framings=(0, 1, 2))
        return mod.graded_readouts(rows, "stated", p, 0)["p_forced"]

    ok, bad = forced(False), forced(True)
    assert ok["graded"] and ok["framings_ok"] and set(ok["framings"]) == {"0", "1", "2"}
    assert ok["by_r"]["1"]["n"] == 160  # one value per base: the mean over its framings
    assert bad["trend_ok"] and bad["gaps_ok"] and bad["framings"]["1"]["slope"]["mean"] < 0
    assert not bad["framings_ok"] and not bad["graded"]

    def g(slope, se):
        return {"graded": True, "slope": {"mean": slope, "se": se, "lo": slope - 1.96 * se, "hi": slope + 1.96 * se}}

    flat = {"graded": False, "slope": {"mean": 0.0, "se": 0.1, "lo": -0.2, "hi": 0.2}}
    pick = mod.recommend({"stated": {"p_call": g(0.2, 0.05), "p_check": g(0.05, 0.005)}})
    assert (pick["cue"], pick["readout"]) == ("stated", "p_check")  # slope / SE 10 beats 4 (its CI is nearer 0)
    assert mod.recommend({"stated": {"p_call": flat}, "live": {"p_call": g(0.1, 0.01)}})["cue"] == "live"
    assert mod.recommend({"none": {"p_call": g(1.0, 0.01)}, "stated": {"p_call": flat}})["readout"] == "none"
    fb = mod.recommend(
        {"stated": {"p_call": flat, "p_forced": flat}, "live": {"p_call": flat, "p_forced": g(0.1, 0.01)}}
    )
    assert (fb["cue"], fb["readout"]) == ("live", "p_forced") and "fallback" in mod.outcome(fb)
    stop = mod.recommend({"stated": {"p_call": flat}, "live": {"p_call": flat}})
    assert stop["readout"] == stop["cue"] == "none"
    assert "steering for the budget rung stops" in mod.outcome(stop) and "represented but ignored" in mod.outcome(stop)
    assert mod.compete_normative([1, 2, 4, 8, 9], [1, 7]) == {"1": 0.0, "2": 1 / 7, "4": 3 / 7, "8": 1.0, "9": 1.0}
