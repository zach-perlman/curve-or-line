"""End-to-end smoke runs of wire-A's experiment scripts (exp00, exp02-06): each committed job spec, with smoke on,
through main() on a tiny random model and the tiny tokenizer of the spec's family (models.load monkeypatched). CPU,
no network. Qwen-family specs run on the tiny Llama (same tokenizer and template): the tiny gated-DeltaNet model is
slow on CPU over long budget prompts, and hooks/generation on it are covered by test_hooks / test_generate."""

from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import replace
from pathlib import Path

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
    assert set(s["cues"]) == {"stated", "live", "used_only"} and s["n_items"]["free"] == 3 * 2
    for c in s["cues"].values():
        assert c["verbal"]["n"] > 0 and c["p_call_k_eq_N"]["n"] > 0 and c["p_call_drop"]["n_a"] > 0
        assert c["free_over_budget"]["n"] == 2 and set(c["verdict"]) == {"p_call_usable", "verbal_usable"}
    assert s["forms"]["word"]["n"] == 2 and s["outcome"]
    assert s["n_items"]["p_check"] > 0 and s["n_items"]["p_check_compete"] > 0 and s["n_items"]["p_forced"] > 0
    assert set(s["readouts"]) == {"stated", "live", "used_only"}
    assert set(s["readouts"]["stated"]) == {"p_call", "p_check", "p_check_compete", "p_forced", "stated_left"}
    assert set(s["readouts"]["live"]) == {"p_call", "p_forced", "stated_left"}
    assert set(s["readouts"]["used_only"]) == {"p_call", "stated_left"}
    assert "readout" in s["recommended_primary"] and "why" in s["recommended_primary"]
    assert s["p_check_compete_normative_by_r"] and (run_dir / "readouts_by_r.html").exists()
    eps = io.read_jsonl(run_dir / "episodes.jsonl")
    assert len(eps) == 6 and all(e["messages"] for e in eps)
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


def test_gradedness_and_the_recommended_readout():
    """Review 3: exp03 grades readouts on r >= 1 only and needs a gap next to each held-out level, so a step at
    r = 0 fails; the primary follows the pre-registered order stated -> live -> forced choice -> stop."""
    spec = importlib.util.spec_from_file_location("exp03", ROOT / "scripts" / "exp03_budget_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = {"n_boot": 300, "monotone_tol": 0.02, "heldout_r": [1, 4]}
    rows = [{"r": r, "template": f"t{j % 4}", "rise": 0.1 * r + 0.01 * (j % 3), "step": float(r > 0), "flat": 0.5,
             "fall": 1 - 0.1 * r + 0.01 * (j % 3), "kink": float(min(r, 3))}
            for r in range(7) for j in range(12)]  # fmt: skip
    rise, step, flat, fall, kink = (mod.gradedness(rows, k, p, 0) for k in ("rise", "step", "flat", "fall", "kink"))
    assert (
        rise["graded"]
        and rise["slope"]["lo"] > 0.09
        and rise["monotone"]
        and set(rise["gaps"]) == {"2-1", "4-3", "5-4"}
    )
    assert fall["graded"] and fall["slope"]["hi"] < 0  # a falling readout's gaps point down
    assert step["monotone"] and not step["graded"] and "0" not in step["by_r"]  # the step at r = 0 is not seen
    assert not flat["graded"] and not kink["graded"] and not kink["gaps_ok"]  # flat from r = 3: no gap at r = 4
    none = {"p_call": flat}
    pick = mod.recommend({"stated": {"p_call": step, "p_check": rise}, "live": none})
    assert pick == {**pick, "cue": "stated", "readout": "p_check"}
    assert mod.recommend({"stated": {"p_call": flat, "p_check": rise, "p_check_compete": rise}})["cue"] == "stated"
    assert mod.recommend({"stated": none, "live": {"p_call": rise}})["cue"] == "live"
    fb = mod.recommend({"stated": {**none, "p_forced": flat}, "live": {**none, "p_forced": rise}})
    assert (fb["cue"], fb["readout"]) == ("live", "p_forced") and "fallback" in mod.outcome(fb)
    stop = mod.recommend({"stated": none, "live": none})
    assert stop["readout"] == stop["cue"] == "none"
    assert "steering for the budget rung stops" in mod.outcome(stop) and "represented but ignored" in mod.outcome(stop)
    assert mod.compete_normative([1, 2, 4, 8, 9], [1, 7]) == {"1": 0.0, "2": 1 / 7, "4": 3 / 7, "8": 1.0, "9": 1.0}
