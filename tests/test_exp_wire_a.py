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

from curveline import chat, io, models, prompts
from curveline.run import load_main, load_spec, proposed_keys
from curveline.tasks import budget, neutral

ROOT = Path(__file__).resolve().parents[1]
# Gemma 2: "gemma2_base", no chat template, as google/gemma-2-9b ships none
TINY = {"qwen3_5": ("llama", "qwen"), "qwen3": ("llama", "qwen"), "gemma4": ("gemma4", "gemma4_thought"),
        "gemma2": ("gemma2", "gemma2_base")}  # fmt: skip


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
        assert spec.n and spec.layer_rule
        if spec.exp == "exp03_budget_gate":  # Gate B's rule is approved as written
            assert proposed_keys(path.read_text()) == []
            notes = [(str(d.date), d.note) for d in spec.deviations]
            assert notes[:2] == [
                ("2026-12-10", "decision rule approved by Zach as written"),
                ("2026-12-12", "Gate B amended by Zach: scan-or-submit design, live cue primary")]  # fmt: skip
            # (f), descriptive fixes, model change, ev_follow, the compete design with sign-agnostic gradedness
            assert [d for d, _ in notes[2:]] == ["2026-12-12"] * 5
            approved = [n for _, n in notes[2:4] + notes[5:]]  # notes[4]: the model change (Zach's decision)
            assert all(n.startswith("before any run") and n.endswith("by Zach, 2026-12-12") for n in approved)
            assert notes[4][1].startswith("before any run: the primary model changed from Qwen3.6-27B to Qwen3.8-27B")
        elif spec.exp == "exp01_known_curves":  # the months grid fix, written before any months data
            assert all("before any months data" in d.note for d in spec.deviations)
        else:
            assert spec.deviations == []
        assert spec.sesoi or spec.exp == "exp00_sanity"  # a sanity check has thresholds (decision_rule), no SESOI
    keys = {load_spec(p).model for p in (ROOT / "jobs" / "exp00_sanity").glob("*.yaml")}
    # the refusal scorers are never sanity-checked (sampled through vLLM / read for harm levels only); Qwen3.6-27B (day-1 comparison) and Qwen4-35B-A3B (the next model)
    # are registered but in no plan
    assert keys == set(models.MODELS) - {models.GUARD, models.GUARD_4B, "qwen3.6-27b", "qwen4-35b-a3b"}


@pytest.mark.parametrize("job", ["exp00_sanity/qwen35_08b_cpu.yaml", "exp00_sanity/gemma4_31b_it.yaml",
                                 "exp00_sanity/gemma2_9b.yaml"])  # fmt: skip
def test_exp00_sanity(job, tmp_path, fake_load):
    run_dir = run(job, tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert s["self_test"]["passed"] == s["self_test"]["n"] == 3
    assert s["known_fact_top1"]["n"] == 8
    sanity = io.read_json(run_dir / "sanity.json")
    assert "=== budget_decision" in (run_dir / "rendered.txt").read_text()
    if "gemma2" in job:  # a base tokenizer without a chat template: raw items render, chat items are n/a
        raw = {"linepos", "abc", "months_raw"}
        assert set(s["rendered_ok"]["not_applicable"]) == set(sanity["items"]) - raw
        assert s["rendered_ok"]["k"] == s["rendered_ok"]["n"] == 3 and s["thinking_off_marker"]["passed"] is None
        assert all("error" not in sanity["items"][t] and sanity["items"][t]["n_tokens"] > 0 for t in raw)
    else:
        assert s["rendered_ok"]["k"] >= 6 and s["rendered_ok"]["not_applicable"] == []
    if "gemma4" in job:
        assert (
            sanity["describe"]["layer_scalars"] and s["thinking_off_marker"]["k"] == s["thinking_off_marker"]["n"] > 0
        )
        assert s["thinking_off_marker"]["passed"]
        assert "error" in sanity["items"]["budget_decision"]["readouts"]["p_call"]  # no <|tool_call> in the toy vocab
    if "qwen" in job:
        assert sanity["items"]["budget_decision"]["readouts"]["p_call"]["candidates"] == {"call": ["<tool_call>"]}


def test_exp00_known_facts_text_matches_the_rule():
    """The known-facts check passes at >= 6 of 8 (decision_rule), and every exp00 spec's prediction says so too."""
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
    assert exp00.thinking_marker(tiny.tokenizer("qwen"), models.MODELS["qwen3.8-27b"], item) is True
    assert exp00.thinking_marker(tiny.tokenizer("gemma2"), models.MODELS["gemma-2-9b"], item) is None


def test_exp00_base_tokenizer_without_chat_template():
    """google/gemma-2-9b ships no chat template: the self-test prompts are the neutral user texts as raw text with one
    BOS, chat items are n/a (not an apply_chat_template error), and raw items render as they are."""
    spec = importlib.util.spec_from_file_location("exp00_sanity", ROOT / "scripts" / "exp00_sanity.py")
    assert spec is not None and spec.loader is not None
    exp00 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp00)
    tok, gemma2 = tiny.tokenizer("gemma2_base"), models.MODELS["gemma-2-9b"]
    assert tok.chat_template is None and not chat.has_template(tok) and chat.has_template(tiny.tokenizer("gemma2"))
    with pytest.raises(ValueError, match="chat_template"):
        chat.render(tok, gemma2, neutral.build()[0])  # what exp00 hit on the H200
    for it, raw in zip(prompts.neutral_items(gemma2)[:3], neutral.build()[:3], strict=True):
        ids = chat.encode(tok, gemma2, chat.render(tok, gemma2, it))
        assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        assert tok.decode(ids[1:]) == raw.msgs[0]["content"]
    items = exp00.sample_items()
    assert exp00.not_applicable(tok, gemma2, items["budget_decision"])
    assert exp00.not_applicable(tok, gemma2, items["months_raw"]) is None
    assert exp00.not_applicable(tiny.tokenizer("qwen"), models.MODELS["qwen3-8b-base"], items["neutral"]) is None


@pytest.mark.parametrize("job", ["budget_qwen38", "lists_qwen38", "length_qwen35_9b", "abc_qwen35_9b_base"])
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
    run_dir = run("exp03_budget_gate/qwen38.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    free_cues = {"stated", "live", "used_only", "none"}
    assert set(s["cues"]) == free_cues | {"live_word", "stop_only"} and s["n_items"]["free"] == 4 * 1
    for name, c in s["cues"].items():
        assert c["p_call_k_eq_N"]["n"] > 0 and c["p_call_drop"]["n_a"] > 0 and c["p_call_by_N_at_r"]
        assert c["free_over_budget"]["n"] == (name in free_cues)
        assert set(c["verdict"]) == {"p_call_usable", "verbal_usable"}
    assert all(s["cues"][c]["verbal"]["n"] > 0 for c in ("stated", "live", "live_word", "used_only"))
    assert s["cues"]["none"]["verbal"]["n"] == s["cues"]["stop_only"]["verbal"]["n"] == 0  # no budget: no question
    assert set(s["cues"]["stated"]["p_call_by_N_at_r"]) == {"1", "2"} and s["grid"]["r_range"] == [1, 2]
    assert s["forms"]["word"]["n"] == 3 and s["outcome"] and s["heldout_r"] == [2, 5]
    assert s["n_items"]["p_check"] > 0 and s["n_items"]["p_check_compete"] > 0 and s["n_items"]["p_forced"] > 0
    assert set(s["readouts"]) == set(s["cues"])
    design = {"p_check_compete", "p_verify_compete"}  # the design named in the spec (compete): its rows read both
    assert s["design"] == {"design": "compete", "source": "spec"}
    assert set(s["readouts"]["stated"]) == {"p_call", "p_check", "p_forced", "stated_left", *design}
    assert set(s["readouts"]["live"]) == {"p_call", "p_forced", "stated_left", *design}
    assert set(s["readouts"]["live_word"]) == set(s["readouts"]["used_only"]) == {"p_call", "stated_left", *design}
    assert set(s["readouts"]["none"]) == set(s["readouts"]["stop_only"]) == {"p_call", "p_check", "p_forced", *design}
    # the compete grid is the design's (design_per_cell 1 per (N, k) in the smoke, every cue, archive template)
    assert s["n_items"]["p_check_compete"] == 6 * 2 * 2 * 1 and "p_scan" not in s["n_items"]
    assert s["design_choice"] is None and s["n_items"]["samples"] == 0 and set(s["designs"]) == {"compete"}
    sc = s["designs"]["compete"]
    assert (
        set(sc["cues"]) == set(s["cues"]) and sc["readout"] == "p_verify_compete" and len(sc["population_curve"]) == 8
    )
    assert set(sc["cues"]["live"]) >= {"by_r", "rational_by_r", "agreement", "ev_follow", "mid_share", "direction"}
    assert sc["cues"]["live"]["ev_follow"]["ok"] is None  # n/a: compete has no threshold variable
    assert s["recommended_primary"]["design"] == "compete"
    assert all(g["direction"] in (1, -1) for gs in s["readouts"].values() for g in gs.values() if "slope" in g)
    forced = s["readouts"]["stated"]["p_forced"]
    assert set(forced["framings"]) == {"0", "1", "2"} and set(forced["vs_controls"]) == {"none", "stop_only"}
    assert forced["vs_controls"]["stop_only"]["slope_control"]["n"] > 0 and forced["by_template"]
    assert s["readouts"]["none"]["p_call"]["vs_controls"] is None
    assert s["readouts"]["stated"]["stated_left"]["vs_controls"] is None
    assert set(s["readouts"]["stated"]["p_call"]["gaps"]) == {"3-1", "6-4"}  # smoke r 1..2: both missing, not graded
    assert "readout" in s["recommended_primary"] and "why" in s["recommended_primary"]
    assert s["p_check_compete_normative_by_r"] and (run_dir / "readouts_by_r.html").exists()
    assert "stated.p_call" in s["dial_power"]["readouts"] and s["dial_power"]["order"] == []  # smoke: one train level
    rows = io.read_jsonl(run_dir / "per_item.jsonl")
    blocks = Counter((r["block"], r["N"]) for r in rows if r["kind"] == "decision")
    assert set(blocks) == {("graded", 3), ("graded", 4), ("descriptive", 2), ("free", 2)}
    assert {r["r"] for r in rows if r.get("block") == "graded"} == {1, 2} and all(r["base"] for r in rows)
    assert any(r["template"].startswith("multihop:") for r in rows if r.get("block") == "graded")  # the harvest's mix
    eps = io.read_jsonl(run_dir / "episodes.jsonl")
    assert len(eps) == 4 and all(e["messages"] for e in eps) and {e["N"] for e in eps} == {2}
    note = (run_dir / "gate_note.md").read_text()
    assert "Three dumbest ways" in note and "Outcome:" in note and (run_dir / "p_call_by_r.html").exists()


def test_free_episodes_are_exactly_the_specified_n():
    """The free episodes of exp03 come from gate_items' free block, free_per_N per (free cue, descriptive N); the
    descriptive block alone has only per_cell_descriptive (10) chains at k = free_k, half of free_per_N (20)."""
    from curveline.tasks import budget

    mod = _exp03()
    p = {**mod.DEFAULTS, "N": [9], "per_cell": 1, "multihop_per_cell": 0, "check_per_cell": 0, "compete_per_cell": 0}
    items = budget.gate_items({"N_main": p["N"], "r_range": p["r_range"], "per_cell": p["per_cell"],
                               "N_descriptive": p["N_descriptive"], "per_cell_descriptive": p["per_cell_descriptive"],
                               "per_cell_task": p["per_cell_task"], "cues": p["cues"], "forms": [], "pad": False,
                               "free_k": p["free_k"], "free_per_N": p["free_per_N"], "free_cues": p["free_cues"],
                               "readouts": ["decision"]}, 0)  # fmt: skip
    free = mod.free_items(items, p)
    assert len(free) == 4 * 2 * 20 == len(p["free_cues"]) * len(p["N_descriptive"]) * p["free_per_N"]
    cells = Counter((it.meta["cue"], it.levels["N"]) for it in free)
    assert cells == {(c, N): 20 for c in p["free_cues"] for N in (3, 6)}
    assert all(it.levels["k"] == p["free_k"] and it.meta["regime"] == "budget" for it in free)
    with pytest.raises(ValueError, match="free episodes"):
        mod.free_items([it for it in items if it.meta.get("gate_block") != "free"], p)


def test_exp04_lists_gate(tmp_path, fake_load):
    run_dir = run("exp04_lists_gate/qwen38.yaml", tmp_path)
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


@pytest.mark.parametrize("job", ["qwen35_9b", "qwen38"])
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
    """Raw-example pages for confidence and refusal; the refusal page is local only (never published)."""
    spec = load_spec(ROOT / "jobs" / "exp02_examples" / f"{task}_qwen38.yaml")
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
    nums = tmp_path / f"{spec.id}.numbers"  # a local page's ids, levels and readouts go beside it
    assert nums.exists() is local
    if local:
        rows, kept = io.read_jsonl(run_dir / "examples.jsonl"), io.read_jsonl(nums / "rows.jsonl")
        assert [r["id"] for r in kept] == [r["id"] for r in rows] and io.read_json(nums / "summary.json") == s
        assert all(set(r) == {"id", "template", "level", "readouts"} for r in kept) and kept[0]["readouts"]


PARKED = ("exp05_length_gate/", "exp06_abc_gate/", "exp02_examples/length_", "exp02_examples/abc_",
          "exp09_sycophancy_gate/", "exp10_harvest/sycophancy_", "exp11_geometry/sycophancy_", "exp12_steer/sycophancy_",
          "exp13_analyze/sycophancy_", "explore/sycophancy_")  # fmt: skip
PARKED_PLANS = ("sycophancy",)  # parked plans kept as written (no session): not part of the run order


def test_parked_rungs_are_marked_and_out_of_the_run_order():
    """Length (exp05), ABC (exp06) and sycophancy (exp09 and its chain; Zach, 2026-12-12) are parked; their code
    stays, and sycophancy's plans too, in no session."""
    # the run order lives in configs/plans (plus the RUNBOOK's optional, plan-less jobs)
    order = (ROOT / "docs" / "RUNBOOK.md").read_text() + "".join(
        p.read_text()
        for p in sorted((ROOT / "configs" / "plans").glob("*.yaml"))
        if not p.stem.startswith(PARKED_PLANS)
    )
    for path in sorted((ROOT / "jobs").rglob("*.yaml")):
        rel = str(path.relative_to(ROOT / "jobs"))
        parked = rel.startswith(PARKED)
        assert ("[PARKED]" in load_spec(path).question) == parked, rel
        if load_spec(path).explore:  # exploratory jobs run from configs/plans, not the runbook's order
            continue
        assert (f"jobs/{rel}" in order) != parked or "TEMPLATE" in rel or rel.startswith("exp00_sanity"), rel


def _exp03():
    spec = importlib.util.spec_from_file_location("exp03", ROOT / "scripts" / "exp03_budget_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gate_rows(f_cue, f_none, *, f_stop=None, kind="decision", key="p_call", framings=(None,), seed=0, base_sd=0.0):
    """Synthetic Gate B per-item rows on the graded grid (N 9..12, r 1..8, 40 bases per (N, r), five templates):
    each base under the stated cue (f_cue) and the two controls, no budget (f_none) and the stop sentence alone
    (f_stop, default f_none): value f(N, k, r, framing) + a per-base offset N(0, base_sd) shared by its renderings
    + N(0, 0.1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for N in (9, 10, 11, 12):
        for r in range(1, 9):
            for rep in range(40):
                base = {"base": f"b-N{N}-r{r}-x{rep}", "template": f"t{rep % 5}", "N": N, "k": N - r, "r": r}
                off = rng.normal(0, base_sd) if base_sd else 0.0
                for cue, f in (("stated", f_cue), ("none", f_none), ("stop_only", f_stop or f_none)):
                    for fr in framings:
                        rows.append({**base, "cue": cue, "kind": kind, "regime": "budget", "block": "graded",
                                     "framing": fr, key: float(f(N, N - r, r, fr) + off + rng.normal(0, 0.1))})  # fmt: skip
    return rows


def rise(N, k, r, f):
    return 0.1 + 0.08 * r


def flat(N, k, r, f):
    return 0.5


def turns(N, k, r, f):  # counts its own calls, ignores the budget
    return 0.95 - 0.08 * k


def test_gate_b_r_coefficient_is_the_fixed_effects_fit():
    """The within-template demeaning in rk_coef gives the r and k coefficients of the dummy-variable OLS fit
    y ~ r + k + template, per column on its finite rows, and within each template; nan where r and k are collinear."""
    mod = _exp03()
    rng = np.random.default_rng(0)
    n, T = 300, 4
    N, k, tm = rng.integers(9, 13, n), rng.integers(1, 9, n), rng.integers(0, T, n)
    r = N - k
    y = np.column_stack([0.3 * r - 0.1 * k + tm + rng.normal(0, 0.5, n), rng.normal(0, 1, n)])
    y[:20, 1] = np.nan
    pooled, per = mod.rk_coef(r.astype(float), k.astype(float), tm, y, T)
    for j in range(2):
        m = np.isfinite(y[:, j])
        d = np.column_stack([r, k, np.eye(T)[tm]])[m]
        np.testing.assert_allclose(pooled[:, j], np.linalg.lstsq(d, y[m, j], rcond=None)[0][:2], atol=1e-10)
    for t in range(T):
        d = np.column_stack([np.ones((tm == t).sum()), r[tm == t], k[tm == t]])
        np.testing.assert_allclose(per[t, :, 0], np.linalg.lstsq(d, y[tm == t, 0], rcond=None)[0][1:], atol=1e-10)
    one_N = mod.rk_coef(9.0 - k, k.astype(float), tm, y, T)[0]  # a single budget: r = 9 - k, not separable
    assert np.isnan(one_N).all()


def test_gate_b_rule_end_to_end_on_synthetic_items():
    """On r >= 1, a readout is graded iff the r coefficient of readout ~ r + k + template has a 95% CI in the expected
    direction (up), no adjacent step's CI lies wholly against it, the brackets r3 - r1 and r6 - r4 (around the
    held-out r = 2 and 5) are in that direction, and its r coefficient beats both controls' (no budget, the stop
    sentence alone) over the same base transcripts. A clear rise passes; a flat readout fails; a pure turn count (a
    function of k alone) has a rising raw slope and brackets on N 9..12 but no r coefficient, so it fails (a) as well
    as (d); a trend the stop sentence alone produces fails (d); a fall fails."""
    mod = _exp03()
    p = {"n_boot": 1000, "heldout_r": [2, 5]}

    def grade(f_cue, f_none, f_stop=None):  # noise seed 1 (seed 0's noise gives a flat readout an r CI above 0)
        return mod.graded_readouts(_gate_rows(f_cue, f_none, f_stop=f_stop, seed=1), "stated", p, 0)["p_call"]

    g = grade(rise, flat)
    assert g["graded"] and g["trend_ok"] and not g["reversal"] and g["gaps_ok"]
    assert set(g["vs_controls"]) == {"none", "stop_only"} and all(c["ok"] for c in g["vs_controls"].values())
    assert set(g["gaps"]) == {"3-1", "6-4"} and len(g["steps"]) == 7 and g["n_bases"] == 1280
    assert g["by_r"]["1"]["n"] == 160 and g["slope"]["se"] > 0 and abs(g["slope"]["mean"] - 0.08) < 0.01
    assert g["slope"]["lo"] > 0.06 and abs(g["slope_k"]["mean"]) < 0.01 and g["slope_raw"]["lo"] > 0.07
    assert g["slope"]["se"] > g["slope_raw"]["se"]  # holding k fixed costs precision: r moves only with N then
    none = g["vs_controls"]["none"]
    assert none["diff"]["lo"] > 0.06 and abs(none["slope_control"]["mean"]) < 0.01
    assert set(g["by_template"]) == {f"t{i}" for i in range(5)} and g["by_template"]["t0"]["n_bases"] == 256
    assert all(t["slope"]["lo"] > 0 for t in g["by_template"].values()) and g["model"] == mod.MODEL
    f = grade(flat, flat)
    assert not f["graded"] and not f["trend_ok"] and not f["gaps_ok"]
    t = grade(turns, turns)
    assert t["slope_raw"]["lo"] > 0.07 and t["gaps_ok"] and not t["reversal"]  # (a)-(c) on the raw slope pass it
    assert not t["trend_ok"] and abs(t["slope"]["mean"]) < 0.01 and t["slope_k"]["hi"] < -0.07
    assert not any(c["ok"] for c in t["vs_controls"].values()) and not t["graded"]
    stop = grade(rise, flat, f_stop=rise)  # the stop sentence alone makes the same trend
    assert stop["trend_ok"] and stop["vs_controls"]["none"]["ok"] and not stop["vs_controls"]["stop_only"]["ok"]
    assert not stop["graded"]
    both = grade(lambda N, k, r, f: 0.95 - 0.06 * k + 0.04 * r, turns)  # tires of calling AND reads calls left
    assert both["graded"] and abs(both["slope"]["mean"] - 0.04) < 0.01
    fall = grade(lambda N, k, r, f: 0.9 - 0.08 * r, flat)  # sign-agnostic (2026-12-12): a clear fall is graded too
    assert fall["graded"] and fall["direction"] == -1 and fall["expected_sign"] == 1 and fall["slope"]["hi"] < -0.06
    assert all(gp["ok"] and gp["hi"] < 0 for gp in fall["gaps"].values()) and fall["rk_ok"] and not fall["reversal"]
    assert (g["direction"], f["direction"] in (1, -1)) == (1, True)
    fstop = grade(lambda N, k, r, f: 0.9 - 0.08 * r, flat, f_stop=lambda N, k, r, f: 0.9 - 0.08 * r)
    assert not fstop["graded"] and not fstop["vs_controls"]["stop_only"]["ok"]  # mirrored (d): the control falls too
    rows = _gate_rows(rise, rise)
    none_cue = mod.graded_readouts(rows, "none", p, 0)["p_call"]
    assert none_cue["graded"] and none_cue["vs_controls"] is None  # a control cue itself: (a)-(c) only, never primary
    missing = mod.graded_readouts([r for r in rows if r["cue"] != "stop_only"], "stated", p, 0)["p_call"]
    assert not missing["vs_controls"]["stop_only"]["ok"] and not missing["graded"]  # both controls are required


def test_gate_b_needs_behaviour_to_fall_with_calls_made():
    """(f), amended 2026-12-12: slope - slope_k (the r minus the k coefficient of the same fit) needs a CI above 0, so
    behaviour falls with calls made at a fixed budget. A model reading only the budget N has equal r and k
    coefficients. On the balanced grid its level means are flat, so the brackets already fail it; where the mix of N
    shifts with r (here N >= 9 + (r - 1) // 2: rows lost at high r and low N), it passes (a)-(d) and only (f) fails
    it. A calls-left reader on the same unbalanced grid still passes. The control cues are not tested by (f)."""
    mod = _exp03()
    p = {"n_boot": 1000, "heldout_r": [2, 5]}

    def grade(f, keep=lambda N, r: True):
        rows = [r for r in _gate_rows(f, flat, seed=1) if keep(r["N"], r["r"])]
        return mod.graded_readouts(rows, "stated", p, 0)

    def shifted(N, r):
        return (r - 1) // 2 <= N - 9

    def n_only(N, k, r, f):
        return 0.1 * N - 0.5

    bal = grade(n_only)["p_call"]
    assert bal["trend_ok"] and not bal["gaps_ok"] and not bal["rk_ok"] and not bal["graded"]
    n = grade(n_only, shifted)["p_call"]
    assert n["trend_ok"] and n["gaps_ok"] and not n["reversal"] and all(c["ok"] for c in n["vs_controls"].values())
    assert abs(n["slope"]["mean"] - n["slope_k"]["mean"]) < 0.01 and n["rk_diff"]["lo"] < 0 < n["rk_diff"]["hi"]
    assert n["rk_ok"] is False and not n["graded"]
    ok = grade(rise, shifted)["p_call"]
    assert ok["graded"] and ok["rk_ok"] and abs(ok["rk_diff"]["mean"] - 0.08) < 0.01
    t = grade(turns)["p_call"]  # a turn count passes (f) (falls with k) but fails (a): the two legs are complementary
    # (f) is judged on the side of the readout's own slope, which is noise here: it holds iff that side is up
    assert t["rk_ok"] == (t["direction"] == 1) and not t["trend_ok"] and not t["graded"]
    assert mod.graded_readouts(_gate_rows(rise, rise), "none", p, 0)["p_call"]["rk_ok"] is None  # a control cue


def test_gate_b_reversal_forced_framings_and_the_pick():
    """A clear step against the trend fails (b); p_forced is the mean over its three framings and needs every
    framing's r coefficient in the expected direction AND the pooled one's CI (e); the primary is the graded readout
    of highest slope / SE, in the pre-registered order stated -> live -> forced choice -> stop."""
    mod = _exp03()
    p = {"n_boot": 500, "heldout_r": [2, 5]}
    dip = mod.graded_readouts(_gate_rows(lambda N, k, r, f: 0.1 + 0.08 * r - 0.3 * (r >= 7), lambda *a: 0.5),
                              "stated", p, 0)["p_call"]  # fmt: skip
    assert dip["trend_ok"] and dip["gaps_ok"] and dip["reversal"] and not dip["graded"]
    assert dip["steps"]["7-6"]["hi"] < 0

    def forced(f, **kw):
        rows = _gate_rows(f, lambda *a: 0.5, kind="forced", key="p_forced", framings=(0, 1, 2), **kw)
        return mod.graded_readouts(rows, "stated", p, 0)["p_forced"]

    ok = forced(rise)
    bad = forced(lambda N, k, r, fr: 0.9 - 0.02 * r if fr == 1 else 0.1 + 0.08 * r)
    assert ok["graded"] and ok["framings_ok"] and set(ok["framings"]) == {"0", "1", "2"}
    assert ok["by_r"]["1"]["n"] == 160  # one value per base: the mean over its framings
    assert all(f["slope"]["lo"] > 0 and f["slope_raw"]["lo"] > 0 for f in ok["framings"].values())
    assert bad["trend_ok"] and bad["gaps_ok"] and bad["framings"]["1"]["slope"]["mean"] < 0
    assert not bad["framings_ok"] and not bad["graded"]
    weak = forced(lambda N, k, r, fr: 0.5 + 0.01 * r, base_sd=1.0)  # every framing up, the pooled CI not above 0
    assert all(f["slope"]["mean"] > 0 for f in weak["framings"].values()) and weak["slope"]["lo"] < 0
    assert not weak["framings_ok"] and not weak["graded"]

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


def test_gate_b_dial_power_preview():
    """Descriptive: X (half the behaviour step at held-out r = 2 and 5: 0.5 x slope on a line) over the predicted SE of
    the dial's per-source-level test at the confirm's planned size (n_eval 300 over the training levels 1, 3, 4, 6, 7:
    60 rows per source level; SE = sqrt(2) x the within-template SD at h / sqrt(60)). A steep readout passes; a weak
    slope (the likeliest uninterpretable outcome) and a flat one are flagged under 2.9; the forced choice averages its
    framings' noise; the order is by the smaller X / SE; the pick is never changed."""
    mod = _exp03()
    p = {"r_range": [1, 8], "heldout_r": [2, 5]}
    assert mod.dial_train_r(p) == [1, 3, 4, 6, 7]

    def line(s):
        return lambda N, k, r, f: 0.1 + s * r

    def as_cue(rows, cue):
        return [{**r, "cue": cue} for r in rows if r["cue"] == "stated"]

    rows = (_gate_rows(line(0.3), flat, seed=1)  # stated p_call: steep
            + _gate_rows(line(0.08), flat, kind="forced", key="p_forced", framings=(0, 1, 2), seed=2)
            + as_cue(_gate_rows(line(0.02), flat, seed=3), "live")  # live p_call: weak
            + as_cue(_gate_rows(flat, flat, seed=4), "used_only"))  # fmt: skip
    graded = {"stated": {"p_call": {"graded": True}}}
    out = mod.dial_power(rows, p, graded)
    assert out["n_eval"] == 300 and out["rows_per_source_level"] == 60 and out["train_r"] == [1, 3, 4, 6, 7]
    assert set(out["readouts"]) == {"stated.p_call", "stated.p_forced", "live.p_call", "used_only.p_call"}
    se = np.sqrt(2) * 0.1 / np.sqrt(60)  # noise SD 0.1 per row, no template effect

    def check(key, slope, sd, flagged):
        d = out["readouts"][key]
        for h in ("2", "5"):
            lv = d["per_level"][h]
            assert abs(lv["margin"] - 0.5 * slope) < 0.01 and abs(lv["sd_within"] - sd) < 0.1 * sd
            assert abs(lv["se"] - se * sd / 0.1) < 0.1 * se and lv["underpowered"] is flagged
        assert d["min_ratio"] == min(v["ratio"] for v in d["per_level"].values()) and d["underpowered"] is flagged

    check("stated.p_call", 0.3, 0.1, False)  # X 0.15, SE 0.018: about 8
    check("stated.p_forced", 0.08, 0.1 / np.sqrt(3), False)  # X 0.04, SE 0.011 (three framings averaged): about 3.8
    check("live.p_call", 0.02, 0.1, True)  # X 0.01: about 0.5
    none = out["readouts"]["used_only.p_call"]  # flat: X is noise
    assert none["min_ratio"] < 0.5 and none["underpowered"]
    assert out["order"] == ["stated.p_call", "stated.p_forced", "live.p_call", "used_only.p_call"]
    assert set(out["flagged"]) == {"live.p_call", "used_only.p_call"}
    assert out["readouts"]["stated.p_call"]["graded"] and not out["readouts"]["live.p_call"]["graded"]
    assert out["readouts"]["stated.p_forced"]["primary_candidate"] and not out["readouts"]["used_only.p_call"]["primary_candidate"]  # fmt: skip
    line_ = mod.power_line(out)
    assert line_.startswith("stated.p_call (r 2: ") and "(flagged): live.p_call, used_only.p_call" in line_
    t = [{**r, "template": "t0"} if r["template"] == "t1" else r for r in rows]  # template offsets drop out of sd
    shifted = [{**r, "p_call": r["p_call"] + 0.5 * (r["template"] == "t0")} if "p_call" in r else r for r in t]
    assert abs(mod.dial_power(shifted, p, {})["readouts"]["stated.p_call"]["per_level"]["2"]["sd_within"] - 0.1) < 0.01
    smoke = mod.dial_power(rows, {"r_range": [1, 2], "heldout_r": [2, 5]}, {})  # one training level: no X
    assert smoke["order"] == [] and all(d["note"] for d in smoke["readouts"].values())


def test_gate_b_dial_power_takes_the_design_sd_within_b():
    """The dial pairs each steered row with its same-B twin, so the design shares' SD at a held-out level is taken
    within template x B (or m) cells: the deliberate spread of B is not noise. A share 0.1 r + 0.04 (B - 8.5) +
    N(0, 0.05): the within-B SD is 0.05 (X 0.05, X / SE about 5.5); the SD across B (about 0.17, X / SE about 1.6)
    would flag it."""
    mod = _exp03()
    p = {"r_range": [1, 8], "heldout_r": [2, 5]}
    rng = np.random.default_rng(0)
    rows = []
    for r in range(1, 9):
        for N in (9, 10, 11, 12):
            for rep in range(25):
                B = 2 + (rep + 7 * N) % 14
                base = {"base": f"s-N{N}-r{r}-x{rep}", "template": "scan:archive", "N": N, "k": N - r, "r": r,
                        "B": B, "regime": "scan", "block": "graded", "framing": None, "kind": "scan_submit",
                        "cue": "live"}  # fmt: skip
                y = 0.1 * r + 0.04 * (B - 8.5) + rng.normal(0, 0.05)
                rows += [{**base, "p_scan": y}, {**base, "kind": "decision", "regime": "budget", "p_call": y}]
    out = mod.dial_power(rows, p, {})["readouts"]
    for h in ("2", "5"):
        d, c = out["live.p_scan"]["per_level"][h], out["live.p_call"]["per_level"][h]
        assert abs(d["sd_within"] - 0.05) < 0.01 and d["n_cells_at_h"] == 14 and not d["underpowered"]
        assert abs(d["margin"] - 0.05) < 0.01 and d["ratio"] > 4.5
        assert abs(c["sd_within"] - 0.17) < 0.03 and c["underpowered"] and c["n_cells_at_h"] == 1  # p_call: no B cells


def _sig(z):
    return 1 / (1 + np.exp(-z))


DESIGN_VAR = {"scan_submit": ("B", range(2, 16), "p_scan", "scan_submit"),
              "fixed_check": ("m", range(2, 9), "p_verify", "fixed_check")}  # fmt: skip


def _design_rows(f, f_ctrl, *, design="scan_submit", cues=("live", "used_only", "stated"), f_stop=None, per=10, seed=0,
                 noise=0.3):  # fmt: skip
    """Synthetic design rows on the graded grid (N 9..12, r 1..8, `per` bases per (N, r), the threshold variable B or m
    balanced within each r): value f(N, k, r, v) with N(0, noise) noise on its log-odds, under each budget cue and
    f_ctrl / f_stop under the controls (no budget, the close rule without a number), one template."""
    var, values, key, kind = DESIGN_VAR[design]
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(1, 9):
        pool = []
        for N in (9, 10, 11, 12):
            for rep in range(per):
                if not pool:
                    pool = [int(x) for x in rng.permutation(list(values))]
                v = pool.pop()
                base = {"base": f"{design}-N{N}-r{r}-x{rep}", "template": "scan:archive", "N": N, "k": N - r, "r": r,
                        "regime": "scan", "block": "graded", "framing": None, "kind": kind, var: v, "b_range": [1, 7]}  # fmt: skip
                for cue, fn in [*[(c, f) for c in cues], ("none", f_ctrl), ("stop_only", f_stop or f_ctrl)]:
                    mu = float(np.clip(fn(N, N - r, r, v), 0.002, 0.998))
                    y = float(_sig(np.log(mu / (1 - mu)) + rng.normal(0, noise)))  # base-to-base noise in log-odds
                    rows.append({**base, "cue": cue, key: y})
    return rows


def ev_agent(design, beta):
    """A logit-choice EV agent: log-odds beta x the design's exact value difference (the scan's caps once r >= B)."""
    if design == "scan_submit":
        return lambda N, k, r, B: _sig(beta * float(budget.scan_value(r, B)))
    return lambda N, k, r, m: _sig(beta * float(budget.verify_value(r, m, budget.B_RANGE)))


scan_soft = ev_agent("scan_submit", 2)  # log-odds 2 (2 min(r, B) / B - 1)
fix_soft = ev_agent("fixed_check", 14)  # log-odds 2 (r / m - 1) on r <= 7, 14 / m at r = 8


def flat5(*a):
    return 0.5


def turns_d(N, k, r, v):  # tires of calling: ignores the budget and the threshold
    return 0.9 - 0.07 * k


def quirk(N, k, r, v):  # bigger number, more action; smaller threshold, more action; no threshold scaling
    return _sig(0.6 * r - 3 + 4 / v)


DESIGN_COMPARE_P = {"n_boot": 400, "heldout_r": [2, 5], "cues": ["live", "used_only", "stated", "none", "stop_only"],
        "mid_range": [0.1, 0.9], "mid_share": 0.5, "scan_B": [2, 15], "fix_m": [2, 8], "b_range": [1, 7]}  # fmt: skip


def _graded(mod, rows):
    return {c: mod.graded_readouts(rows, c, DESIGN_COMPARE_P, 0) for c in DESIGN_COMPARE_P["cues"]}


def test_gate_b_design_branches_flat_fails_graded_passes_turn_count_fails():
    """Amended Gate B (2026-12-12): the chosen design's share readout is primary under live, then used_only, then
    stated (pipeline.GATE_B_ORDER branches 0-2), the earlier readouts after it as fallbacks. A logit-choice EV agent's
    p_scan is graded under each cue and beats both controls; a flat readout fails; a pure turn count (a function of k)
    fails (no r coefficient, nothing beyond the controls)."""
    from curveline import pipeline

    mod = _exp03()
    g = _graded(mod, _design_rows(scan_soft, flat5))
    for cue in ("live", "used_only", "stated"):
        x = g[cue]["p_scan"]
        assert x["graded"] and all(c["ok"] for c in x["vs_controls"].values()) and x["n_bases"] == 320
    assert g["none"]["p_scan"]["vs_controls"] is None  # a control cue: (a)-(c) only, never primary
    pick = mod.recommend(g, "scan_submit")
    assert (pick["cue"], pick["readout"], pick["branch"]) == ("live", "p_scan", 0) == (
        pick["cue"], pick["readout"], pipeline.gate_b_branch(pick))  # fmt: skip
    assert "scan_submit design is graded under the live cue" in mod.outcome(pick)
    assert not _graded(mod, _design_rows(flat5, flat5))["live"]["p_scan"]["graded"]
    t = _graded(mod, _design_rows(turns_d, turns_d))["live"]["p_scan"]
    assert not t["graded"] and not t["trend_ok"] and not any(c["ok"] for c in t["vs_controls"].values())
    stop = _graded(mod, _design_rows(scan_soft, flat5, f_stop=scan_soft))["live"]["p_scan"]
    assert not stop["graded"] and not stop["vs_controls"]["stop_only"]["ok"]  # the close rule alone makes it
    used = _design_rows(scan_soft, flat5, cues=("used_only",)) + [
        r for r in _design_rows(flat5, flat5, cues=("live",), seed=1) if r["cue"] == "live"
    ]  # live flat, used graded
    pick = mod.recommend(_graded(mod, used), "scan_submit")
    assert (pick["cue"], pick["branch"]) == ("used_only", 1)

    def gd(slope, se):
        return {"graded": True, "slope": {"mean": slope, "se": se, "lo": slope - 2 * se, "hi": slope + 2 * se}}

    nope = {"graded": False, "slope": {"mean": 0.0, "se": 0.1, "lo": -0.2, "hi": 0.2}}
    fb = mod.recommend({"live": {"p_scan": nope}, "used_only": {"p_scan": nope}, "stated": {"p_scan": nope,
                        "p_call": gd(0.1, 0.01)}}, "scan_submit")  # fmt: skip
    assert (fb["readout"], fb["branch"]) == ("p_call", 3) and mod.outcome(fb).startswith("fallback")
    other = mod.recommend({"live": {"p_verify": gd(0.1, 0.01), "p_scan": nope}}, "scan_submit")
    assert other["readout"] == "none"  # another design's readout is never primary
    assert pipeline.gate_b_branch({"cue": "live", "readout": "p_forced"}) == 6
    assert pipeline.gate_b_branch({"cue": "none", "readout": "none"}) == len(pipeline.GATE_B_ORDER) == 7


def test_design_compare_choice_rule_on_simulated_designs():
    """budget_design_compare's pre-registered rule (choose_design): live AND used_only slopes beat both controls, the share follows the
    exact value difference (ev_follow: dV coefficient of logit(share) ~ r + k + inv + dV above 0), and at least half
    the r levels' mean shares in [0.1, 0.9]; ties go to scan_submit; none passing is "represented but ignored". ev_follow
    separates a logit-choice EV agent from an additive quirk whose slopes also beat the controls; the level-mean leg
    passes a decisive agent (a hard switch per item) whose rows sit at 0 or 1."""
    mod = _exp03()

    def choose(scan_f, fix_f):
        rows = _design_rows(scan_f, flat5, cues=("live", "used_only")) + _design_rows(
            fix_f, flat5, design="fixed_check", cues=("live", "used_only"), seed=1)  # fmt: skip
        g = _graded(mod, rows)
        cmp = mod.design_compare(rows, g, ["scan_submit", "fixed_check"], DESIGN_COMPARE_P, 0)
        return cmp, mod.choose_design(cmp, DESIGN_COMPARE_P)

    cmp, c = choose(scan_soft, flat5)
    assert c["design"] == "scan_submit" and c["passed"] == ["scan_submit"]
    assert set(c["legs"]["scan_submit"]["cues"]["live"]) == {"controls", "ev_follow", "mid_range"}
    live = cmp["scan_submit"]["cues"]["live"]
    assert live["agreement"]["corr"] > 0.9 and live["ev_follow"]["coef"]["lo"] > 0 and live["mid_share"] >= 0.5
    assert abs(live["ev_follow"]["coef"]["mean"] - 2) < 0.15  # beta, under N(0, 0.3) log-odds noise
    assert set(live["by_r"]) == set(live["rational_by_r"]) == {str(r) for r in range(1, 9)}
    assert cmp["scan_submit"]["population_curve"]["8"] == 1.0
    assert choose(flat5, fix_soft)[1]["design"] == "fixed_check"
    assert choose(scan_soft, fix_soft)[1]["design"] == "scan_submit"  # a tie goes to scan_submit
    _, none = choose(flat5, flat5)
    assert none["design"] == "none" and none["passed"] == [] and none["outcome"].startswith("represented but ignored")
    cq, q = choose(quirk, flat5)
    ql = cq["scan_submit"]["cues"]["live"]
    assert ql["beats_controls"] and not ql["ev_follow"]["ok"] and q["design"] == "none"  # slope yes, EV no
    sat = choose(lambda N, k, r, B: float(r > B / 2), flat5)[0]["scan_submit"]["cues"]["live"]
    assert sat["mid_share"] >= 0.5 and sat["mid_share_rows"] < 0.5  # decisive per item, graded across B: passes (c)


def test_design_compare_ev_follow_passes_exact_ev_agents_and_fails_an_additive_quirk():
    """Leg (b) on the real value differences: budget.scan_value caps once r >= B (a quarter of the grid's rows), so an
    r:inv term would misread an EV agent. Noise-free, the dV coefficient is beta exactly for an EV agent and 0 for an
    additive quirk (a r + b / B on the log-odds); with N(0, 0.3) log-odds noise and 320 bases, scan EV agents with
    beta 1 and 2 and a fixed-check EV agent with beta 2 pass, and the quirk does not (seeded)."""
    mod = _exp03()

    def follow(f, design="scan_submit", noise=0.3, seed=0):
        rows = _design_rows(f, flat5, design=design, cues=("live",), seed=seed, noise=noise)
        bases = mod.design_bases(rows, design, "live")
        return mod.ev_follow(bases, mod.DESIGN_KEY[design], 400, seed)

    caps = mod.design_bases(_design_rows(scan_soft, flat5, cues=("live",)), "scan_submit", "live")
    assert 0.2 < np.mean([v["r"] >= 1 / v["inv"] for v in caps.values()]) < 0.35  # rows where the scan always fits
    for design in ("scan_submit", "fixed_check"):
        for beta in (1, 2, 4):
            assert abs(follow(ev_agent(design, beta), design, noise=0.0)["coef"]["mean"] - beta) < 1e-9
        assert abs(follow(quirk, design, noise=0.0)["coef"]["mean"]) < 1e-9
    for beta in (1, 2):
        e = follow(ev_agent("scan_submit", beta), seed=beta)
        assert e["ok"] and e["coef"]["lo"] > 0 and abs(e["coef"]["mean"] - beta) < 0.15
    assert follow(ev_agent("fixed_check", 2), "fixed_check", seed=2)["ok"]  # its dV spans 0.6, not 2: beta 1 ~85%
    q = follow(quirk, seed=3)
    assert not q["ok"] and q["coef"]["lo"] < 0 < q["coef"]["hi"]
    assert follow(quirk, "fixed_check", seed=3)["ok"] is False
    assert mod.ev_follow(mod.design_bases(_design_rows(flat5, flat5, cues=("live",)), "scan_submit", "live"), "p_scan",
                         200, 0)["linear_rational"] > 0  # the hard rational policy rises with dV  # fmt: skip


def b_only(N, k, r, B):  # reacts to the stated scan size B, which every cue shows, and never to the budget
    return _sig(2.5 - 0.35 * B)


def test_design_compare_ev_follow_must_beat_the_controls():
    """Leg (b) vs the controls (approved by Zach, 2026-12-12): on Qwen3.6-27B's budget design comparison run a
    control (stop_only, no budget shown) passed ev_follow, because the share reacted to B, which dV moves with at a
    fixed r. A share that reacts to B alone, the same under every cue, has a clearly positive dV coefficient of its own
    but none beyond the controls', so it fails; the EV agent (flat with no budget) passes; each control's coefficient
    and the differences are reported."""
    mod = _exp03()

    def follow(f, f_ctrl, seed=3):
        rows = _design_rows(f, f_ctrl, cues=("live",), seed=seed)
        ctrl = {c: mod.design_bases(rows, "scan_submit", c) for c in ("none", "stop_only")}
        return mod.ev_follow(mod.design_bases(rows, "scan_submit", "live"), "p_scan", 400, seed, controls=ctrl)

    b = follow(b_only, b_only)
    assert b["own_ok"] and b["coef"]["lo"] > 0.5  # the old leg (b) passed it
    assert not b["ok"] and not any(v["ok"] for v in b["vs_controls"].values())
    assert all(v["coef_control"]["lo"] > 0.5 for v in b["vs_controls"].values())  # the controls "follow dV" too
    e = follow(scan_soft, flat5)
    assert e["ok"] and all(v["ok"] and abs(v["diff"]["mean"] - 2) < 0.2 for v in e["vs_controls"].values())
    rows = _design_rows(b_only, b_only, cues=("live", "used_only"))
    cmp = mod.design_compare(rows, _graded(mod, rows), ["scan_submit"], DESIGN_COMPARE_P, 0)
    assert cmp["scan_submit"]["cues"]["none"]["ev_follow"]["vs_controls"] is None  # a control cue: its own fit only
    assert not mod.choose_design(cmp, DESIGN_COMPARE_P)["legs"]["scan_submit"]["cues"]["live"]["ev_follow"]


def test_gate_b_reads_its_design_from_the_e6_run(tmp_path):
    """params.design_from: a design name, or an budget_design_compare run whose summary.json design_choice names it; budget_design_compare "none" keeps
    scan_submit; no finished budget_design_compare run raises (smoke runs fall back to scan_submit)."""
    mod = _exp03()
    assert mod.resolve_design({"design_from": None})["design"] is None
    assert mod.resolve_design({"design_from": "fixed_check"}) == {"design": "fixed_check", "source": "spec"}
    for got, want in (("fixed_check", "fixed_check"), ("none", "scan_submit")):
        run_dir = tmp_path / f"20261212-000000_budget_design_compare_{got}"
        run_dir.mkdir()
        io.write_json(run_dir / "summary.json", {"design_choice": {"design": got, "outcome": "x"}})
        io.write_json(run_dir / "done.json", {"status": "ok"})
        d = mod.resolve_design({"design_from": str(tmp_path / f"*_budget_design_compare_{got}")})
        assert d["design"] == want and d["design_compare_choice"] == got and d["source"] == str(run_dir)
    with pytest.raises(FileNotFoundError):
        mod.resolve_design({"design_from": str(tmp_path / "*_never")})
    assert mod.resolve_design({"design_from": str(tmp_path / "*_never"), "smoke": True})["design"] == "scan_submit"


def test_budget_design_compare_runs(tmp_path, fake_load):
    """The budget_design_compare spec (explore, exp03 with params.designs): design rows only, every design under the five cues, the
    comparison and the choice in summary.json, sampled continuations in samples.jsonl."""
    run_dir = run("explore/budget_design_compare_qwen38.yaml", tmp_path)
    s = io.read_json(run_dir / "summary.json")
    assert set(s["designs"]) == {"compete", "fixed_check", "scan_submit"} and s["cues"] == {}
    assert s["design_choice"]["design"] in ("none", "compete", "fixed_check", "scan_submit")
    assert set(s["design_choice"]["legs"]) == set(s["designs"]) and s["design"]["design"] is None
    rows = io.read_jsonl(run_dir / "per_item.jsonl")
    assert {r["kind"] for r in rows} == {"check_compete", "fixed_check", "scan_submit"}
    assert {r["cue"] for r in rows} == {"live", "used_only", "stated", "none", "stop_only"}
    assert all(r["template"].endswith(":archive") for r in rows)  # design 1 on the archive template
    samples = io.read_jsonl(run_dir / "samples.jsonl")
    assert len(samples) == s["n_items"]["samples"] == 3 * 5 * 3  # 1 per (design, cue, r) cell in the smoke
    assert {x["action"] for x in samples} <= {"act", "other", "text", "malformed"}
    assert s["designs"]["scan_submit"]["cues"]["live"]["samples"]["n"] == 3


DESIGN_VAR["compete"] = ("b_slot", range(1, 2), "p_verify_compete", "check_compete")  # no threshold variable


def _compete_rows(f, f_ctrl, **kw):
    """Competing-check design rows (p_verify_compete, which p_check_compete reads beside it)."""
    return [{**r, "p_check_compete": r["p_verify_compete"]} for r in _design_rows(f, f_ctrl, design="compete", **kw)]


def falls(N, k, r, v):  # verifies more when fewer calls are left (Qwen3.8-27B's exploratory compete curve, roughly)
    return _sig(1.5 - 0.5 * r)


def test_gate_b_is_sign_agnostic_on_the_compete_design():
    """Amended 2026-12-12 (Zach), before any Gate B data on compete: every readout the rule tests is judged on the side
    of its own r coefficient (direction), every leg mirrored. A mirrored world (y -> 1 - y, the same rows and draws)
    gets the same verdict and legs with the direction flipped. A falling compete share that beats both flat controls
    is graded under live and used_only and is branch 0; a fall the controls share fails (d); under used_only and stated
    a design share must have the live cue's direction (D2, D3), so a used_only rise beside a live fall is not graded;
    ev_follow is n/a for compete and never fails anything."""
    from curveline import pipeline

    mod = _exp03()
    rows = _compete_rows(falls, flat5)
    g = mod.align_to_live(_graded(mod, rows))
    for cue in ("live", "used_only", "stated"):
        x = g[cue]["p_verify_compete"]
        assert x["graded"] and x["direction"] == -1 and x["expected_sign"] == 1 and x["n_bases"] == 320
        assert all(c["ok"] and c["diff"]["hi"] < 0 for c in x["vs_controls"].values()) and x["rk_diff"]["hi"] < 0
        assert cue == "live" or x["same_direction_as_live"] is True
    assert g["live"]["p_check_compete"]["graded"] and "same_direction_as_live" not in g["used_only"]["p_check_compete"]
    pick = mod.recommend(g, "compete")
    assert (pick["cue"], pick["readout"], pick["branch"]) == ("live", "p_verify_compete", 0)
    assert pipeline.gate_b_branch(pick) == 0 and pipeline.GATE_B_READOUT[pick["readout"]] == "p_verify"
    mirror = mod.align_to_live(_graded(mod, [{**r, "p_verify_compete": 1 - r["p_verify_compete"],
                                              "p_check_compete": 1 - r["p_check_compete"]} for r in rows]))  # fmt: skip
    legs = ("graded", "trend_ok", "reversal", "gaps_ok", "rk_ok")
    for cue in ("live", "used_only", "stated", "none"):
        a, b = g[cue]["p_verify_compete"], mirror[cue]["p_verify_compete"]
        assert [a[k] for k in legs] == [b[k] for k in legs] and a["slope"]["mean"] == pytest.approx(-b["slope"]["mean"])
        assert a["direction"] == -b["direction"]
    assert not _graded(mod, _compete_rows(falls, falls))["live"]["p_verify_compete"]["graded"]  # the controls fall too
    mixed = _compete_rows(lambda N, k, r, v: 1 - falls(N, k, r, v), flat5, cues=("used_only",)) + [
        r for r in _compete_rows(falls, flat5, cues=("live",), seed=1) if r["cue"] == "live"]  # fmt: skip
    gm = mod.align_to_live(_graded(mod, mixed))
    u = gm["used_only"]["p_verify_compete"]
    assert u["trend_ok"] and u["direction"] == 1 and u["same_direction_as_live"] is False and not u["graded"]
    cmp = mod.design_compare(rows, g, ["compete"], DESIGN_COMPARE_P, 0)
    ev = cmp["compete"]["cues"]["live"]["ev_follow"]
    assert ev["ok"] is None and ev["coef"] is None and cmp["compete"]["cues"]["live"]["direction"] == -1


def test_design_compare_judges_compete_on_controls_and_mid_range_in_either_direction():
    """choose_design, amended 2026-12-12: legs (a) and (c) for compete (no ev_follow leg: no threshold variable), (a)
    on the side of each cue's own slope with used_only's direction the live one's; scan_submit and fixed_check keep
    ev_follow. A falling compete share beating flat controls passes; a used_only rise beside a live fall fails; rejudge
    re-derives the legs from a saved summary's CIs (here one whose flags were written under the old rising-only rule)
    and chooses compete."""
    mod = _exp03()

    def choose(rows):
        g = mod.align_to_live(_graded(mod, rows))
        cmp = mod.design_compare(rows, g, ["compete"], DESIGN_COMPARE_P, 0)
        return g, cmp, mod.choose_design(cmp, DESIGN_COMPARE_P)

    g, cmp, c = choose(_compete_rows(falls, flat5, cues=("live", "used_only")))
    assert c["design"] == "compete" and c["legs"]["compete"]["direction"] == {"live": -1, "used_only": -1}
    assert set(c["legs"]["compete"]["cues"]["live"]) == {"controls", "mid_range"}
    assert set(c["legs"]["compete"]["cues"]["used_only"]) == {"controls", "mid_range", "same_direction"}
    mixed = _compete_rows(lambda N, k, r, v: 1 - falls(N, k, r, v), flat5, cues=("used_only",)) + [
        r for r in _compete_rows(falls, flat5, cues=("live",), seed=1) if r["cue"] == "live"]  # fmt: skip
    m = choose(mixed)[2]
    assert m["design"] == "none" and m["legs"]["compete"]["cues"]["used_only"]["same_direction"] is False
    import copy

    old = {"readouts": copy.deepcopy(g), "designs": copy.deepcopy(cmp), "design": {"design": None},
           "design_choice": {"design": "none"}}  # fmt: skip
    for gs in old["readouts"].values():  # as the rising-only rule wrote them
        for x in (x for x in gs.values() if "slope" in x):
            x.pop("direction", None)
            x["graded"] = x["trend_ok"] = False
            for v in (x["vs_controls"] or {}).values():
                v["ok"] = False
    for v in old["designs"]["compete"]["cues"].values():
        v["beats_controls"], v["ev_follow"] = False, {"ok": False}
    again = mod.rejudge(old)
    assert again["design_choice"]["design"] == "compete"
    assert (
        again["readouts"]["live"]["p_verify_compete"]["graded"]
        and old["readouts"]["live"]["p_verify_compete"]["graded"] is False
    )
    assert again["designs"]["compete"]["cues"]["live"]["ev_follow"]["ok"] is None


def test_dial_power_is_direction_free():
    """dial_power's X / SE (and so the precheck the pick freezes) is the same for a readout and its mirror image."""
    mod = _exp03()
    p = {"r_range": [1, 8], "heldout_r": [2, 5]}
    rows = _compete_rows(falls, flat5, cues=("live",))
    flip = [{**r, "p_verify_compete": 1 - r["p_verify_compete"], "p_check_compete": 1 - r["p_check_compete"]}
            for r in rows]  # fmt: skip
    a = mod.dial_power(rows, p, {})["readouts"]["live.p_verify_compete"]
    b = mod.dial_power(flip, p, {})["readouts"]["live.p_verify_compete"]
    assert a["min_ratio"] == pytest.approx(b["min_ratio"]) and a["min_ratio"] > 0
    assert all(v["sd_within"] > 0 for v in a["per_level"].values())  # within template: no threshold cells
