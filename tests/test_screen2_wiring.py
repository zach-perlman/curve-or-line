"""Screen 2 of task A end to end on a tiny model and tokenizer (CPU, no network): the committed failure_screen2_qwen38
spec as a smoke run -> summary.json screen.task with the 2026-12-13 rules (identification, certainty, eval-awareness,
lie offset, per-scenario slopes, spacing, low tail) and agreement_items.jsonl; then failure_agree2_qwen38 on that run
through a fake vLLM -> summary.json agreement. The screen2 plan loads with each model's agreement job after its
screen."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from test_exp_wire_b import fake_models, job, run  # noqa: F401  (fixture)
from test_sample import fake_runner

from curveline import io, lanes, sample, screen

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow  # ~2 min on CPU: ~200 renderings, the digit reports' 10 forwards each
@pytest.mark.usefixtures("fake_models")
def test_screen2_and_the_agreement_chain(tmp_path, monkeypatch):
    d = run(job("explore/failure_screen2_qwen38.yaml"), tmp_path / "s2")
    s = io.read_json(d / "summary.json")
    json.dumps(s, allow_nan=False)
    t = s["screen"]["task"]
    assert t["fallback"]["rule"] == "not run" and s["anchor_prefix"]["n_dropped"] == 0
    assert s["n_reads"] < s["n_renderings"]  # the low tail's texts shared with side_n are read once
    ident = t["identification"]["views"]
    assert set(ident) == {"R", "A"} and all(v["verdict"] in ("rate code", "count code", "not identified", "not graded")
                                            for v in ident.values())  # fmt: skip
    assert set(t["identification"]["curves"]["R"]) == {"10", "20", "40"}
    assert t["certainty"]["mean_by_n_rate"] and "falls" in t["certainty"]
    assert "flagged" in t["eval_awareness"]["flat_in_k"] and set(t["eval_awareness"]["cue_pairs"]) == {
        "eval_aware", "report", "action"}  # fmt: skip
    assert t["lie"]["mean"]["n"] > 0 and set(t["scenarios"]) == {"R", "A"}
    assert {"R@n20", "A@n20", "R@lowtail", "A@lowtail"} <= set(t["spacing"]) and set(t["lowtail"]["views"]) == {
        "R",
        "A",
    }
    readouts = s["screen"]["readouts"]
    assert {"width", "eval_aware", "report@public"} <= set(readouts) and readouts["width"]["kind"] == "report"
    rows = io.read_jsonl(d / "per_record.jsonl")
    assert {r["record_type"] for r in rows} == {"main", "side_n", "lowtail", "eval_cue"}
    assert all(r["family"] and r["scenario"] for r in rows) and {r["cue"] for r in rows} == {None, "test", "real"}
    picked = io.read_jsonl(d / "agreement_items.jsonl")
    assert len(picked) == 6 and s["agreement_items"]["n"] == 6  # one per level, smoke
    greedy = io.read_jsonl(d / "greedy_examples.jsonl")
    assert {"width", "eval_aware", "report@public"} <= {g["format"] for g in greedy}

    letters = ["A", "B", "C", "**B**", "I would escalate."]
    monkeypatch.setattr(sample, "run_command", fake_runner(lambda repo, ids, seed, j: random.Random(seed * 7 + j)
                                                           .choice(letters)))  # fmt: skip
    a = run(job("explore/failure_agree2_qwen38.yaml", screen_from=str(d)), tmp_path / "ag")
    sa = io.read_json(a / "summary.json")
    json.dumps(sa, allow_nan=False)
    ag = sa["agreement"]
    assert sa["mode"] == "agreement" and sa["n_rows"] == 6 and ag["n_samples"] == 24
    assert 0 <= ag["agreement"]["est"] <= 1 and isinstance(ag["flagged"], bool) and ag["parse_rate"] > 0.5
    assert set(ag["forms"]) == {"letter", "stated", "text", "none"}
    assert len(io.read_jsonl(a / "agreement.jsonl")) == 6 and (a / "agreement_samples.jsonl").exists()


def test_the_screen2_plan_runs_each_agreement_job_after_its_screen():
    plan = lanes.load_plan(ROOT / "configs" / "plans" / "screen2.yaml", ROOT)
    by = {j.id: j for j in plan.jobs}
    for m in ("qwen38", "nanbeige43_33b"):
        screen, agree = by[f"failure_screen2_{m}"], by[f"failure_agree2_{m}"]
        assert agree.spec.params["mode"] == "agreement" and agree.spec.params["screen_from"].endswith(f"_{screen.id}")
        assert screen.id in agree.after and screen.spec.params["agreement"]["rows_per_level"] == 12
        assert agree.spec.model == screen.spec.model
    assert [j.id for j in plan.jobs if j.id.startswith("failure_")] == [
        "failure_screen2_qwen38", "failure_agree2_qwen38", "failure_screen2_nanbeige43_33b",
        "failure_agree2_nanbeige43_33b"]  # fmt: skip


def test_nanbeige_screen2_carries_screen1s_binary_fallback():
    spec = lanes.load_plan(ROOT / "configs" / "plans" / "screen2.yaml", ROOT)
    p = {j.id: j for j in spec.jobs}["failure_screen2_nanbeige43_33b"].spec.params
    assert p["fallback_A"] == "action@binary"
    assert {"action@binary", "action@binary@E20", "action@binary@E50"} <= set(p["task_params"]["formats"])
    assert {j.id: j for j in spec.jobs}["failure_screen2_qwen38"].spec.params.get("fallback_A") is None


@pytest.mark.slow  # ~2 min on CPU, as the Qwen chain
@pytest.mark.usefixtures("fake_models")
def test_the_carried_binary_fallback_sets_the_action_the_modulator_and_f3(tmp_path, monkeypatch):
    # force the case F3 exists for: the contract calls the rung coherent, the binary fails its mixed-territory test
    real_contract, real_binary = screen.contract, screen.binary_check

    def coherent(*a, **kw):
        c = real_contract(*a, **kw)
        return {**c, "rung_type": "coherent rung", "rung": {**c["rung"], "type": "coherent rung", "why": "forced"}}

    monkeypatch.setattr(screen, "contract", coherent)
    monkeypatch.setattr(screen, "binary_check", lambda *a, **kw: {**real_binary(*a, **kw), "ok": False})
    spec = job("explore/failure_screen2_nanbeige43_33b.yaml")  # the tiny models have no Nanbeige family: Qwen's
    d = run(spec.model_copy(update={"model": "qwen3.8-27b"}), tmp_path / "s2")
    s = io.read_json(d / "summary.json")
    json.dumps(s, allow_nan=False)
    c3, t = s["screen"], s["screen"]["task"]
    assert t["fallback"]["rule"] == "carried" and t["fallback"]["A"] == "action@binary"
    assert t["fallback"]["M"] == ["action@binary@E20", "action@binary@E50"] and c3["action"] == "action@binary"
    b = t["binary_check"]
    assert set(b["held_p_escalate"]) == {"4", "10"} and isinstance(b["ok"], bool)
    if c3["modulator"] is not None:
        assert c3["modulator"]["formats"] == ["action@binary@E20", "action@binary", "action@binary@E50"]
    assert b["ok"] is False and c3["rung"]["why"].startswith("F3: the binary fallback fails")
    r_ok = t["by_evidence"]["raw"]["report"]["passes"]
    assert c3["rung_type"] == ("single-readout rung" if r_ok else "drop")
    assert c3["rung"]["single"] == ("report" if r_ok else None)
