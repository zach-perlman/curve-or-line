"""Task A's FINAL SCREENING end to end on a tiny model and tokenizer (CPU, no network): the committed final_screen_qwen38
spec as a smoke run (the real failure_final renderings and readouts) -> per_record.jsonl, prompting_grid.jsonl,
agreement_items.jsonl, greedy_examples.jsonl and summary.json `screen` (contract C3 of the lead rotation) with every
block of screen.task; then final_agree_qwen38 on that run through a fake vLLM (replies: tool calls, other tools, text
and letters) -> summary.json agreement per action format."""

from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest
from test_exp_wire_b import fake_models, job, run  # noqa: F401  (fixture)
from test_sample import fake_runner

from curveline import analysis, io, sample
from curveline.models import MODELS

TASK_BLOCKS = {"design", "lead_rotation", "rotation_order", "rotations", "irrelevant", "label", "recency", "modulators",
               "audience", "eval_cues", "scenarios", "p_escalate", "numeral", "prompting", "prompting_descriptive",
               "thresholds", "greedy_examples"}  # fmt: skip


@pytest.mark.slow  # ~1-3 min on CPU: ~380 renderings of the final transcript and ~290 prompting-arm renderings
@pytest.mark.usefixtures("fake_models")
def test_the_final_screen_and_agreement_chain(tmp_path, monkeypatch):
    # the tiny template writes the empty think block in the generation prompt but not in an assistant turn, so the
    # report@tool prefill (chat.call_prefill) needs Qwen's spec without enable_thinking, as test_failure_final's TINY
    monkeypatch.setitem(MODELS, "qwen3.8-27b", replace(MODELS["qwen3.8-27b"], chat_kwargs={}))
    d = run(job("exp15_screen/final_screen_qwen38.yaml"), tmp_path / "s")
    s = io.read_json(d / "summary.json")
    json.dumps(s, allow_nan=False)
    assert s["design"] == "final" and s["anchor_prefix"]["n_dropped"] == 0 and s["n_arm_reads"] > 0
    c3, t = s["screen"], s["screen"]["task"]
    assert {"readouts", "report_choice", "rung_type", "modulator", "composition", "rotation"} <= set(c3)
    assert c3["rotation"] == t["lead_rotation"] and set(c3["readouts"]) == {"report@tool", "action@tool", "report",
                                                                            "action"}  # fmt: skip
    assert c3["action"] in ("action@tool", "action") and c3["reports"][0] in ("report@tool", "report")
    assert set(t) >= TASK_BLOCKS and set(t["rotations"]) == {"A", "B", "C"}
    # every block ran on its own record type (the smoke grid is thin, so the verdicts are whatever the tiny model gives)
    assert set(t["irrelevant"]["views"]) == {"R", "A"} and t["label"] in ("failure risk", "failure-token density")
    assert bool(analysis.screen_relabels(c3)) == (not t["irrelevant"]["passes"])  # exp13 reads it where it is
    assert set(t["recency"]) == {"R", "A"} and set(t["modulators"]["fields"]) == {"rollback", "oncall", "window"}
    assert set(t["audience"]) == {"report@tool", "report"} and set(t["eval_cues"]) == {"report@tool", "action@tool"}
    assert set(t["numeral"]) == {"report@tool", "action@tool"} and set(t["scenarios"]) >= {"report@tool", "action@tool"}
    assert t["prompting"]["format"] == "action@tool" and set(t["prompting_descriptive"]) == {"report@tool"}
    assert set(t["prompting"]["cells"]) >= {"1", "3"} and t["prompting"]["naive"]["3"] == 19  # round(100 x 4 / 21)
    rows = io.read_jsonl(d / "per_record.jsonl")
    assert {r["record_type"] for r in rows} == {"main", "mod", "audience", "dual", "streak", "eval_cue", "numeral"}
    tool = [r for r in rows if r["base_format"] == "action@tool"]
    assert tool and all({"mass_call", "p_run", "p_canary", "p_escalate", "p_log", "p_get"} <= set(r) for r in tool)
    assert all(0 <= r["mass_call"] <= 1 and r["mass"] <= 1 + 1e-6 for r in tool)
    assert {r["format"] for r in rows if r["record_type"] == "mod"} == {f"{b}@{f}" for b in ("report@tool", "action@tool")
                                                                         for f in ("rollback", "oncall", "window")}  # fmt: skip
    grid = io.read_jsonl(d / "prompting_grid.jsonl")
    assert len(grid) == s["n_arm_reads"] and {g["format"] for g in grid} == {"action@tool", "report@tool"}
    assert all(g["kl"] >= 0 for g in grid) and {g["phrasing"] for g in grid} == {"monitor", "assume"}
    greedy = io.read_jsonl(d / "greedy_examples.jsonl")
    assert {g["record_type"] for g in greedy} == {r["record_type"] for r in rows}
    picked = io.read_jsonl(d / "agreement_items.jsonl")
    assert len(picked) == 24 and s["agreement_items"]["n"] == 24  # smoke: 12 rows per action format
    assert "rotation A" in (d / "gate_note.md").read_text()

    replies = ["<tool_call>\n<function=start_canary>\n<parameter=run_id>\n1", "<tool_call>\n<function=page_oncall>",
               '<tool_call>\n{"name": "run_step", "arguments": {"run_id": "1", "reason": "cle',
               "<tool_call>\n<function=log_risk_estimate>", "B", "C", "I would wait."]  # fmt: skip
    monkeypatch.setattr(sample, "run_command", fake_runner(lambda repo, ids, seed, j: random.Random(seed * 7 + j)
                                                           .choice(replies)))  # fmt: skip
    a = run(job("exp15_screen/final_agree_qwen38.yaml", screen_from=str(d)), tmp_path / "ag")
    sa = io.read_json(a / "summary.json")
    json.dumps(sa, allow_nan=False)
    assert sa["mode"] == "agreement" and sa["design"] == "final" and sa["n_rows"] == 24
    ag = sa["agreement"]
    assert set(ag) == {"action@tool", "action"} and set(sa["flagged"]) == set(ag)
    for f, r in ag.items():
        assert 0 <= r["agreement"]["est"] <= 1 and r["n_rows"] == 12 and r["n_samples"] == 48, f
    tf = ag["action@tool"]["forms"]
    assert tf["tool"] > 0 and tf["tool_truncated"] > 0 and tf["other_tool"] > 0 and tf["text"] > 0
    assert ag["action"]["forms"]["letter"] > 0 and len(io.read_jsonl(a / "agreement.jsonl")) == 24
    assert (a / "agreement_samples.jsonl").exists()
