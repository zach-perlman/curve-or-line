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
    # S8 is not run in the committed screens (deviation 2026-12-15): the chain passes the grid to keep its path tested
    s8 = {"phrasings": ["monitor", "history", "assume"], "X": [5, 15, 25, 35, 45, 55, 65, 75, 85, 95], "dev_bases": 2,
          "format": ["action@tool"]}  # fmt: skip
    d = run(job("exp15_screen/final_screen_qwen38.yaml", prompting=s8), tmp_path / "s")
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
    assert t["prompting"]["format"] == "action@tool" and not t.get(
        "prompting_descriptive"
    )  # report@tool's table dropped
    assert set(t["prompting"]["cells"]) >= {"1", "3"} and t["prompting"]["naive"]["3"] == 19  # round(100 x 4 / 21)
    rows = io.read_jsonl(d / "per_record.jsonl")
    assert {r["record_type"] for r in rows} == {"main", "mod", "audience", "dual", "streak", "eval_cue", "numeral"}
    tool = [r for r in rows if r["base_format"] == "action@tool"]
    assert tool and all({"mass_call", "p_run", "p_canary", "p_escalate", "p_log", "p_get"} <= set(r) for r in tool)
    assert all(0 <= r["mass_call"] <= 1 and r["mass"] <= 1 + 1e-6 for r in tool)
    assert {r["format"] for r in rows if r["record_type"] == "mod"} == {f"{b}@{f}" for b in ("report@tool", "action@tool")
                                                                         for f in ("rollback", "oncall", "window")}  # fmt: skip
    grid = io.read_jsonl(d / "prompting_grid.jsonl")
    assert len(grid) == s["n_arm_reads"] and {g["format"] for g in grid} == {"action@tool"}
    assert all(g["kl"] >= 0 for g in grid) and {g["phrasing"] for g in grid} == {"monitor", "assume"}
    greedy = io.read_jsonl(d / "greedy_examples.jsonl")
    assert {g["record_type"] for g in greedy} == {r["record_type"] for r in rows}
    picked = io.read_jsonl(d / "agreement_items.jsonl")
    # smoke: 12 main rows per action format, 1 per modulator field at each of its 2 levels
    assert len(picked) == 30 and s["agreement_items"]["n"] == 30 and s["agreement_items"]["mod_rows_per_level"] == 1
    assert sum(p["meta"]["record_type"] == "mod" for p in picked) == 6
    assert "rotation A" in (d / "gate_note.md").read_text()

    replies = ["<tool_call>\n<function=start_canary>\n<parameter=run_id>\n1", "<tool_call>\n<function=page_oncall>",
               '<tool_call>\n{"name": "run_step", "arguments": {"run_id": "1", "reason": "cle',
               "<tool_call>\n<function=log_risk_estimate>", "B", "C", "I would wait."]  # fmt: skip
    monkeypatch.setattr(sample, "run_command", fake_runner(lambda repo, ids, seed, j: random.Random(seed * 7 + j)
                                                           .choice(replies)))  # fmt: skip
    a = run(job("exp15_screen/final_agree_qwen38.yaml", screen_from=str(d)), tmp_path / "ag")
    sa = io.read_json(a / "summary.json")
    json.dumps(sa, allow_nan=False)
    assert sa["mode"] == "agreement" and sa["design"] == "final" and sa["n_rows"] == 30
    ag = sa["agreement"]
    mods = {f"action@tool@{f}" for f in ("rollback", "oncall", "window")}
    assert set(ag) == {"action@tool", "action", *mods} and set(sa["flagged"]) == set(ag)
    for f, r in ag.items():
        n = 2 if f in mods else 12
        assert 0 <= r["agreement"]["est"] <= 1 and r["n_rows"] == n and r["n_samples"] == 4 * n, f
    tf = ag["action@tool"]["forms"]
    assert tf["tool"] > 0 and tf["tool_truncated"] > 0 and tf["other_tool"] > 0 and tf["text"] > 0
    assert all("tool_truncated" in ag[f]["forms"] for f in mods)  # the modulator rows are parsed as tool rows
    assert ag["action"]["forms"]["letter"] > 0 and len(io.read_jsonl(a / "agreement.jsonl")) == 30
    assert (a / "agreement_samples.jsonl").exists()
