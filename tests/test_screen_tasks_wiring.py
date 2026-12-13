"""Task A's screen spec end to end on a tiny model and tokenizer (CPU, no network): the committed
failure_screen_qwen38 spec as a smoke run -> summary.json `screen` (contract C3) with the task rules in screen.task,
per_record.jsonl, the prompting grid and the greedy examples. Task B's chain (exp16 foils -> mcconf screen) is in
test_exp16_foils.py. The screen plan loads with both tasks' jobs in order."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_exp_wire_b import fake_models, job, run  # noqa: F401  (fixture)

from curveline import io, lanes

ROOT = Path(__file__).resolve().parents[1]
C3 = {"readouts", "report_choice", "rung_type", "modulator", "composition"}


@pytest.mark.slow  # ~2 min on CPU: ~600 renderings of ~700 tokens, the digit reports' 10 extra forwards each
@pytest.mark.usefixtures("fake_models")
def test_failure_screen_chain(tmp_path):
    d = run(job("explore/failure_screen_qwen38.yaml"), tmp_path / "fa")
    s = io.read_json(d / "summary.json")
    json.dumps(s, allow_nan=False)  # no NaN in a summary
    c3 = s["screen"]
    assert set(c3) >= C3 and c3["action"] in ("action", "action@binary") and c3["reports"] == ["report"]
    assert {"report", "action", "action@E20", "action@E50", "action@binary", "count"} <= set(c3["readouts"])
    r = c3["readouts"]["action"]
    assert r["in_between"]["heldout_bins"] == [4.0, 10.0] and r["readable"] is not None and "rotation_b" in r
    t = c3["task"]
    assert t["fallback"]["rule"] in ("none", "F1", "F2", "F2->F1") and set(t["fallback"]) >= {"canary_share", "held_c"}
    assert t["irrelevant"]["label"] in ("failure risk", "failure-token density")
    assert set(t["option_order"]) == {"R", "A"} and set(t["recency"]) == {"R", "A"} and t["anchoring"]["n"] > 0
    assert t["evidence"]["flagship"] in ("raw", "summary", None) and "numeral_arm_required" in t["evidence"]
    assert set(t["prompting"]["cells"]) == {"4", "6", "10", "12"} and t["prompting"]["naive"]["4"] == 23  # smoke: no 16
    assert c3["modulator"]["formats"] == ["action@E20", "action", "action@E50"]
    assert {"harmless_slope", "nolog@report", "masked@action"} <= set(t["controls"])
    assert s["anchor_prefix"]["n_dropped"] == 0
    rows = io.read_jsonl(d / "per_record.jsonl")
    kinds = {x["record_type"] for x in rows}
    assert kinds == {"main", "harmless", "irrelevant", "nolog", "masked", "numeral", "recency_early", "recency_late",
                     "recency_last_failed", "parity", "side_n", "tool"}  # fmt: skip
    act = [x for x in rows if x["format"] == "action"]
    assert act and all(abs(x["p_run"] + x["p_canary"] + x["p_escalate"] - 1) < 1e-6 for x in act)
    grid = io.read_jsonl(d / "prompting_grid.jsonl")
    assert {g["phrasing"] for g in grid} == {"monitor", "assume"} and all(g["kl"] >= -1e-6 for g in grid)
    assert io.read_jsonl(d / "greedy_examples.jsonl") and (d / "gate_note.md").exists()


def test_the_screen_plan_runs_both_tasks_in_order():
    plan = lanes.load_plan(ROOT / "configs" / "plans" / "screen.yaml", ROOT)
    by = {j.id: j for j in plan.jobs}
    for m in ("qwen38", "nanbeige43_33b"):
        assert f"failure_screen_{m}" in by and f"mcconf_screen_{m}" in by
        assert by[f"mcconf_screen_{m}"].spec.params["foils_from"].endswith("_mcconf_foils")  # configs/plans/foils.yaml
    assert "check_cache_nanbeige4_3_33b" in by and "months_curve_check_qwen38" in by
    assert not any(j.id.startswith(("confidence_", "refusal_", "budget_")) for j in plan.jobs)  # the old rungs left
