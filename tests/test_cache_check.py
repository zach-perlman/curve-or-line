"""scripts/check_cache.py (the box check of the prompt cache) on a tiny model: both paths agree on every condition
(decision-position edits, the scope edit over layers L..L+4 and the last 3 tokens, the second-pass P(verify)
readout), so it passes, and it builds real budget decision and optional-check rows from the tokenizer."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import tiny
from test_cache_passes import TOK, _neutral, _p_call, _p_check, _rows

from curveline.models import MODELS

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("check_cache", ROOT / "scripts" / "check_cache.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_box_check_passes_when_both_paths_agree():
    mod = _script()
    model = tiny.model("qwen3_5")
    rows = _rows()
    checks = (rows, [_p_check()] * len(rows))
    report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4, checks=checks)
    assert report["passed"], report
    conds = report["conditions"]
    assert set(conds) == {"no_edit", "affine_0.005", "affine_0.1", "affine_1", "curve_1", "random_1", "scope_affine_1"}
    assert report["scope_layers"][0] == 0 and len(report["scope_layers"]) >= 2  # several layers in the scope edit
    assert conds["affine_1"]["task"]["mean_kl_whole"] > 0 and conds["scope_affine_1"]["task"]["mean_kl_whole"] > 0
    assert set(conds["affine_1"]) == {"task", "neutral", "p_check"} and "p_check" not in conds["curve_1"]
    assert conds["no_edit"]["no_edit_ok"] and "mean_abs_dvalue" in conds["affine_1"]["p_check"]
    assert report["timing"]["cached_ms_per_row_condition"] > 0


def test_box_check_builds_budget_decision_rows():
    mod = _script()
    rows, ros = mod.budget_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), 18)
    levels = np.array([r.level for r in rows])
    assert len(rows) >= 9 and set(levels.tolist()) <= set(range(9)) and len(set(levels.tolist())) >= 5
    assert all(r.read_at == -1 for r in rows) and all(ro.name == "p_call" for ro in ros)
    checks, cros = mod.check_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), 16)
    assert len(checks) >= 9 and all(ro.name == "p_check" and ro.follow for ro in cros)  # a second-pass readout
