"""scripts/check_cache.py (the box check of the prompt cache) on a tiny model: both paths agree on every condition
(decision-position edits, the scope edit over layers L..L+4 and the last 3 tokens, the second-pass P(verify)
readout), so it passes, and it builds real budget decision and optional-check rows from the tokenizer."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tiny
import torch
from test_cache_passes import TOK, _neutral, _p_call, _p_check, _rows

from curveline import cache, readouts
from curveline.models import MODELS, pinned, tokenizer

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
    assert "mean_abs_dvalue" in conds["affine_1"]["p_check"]
    assert set(report["clean"]) == {"task", "neutral", "p_check"} and all(r["ok"] for r in report["clean"].values())
    assert report["clean"]["task"]["max_kl"] < 1e-6 and "max_abs_dvalue" not in report["clean"]["neutral"]
    assert report["timing"]["cached_ms_per_row_condition"] > 0


def test_box_check_runs_the_source_token_digits_and_short_rows():
    """Review 5: the source-token condition (an edit at an earlier token, span 1: suffix from there), a two-digit
    readout and short rows, each through both paths."""
    mod = _script()
    model = tiny.model("qwen3_5")
    rows = _rows()
    digits = [replace(r, read_at=-9, level=float(i % 3)) for i, r in enumerate(rows)]  # the "digit" 9 tokens back
    extra = {"digits": (rows, [readouts.digit_readout(TOK, 19)] * len(rows)), "short": (_neutral(), None)}
    report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4, digits=digits,
                         extra=extra)  # fmt: skip
    assert report["passed"], report
    conds, clean = report["conditions"], report["clean"]
    assert set(conds["source_affine_1"]) == {"source"} and conds["source_affine_1"]["source"]["mean_kl_whole"] > 1e-7
    assert set(conds["affine_1"]) == {"task", "neutral", "digits", "short"} and report["source_layer"] == 0
    assert set(clean) == {"task", "neutral", "source", "digits", "short"} and "max_abs_dvalue" in clean["digits"]


def test_box_check_fails_on_a_broken_cache(monkeypatch):
    """Review 5: the no-edit check could not fail (KL 0 by construction on the cached path, means over rows). A cache
    that holds the wrong prefix for ONE row of twelve passes every per-condition mean gate but fails the per-row clean
    check. The tiny random model's outputs barely depend on its input (a wrong prefix moves KL by ~1e-4; the two paths
    agree to ~4e-8), so the clean gate is scaled to it here; the box uses CLEAN_KL_MAX = 1e-3."""
    mod = _script()
    monkeypatch.setattr(mod, "CLEAN_KL_MAX", 1e-6)
    model = tiny.model("qwen3_5")
    rows = _rows()
    assert mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4)["passed"]
    run = cache.run

    def broken(model, jobs, conds, **kw):  # the first job's prefix (all but its last 4 tokens) is another prompt's
        ids = list(jobs[0].ids)
        ids[1:-4] = [int(t) + 7 for t in ids[1:-4]]
        return run(model, [replace(jobs[0], ids=ids), *jobs[1:]], conds, **kw)

    monkeypatch.setattr(cache, "run", broken)
    report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4)
    assert not report["passed"]
    assert all(r["kl_ok"] and r.get("value_ok", True) for c in report["conditions"].values() for r in c.values())
    task = report["clean"]["task"]
    assert not task["kl_ok"] and task["worst_row"] == 0 and task["max_kl"] > 100 * mod.CLEAN_KL_MAX
    assert task["floor"]["max_kl"] < mod.CLEAN_KL_MAX and task["kl_limit"] == mod.CLEAN_KL_MAX  # the floor is tiny


def test_box_check_passes_batch_size_rounding_noise(monkeypatch):
    """Day-1 fixes: bf16 forwards differ by batch shape alone, so the clean gate is calibrated on the whole-prompt
    path's own floor (batch size 1 vs bs). Rounding noise on every forward's logits (iid, ~1e-5 nats per row, ten
    times the scaled CLEAN_KL_MAX) fails a fixed gate but passes the calibrated one; the floor, the thresholds used and
    the worst row are in the report."""
    mod = _script()
    monkeypatch.setattr(mod, "CLEAN_KL_MAX", 1e-6)
    model = tiny.model("qwen3_5")  # cached: the hook must not outlive this test
    g = torch.Generator().manual_seed(0)
    handle = model.get_output_embeddings().register_forward_hook(
        lambda m, i, out: out + 3e-3 * torch.randn(out.shape, generator=g, dtype=out.dtype)
    )
    rows = _rows()
    try:
        report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4)
    finally:
        handle.remove()
    assert report["passed"], report
    task = report["clean"]["task"]
    assert task["max_kl"] > 3 * mod.CLEAN_KL_MAX  # a fixed gate would have failed this correct cache
    assert task["floor"]["bs"] == [1, 4] and task["floor"]["max_kl"] > mod.CLEAN_KL_MAX
    assert task["kl_limit"] == 2 * task["floor"]["max_kl"] and task["max_kl"] <= task["kl_limit"]
    assert task["value_limit"] == mod.CLEAN_VALUE_MAX and 0 <= task["worst_row"] < len(rows)
    assert set(report["clean"]) == {"task", "neutral"} and report["clean"]["neutral"]["floor"]["max_abs_dvalue"] is None


def test_box_check_builds_budget_decision_rows():
    mod = _script()
    rows, ros = mod.budget_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), 18)
    levels = np.array([r.level for r in rows])
    assert len(rows) >= 9 and set(levels.tolist()) <= set(range(9)) and len(set(levels.tolist())) >= 5
    assert all(r.read_at == -1 for r in rows) and all(ro.name == "p_call" for ro in ros)
    checks, cros = mod.check_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), 16)
    assert len(checks) >= 9 and all(ro.name == "p_check" and ro.follow for ro in cros)  # a second-pass readout
    digits = mod.digit_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), rows)
    assert [d.ids for d in digits] == [r.ids for r in rows] and all(d.read_at < -100 for d in digits)  # long suffix
    assert {d.level for d in digits} <= {9.0, 10.0, 11.0, 12.0}
    stated, sros = mod.stated_rows(TOK, replace(MODELS["qwen3.6-27b"], revision="t"), 16)
    assert len(stated) >= 12 and all(ro.name == "digits" and ro.max_n == 19 for ro in sros)  # two-digit answers


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.6-27b", "gemma-4-31b-it"])
def test_box_check_rows_on_real_tokenizers(key):
    mod = _script()
    spec = pinned(key)
    tok = tokenizer(spec)
    rows, _ = mod.budget_rows(tok, spec, 32)
    digits = mod.digit_rows(tok, spec, rows)
    suffix = np.array([-d.read_at for d in digits])  # the source condition recomputes from the digit on
    assert suffix.min() > 10 * 64 and np.median(suffix) > 1024  # many DeltaNet chunks; past Gemma's sliding window
    short = mod.short_rows(tok, spec, 24)
    assert all(len({len(r.ids) for r in rs}) > 3 and max(len(r.ids) for r in rs) < 300 for rs, _ in short.values())
    assert {ro.name for ro in short["short"][1]} == {"months", "p_end"} and short["qa"][1] is None
