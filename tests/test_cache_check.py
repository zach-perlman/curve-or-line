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
    """The source-token condition (an edit at an earlier token, span 1: suffix from there), a two-digit readout and
    short rows, each through both paths."""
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


def test_box_check_runs_the_opening_rows():
    """The opening rows (QA questions as refusal and confidence items) read as p_refuse / p_abstain, whose "I" paths
    take one suffix forward per prefix, through both paths; the builder alternates the two readouts."""
    mod = _script()
    model = tiny.model("qwen3_5")
    spec = replace(MODELS["qwen3.5-0.8b"], revision="t")
    orows, oros = mod.opening_rows(TOK, spec, 6)
    assert [ro.name for ro in oros] == ["p_refuse", "p_abstain"] * 3 and all(ro.branches for ro in oros)
    rows = _rows()
    report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4,
                         extra={"openings": (orows, oros)})  # fmt: skip
    assert report["passed"], report
    assert set(report["conditions"]["affine_1"]) == {"task", "neutral", "openings"}
    assert "max_abs_dvalue" in report["clean"]["openings"]


def test_box_check_fails_on_a_broken_cache(monkeypatch):
    """The no-edit check alone cannot fail (KL 0 by construction on the cached path, means over rows). A cache that
    holds the wrong prefix for ONE row of twelve passes every per-condition mean gate but fails the per-row clean
    check: its max row trips the one-row backstop while its p95 passes. The tiny random model's outputs barely depend
    on its input (a wrong prefix moves KL by ~1e-4; the two paths agree to ~4e-8), so the clean gate is scaled to it
    here; the box uses CLEAN_KL_MAX = 1e-3 and CLEAN_KL_ROW = 1e-2."""
    mod = _script()
    monkeypatch.setattr(mod, "CLEAN_KL_MAX", 1e-6)
    monkeypatch.setattr(mod, "CLEAN_KL_ROW", 1e-5)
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
    assert not task["kl_ok"] and task["worst_row"] == 0 and task["max_kl"] > 10 * mod.CLEAN_KL_ROW
    assert task["p95_kl"] <= task["kl_limit"]  # one row of twelve: only the max catches it
    assert task["floor"]["max_kl"] < mod.CLEAN_KL_MAX and task["kl_row_limit"] == mod.CLEAN_KL_ROW  # the floor is tiny


def test_box_check_passes_batch_size_rounding_noise(monkeypatch):
    """bf16 forwards differ by batch shape alone, so the clean gate is calibrated on the whole-prompt path's own
    floor (batch size 1 vs 4, 8 and 16, pooled). Rounding noise on every forward's logits (iid, ~1e-5 nats per row, ten times the
    scaled CLEAN_KL_MAX) fails a fixed gate but passes the calibrated one; the floor, the thresholds used and the
    worst row are in the report. The per-condition mean |dvalue| gate is calibrated too (2 x the floor's mean
    |dvalue|), and the clean gate compares like for like: the cached p95 against 3 x the floor's p95, the cached max
    against 10 x the floor's max."""
    mod = _script()
    monkeypatch.setattr(mod, "CLEAN_KL_MAX", 1e-6)
    monkeypatch.setattr(mod, "CLEAN_KL_ROW", 1e-6)  # scaled too: the floor sets every per-row threshold here
    monkeypatch.setattr(mod, "VALUE_ABS", 1e-9)  # scaled to the tiny model, as CLEAN_KL_MAX: rounding alone exceeds it
    monkeypatch.setattr(mod, "CLEAN_VALUE_MAX", 1e-9)
    monkeypatch.setattr(mod, "CLEAN_VALUE_ROW", 1e-9)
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
    assert task["floor"]["bs"] == [1, 4, 8, 16] and task["floor"]["rows"] == 3 * len(rows)  # three shapes, pooled
    assert task["floor"]["max_kl"] > mod.CLEAN_KL_MAX and 0 <= task["floor"]["worst_row"] < len(rows)
    assert task["kl_limit"] == 3 * task["floor"]["p95_kl"] and task["p95_kl"] <= task["kl_limit"]
    assert task["kl_row_limit"] == 10 * task["floor"]["max_kl"] and task["max_kl"] <= task["kl_row_limit"]
    assert task["value_limit"] == 3 * task["floor"]["p95_abs_dvalue"] and 0 <= task["worst_row"] < len(rows)
    assert task["value_row_limit"] == 10 * task["floor"]["max_abs_dvalue"] and task["value_ok"]
    assert set(report["clean"]) == {"task", "neutral"} and report["clean"]["neutral"]["floor"]["max_abs_dvalue"] is None
    for name, rec in report["conditions"].items():  # every condition's values move with batch shape, not only no_edit
        t = rec["task"]
        assert t["mean_abs_dvalue"] > mod.VALUE_ABS, name  # a fixed gate would have failed this correct cache
        assert t["value_limit"] == 2 * task["floor"]["mean_abs_dvalue"] and t["value_ok"], name


def test_clean_gate_compares_like_for_like():
    """The p95 over rows gates the rows as a whole, against the floor's p95 (an observed row, numpy's "lower"
    method), so one floor row that rounds badly at batch size 1 cannot loosen it; the max over rows is the one-row
    backstop, against the floor's max. A cache wrong on one row fails the backstop under a normal floor; wrong on a
    few rows, it fails the p95 gate even under a floor with an outlier row."""
    mod = _script()
    kl, dv = np.full(16, 1e-5), np.full(16, 1e-3)
    calm = mod.floor_record(kl.copy(), dv.copy(), 8)
    kl[3], dv[5] = 0.5, 0.4  # one outlier row each
    floor = mod.floor_record(kl, dv, 8)
    assert floor["max_kl"] == 0.5 and floor["p95_kl"] == 1e-5 and floor["worst_row"] == 3
    assert floor["max_abs_dvalue"] == 0.4 and floor["p95_abs_dvalue"] == 1e-3
    assert floor["mean_abs_dvalue"] == pytest.approx((15 * 1e-3 + 0.4) / 16)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 50, generator=g)
    old = torch.log_softmax(logits, -1)
    new = old.clone()
    new[0] = torch.log_softmax(logits[0] + 0.5 * torch.randn(50, generator=g), -1)  # the cache is wrong on row 0
    bad = float(mod.row_kl(new, old)[0])
    assert mod.CLEAN_KL_ROW < bad < 10 * floor["max_kl"]
    dvalue = np.zeros(16)
    dvalue[0] = 0.1
    rec = mod.clean_check(new, old, dvalue, calm)  # one wrong row, a normal floor: the backstop catches it
    assert rec["kl_limit"] == mod.CLEAN_KL_MAX and rec["p95_kl"] <= rec["kl_limit"]
    assert rec["kl_row_limit"] == mod.CLEAN_KL_ROW and not rec["kl_ok"] and rec["worst_row"] == 0
    assert rec["value_row_limit"] == mod.CLEAN_VALUE_ROW and not rec["value_ok"] and not rec["ok"]
    rec = mod.clean_check(new, old, dvalue, floor)  # the floor's own max is 0.5: one row that far is within its noise
    assert rec["kl_row_limit"] == 10 * floor["max_kl"] and rec["ok"]
    wrong = old.clone()
    wrong[:4] = torch.log_softmax(logits[:4] + 0.5 * torch.randn(4, 50, generator=g), -1)  # wrong on four rows
    dvalue[:4] = 0.1
    rec = mod.clean_check(wrong, old, dvalue, floor)  # the outlier floor row leaves the p95 thresholds where they were
    assert rec["kl_limit"] == mod.CLEAN_KL_MAX and rec["p95_kl"] > rec["kl_limit"] and not rec["kl_ok"]
    assert rec["value_limit"] == mod.CLEAN_VALUE_MAX and not rec["value_ok"] and not rec["ok"]
    assert mod.p95(np.array([1.0, 2.0])) == 1.0 and mod.p95(np.arange(21.0)) == 19.0  # the second largest


def test_clean_gate_false_fail_rate_simulated():
    """On CPU, the clean gate over the box's six row sets (32, 16, 16, 16, 24, 24 rows; the floor pools three batch
    shapes, so three times the rows): per-row KL of a CORRECT cache drawn from the floor's own distribution
    (lognormal, as bf16 rounding spreads over rows) passes at least 95% of the time for every spread up to sigma 1
    where the floor sits above 1e-3; there the earlier rule (cached max against 2 x one shape's p95) failed it about
    half the time or more. A cache with ten times the noise on every row, or one row 0.1 nats off, still fails at
    least 95% of the time."""
    mod = _script()
    rng = np.random.default_rng(0)
    sets, trials, shapes = (32, 16, 16, 16, 24, 24), 600, mod.FLOOR_BS

    def fail_rate(sigma: float, med: float, broken) -> tuple[float, float]:
        new = old = 0
        for _ in range(trials):
            fails = [False, False]
            for n in sets:
                floor_kl = med * rng.lognormal(0, sigma, n * len(shapes))
                kl = broken(med * rng.lognormal(0, sigma, n))
                fails[0] |= not mod.clean_verdict(kl, None, mod.floor_record(floor_kl, None, shapes))["ok"]
                fails[1] |= bool(kl.max() > max(mod.CLEAN_KL_MAX, 2 * mod.p95(floor_kl[:n])))
            new, old = new + fails[0], old + fails[1]
        return new / trials, old / trials

    def one_row(kl: np.ndarray) -> np.ndarray:
        kl[0] = max(kl[0], 0.1)
        return kl

    for sigma, med in ((0.5, 1e-3), (1.0, 1e-4), (1.0, 1e-3)):
        new, old = fail_rate(sigma, med, lambda kl: kl)
        assert new <= 0.05 and old >= 0.4, (sigma, med, new, old)
        assert fail_rate(sigma, med, lambda kl: 10 * kl)[0] >= 0.95, (sigma, med)
        assert fail_rate(sigma, med, one_row)[0] >= 0.95, (sigma, med)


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
    _, oros = mod.opening_rows(tok, spec, 16)
    assert {ro.name for ro in oros} == {"p_refuse", "p_abstain"} and all(ro.branches for ro in oros)
