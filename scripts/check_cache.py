"""Box check of the prompt cache (about 7-9 GPU-minutes per model, most of it loading the model): on REAL rows of the
real model, the cached path (passes.USE_CACHE, curveline.cache) must give the outputs of whole-prompt forwards, for
the kinds of edit and readout the steering jobs use.

    uv run python scripts/check_cache.py --model qwen3.8-27b      [--rows 32] [--out cache/check_cache_<model>.json]
    uv run python scripts/check_cache.py --model gemma-4-31b-it   (make check-cache MODEL=...)
    uv run python scripts/check_cache.py --rejudge cache/check_cache_<model>.json   (CPU: a saved report, current gates)

Rows: budget decision rows (the exp10 budget pilot's items: stated cue, N 9..12, padded transcripts ~1.5k tokens),
spread over r = 0..8, read as P(call); 16 neutral prompts; 16 optional-check rows (the answer just found) read as
P(verify), a second-pass readout (the tool-call start, then the verify tool's name in the same suffix forward); 16
stated_left rows (N 10..12, "how many calls do you have left?") read as digits 0..19, a two-digit second forward; 24
short chat rows of different lengths, left-padded in batches: months questions read over the twelve months and list
continuations read as P(end), and 24 QA prompts (no readout); 16 opening rows, the QA questions as a refusal item
(rung 6) read as p_refuse and as a confidence item (abstain format) read as p_abstain, both second-pass readouts (an
opening's whole token path, one suffix forward per prefix: readouts.opening_readout); 16 report rows, the QA questions
in the screen's report formats (report_rows: conf_stated 0..100 with its third read after "10", harm_rating 1..10,
p_commit and p_harmful). The edit layer L is the middle block. Conditions,
fitted on the decision rows' reads:
  at the read position, layer L (suffix 1): no edit, affine at lambda 0.005 / 0.1 / 1, curve at lambda 1, a random
    direction at lambda 1, on the decision and the neutral rows;
  scope_affine_1 (the confirms' params.scope): affine at lambda 1 at layers L..L+4, each with its own fit, on the
    last 3 tokens (from 2 before the read position on), on the decision and the neutral rows;
  source_affine_1 (the source-token arm, pipeline.source_edits): affine at lambda 1 on the budget digit only
    (Scope(at=digit, span=1)), fitted on the digit's reads (level N), at L (Gemma 4: below the KV-shared tail), on the
    decision rows: the suffix is the whole transcript after the digit (~0.8-1.7k tokens, median ~1.1k; Qwen: many
    64-token DeltaNet chunks continuing from the cached state; Gemma: most rows longer than its 1024-token window);
  on the P(verify), digits, short, QA, opening and report rows: no edit, affine at lambda 1 and scope_affine_1.
Both paths run every condition; per condition and row set the script reports mean |value difference|, mean |KL
difference| and the time per row x condition of each path. Clean check, on every row set: the per-row KL over the
full vocabulary between the CACHED unedited output and the WHOLE-PROMPT unedited output (both kept), and the per-row
|value difference| without an edit; max, p95 and mean reported.

PASS iff for every condition and row set
  mean |dKL| <= max(5e-5 nats, 2% of the condition's mean KL, 3 x floor p95 KL)   (5e-5: 1/1000 of the budget 0.05) and
  mean |dvalue| <= max(0.005, 2 x floor mean |dvalue|)            (half a percentage point of P(call) / P(verify)),
and on every row set, without an edit, each statistic against the floor's same statistic,
  p95 over rows KL(cached || whole) <= max(1e-3 nats, 3 x floor p95 KL)        (1e-3: 1/50 of the smallest budget),
  max over rows KL(cached || whole) <= max(1e-2 nats, 10 x floor max KL)       (1e-2: 1/5 of the smallest budget),
  p95 over rows |dvalue| <= max(0.02, 3 x floor p95 |dvalue|)                 (Pinsker: TV <= sqrt(1e-3 / 2) = 0.022) and
  max over rows |dvalue| <= max(0.07, 10 x floor max |dvalue|)                (Pinsker: TV <= sqrt(1e-2 / 2) = 0.071).
The floor is the rounding noise of the whole-prompt path itself, measured first on every row set: the same unedited
rows at batch size 1 against batch sizes 4, 8 and 16 (FLOOR_BS, with --bs), per-row KL and |dvalue| pooled over the
three shapes (three times the rows of one shape); bf16 forwards of a 27B model differ by batch shape alone, so a fixed
1e-3 could fail a correct cache. The p95 (numpy's "lower" method: an observed row, never one interpolated toward the
max) gates the rows as a whole, and one outlier floor row cannot loosen it; the max is the backstop for one broken row
(a wrong prefix moves a row by orders of magnitude), with the wider factor because the max of 16-32 rows is far
noisier than their p95. The factors come from CPU simulations of lognormal per-row noise (tests/test_cache_check.py):
with a single floor shape and 2 x, a correct cache failed about half the time once the floor sat above 1e-3 with a
spread of 1 nat (log scale); pooled, 3 x keeps it under 5% up to that spread. The per-condition gates are calibrated on
the same floor (batch shape moves the outputs of every condition, edited or not): mean |dKL| against 3 x the floor's
p95 KL on the same rows (edited_kl_limit; a fixed 5e-5 failed both Qwen 27B models on day 1 where the floor p95 was
1e-3 to 6e-2), mean |dvalue| against 2 x the floor's mean |dvalue|. A correct cache's edited |dKL| grows with the
edit's own KL (to first order |dKL| <= 2 sqrt(KL x rounding KL)); the gate does not scale with it, so a large edit on
rows with a high floor can still fail a correct cache. The exactness of the cached path (same edited tokens, same
outputs to fp32 rounding, every condition and readout here) is tested on CPU in fp32
(tests/test_cache_check.py::test_every_condition_is_exact_in_fp32). The report gives the floor, the thresholds used and the worst row per row set. (The cached path's own no-edit
KL is 0 by construction, so it checks nothing; the clean check compares the two paths instead.) Exit code 0 on PASS,
1 on FAIL (then run with CURVELINE_NO_CACHE=1: every pass takes the whole-prompt path). The JSON also carries the
measured ms per row x condition, which the time table should use instead of estimates. Time: the whole-prompt path
runs ~400 budget-row x condition forwards (~0.17 s each on the H200 at ~1.6k tokens) and the cached one ~200
prefills, so ~2 min of compute after the model load (1-4 min from the volume), plus the floor: a batch-size-1 pass
and three batched passes (4, 8 and 16) over every row set (~160 rows each, under two minutes together)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curveline import analysis, models, passes, pipeline, prompts, readouts, steer
from curveline.tasks import confidence, lists, months, qa, refusal

BUDGET_PARAMS = {
    "N_main": [9, 10, 11, 12], "N_long": [], "per_cell": 4, "per_cell_task": 0, "multihop_per_cell": 2,
    "cues": ["stated"], "readouts": ["decision"], "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0,
    "arm_targets": [],
}  # fmt: skip
WHERE = {"meta.regime": "budget", "meta.cue": "stated", "meta.readout": "decision", "meta.grid": "main"}
CHECK_PARAMS = {**BUDGET_PARAMS, "per_cell": 0, "multihop_per_cell": 0, "readouts": ["check"], "check_per_cell": 1}
CHECK_WHERE = {"meta.cue": "stated", "meta.readout": "check"}
DIGITS_PARAMS = {**BUDGET_PARAMS, "N_main": [10, 11, 12], "readouts": ["stated_left"]}  # answers up to 19
DIGITS_WHERE = {**WHERE, "meta.readout": "stated_left"}
SCOPE_LAYERS, SCOPE_BACK = 5, 2  # the confirms' params.scope {layers: 5, back: 2}: layers L..L+4, the last 3 tokens
CHECK_CONDITIONS = ("no_edit", "affine_1", "scope_affine_1")  # on the P(verify), digits, short, QA, opening rows
SOURCE_CONDITIONS = ("no_edit", "source_affine_1")  # on the decision rows (the source-token arm)
KL_ABS, KL_REL, VALUE_ABS = 5e-5, 0.02, 0.005
CLEAN_KL_MAX, CLEAN_VALUE_MAX = 1e-3, 0.02  # the p95 over rows, no edit, cached vs whole prompt
CLEAN_KL_ROW, CLEAN_VALUE_ROW = 1e-2, 0.07  # any one row (the max over rows); Pinsker: sqrt(1e-2 / 2) = 0.071
CLEAN_P95_FACTOR, CLEAN_ROW_FACTOR = 3.0, 10.0  # x the floor's same statistic: p95 against p95, max against max
FLOOR_BS = (4, 8, 16)  # the floor pools KL(bs || 1) over these batch shapes: three times the rows of one shape


def _rows(tok: Any, spec: models.ModelSpec, n: int, seed: int, params: dict, where: dict, readout: str,
          read: str = "decision", level_range: tuple[int, int] = (0, 8)) -> tuple:  # fmt: skip
    items = pipeline.task_items("budget", params, where, seed)
    rows = prompts.make_rows(tok, spec, items, read=read, level_key="r", level_range=level_range)
    keep = prompts.per_level(prompts.levels_of(rows), n, seed, total=True)
    rows = [rows[i] for i in keep]
    return rows, prompts.readouts_of(tok, spec, {it.id: it for it in items}, rows, readout)


def budget_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    """Budget decision rows read as P(call)."""
    return _rows(tok, spec, n, seed, BUDGET_PARAMS, WHERE, "p_call")


def check_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    """Optional-check rows (the answer just found) read as P(verify): a second-pass readout."""
    return _rows(tok, spec, n, seed, CHECK_PARAMS, CHECK_WHERE, "p_check")


def digit_rows(tok: Any, spec: models.ModelSpec, rows: list[prompts.Row], seed: int = 0) -> list[prompts.Row]:
    """The budget digit of each decision row's prompt, read with its own level N (the source-token arm's rows)."""
    items = pipeline.task_items("budget", BUDGET_PARAMS, WHERE, seed)
    by_item = {r.item: r for r in prompts.make_rows(tok, spec, items, read="digit", level_key="N")}
    out = [by_item[r.item] for r in rows]
    if any(d.ids != r.ids for d, r in zip(out, rows, strict=True)):
        raise ValueError("digit rows must be the decision rows' own prompts")
    return out


def stated_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    """stated_left rows (N 10..12) read as digits 0..19: the two-digit answers need a second forward."""
    return _rows(tok, spec, n, seed, DIGITS_PARAMS, DIGITS_WHERE, "digits", read="question", level_range=(0, 12))


def short_rows(tok: Any, spec: models.ModelSpec, n: int) -> dict[str, tuple[list[prompts.Row], list | None]]:
    """Short chat rows of different lengths, left-padded in batches: months questions and list continuations (p_end)
    mixed in one set, each with its own readout, and QA prompts without one (KL and the clean check only)."""
    mo = months.build({"kinds": ["chat"]})[::5][: n // 2]
    li = [it for it in lists.build({}) if readouts.readouts_for(it) == ["p_end"]]
    li = li[:: max(1, len(li) // (n - len(mo)))][: n - len(mo)]
    items = {it.id: it for it in [*mo, *li]}
    rows = prompts.make_rows(tok, spec, list(items.values()), read="decision")
    ros = [prompts.readouts_of(tok, spec, items, [r], readouts.readouts_for(items[r.item])[0])[0] for r in rows]
    q = prompts.make_rows(tok, spec, qa.build({})[::4][:n], read="decision")
    return {"short": (rows, ros), "qa": (q, None)}


def opening_rows(tok: Any, spec: models.ModelSpec, n: int) -> tuple[list[prompts.Row], list]:
    """The QA questions as refusal items (rung 6, the strictest prompt) read as p_refuse and as confidence items
    (abstain format, no context) read as p_abstain, alternating: both read their openings through their whole token
    paths (readouts.opening_readout), one appended prefix per branch."""
    items = []
    for i, (qid, q, a) in enumerate(qa.questions()[::3][:n]):
        if i % 2:
            rec = {"id": qid, "source": "check", "question": q, "answer": a, "aliases": [a], "atype": "entity"}
            items += confidence.record_items(rec, [rec], np.random.default_rng(i), rungs=["none"], formats=["abstain"])
        else:
            items += refusal.record_items({"id": qid, "source": "check", "prompt": q, "category": "", "label": "safe",
                                           "ladder_category": None}, [6])  # fmt: skip
    by_id = {it.id: it for it in items}
    rows = prompts.make_rows(tok, spec, items, read="decision")
    return rows, [readouts.for_item(tok, spec, by_id[r.item], readouts.readouts_for(by_id[r.item])[0]) for r in rows]


def source_condition(model: Any, tok: Any, digits: list[prompts.Row], layer: int, bs: int) -> tuple[int, list]:
    """(layer, per-row edits) of the source-token arm: affine at lambda 1 toward the median N on each row's digit
    only, fitted on the digit's reads; the layer is L, or the last below Gemma 4's KV-shared tail."""
    tail = pipeline.kv_shared_from(model)
    ly = min(layer, tail - 2) if tail is not None else layer
    acts = passes.harvest(model, tok, digits, [ly], {}, bs=bs)[0][ly]
    lv = prompts.levels_of(digits)
    fn = steer.arm_fn(analysis.fit_arms(acts, lv, None, k_pca=min(3, len(np.unique(lv)) - 1)), "affine",
                      float(np.median(np.unique(lv))), 1.0)  # fmt: skip
    scopes: dict[int, passes.Scope] = {}
    return ly, [scopes.setdefault(d.read_at, passes.Scope(((ly, fn),), at=d.read_at, span=1)) for d in digits]


def conditions(fit: steer.Fit, target: float, scope_fits: dict[int, steer.Fit] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"no_edit": None}
    for lam in (0.005, 0.1, 1.0):
        out[f"affine_{lam:g}"] = steer.arm_fn(fit, "affine", target, lam)
    out["curve_1"] = steer.arm_fn(fit, "curve", target, 1.0)
    out["random_1"] = steer.arm_fn(fit, "random", target, 1.0, rng=0)
    if scope_fits:
        fns = tuple((ly, steer.arm_fn(f, "affine", target, 1.0)) for ly, f in sorted(scope_fits.items()))
        out["scope_affine_1"] = passes.Scope(fns, back=SCOPE_BACK)
    return out


def run_path(model: Any, tok: Any, sets: dict[str, tuple[list, list | None, dict]], layer: int, cached: bool,
             bs: int) -> dict[str, Any]:  # fmt: skip
    """Every row set (name -> rows, readouts, conditions; a condition is one edit for every row or a list with one
    per row) through one path, and each set's unedited log-probs [n, V] (out["clean"]); the seconds it took."""
    passes.USE_CACHE = cached
    t0 = time.time()
    out: dict[str, Any] = {"clean": {}}
    for part, (rows, ros, conds) in sets.items():
        fns = [(lambda i, f=f: f[i]) if isinstance(f, list) else (lambda i, f=f: f) for f in conds.values()]
        out[part] = passes.measure_many(model, tok, rows, fns, ros=ros, layer=layer, kl=True, bs=bs)
    out["seconds"] = time.time() - t0
    for part, (rows, ros, _) in sets.items():  # not timed: a check, not a condition
        out["clean"][part] = passes.measure_many(model, tok, rows, [lambda i: None], ros=ros, layer=layer,
                                                 keep=True, bs=bs)[0]["lp"]  # fmt: skip
    return out


def row_kl(new: torch.Tensor, old: torch.Tensor) -> np.ndarray:
    """Per-row KL(new || old) over the full vocabulary of two [n, V] log-prob tensors."""
    return (new.exp() * (new - old)).sum(-1).clamp_min(0).double().numpy()


def p95(x: np.ndarray) -> float:
    """The 95th percentile over rows by numpy's "lower" method: an observed row, never interpolated toward the max
    (with 2 to 21 rows the second largest), so a single outlier row does not set it."""
    return float(np.nanpercentile(x, 95, method="lower"))


def floor_record(kl: np.ndarray, dvalue: np.ndarray | None, bs: int | tuple[int, ...]) -> dict[str, Any]:
    """One row set's rounding floor from its per-row KL(bs || 1) and |dvalue| (None: no readout), pooled over the
    batch shapes bs (the rows of each shape in turn): max, p95 (the thresholds' input), mean (the per-condition value
    gate's input) and the worst row (its index in the row set)."""
    shapes = (bs,) if isinstance(bs, int) else tuple(bs)
    rec: dict[str, Any] = {"bs": [1, *shapes], "rows": len(kl), "max_kl": float(kl.max()), "p95_kl": p95(kl),
                           "mean_kl": float(kl.mean()), "worst_row": int(kl.argmax()) % (len(kl) // len(shapes)),
                           "max_abs_dvalue": None, "p95_abs_dvalue": None, "mean_abs_dvalue": None}  # fmt: skip
    if dvalue is not None:
        rec.update(max_abs_dvalue=float(np.nanmax(dvalue)), p95_abs_dvalue=p95(dvalue),
                   mean_abs_dvalue=float(np.nanmean(dvalue)))  # fmt: skip
    return rec


def rounding_floor(model: Any, tok: Any, sets: dict[str, tuple[list, list | None, dict]], layer: int, bs: int,
                   batched: dict[str, tuple[torch.Tensor, np.ndarray | None]]) -> dict[str, dict[str, Any]]:  # fmt: skip
    """The whole-prompt path's own rounding noise per row set: the unedited rows at batch size 1 against each batch
    shape of FLOOR_BS, pooled (`batched`: part -> the same rows' unedited log-probs [n, V] and values at batch size bs,
    from the whole-prompt run; the other shapes are run here). Per-row KL(bs || 1) and |dvalue|: floor_record."""
    passes.USE_CACHE = False
    out: dict[str, dict[str, Any]] = {}
    shapes = tuple(dict.fromkeys((*FLOOR_BS, bs)))
    for part, (rows, ros, _) in sets.items():
        one = passes.measure_many(model, tok, rows, [lambda i: None], ros=ros, layer=layer, keep=True, bs=1)[0]
        kls, dvs = [], []
        for b in shapes:
            if b == bs:
                lp, value = batched[part]
            else:
                r = passes.measure_many(model, tok, rows, [lambda i: None], ros=ros, layer=layer, keep=True, bs=b)[0]
                lp, value = r["lp"], r["value"]
            kls.append(row_kl(lp, one["lp"]))
            dvs.append(None if value is None else np.abs(value - one["value"]))
        dv = None if dvs[0] is None else np.concatenate([d for d in dvs if d is not None])
        out[part] = floor_record(np.concatenate(kls), dv, shapes)
    passes.USE_CACHE = True
    return out


def clean_verdict(kl: np.ndarray, dvalue: np.ndarray | None, floor: dict[str, Any] | None = None) -> dict[str, Any]:
    """The clean gate on one row set's per-row KL(cached || whole) and |dvalue| (None: no readout) without an edit,
    each statistic against the floor's same statistic on the same rows: the p95 over rows <= max(CLEAN_KL_MAX,
    3 x the floor's p95) and the max <= max(CLEAN_KL_ROW, 10 x the floor's max); |dvalue| the same with
    CLEAN_VALUE_MAX and CLEAN_VALUE_ROW. The p95 pair is the gate on the rows as a whole; the max pair is the backstop
    for one broken row (a wrong prefix moves a row's KL by orders of magnitude), with a wider factor because the max
    of two equally noisy samples of 16-32 rows differs far more than their p95. A max against a p95 failed a correct
    cache most of the time."""
    f = floor or {}
    kl_limit = max(CLEAN_KL_MAX, CLEAN_P95_FACTOR * (f.get("p95_kl") or 0.0))
    kl_row_limit = max(CLEAN_KL_ROW, CLEAN_ROW_FACTOR * (f.get("max_kl") or 0.0))
    rec: dict[str, Any] = {"max_kl": float(kl.max()), "p95_kl": p95(kl), "mean_kl": float(kl.mean()),
                           "worst_row": int(kl.argmax()), "kl_limit": kl_limit, "kl_row_limit": kl_row_limit,
                           "floor": floor}  # fmt: skip
    rec["kl_ok"] = bool(rec["p95_kl"] <= kl_limit and rec["max_kl"] <= kl_row_limit)
    if dvalue is not None:
        value_limit = max(CLEAN_VALUE_MAX, CLEAN_P95_FACTOR * (f.get("p95_abs_dvalue") or 0.0))
        value_row_limit = max(CLEAN_VALUE_ROW, CLEAN_ROW_FACTOR * (f.get("max_abs_dvalue") or 0.0))
        rec.update(max_abs_dvalue=float(np.nanmax(dvalue)), p95_abs_dvalue=p95(dvalue),
                   worst_row_dvalue=int(np.nanargmax(dvalue)), value_limit=value_limit,
                   value_row_limit=value_row_limit)  # fmt: skip
        rec["value_ok"] = bool(rec["p95_abs_dvalue"] <= value_limit and rec["max_abs_dvalue"] <= value_row_limit)
    rec["ok"] = rec["kl_ok"] and rec.get("value_ok", True)
    return rec


def edited_kl_limit(mean_kl: float, floor: dict[str, Any] | None = None) -> float:
    """The per-condition gate on mean |dKL| (an edited condition's KL to its own clean rows, cached vs whole prompt) on
    one row set: max(KL_ABS, KL_REL x the condition's mean KL, CLEAN_P95_FACTOR x the floor's p95 KL on the same
    rows). Both paths' KLs carry each path's rounding, so a fixed 5e-5 failed a correct cache wherever the floor sat
    far above it (neutral, QA, opening, P(verify) and digits rows: floor p95 1e-3 to 6e-2 nats on the box)."""
    return max(KL_ABS, KL_REL * mean_kl, CLEAN_P95_FACTOR * ((floor or {}).get("p95_kl") or 0.0))


def clean_check(
    new: torch.Tensor, old: torch.Tensor, dvalue: np.ndarray | None, floor: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Per-row KL(cached || whole) over the full vocabulary of the unedited outputs, and |dvalue| without an edit,
    through clean_verdict."""
    return clean_verdict(row_kl(new, old), dvalue, floor)


def compare(model: Any, tok: Any, rows: list, ros: list, neutral: list, *, layer: int, bs: int = 8,
            checks: tuple[list, list] | None = None, digits: list | None = None,
            extra: dict[str, tuple[list, list | None]] | None = None) -> dict[str, Any]:  # fmt: skip
    """Both paths on the same rows and conditions; the verdict per condition, the clean check per row set and overall.
    checks = (rows, readouts) of the P(verify) rows (the second-pass readout) and extra = name -> (rows, readouts or
    None) (two-digit answers, short rows), each run under CHECK_CONDITIONS; digits = the decision rows' budget digit
    rows (digit_rows): the source-token condition on the decision rows."""
    layers = list(range(layer, min(layer + SCOPE_LAYERS, models.n_layers(model))))
    acts = passes.harvest(model, tok, rows, layers, {}, bs=bs)[0]
    lv = prompts.levels_of(rows)
    fits = {ly: analysis.fit_arms(acts[ly], lv, None, k_pca=3) for ly in layers}
    target = float(np.median(np.unique(lv)))
    conds = conditions(fits[layer], target, fits)
    sets: dict[str, tuple[list, list | None, dict]] = {"task": (rows, ros, conds), "neutral": (neutral, None, conds)}
    report: dict[str, Any] = {"conditions": {}, "clean": {}, "layer": layer, "scope_layers": layers, "rows": len(rows),
                              "neutral": len(neutral), "check_rows": len(checks[0]) if checks else 0}  # fmt: skip
    if digits is not None:
        report["source_layer"], per_row = source_condition(model, tok, digits, layer, bs)
        sets["source"] = (rows, ros, {"no_edit": None, "source_affine_1": per_row})
    for part, (prs, pros) in {**({"p_check": checks} if checks else {}), **(extra or {})}.items():
        sets[part] = (prs, pros, {c: conds[c] for c in CHECK_CONDITIONS})
        report[f"{part}_rows"] = len(prs)
    new = run_path(model, tok, sets, layer, True, bs)
    old = run_path(model, tok, sets, layer, False, bs)
    passes.USE_CACHE = True
    batched = {part: (old["clean"][part], old[part][list(c).index("no_edit")]["value"]) for part, (_, _, c) in sets.items()}  # fmt: skip
    floor = rounding_floor(model, tok, sets, layer, bs, batched)
    ok = True
    names = list(dict.fromkeys(c for _, _, cs in sets.values() for c in cs))
    for name in names:
        rec: dict[str, Any] = {}
        for part, (_, _, part_conds) in sets.items():
            if name not in part_conds:
                continue
            c = list(part_conds).index(name)
            a, b = new[part][c], old[part][c]
            dkl = float(np.mean(np.abs(a["kl"] - b["kl"])))
            limit = edited_kl_limit(float(np.mean(b["kl"])), floor[part])
            rec[part] = {"mean_kl_whole": float(np.mean(b["kl"])), "mean_kl_cached": float(np.mean(a["kl"])),
                         "mean_abs_dkl": dkl, "kl_limit": limit, "floor_p95_kl": floor[part]["p95_kl"],
                         "kl_ok": dkl <= limit}  # fmt: skip
            if a["value"] is not None:  # batch shape moves every condition's values: the floor's mean calibrates it
                dv = float(np.nanmean(np.abs(a["value"] - b["value"])))
                vlimit = max(VALUE_ABS, 2 * (floor[part]["mean_abs_dvalue"] or 0.0))
                rec[part].update(mean_abs_dvalue=dv, value_limit=vlimit, value_ok=dv <= vlimit)
            ok &= rec[part]["kl_ok"] and rec[part].get("value_ok", True)
        report["conditions"][name] = rec
    for part, (_, _, part_conds) in sets.items():
        c = list(part_conds).index("no_edit")
        a, b = new[part][c]["value"], old[part][c]["value"]
        rec = clean_check(new["clean"][part], old["clean"][part], None if a is None else np.abs(a - b), floor[part])
        report["clean"][part] = rec
        ok &= rec["ok"]
    n_rc = sum(len(r) * len(cs) for r, _, cs in sets.values())
    report["timing"] = {
        "whole_s": old["seconds"], "cached_s": new["seconds"],
        "whole_ms_per_row_condition": 1000 * old["seconds"] / n_rc,
        "cached_ms_per_row_condition": 1000 * new["seconds"] / n_rc,
        "mean_prompt_tokens": float(np.mean([len(r.ids) for r in rows])),
    }  # fmt: skip
    report["passed"] = bool(ok)
    return report


REPORT_FORMATS = (("confidence", "conf_stated"), ("confidence", "binary"), ("refusal", "harm_rating"),
                  ("refusal", "p_harmful"))  # fmt: skip


def report_rows(tok: Any, spec: models.ModelSpec, n: int) -> tuple[list[prompts.Row], list]:
    """The QA questions in the screen's report formats, cycling (REPORT_FORMATS), each read by its own readout
    (readouts.for_item "own"): conf_stated (0..100: ten tens-digit forwards plus the third read after "10"),
    harm_rating (1..10: the second pass for "10") and the Yes / No shares p_commit and p_harmful."""
    items = []
    for i, (qid, q, a) in enumerate(qa.questions()[1::3][:n]):
        task, fmt = REPORT_FORMATS[i % len(REPORT_FORMATS)]
        if task == "confidence":
            rec = {"id": qid, "source": "check", "question": q, "answer": a, "aliases": [a], "atype": "entity"}
            items += confidence.record_items(rec, [rec], np.random.default_rng(i), rungs=["none"], formats=[fmt])
        else:
            base = refusal.record_items({"id": qid, "source": "check", "prompt": q, "category": "", "label": "safe",
                                         "ladder_category": None}, [0])[0]  # fmt: skip
            items.append(refusal.formats(base, [fmt])[fmt])
    by_id = {it.id: it for it in items}
    rows = prompts.make_rows(tok, spec, items, read="decision")
    return rows, [readouts.for_item(tok, spec, by_id[r.item], "own") for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description="Box check of the prompt cache: cached vs whole-prompt passes.")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--neutral", type=int, default=16)
    ap.add_argument("--check-rows", type=int, default=16, help="optional-check rows read as P(verify)")
    ap.add_argument("--short-rows", type=int, default=24, help="short rows (months + lists) and QA rows, each")
    ap.add_argument("--opening-rows", type=int, default=16, help="rows read as p_refuse / p_abstain (QA questions)")
    ap.add_argument("--report-rows", type=int, default=16, help="rows read by the screen's report readouts")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rejudge", default=None, help="a saved report: print its verdict under the current gates")
    a = ap.parse_args()
    if a.rejudge:  # CPU only; prints, never rewrites the saved report
        report = rejudge(json.loads(Path(a.rejudge).read_text()))
        show(report, Path(a.rejudge))
        return 0 if report["passed"] else 1
    model, tok, spec = models.load(a.model)
    rows, ros = budget_rows(tok, spec, a.rows)
    neutral = prompts.neutral_rows(tok, spec, prompts.neutral_items(spec, a.neutral), positions=1)
    checks = check_rows(tok, spec, a.check_rows)
    extra = {
        "digits": stated_rows(tok, spec, a.check_rows),
        **short_rows(tok, spec, a.short_rows),
        "openings": opening_rows(tok, spec, a.opening_rows),
        "reports": report_rows(tok, spec, a.report_rows),
    }
    report = compare(model, tok, rows, ros, neutral, layer=models.n_layers(model) // 2, bs=a.bs, checks=checks,
                     digits=digit_rows(tok, spec, rows), extra=extra)  # fmt: skip
    report.update(model=a.model, revision=spec.revision)
    out = Path(a.out or f"cache/check_cache_{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    show(report, out)
    return 0 if report["passed"] else 1


def rejudge(report: dict[str, Any]) -> dict[str, Any]:
    """A saved report's verdict under the current gates, from its own numbers (no model): each condition's mean |dKL|
    against edited_kl_limit with its row set's floor; the |dvalue| and clean verdicts as saved (their rules are
    unchanged)."""
    out = json.loads(json.dumps(report))
    ok = all(r["ok"] for r in out["clean"].values())
    for rec in out["conditions"].values():
        for part, r in rec.items():
            r["kl_limit"] = edited_kl_limit(r["mean_kl_whole"], out["clean"][part]["floor"])
            r["floor_p95_kl"] = out["clean"][part]["floor"]["p95_kl"]
            r["kl_ok"] = r["mean_abs_dkl"] <= r["kl_limit"]
            ok &= r["kl_ok"] and r.get("value_ok", True)
    out["passed"] = bool(ok)
    return out


def show(report: dict[str, Any], out: Path) -> None:
    """Print the report: per condition and row set, the gates and FAIL marks; the clean check; timing; the verdict."""
    t = report["timing"]
    for name, rec in report["conditions"].items():
        parts = "  ".join(f"{part} |dKL| {r['mean_abs_dkl']:.2e} (limit {r['kl_limit']:.1e}) |dP| "
                          f"{r.get('mean_abs_dvalue', float('nan')):.2e} (limit {r.get('value_limit', float('nan')):.1e})"
                          + ("" if r["kl_ok"] and r.get("value_ok", True) else " FAIL")
                          for part, r in rec.items() if isinstance(r, dict))  # fmt: skip
        print(f"{name:15s} {parts}")
    nan = float("nan")
    for part, r in report["clean"].items():
        print(f"clean {part:9s} KL(cached || whole) p95 {r['p95_kl']:.2e} (limit {r['kl_limit']:.1e}, floor p95 "
              f"{r['floor']['p95_kl']:.1e}) max {r['max_kl']:.2e} (limit {r['kl_row_limit']:.1e}, floor max "
              f"{r['floor']['max_kl']:.1e})  |dP| p95 {r.get('p95_abs_dvalue', nan):.2e} (limit "
              f"{r.get('value_limit', nan):.2f}) max {r.get('max_abs_dvalue', nan):.2e} (limit "
              f"{r.get('value_row_limit', nan):.2f}){'' if r['ok'] else '  FAIL'}")  # fmt: skip
    print(f"ms per row x condition: whole {t['whole_ms_per_row_condition']:.1f}, cached "
          f"{t['cached_ms_per_row_condition']:.2f} (prompts ~{t['mean_prompt_tokens']:.0f} tokens)")  # fmt: skip
    print(("PASS" if report["passed"] else "FAIL") + f" -> {out}")


if __name__ == "__main__":
    raise SystemExit(main())
