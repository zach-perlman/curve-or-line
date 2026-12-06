"""Box check of the prompt cache (about 5-6 GPU-minutes per model, most of it loading the model): on REAL budget rows
of the real model, the cached path (passes.USE_CACHE, curveline.cache) must give the readouts and KLs of whole-prompt
forwards, for the three kinds of edit the steering jobs use.

    uv run python scripts/check_cache.py --model qwen3.6-27b      [--rows 32] [--out cache/check_cache_<model>.json]
    uv run python scripts/check_cache.py --model gemma-4-31b-it   (make check-cache MODEL=...)

Rows: budget decision rows (the exp10 budget pilot's items: stated cue, N 9..12, padded transcripts ~1.5k tokens),
spread over r = 0..8, read as P(call); 16 neutral prompts; 16 optional-check rows (the answer just found) read as
P(verify), a second-pass readout (the tool-call start, then the verify tool's name in the same suffix forward). The
edit layer L is the middle block. Conditions, fitted on the decision rows' reads:
  at the read position, layer L (suffix 1): no edit, affine at lambda 0.005 / 0.1 / 1, curve at lambda 1, a random
    direction at lambda 1, on the decision and the neutral rows;
  scope_affine_1 (the confirms' params.scope): affine at lambda 1 at layers L..L+4, each with its own fit, on the
    last 3 tokens (from 2 before the read position on), on the decision and the neutral rows;
  on the check rows (P(verify)): no edit and affine at lambda 1.
Both paths run every condition; per condition and row set the script reports mean |value difference|, mean |KL
difference| and the time per row x condition of each path.

PASS iff for every condition and row set
  mean |dKL| <= max(5e-5 nats, 2% of the condition's mean KL)   (5e-5 = 1/1000 of the smallest budget, 0.05) and
  mean |dvalue| <= 0.005                                          (half a percentage point of P(call) / P(verify)),
and the no-edit condition's cached KL is below 5e-5 everywhere. Exit code 0 on PASS, 1 on FAIL (then run with
CURVELINE_NO_CACHE=1: every pass takes the whole-prompt path). The JSON also carries the measured ms per row x
condition, which the time table should use instead of estimates. Time: the whole-prompt path runs ~260 budget-row x
condition forwards (~0.17 s each on the H200 at ~1.6k tokens) and the cached one ~100 prefills, so ~1.3 min of
compute after the model load (1-4 min from the volume)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, models, passes, pipeline, prompts, steer

BUDGET_PARAMS = {
    "N_main": [9, 10, 11, 12], "N_long": [], "per_cell": 4, "per_cell_task": 0, "multihop_per_cell": 2,
    "cues": ["stated"], "readouts": ["decision"], "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0,
    "arm_targets": [],
}  # fmt: skip
WHERE = {"meta.regime": "budget", "meta.cue": "stated", "meta.readout": "decision", "meta.grid": "main"}
CHECK_PARAMS = {**BUDGET_PARAMS, "per_cell": 0, "multihop_per_cell": 0, "readouts": ["check"], "check_per_cell": 1}
CHECK_WHERE = {"meta.cue": "stated", "meta.readout": "check"}
SCOPE_LAYERS, SCOPE_BACK = 5, 2  # the confirms' params.scope {layers: 5, back: 2}: layers L..L+4, the last 3 tokens
CHECK_CONDITIONS = ("no_edit", "affine_1")  # on the P(verify) rows
KL_ABS, KL_REL, VALUE_ABS = 5e-5, 0.02, 0.005


def _rows(tok: Any, spec: models.ModelSpec, n: int, seed: int, params: dict, where: dict, readout: str) -> tuple:
    items = pipeline.task_items("budget", params, where, seed)
    rows = prompts.make_rows(tok, spec, items, read="decision", level_key="r", level_range=[0, 8])
    keep = prompts.per_level(prompts.levels_of(rows), n, seed, total=True)
    rows = [rows[i] for i in keep]
    return rows, prompts.readouts_of(tok, spec, {it.id: it for it in items}, rows, readout)


def budget_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    """Budget decision rows read as P(call)."""
    return _rows(tok, spec, n, seed, BUDGET_PARAMS, WHERE, "p_call")


def check_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    """Optional-check rows (the answer just found) read as P(verify): a second-pass readout."""
    return _rows(tok, spec, n, seed, CHECK_PARAMS, CHECK_WHERE, "p_check")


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
    """Every row set (name -> rows, readouts, conditions) through one path; the seconds it took."""
    passes.USE_CACHE = cached
    t0 = time.time()
    out: dict[str, Any] = {}
    for part, (rows, ros, conds) in sets.items():
        fns = [lambda i, f=f: f for f in conds.values()]
        out[part] = passes.measure_many(model, tok, rows, fns, ros=ros, layer=layer, kl=True, bs=bs)
    out["seconds"] = time.time() - t0
    return out


def compare(model: Any, tok: Any, rows: list, ros: list, neutral: list, *, layer: int, bs: int = 8,
            checks: tuple[list, list] | None = None) -> dict[str, Any]:  # fmt: skip
    """Both paths on the same rows and conditions; the verdict per condition and overall. checks = (rows, readouts)
    of the P(verify) rows (the second-pass readout), run under CHECK_CONDITIONS."""
    layers = list(range(layer, min(layer + SCOPE_LAYERS, models.n_layers(model))))
    acts = passes.harvest(model, tok, rows, layers, {}, bs=bs)[0]
    lv = prompts.levels_of(rows)
    fits = {ly: analysis.fit_arms(acts[ly], lv, None, k_pca=3) for ly in layers}
    target = float(np.median(np.unique(lv)))
    conds = conditions(fits[layer], target, fits)
    sets: dict[str, tuple[list, list | None, dict]] = {"task": (rows, ros, conds), "neutral": (neutral, None, conds)}
    if checks is not None:
        sets["p_check"] = (checks[0], checks[1], {c: conds[c] for c in CHECK_CONDITIONS})
    new = run_path(model, tok, sets, layer, True, bs)
    old = run_path(model, tok, sets, layer, False, bs)
    passes.USE_CACHE = True
    report: dict[str, Any] = {"conditions": {}, "layer": layer, "scope_layers": layers, "rows": len(rows),
                              "neutral": len(neutral), "check_rows": len(checks[0]) if checks else 0}  # fmt: skip
    ok = True
    for name in conds:
        rec: dict[str, Any] = {}
        for part, (_, _, part_conds) in sets.items():
            if name not in part_conds:
                continue
            c = list(part_conds).index(name)
            a, b = new[part][c], old[part][c]
            dkl = float(np.mean(np.abs(a["kl"] - b["kl"])))
            limit = max(KL_ABS, KL_REL * float(np.mean(b["kl"])))
            rec[part] = {"mean_kl_whole": float(np.mean(b["kl"])), "mean_kl_cached": float(np.mean(a["kl"])),
                         "mean_abs_dkl": dkl, "kl_limit": limit, "kl_ok": dkl <= limit}  # fmt: skip
            if a["value"] is not None:
                dv = float(np.nanmean(np.abs(a["value"] - b["value"])))
                rec[part].update(mean_abs_dvalue=dv, value_ok=dv <= VALUE_ABS)
            ok &= rec[part]["kl_ok"] and rec[part].get("value_ok", True)
        if name == "no_edit":
            rec["no_edit_ok"] = max(r["mean_kl_cached"] for r in rec.values()) <= KL_ABS
            ok &= rec["no_edit_ok"]
        report["conditions"][name] = rec
    n_rc = sum(len(r) * len(cs) for r, _, cs in sets.values())
    report["timing"] = {
        "whole_s": old["seconds"], "cached_s": new["seconds"],
        "whole_ms_per_row_condition": 1000 * old["seconds"] / n_rc,
        "cached_ms_per_row_condition": 1000 * new["seconds"] / n_rc,
        "mean_prompt_tokens": float(np.mean([len(r.ids) for r in rows])),
    }  # fmt: skip
    report["passed"] = bool(ok)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Box check of the prompt cache: cached vs whole-prompt passes.")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--neutral", type=int, default=16)
    ap.add_argument("--check-rows", type=int, default=16, help="optional-check rows read as P(verify)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok, spec = models.load(a.model)
    rows, ros = budget_rows(tok, spec, a.rows)
    neutral = prompts.neutral_rows(tok, spec, prompts.neutral_items(spec, a.neutral), positions=1)
    checks = check_rows(tok, spec, a.check_rows)
    report = compare(model, tok, rows, ros, neutral, layer=models.n_layers(model) // 2, bs=a.bs, checks=checks)
    report.update(model=a.model, revision=spec.revision)
    out = Path(a.out or f"cache/check_cache_{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    t = report["timing"]
    for name, rec in report["conditions"].items():
        parts = "  ".join(f"{part} |dKL| {r['mean_abs_dkl']:.2e} (limit {r['kl_limit']:.1e}) |dP| "
                          f"{r.get('mean_abs_dvalue', float('nan')):.2e}" for part, r in rec.items() if isinstance(r, dict))  # fmt: skip
        print(f"{name:15s} {parts}")
    print(f"ms per row x condition: whole {t['whole_ms_per_row_condition']:.1f}, cached "
          f"{t['cached_ms_per_row_condition']:.2f} (prompts ~{t['mean_prompt_tokens']:.0f} tokens)")  # fmt: skip
    print(("PASS" if report["passed"] else "FAIL") + f" -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
