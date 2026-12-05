"""Box check of the prompt cache (about 5 GPU-minutes per model): on REAL budget rows of the real model, the cached
path (passes.USE_CACHE, curveline.cache) must give the readouts and KLs of whole-prompt forwards.

    uv run python scripts/check_cache.py --model qwen3.6-27b      [--rows 32] [--out cache/check_cache_<model>.json]
    uv run python scripts/check_cache.py --model gemma-4-31b-it

Rows: budget decision rows (the exp10 budget pilot's items: stated cue, N 9..12, padded transcripts ~1.5k tokens),
spread over r = 0..8; 16 neutral prompts; the edit layer is the middle block. Conditions (fitted on the same rows'
reads at that layer): no edit, affine at lambda 0.005 / 0.1 / 1, curve at lambda 1, a random direction at lambda 1.
Both paths run every condition; per condition the script reports mean |value difference| (P(call)), mean |KL
difference| on the task and the neutral rows, and the time per row x condition of each path.

PASS iff for every condition
  mean |dKL| <= max(5e-5 nats, 2% of the condition's mean KL)   (5e-5 = 1/1000 of the smallest budget, 0.05) and
  mean |dP(call)| <= 0.005                                         (half a percentage point),
on both the task rows and the neutral prompts, and the no-edit condition's cached KL is below 5e-5. Exit code 0 on
PASS, 1 on FAIL (then run with CURVELINE_NO_CACHE=1: every pass takes the whole-prompt path). The JSON also carries
the measured ms per row x condition, which the time table should use instead of estimates."""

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
KL_ABS, KL_REL, VALUE_ABS = 5e-5, 0.02, 0.005


def budget_rows(tok: Any, spec: models.ModelSpec, n: int, seed: int = 0) -> tuple[list[prompts.Row], list]:
    items = pipeline.task_items("budget", BUDGET_PARAMS, WHERE, seed)
    rows = prompts.make_rows(tok, spec, items, read="decision", level_key="r", level_range=[0, 8])
    keep = prompts.per_level(prompts.levels_of(rows), n, seed, total=True)
    rows = [rows[i] for i in keep]
    ros = prompts.readouts_of(tok, spec, {it.id: it for it in items}, rows, "p_call")
    return rows, ros


def conditions(fit: steer.Fit, target: float) -> dict[str, Any]:
    out: dict[str, Any] = {"no_edit": None}
    for lam in (0.005, 0.1, 1.0):
        out[f"affine_{lam:g}"] = steer.arm_fn(fit, "affine", target, lam)
    out["curve_1"] = steer.arm_fn(fit, "curve", target, 1.0)
    out["random_1"] = steer.arm_fn(fit, "random", target, 1.0, rng=0)
    return out


def run_path(model: Any, tok: Any, rows: list, ros: list, neutral: list, conds: dict, layer: int, cached: bool,
             bs: int) -> dict[str, Any]:  # fmt: skip
    passes.USE_CACHE = cached
    fns = [lambda i, f=f: f for f in conds.values()]
    t0 = time.time()
    task = passes.measure_many(model, tok, rows, fns, ros=ros, layer=layer, kl=True, bs=bs)
    neut = passes.measure_many(model, tok, neutral, fns, layer=layer, kl=True, bs=bs)
    seconds = time.time() - t0
    return {"task": task, "neutral": neut, "seconds": seconds}


def compare(model: Any, tok: Any, rows: list, ros: list, neutral: list, *, layer: int, bs: int = 8) -> dict[str, Any]:
    """Both paths on the same rows and conditions; the verdict per condition and overall."""
    acts = passes.harvest(model, tok, rows, [layer], {}, bs=bs)[0][layer]
    lv = prompts.levels_of(rows)
    fit = analysis.fit_arms(acts, lv, None, k_pca=3)
    target = float(np.median(np.unique(lv)))
    conds = conditions(fit, target)
    new = run_path(model, tok, rows, ros, neutral, conds, layer, True, bs)
    old = run_path(model, tok, rows, ros, neutral, conds, layer, False, bs)
    passes.USE_CACHE = True
    report: dict[str, Any] = {"conditions": {}, "layer": layer, "rows": len(rows), "neutral": len(neutral)}
    ok = True
    for c, name in enumerate(conds):
        rec: dict[str, Any] = {}
        for part in ("task", "neutral"):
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
            rec["no_edit_ok"] = max(rec["task"]["mean_kl_cached"], rec["neutral"]["mean_kl_cached"]) <= KL_ABS
            ok &= rec["no_edit_ok"]
        report["conditions"][name] = rec
    n_rc = len(conds) * (len(rows) + len(neutral))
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
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok, spec = models.load(a.model)
    rows, ros = budget_rows(tok, spec, a.rows)
    neutral = prompts.neutral_rows(tok, spec, prompts.neutral_items(spec, a.neutral), positions=1)
    report = compare(model, tok, rows, ros, neutral, layer=models.n_layers(model) // 2, bs=a.bs)
    report.update(model=a.model, revision=spec.revision)
    out = Path(a.out or f"cache/check_cache_{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    t = report["timing"]
    for name, rec in report["conditions"].items():
        print(f"{name:12s} task |dKL| {rec['task']['mean_abs_dkl']:.2e} (limit {rec['task']['kl_limit']:.1e}) "
              f"|dP| {rec['task'].get('mean_abs_dvalue', float('nan')):.2e}  neutral |dKL| "
              f"{rec['neutral']['mean_abs_dkl']:.2e}")  # fmt: skip
    print(f"ms per row x condition: whole {t['whole_ms_per_row_condition']:.1f}, cached "
          f"{t['cached_ms_per_row_condition']:.2f} (prompts ~{t['mean_prompt_tokens']:.0f} tokens)")  # fmt: skip
    print(("PASS" if report["passed"] else "FAIL") + f" -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
