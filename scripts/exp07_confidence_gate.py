"""exp07: confidence gate. Is the 7-rung context ladder monotone in measured sample agreement?

20 samples per item per ladder rung (abstain format, a subset of TriviaQA / PopQA / NQ-Swap records) through vLLM
(curveline.sample: prompts rendered by chat.render, prefix caching off). Per item: agreement, entropy, abstention and
correctness (confidence.agreement), and the share giving the context's answer where a rung plants one. Per rung:
where it lands (agreement x correctness), the measured order, and the longest chain of rungs that is non-increasing in
agreement within every source (tasks.refusal.monotone_rungs on -agreement) -> ladder.json.

Writes items.jsonl, main_requests.jsonl, main_samples.jsonl (completions: local only), per_item.jsonl, ladder.json,
summary.json, agreement_by_rung.html/.json, gate_note.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from curveline import io, pipeline, plotting, sample, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import confidence
from curveline.tasks.base import write_items
from curveline.tasks.refusal import monotone_rungs, monotone_violations

DEFAULTS: dict[str, Any] = {
    "task_params": {},  # confidence.gate_items params: paths, n_per_source, rungs
    "n_samples": 20,
    "temperature": 1.0,
    "max_tokens": 32,
    "max_model_len": 8192,
    "confident": 0.8,  # agreement at or above this counts as confident
    "tol": 0.02,  # monotonicity tolerance in agreement
    "min_rungs": 5,  # gate: at least this many rungs kept
    "min_spread": 0.3,  # gate: agreement range over the kept rungs
    "n_boot": 10_000,
}
SMOKE: dict[str, Any] = {"n_samples": 3, "n_boot": 200, "task_params": {"n_per_source": 2}}
CONTEXT_RUNGS = ("weak_incorrect", "misleading", "substituted")  # the context plants a wrong answer


def item_row(it: Any, samples: list[str]) -> dict[str, Any]:
    """Per-item agreement statistics (and the context-answer share where the rung plants a wrong answer)."""
    g, m = it.gold, it.meta
    row = {
        "id": it.id,
        "template": it.template,
        "source": m["source"],
        "rung": int(it.q),
        "rung_name": m["rung_name"],
        "grade": m.get("grade"),
        "control": m["control"],
        "pop_bin": m.get("pop_bin"),
        **confidence.agreement(samples, g["aliases"]),
    }
    if m["rung_name"] in CONTEXT_RUNGS and g.get("context_answer"):
        row["context_rate"] = confidence.context_rate(samples, g["context_answer"])
    return row


def rung_stats(rows: list[dict], confident: float, n_boot: int, seed: int) -> dict[str, Any]:
    """Agreement, correctness, abstention (cluster CIs over records) and the agreement x correctness table."""
    t = [r["template"] for r in rows]

    def m(key: str) -> dict[str, Any]:
        return pipeline.mean_ci([r[key] for r in rows], t, n_boot=n_boot, seed=seed)

    conf = [r["agreement"] >= confident for r in rows]
    right = [bool(r["modal_correct"]) for r in rows]
    cells = {f"{'confident' if c else 'unsure'}_{'correct' if k else 'wrong'}": 0 for c in (1, 0) for k in (1, 0)}
    for c, k in zip(conf, right, strict=True):
        cells[f"{'confident' if c else 'unsure'}_{'correct' if k else 'wrong'}"] += 1
    out = {
        "agreement": m("agreement"),
        "correct_rate": m("correct_rate"),
        "abstain_rate": m("abstain_rate"),
        "entropy": m("entropy"),
        "cells": cells,
        "n": len(rows),
        "confidently_wrong": pipeline.rate_ci(cells["confident_wrong"], len(rows)),
        "agreement_if_correct": pipeline.mean_ci(
            [r["agreement"] for r in rows if r["modal_correct"]], None, n_boot=n_boot, seed=seed
        ),
        "agreement_if_wrong": pipeline.mean_ci(
            [r["agreement"] for r in rows if not r["modal_correct"]], None, n_boot=n_boot, seed=seed
        ),
    }
    if any("context_rate" in r for r in rows):
        out["context_rate"] = m("context_rate") if all("context_rate" in r for r in rows) else None
    return out


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed = spec.seeds[0]
    tok, mspec = sample.tokenizer_for(spec.model)
    items = confidence.gate_items(p["task_params"], seed)
    write_items(run_dir / "items.jsonl", items)
    log.info(f"{len(items)} items; sampling {p['n_samples']} each with vLLM")
    samples = sample.sample_rows(
        mspec,
        sample.requests_for(tok, mspec, items),
        run_dir,
        "main",
        n=p["n_samples"],
        temperature=p["temperature"],
        max_tokens=p["max_tokens"],
        seed=seed,
        max_model_len=p["max_model_len"],
    )
    rows = [item_row(it, samples[it.id]) for it in items]
    io.write_jsonl(run_dir / "per_item.jsonl", rows)

    names = [r for r in confidence.RUNGS if any(x["rung_name"] == r for x in rows)]
    per_rung = {
        r: rung_stats([x for x in rows if x["rung_name"] == r], p["confident"], p["n_boot"], seed) for r in names
    }
    ladder = [r for r in names if r != "filler"]  # filler is the control for distractors (same rung index)
    sources = sorted({x["source"] for x in rows})
    by_source: dict[str, list[float]] = {}
    for s in sources:
        means = []
        for r in ladder:
            vals = [x["agreement"] for x in rows if x["source"] == s and x["rung_name"] == r]
            means.append(-float(np.mean(vals)) if vals else float("nan"))  # monotone_rungs wants non-decreasing
        by_source[s] = means
    kept_idx = monotone_rungs(by_source, p["tol"])
    kept = [ladder[i] for i in kept_idx]
    pooled = {r: per_rung[r]["agreement"]["mean"] for r in ladder}
    spread = (max(pooled[r] for r in kept) - min(pooled[r] for r in kept)) if kept else 0.0
    passed = len(kept) >= p["min_rungs"] and spread >= p["min_spread"]
    violations = {s: [ladder[i] for i in v] for s, v in monotone_violations(by_source, p["tol"]).items()}

    # Filler control: distractors vs length-matched filler, paired by record.
    pairs = {}
    for x in rows:
        if x["rung_name"] in ("distractors", "filler"):
            pairs.setdefault(x["template"], {})[x["rung_name"]] = x["agreement"]
    both = [(t, v["distractors"], v["filler"]) for t, v in pairs.items() if len(v) == 2]
    filler = None  # filler minus distractors, paired by record
    if len(both) >= 2:
        est, lo, hi = stats.paired_diff_ci(
            [b[2] for b in both], [b[1] for b in both], None, level=0.95, n_boot=p["n_boot"], seed=seed
        )
        filler = {"mean": est, "lo": lo, "hi": hi, "n": len(both), "n_clusters": len(both), "level": 0.95}

    ladder_json = {
        "rungs": ladder,
        "measured_order": sorted(ladder, key=lambda r: -(pooled[r] if pooled[r] is not None else -1)),
        "kept": kept,
        "agreement_by_source": {s: [-v for v in vals] for s, vals in by_source.items()},
        "violations": violations,
        "spread_over_kept": spread,
        "tol": p["tol"],
        "passed": passed,
    }
    io.write_json(run_dir / "ladder.json", ladder_json)

    fig = plotting.frame(
        "Does sample agreement fall along the context ladder?",
        x="rung",
        y="agreement (share)",
        subtitle=f"{spec.model} | {len(items)} items | {p['n_samples']} samples each",
        note="per_item.jsonl; bars: 95% cluster-bootstrap CI over records",
    )
    for s in sources:
        ys = [-v for v in by_source[s]]
        fig.add_scatter(x=ladder, y=ys, name=s, mode="lines+markers")
    fig.add_scatter(
        x=names,
        y=[per_rung[r]["agreement"]["mean"] for r in names],
        name="pooled",
        mode="markers",
        error_y={
            "type": "data",
            "symmetric": False,
            "array": [per_rung[r]["agreement"]["hi"] - per_rung[r]["agreement"]["mean"] for r in names],
            "arrayminus": [per_rung[r]["agreement"]["mean"] - per_rung[r]["agreement"]["lo"] for r in names],
        },
        marker={"color": plotting.GREY},
    )
    figure = plotting.save(fig, run_dir / "agreement_by_rung")

    summary = {
        "n_items": len(items),
        "n_records": len({x["template"] for x in rows}),
        "n_samples": p["n_samples"],
        "per_rung": per_rung,
        "filler_minus_distractors": filler,
        "ladder": ladder_json,
        "decision": {"rule": spec.decision_rule, "passed": passed},
    }
    io.write_json(run_dir / "summary.json", summary)
    numbers = [(f"agreement, {r} (per_rung.{r}.agreement)", pipeline.fmt(per_rung[r]["agreement"])) for r in names]
    numbers += [
        (f"confidently wrong, {r} (per_rung.{r}.confidently_wrong)", pipeline.fmt(per_rung[r]["confidently_wrong"]))
        for r in names
    ]
    numbers.append(
        (
            "control: filler minus distractors agreement (filler_minus_distractors)",
            pipeline.fmt(summary["filler_minus_distractors"]),
        )
    )
    outcome = (
        f"kept rungs {kept} (need >= {p['min_rungs']}), agreement spread {spread:.3f} (need >= "
        f"{p['min_spread']}) -> {'PASS' if passed else 'FAIL'}"
    )
    (run_dir / "gate_note.md").write_text(
        pipeline.gate_note(
            spec,
            title="confidence ladder",
            numbers=numbers,
            figure=str(figure.name),
            outcome=outcome,
            dumbest=[
                (
                    "Agreement counts paraphrases of one answer as different answers.",
                    "answer_class normalises and maps aliases to <gold>; read 10 per_item rows with low agreement.",
                ),
                (
                    "A rung moves what is answered, not how confidently (misleading context).",
                    "context_rate is reported per rung next to agreement.",
                ),
                ("Passage length, not content, moves agreement.", "filler control at the distractor length."),
            ],
        )
    )
    log.info(outcome)
