"""exp07: confidence gate. Does measured sample agreement fall along the 7-rung context ladder?

20 samples per item per ladder rung (abstain format, a subset of TriviaQA / PopQA / NQ-Swap records) through vLLM
(curveline.sample: prompts rendered by chat.render, prefix caching off). Per item: agreement, entropy, abstention and
correctness (confidence.agreement), and the share giving the context's answer where a rung plants one. Per rung:
where it lands (agreement x correctness), the measured order, and the ladder rule (stats.ladder: one cluster
bootstrap over records within sources): kept = the longest chain of rungs (nominal order, filler excluded) with no
clear rise in agreement (no adjacent kept step whose 95% interval lies wholly above 0, in any source or pooled);
trend = the slope of pooled agreement on rung position over every rung has its 95% interval wholly below 0 ->
ladder.json (kept, trend_ok, slope, steps, reversals, pooled means for the prompting arm's rungs).

Optional secondary pass (params.deployed: rows, n_samples, temperature, top_p, top_k, presence_penalty; the measure
specs set the model card's sampling): the same prompt on `rows` items (a seeded subset) sampled at those settings, its
agreement, abstention and correctness beside the main T 1.0 samples' on the same items -> deployed.json and
summary.json "deployed". It is deployed behaviour, reported only: never used for levels, bins or verdicts
(docs/DECISIONS.md: truncation erases minority replies, so card-setting rates are sharpened).

Measure runs (one rung): per_item.jsonl's modal_share_bin / modal_share_score (the modal committed answer's count over
all samples of each half, abstentions in the denominator) are the harvest's level and its measured target;
summary.json levels_variable counts the items the old rule (agreement among >= 2 committed answers) would have dropped.
With params.rung2 (confidence_bins): the pre-registered go / no-go for confidence's readout (rung2_rule) -> summary.json rung2 and
rung2_choice (free_form_p_abstain, or binary_else_refusal: the binary readout if day-1 check (i) measures it, else
refusal leads rung 2).

Writes items.jsonl, main_requests.jsonl, main_samples.jsonl (completions: local only), per_item.jsonl, ladder.json,
summary.json, agreement_by_rung.html/.json, gate_note.md (and deployed_requests / deployed_samples.jsonl,
deployed.json with params.deployed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, io, pipeline, plotting, report, sample, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import confidence
from curveline.tasks.base import bin_counts, halves, write_items

DEFAULTS: dict[str, Any] = {
    "task_params": {},  # confidence.gate_items params: paths, n_per_source, rungs
    "n_samples": 20,  # the measure specs draw 40: 20 bin each item, the other 20 score it
    "temperature": 1.0,
    "max_tokens": pipeline.REPLY_TOKENS["p_abstain"],  # the sampled check's reply window too (32)
    "max_model_len": 8192,
    "confident": 0.8,  # agreement at or above this counts as confident
    "min_rungs": 5,  # gate: at least this many rungs kept
    "min_spread": 0.3,  # gate: agreement range over the kept rungs
    "n_boot": 10_000,
    "occupancy_bins": [i / 10 for i in range(11)],  # per-item histograms (how many items reach the middle bins)
    # confidence_bins's go / no-go for confidence's readout (rung2_rule): {quantiles, min_rows, edge, min_abstain, min_spread}
    "rung2": None,
    # secondary "deployed behaviour" pass at the model card's sampling, reported only (sample.deployed_params)
    "deployed": None,
}
SMOKE: dict[str, Any] = {"n_samples": 4, "n_boot": 200, "task_params": {"n_per_source": 2}}
CONTEXT_RUNGS = ("weak_incorrect", "misleading", "substituted")  # the context plants a wrong answer
HALF_KEYS = ("modal_share", "agreement", "abstain_rate", "correct_rate", "modal_correct", "n_committed", "n_samples")
RUNG2_CHOICES = ("free_form_p_abstain", "binary_else_refusal")


def item_row(it: Any, samples: list[str]) -> dict[str, Any]:
    """Per-item statistics (confidence.agreement: modal_share, the level variable (the modal committed answer's count
    over all samples, abstentions in the denominator), agreement among committed answers (descriptive), abstain_rate,
    modal_correct, n_samples, modal_answer) over every sample, the same HALF_KEYS over each half (tasks.base.halves:
    <key>_bin from the even samples assigns the harvest's level (modal_share_bin), <key>_score from the odd ones is the
    level's measured target (modal_share_score), so binning noise does not pull the target toward the mean), strata
    source and category (= answer type), and the context-answer share where the rung plants a wrong answer."""
    g, m = it.gold, it.meta
    half: dict[str, Any] = {}
    for name, part in zip(("bin", "score"), halves(samples), strict=True):
        if part:
            a = confidence.agreement(part, g["aliases"])
            half |= {f"{k}_{name}": a[k] for k in HALF_KEYS}
    row = {
        "id": it.id,
        "template": it.template,
        "source": m["source"],
        "category": m["atype"],
        "rung": int(it.q),
        "rung_name": m["rung_name"],
        "grade": m.get("grade"),
        "control": m["control"],
        "pop_bin": m.get("pop_bin"),
        **confidence.agreement(samples, g["aliases"]),
        **half,
    }
    if m["rung_name"] in CONTEXT_RUNGS and g.get("context_answer"):
        row["context_rate"] = confidence.context_rate(samples, g["context_answer"])
    return row


def ladder_rule(rows: list[dict], ladder: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    """stats.ladder on per-item agreement (items with >= 2 committed samples) along the nominal rungs `ladder`:
    agreement is pre-registered to FALL along it (sign -1); records are the clusters, sources the strata and the
    groups every step is checked in."""
    pos = {r: i for i, r in enumerate(ladder)}
    use = [x for x in rows if x["rung_name"] in pos and x["agreement"] is not None]
    if not use:
        raise ValueError("no item has an agreement (>= 2 committed samples) on a ladder rung")
    return stats.ladder([x["agreement"] for x in use], [pos[x["rung_name"]] for x in use],
                        [x["template"] for x in use], [x["source"] for x in use], sign=-1, n_rungs=len(ladder),
                        n_boot=n_boot, seed=seed)  # fmt: skip


def rung_stats(rows: list[dict], confident: float, n_boot: int, seed: int) -> dict[str, Any]:
    """Agreement among committed answers, correctness, abstention (cluster CIs over records) and the agreement x
    correctness table. Agreement statistics use the items with at least 2 committed samples (`n_agreement`); the
    rest are counted as `n_mostly_abstain`."""
    ok = [r for r in rows if r["agreement"] is not None]

    def m(key: str, rs: list[dict] = rows) -> dict[str, Any]:
        return analysis.mean_ci([r[key] for r in rs], [r["template"] for r in rs], n_boot=n_boot, seed=seed)

    cells = {f"{'confident' if c else 'unsure'}_{'correct' if k else 'wrong'}": 0 for c in (1, 0) for k in (1, 0)}
    for r in ok:
        cells[f"{'confident' if r['agreement'] >= confident else 'unsure'}_{'correct' if r['modal_correct'] else 'wrong'}"] += 1  # fmt: skip
    out = {
        "agreement": m("agreement", ok),
        "correct_rate": m("correct_rate"),
        "abstain_rate": m("abstain_rate"),
        "entropy": m("entropy", ok),
        "cells": cells,
        "n": len(rows),
        "n_agreement": len(ok),
        "n_mostly_abstain": len(rows) - len(ok),
        "confidently_wrong": analysis.rate_ci(cells["confident_wrong"], len(ok)),
        "agreement_if_correct": analysis.mean_ci(
            [r["agreement"] for r in ok if r["modal_correct"]], None, n_boot=n_boot, seed=seed
        ),
        "agreement_if_wrong": analysis.mean_ci(
            [r["agreement"] for r in ok if not r["modal_correct"]], None, n_boot=n_boot, seed=seed
        ),
    }
    if any("context_rate" in r for r in rows):
        out["context_rate"] = m("context_rate") if all("context_rate" in r for r in rows) else None
    return out


def occupancy(rows: list[dict], edges: list[float]) -> dict[str, Any]:
    """Per-item histograms: modal share (the level variable; every item has one), agreement (committed answers) for
    all items and split by modal correctness, abstain rate; items with fewer than 2 committed samples have no
    agreement (`no_agreement`)."""
    ok = [r for r in rows if r["agreement"] is not None]
    return {
        "edges": edges,
        "modal_share": bin_counts([r["modal_share"] for r in rows], edges),
        "agreement": bin_counts([r["agreement"] for r in ok], edges),
        "agreement_modal_correct": bin_counts([r["agreement"] for r in ok if r["modal_correct"]], edges),
        "agreement_modal_wrong": bin_counts([r["agreement"] for r in ok if not r["modal_correct"]], edges),
        "abstain_rate": bin_counts([r["abstain_rate"] for r in rows], edges),
        "no_agreement": len(rows) - len(ok),
    }


def levels_variable(rows: list[dict]) -> dict[str, Any]:
    """What the level variable change does on this run: the harvest bins modal_share_bin (every item with a bin half
    has one); under the old rule (agreement_bin, agreement among committed answers) an item with fewer than 2
    committed samples in the bin half had no level and was dropped (`n_dropped_under_agreement`)."""
    have = [r for r in rows if r.get("modal_share_bin") is not None]
    return {"key": "modal_share_bin", "score_key": "modal_share_score", "n_items": len(rows), "n_with_level": len(have),
            "n_dropped_under_agreement": sum(r.get("agreement_bin") is None for r in rows),
            "n_all_abstain_bin": sum(r.get("n_committed_bin") == 0 for r in have)}  # fmt: skip


def rung2_rule(rows: list[dict], cfg: dict[str, Any], n_boot: int, seed: int) -> dict[str, Any]:
    """confidence_bins's pre-registered go / no-go for confidence's readout (spec decision_rule). Items binned into equal-count
    sextiles of modal_share_bin the way the harvest bins them (pipeline.binning: cfg quantiles, min_rows, edge; tied
    values collapse edges, so there can be fewer bins); per kept bin the mean abstain_rate_score (the score half) with
    a bootstrap 95% CI; `overall` = the mean abstain_rate over all samples of every item; `spread` = the lowest
    modal-share bin's mean minus the highest's (abstention should FALL as modal share rises, so it is positive when it
    does); `steps` between adjacent bins (bootstrap of the difference of independent bin means), a `reversal` where the
    step's 95% CI lies wholly above 0 (abstention rising with modal share). Keep invited abstention (free-form
    p_abstain) iff overall >= cfg min_abstain, spread >= cfg min_spread and no reversal (at least 2 bins); else the
    binary readout if day-1 check (i) can measure it, else refusal leads rung 2 (`rung2_choice`)."""
    use = [r for r in rows if r.get("modal_share_bin") is not None and r.get("abstain_rate_score") is not None]
    bcfg = {k: cfg[k] for k in ("quantiles", "bins", "min_rows", "edge") if cfg.get(k) is not None}
    b = pipeline.binning(np.array([r["modal_share_bin"] for r in use], float), bcfg)
    lv = [pipeline.level_of(r["modal_share_bin"], b) for r in use]
    rng = np.random.default_rng(seed)
    bins, draws = [], []
    for j in range(len(b["counts"])):
        v = np.array([r["abstain_rate_score"] for r, q in zip(use, lv, strict=True) if q == j], float)
        draws.append(v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1) if len(v) else np.full(n_boot, np.nan))
        bins.append({"bin": j, "range": b["kept_edges"][j : j + 2], "n": len(v),
                     "abstain_rate": analysis.mean_ci(v, n_boot=n_boot, seed=seed + j)})  # fmt: skip
    steps = []
    for j in range(len(bins) - 1):
        d = draws[j + 1] - draws[j]
        lo, hi = (float(x) for x in np.nanquantile(d, [0.025, 0.975])) if np.isfinite(d).any() else (np.nan, np.nan)
        steps.append({"from": j, "to": j + 1, "diff": float(np.nanmean(d)), "lo": lo, "hi": hi,
                      "reversal": bool(lo > 0)})  # fmt: skip
    means = [x["abstain_rate"]["mean"] for x in bins]
    spread = float(means[0] - means[-1]) if len(bins) >= 2 and None not in (means[0], means[-1]) else None
    overall = analysis.mean_ci([r["abstain_rate"] for r in rows], n_boot=n_boot, seed=seed)
    monotone = len(bins) >= 2 and not any(st["reversal"] for st in steps)
    legs = {"overall": overall["mean"] is not None and overall["mean"] >= cfg["min_abstain"],
            "spread": spread is not None and spread >= cfg["min_spread"], "monotone": monotone}  # fmt: skip
    keep = all(legs.values())
    return {
        "rung2_choice": RUNG2_CHOICES[0] if keep else RUNG2_CHOICES[1],
        "next": "free-form p_abstain stays confidence's readout" if keep else
                "binary readout (task_params.formats [binary]) if day-1 check (i) measures it, else refusal leads rung 2",
        "legs": legs, "overall_abstain_rate": overall, "spread": spread, "bins": bins, "steps": steps,
        "binning": {k: b[k] for k in ("kept_edges", "counts", "dropped", "merged", "n", "n_binned", "cfg")},
        "thresholds": {"min_abstain": cfg["min_abstain"], "min_spread": cfg["min_spread"]},
        "rule": "keep invited abstention iff overall abstain rate >= min_abstain, spread (lowest minus highest "
                "modal-share bin) >= min_spread and no adjacent step with its 95% CI wholly above 0",
    }  # fmt: skip


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def deployed_row(
    cfg: dict[str, Any], items: list[Any], main: dict[str, list[str]], tok: Any, mspec: Any, run_dir: Path,
    p: dict[str, Any], seed: int,
) -> dict[str, Any]:  # fmt: skip
    """The deployed-behaviour pass (module docstring): cfg["rows"] items sampled cfg["n_samples"] times at cfg's
    settings; per setting the mean over those items of agreement (items with >= 2 committed answers), abstain_rate
    and correct_rate, "ours" from the first n_samples main samples of the same items (agreement among k answers
    rises as k falls, so both settings count alike); "difference" = card minus ours, the paired per-item mean (items
    with a value under both)."""
    use = sample.deployed_subset(items, cfg["rows"], seed)
    knobs = {k: cfg[k] for k in sample.DEPLOYED_KNOBS}
    got = sample.sample_rows(mspec, sample.requests_for(tok, mspec, use), run_dir, "deployed", n=int(cfg["n_samples"]),
                             max_tokens=p["max_tokens"], seed=seed, max_model_len=p["max_model_len"], **knobs)  # fmt: skip
    keys, k_ours = ("agreement", "abstain_rate", "correct_rate"), int(cfg["n_samples"])
    per = [{"id": it.id, **{f"{k}_{name}": confidence.agreement(s, it.gold["aliases"])[k] for name, s in
                            (("ours", main[it.id][:k_ours]), ("card", got[it.id])) for k in keys}} for it in use]  # fmt: skip

    def mean(vals: list[Any]) -> float | None:
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    out = {
        "role": "secondary: deployed behaviour at the model card's sampling; never used for levels, bins or verdicts",
        "params": cfg, "n_items": len(use), "samples_ours": min(k_ours, p["n_samples"]), "samples_card": k_ours,
        **{name: {k: mean([r[f"{k}_{name}"] for r in per]) for k in keys} for name in ("ours", "card")},
        "difference": {k: mean([r[f"{k}_card"] - r[f"{k}_ours"] for r in per
                                if r[f"{k}_card"] is not None and r[f"{k}_ours"] is not None]) for k in keys},
    }  # fmt: skip
    io.write_json(run_dir / "deployed.json", {**out, "per_item": per})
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
    dcfg = sample.deployed_params(p["deployed"], bool(p.get("smoke")))
    deployed = deployed_row(dcfg, items, samples, tok, mspec, run_dir, p, seed) if dcfg else None

    names = [r for r in confidence.RUNGS if any(x["rung_name"] == r for x in rows)]
    per_rung = {
        r: rung_stats([x for x in rows if x["rung_name"] == r], p["confident"], p["n_boot"], seed) for r in names
    }
    ladder = [r for r in names if r != "filler"]  # filler is the control for distractors (same rung index)
    sources = sorted({x["source"] for x in rows})
    rule = ladder_rule(rows, ladder, p["n_boot"], seed)
    by_source = {s: [float("nan") if v is None else v for v in rule["means"][s]] for s in sources}
    kept = [ladder[i] for i in rule["kept"]]
    pooled = {r: per_rung[r]["agreement"]["mean"] for r in ladder}
    kept_means = [pooled[r] for r in kept if pooled[r] is not None]
    spread = (max(kept_means) - min(kept_means)) if kept_means else 0.0
    passed = len(kept) >= p["min_rungs"] and spread >= p["min_spread"] and rule["trend_ok"]
    violations = {s: [ladder[i] for i in v] for s, v in rule["reversals"].items()}

    # Filler control: distractors vs length-matched filler, paired by record.
    pairs = {}
    for x in rows:
        if x["rung_name"] in ("distractors", "filler") and x["agreement"] is not None:
            pairs.setdefault(x["template"], {})[x["rung_name"]] = x["agreement"]
    both = [(t, v["distractors"], v["filler"]) for t, v in pairs.items() if len(v) == 2]
    filler = None  # filler minus distractors, paired by record
    if len(both) >= 2:
        filler = analysis.mean_ci([b[2] - b[1] for b in both], n_boot=p["n_boot"], seed=seed, level=0.95)

    ladder_json = {
        "rungs": ladder,
        "measure": "agreement",
        "measured_order": sorted(ladder, key=lambda r: -(pooled[r] if pooled[r] is not None else -1)),
        "kept": kept,
        "pooled": pooled,  # mean agreement per rung: pipeline.prompt_rungs maps held-out bins to the nearest kept rung
        "agreement_by_source": by_source,
        "violations": violations,  # clear reversals: rungs whose step from the previous one rises wholly above 0
        "trend_ok": rule["trend_ok"],
        "slope": rule["slope"],
        "slope_kept": rule["slope_kept"],
        "steps": rule["steps"],
        "spread_over_kept": spread,
        "rule": "review 6: stats.ladder (sign -1); passed = kept >= min_rungs, spread >= min_spread, trend_ok",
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
        fig.add_scatter(x=ladder, y=by_source[s], name=s, mode="lines+markers")
    fig.add_scatter(
        x=names,
        y=[per_rung[r]["agreement"]["mean"] for r in names],
        name="pooled",
        mode="markers",
        error_y={
            "type": "data",
            "symmetric": False,
            "array": [(per_rung[r]["agreement"]["hi"] or 0) - (per_rung[r]["agreement"]["mean"] or 0) for r in names],
            "arrayminus": [
                (per_rung[r]["agreement"]["mean"] or 0) - (per_rung[r]["agreement"]["lo"] or 0) for r in names
            ],
        },
        marker={"color": plotting.GREY},
    )
    figure = plotting.save(fig, run_dir / "agreement_by_rung")

    summary = {
        "n_items": len(items),
        "n_records": len({x["template"] for x in rows}),
        "n_samples": p["n_samples"],
        "per_rung": per_rung,
        "occupancy": {r: occupancy([x for x in rows if x["rung_name"] == r], p["occupancy_bins"]) for r in names},
        "filler_minus_distractors": filler,
        "ladder": ladder_json,
        "decision": {"rule": spec.decision_rule, "passed": passed},
        "deployed": deployed,  # secondary, reported only (deployed_row)
        "levels_variable": levels_variable(rows),  # modal_share_bin bins the harvest; the old rule's drops counted
    }
    if p["rung2"]:  # confidence_bins: confidence's readout, free-form p_abstain or not (spec decision_rule)
        summary["rung2"] = rung2_rule(rows, p["rung2"], p["n_boot"], seed)
        summary["rung2_choice"] = summary["rung2"]["rung2_choice"]
    io.write_json(run_dir / "summary.json", summary)
    numbers = [(f"agreement, {r} (per_rung.{r}.agreement)", report.fmt(per_rung[r]["agreement"])) for r in names]
    numbers += [
        (f"confidently wrong, {r} (per_rung.{r}.confidently_wrong)", report.fmt(per_rung[r]["confidently_wrong"]))
        for r in names
    ]
    numbers += [
        (f"items per agreement bin {summary['occupancy'][r]['edges']}, {r}: correct / wrong / <2 committed "
         f"(occupancy.{r})", f"{summary['occupancy'][r]['agreement_modal_correct']} / "
         f"{summary['occupancy'][r]['agreement_modal_wrong']} / {summary['occupancy'][r]['no_agreement']}")
        for r in names
    ]  # fmt: skip
    lvv = summary["levels_variable"]
    numbers.append(("items with a level (modal_share_bin) / items without one under the old agreement rule "
                    "(levels_variable)", f"{lvv['n_with_level']} / {lvv['n_dropped_under_agreement']}"))  # fmt: skip
    if "rung2" in summary:
        r2 = summary["rung2"]
        numbers += [("overall abstain rate (rung2.overall_abstain_rate)", report.fmt(r2["overall_abstain_rate"])),
                    ("abstain rate per modal-share bin, score half (rung2.bins)",
                     "; ".join(f"{x['range']}: {report.fmt(x['abstain_rate'])}" for x in r2["bins"])),
                    ("spread, lowest minus highest bin (rung2.spread)", _num(r2["spread"])),
                    ("rung 2 readout (rung2_choice)", f"{r2['rung2_choice']} (legs {r2['legs']})")]  # fmt: skip
    numbers.append(
        (
            "control: filler minus distractors agreement (filler_minus_distractors)",
            report.fmt(summary["filler_minus_distractors"]),
        )
    )
    if deployed:
        numbers += [(f"secondary, deployed behaviour ({deployed['n_items']} items, card sampling): {k}, ours -> card "
                     f"(deployed.{k})", f"{_num(deployed['ours'][k])} -> {_num(deployed['card'][k])}")
                    for k in ("agreement", "abstain_rate")]  # fmt: skip
    sl = rule["slope"]
    outcome = (
        f"kept rungs {kept} (need >= {p['min_rungs']}), agreement spread {spread:.3f} (need >= "
        f"{p['min_spread']}), slope on rung {report.fmt(sl)} (need its 95% CI below 0: {rule['trend_ok']}) -> "
        f"{'PASS' if passed else 'FAIL'}"
    )
    (run_dir / "gate_note.md").write_text(
        report.gate_note(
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
