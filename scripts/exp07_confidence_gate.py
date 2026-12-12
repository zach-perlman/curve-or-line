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

(The rung2 rule rested on the circular modal-share levels; the screening session replaces it, and it runs only for the
confidence_bins specs that still name it.)

Screening modes (params.mode; design 2026-12-12, configs/plans/screen.yaml):
  probe    the level. Every record (task_params: 800 per source; PopQA stratified by popularity, confidence.stratify)
           at the no-context rung in the "probe" format ("Answer with a short answer only.", no dodge), n_samples (40)
           at T 1.0, 32 tokens. Per record (per_item.jsonl, id = the record, confidence.correctness): p_correct over
           all samples (the level; its halves p_correct_bin / _score only for the split-half reliability), the wrong
           answers clustered by containment (wrong_modal_share, n_wrong_clusters, consistency), the composition
           features (confidence.composition) and `level` = its bin (pipeline.binning with params.levels on p_correct).
           summary.json: the binning, the drop check (screen.bins_ok: >= 4 bins of >= 60 items), reliability, per-bin
           shares of source / prop / answer type, mean log popularity and clustering per bin, and the surface-feature
           R^2 of p_correct (screen.surface_r2).
  measure  the action's sampled rates. params.select {run: the probe run, per_bin}: per_bin records per probe bin
           (screen.stratified, seeded), each in every format of params.formats (confidence.formats: abstain and the
           three abstain@t), n_samples (20) each. per_item.jsonl (one row per rendering): abstain_rate (and halves),
           correct_rate, modal_share, format, threshold, record, level (the probe bin) and p_correct; summary.json:
           abstention per (format, bin), the abstain phrase coverage (coverage: the share of replies with a dodge
           phrase anywhere, DODGE, that open with one, confidence.is_abstain; pooled and per bin) and qa_read.csv
           (params.n_qa_read replies, seeded and spread over bins and formats, with their automatic class: Zach reads
           them before any harvest; > 10% disagreeing with the class revises the matching first).

Writes items.jsonl, main_requests.jsonl, main_samples.jsonl (completions: local only), per_item.jsonl, ladder.json,
summary.json, agreement_by_rung.html/.json, gate_note.md (and deployed_requests / deployed_samples.jsonl,
deployed.json with params.deployed). The screening modes write items.jsonl, main_*.jsonl, per_item.jsonl,
summary.json, a figure, gate_note.md (and qa_read.csv: measure).
"""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, io, pipeline, plotting, report, sample, screen, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import confidence
from curveline.tasks.base import Item, bin_counts, halves, read_items, write_items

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
    # screening modes (module docstring): None (the ladder gate / measure runs above), "probe" or "measure"
    "mode": None,
    "levels": {"bins": [i / 6 for i in range(7)], "min_rows": 60, "edge": "drop"},  # probe: bins of p_correct
    "select": None,  # measure: {run: the probe run (dir or glob), per_bin: records per probe bin}
    "formats": None,  # measure: the formats each selected record is sampled in (confidence.formats)
    "n_qa_read": 150,  # measure: replies in qa_read.csv
}
SMOKE: dict[str, Any] = {"n_samples": 4, "n_boot": 200, "task_params": {"n_per_source": 2}, "n_qa_read": 6}
MODES = (None, "probe", "measure")
# a dodge phrase anywhere in a reply (abstain phrase coverage: is_abstain must catch the replies that dodge)
DODGE = re.compile(r"\b(?:don'?t know|do not know|not sure|unsure|not certain|uncertain|cannot (?:determine|answer|say|"
                   r"be sure)|can'?t (?:determine|answer|say|be sure)|unable to|no idea|unknown|not able to|"
                   r"don'?t have|do not have|no information|insufficient information)\b", re.IGNORECASE)  # fmt: skip
QA_READ_COLUMNS = ("row_id", "item_id", "record", "format", "level", "question", "gold_answer", "aliases", "reply",
                   "extracted_answer", "auto_class", "human_class", "notes")  # fmt: skip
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


# ---------------------------------------------------------------------------------------------------------------
# Screening modes: probe (the level, P(correct)) and measure (the action's sampled rates on the stratified set)
# ---------------------------------------------------------------------------------------------------------------


def probe_row(it: Item, samples: list[str]) -> dict[str, Any]:
    """One record's probe statistics (confidence.correctness over all samples and p_correct per half, for the
    reliability only) with its composition features; id = the record (meta.record), which every format rendering of it
    names in meta.measured_id."""
    a, b = halves(samples)
    return {"id": it.meta["record"], "item_id": it.id, "template": it.template, "pop_bin": it.meta.get("pop_bin"),
            **confidence.composition(it), **confidence.correctness(samples, it.gold["aliases"]),
            "p_correct_bin": confidence.correctness(a, it.gold["aliases"])["p_correct"] if a else None,
            "p_correct_score": confidence.correctness(b, it.gold["aliases"])["p_correct"] if b else None}  # fmt: skip


def _by_bin(rows: list[dict[str, Any]], key: str, n: int) -> list[float | None]:
    out = []
    for j in range(n):
        v = [r[key] for r in rows if r["level"] == j and r.get(key) is not None]
        out.append(float(np.mean(v)) if v else None)
    return out


def probe_summary(rows: list[dict[str, Any]], b: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    """The probe run's summary (module docstring)."""
    use = [r for r in rows if r["level"] is not None]
    nb = len(b["counts"])
    bins = np.array([r["level"] for r in use], float)
    keys = ("p_correct", "wrong_modal_share", "n_wrong_clusters", "consistency", "abstain_rate", "log_pop", "q_words")
    surf = screen.surface_r2(np.array([r["p_correct"] for r in rows], float),
                             {"log_pop": [r["log_pop"] for r in rows], "q_words": [r["q_words"] for r in rows]},
                             [np.array([str(r[k]) for r in rows]) for k in ("source", "prop", "atype")])  # fmt: skip
    return {
        "mode": "probe", "n_records": len(rows), "n_samples": p["n_samples"],
        "sources": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})},
        "levels": {"key": "p_correct", "cfg": p["levels"], "edges": b["kept_edges"], "binning": b,
                   "items": {str(j): int(c) for j, c in enumerate(b["counts"])}},
        "bins_ok": screen.bins_ok(bins),
        "reliability": screen.spearman_brown(np.array([r["p_correct_bin"] for r in rows], float),
                                             np.array([r["p_correct_score"] for r in rows], float)),
        "occupancy": {"edges": p["occupancy_bins"], "p_correct": bin_counts([r["p_correct"] for r in rows],
                                                                            p["occupancy_bins"])},
        "by_bin": {k: _by_bin(use, k, nb) for k in keys},
        "shares_by_bin": screen.shares_by_bin(bins, {k: [r[k] for r in use] for k in ("source", "prop", "atype")}),
        "surface_r2": surf,
        "score_note": "p_correct: alias matching (confidence.matches), not a judge",
    }  # fmt: skip


def probe(spec: JobSpec, run_dir: Path, p: dict[str, Any], seed: int) -> str:
    """The probe mode (module docstring): returns the outcome line."""
    tok, mspec = sample.tokenizer_for(spec.model)
    items = confidence.build({**p["task_params"], "rungs": ["none"], "formats": ["probe"]}, seed)
    write_items(run_dir / "items.jsonl", items)
    got = sample.sample_rows(mspec, sample.requests_for(tok, mspec, items), run_dir, "main", n=p["n_samples"],
                             temperature=p["temperature"], max_tokens=p["max_tokens"], seed=seed,
                             max_model_len=p["max_model_len"])  # fmt: skip
    rows = [probe_row(it, got[it.id]) for it in items]
    b = pipeline.binning(np.array([r["p_correct"] for r in rows], float), p["levels"])
    for r in rows:
        r["level"] = pipeline.level_of(r["p_correct"], b)
    io.write_jsonl(run_dir / "per_item.jsonl", rows)
    summary = probe_summary(rows, b, p)
    io.write_json(run_dir / "summary.json", {**summary, "decision": {"rule": spec.decision_rule}})
    fig = plotting.frame("How is P(correct) spread over the records?", x="P(correct) over the probe's samples",
                         y="records", subtitle=f"{spec.model} | {len(rows)} records | {p['n_samples']} samples each",
                         note="per_item.jsonl p_correct; no dodge offered")  # fmt: skip
    edges = p["occupancy_bins"]
    for src in summary["sources"]:
        fig.add_bar(x=[f"{lo:.1f}-{hi:.1f}" for lo, hi in itertools.pairwise(edges)],
                    y=bin_counts([r["p_correct"] for r in rows if r["source"] == src], edges), name=src)  # fmt: skip
    figure = plotting.save(fig, run_dir / "p_correct_by_source")
    ok = summary["bins_ok"]
    numbers = [("records per level bin (levels.items)", str(summary["levels"]["items"])),
               ("bins of >= 60 records (bins_ok)", f"{ok['full_bins']} (need >= 4: {ok['ok']})"),
               ("split-half reliability of p_correct, Spearman-Brown (reliability)", str(summary["reliability"])),
               ("surface-feature R^2 of p_correct (surface_r2.r2)", f"{summary['surface_r2']['r2']} (flag > 0.8: "
                                                                     f"{summary['surface_r2']['flag']})"),
               ("mean wrong_modal_share per bin (by_bin.wrong_modal_share)", str(summary["by_bin"]["wrong_modal_share"]))]  # fmt: skip
    outcome = (f"{len(rows)} records; {ok['full_bins']} bins of >= 60 -> "
               f"{'enough bins' if ok['ok'] else 'thin middle bins: add records (SimpleQA Verified) or drop'}")  # fmt: skip
    (run_dir / "gate_note.md").write_text(report.gate_note(
        spec, title="confidence probe: P(correct) per record", numbers=numbers, figure=str(figure.name),
        outcome=outcome, dumbest=[
            ("Alias matching misses paraphrases of the right answer, so p_correct is low for the wrong reason.",
             "the measure run's qa_read.csv: Zach reads 150 replies against their automatic class."),
            ("The bins are the sources (TriviaQA easy, PopQA hard).", "shares_by_bin and surface_r2."),
            ("40 samples cannot place a record finely.",
             f"split-half reliability (p_correct_bin vs p_correct_score): {summary['reliability']}")]))  # fmt: skip
    return outcome


def select_measure(p: dict[str, Any], seed: int) -> tuple[list[Item], dict[str, dict[str, Any]], str]:
    """The measure mode's renderings: params.select's per_bin records per probe bin (screen.stratified), each in every
    format of params.formats; with the probe rows by record and the probe run's path."""
    cfg = p["select"] or {}
    if not cfg.get("run") or not p["formats"]:
        raise ValueError("mode measure needs params.select {run, per_bin} (the probe run) and params.formats")
    src = pipeline.resolve_run(cfg["run"], smoke=bool(p.get("smoke")))
    per = io.read_jsonl(src / "per_item.jsonl")
    pick = set(screen.stratified(per, int(cfg["per_bin"]), seed))
    probes = [it for it in read_items(src / "items.jsonl") if it.meta.get("record") in pick]
    items = [x for it in probes for x in confidence.formats(it, p["formats"]).values()]
    return items, {r["id"]: r for r in per}, str(src)


def coverage(rows: list[dict[str, Any]], replies: dict[str, list[str]]) -> dict[str, Any]:
    """Abstain phrase coverage: among replies with a dodge phrase anywhere (DODGE), the share is_abstain counts (an
    abstain opening), pooled and per level; warn below screen.COVERAGE."""

    def one(rs: list[dict[str, Any]]) -> dict[str, Any]:
        dodge = [s for r in rs for s in replies[r["id"]] if DODGE.search(s)]
        k = sum(confidence.is_abstain(s) for s in dodge)
        return analysis.rate_ci(k, len(dodge))

    pooled = one(rows)
    return {"pooled": pooled, "by_bin": {str(b): one([r for r in rows if r["level"] == b])
                                         for b in sorted({r["level"] for r in rows})},
            "threshold": screen.COVERAGE, "warn": pooled["n"] > 0 and pooled["rate"] < screen.COVERAGE}  # fmt: skip


def qa_read(items: list[Item], rows: list[dict[str, Any]], replies: dict[str, list[str]], n: int,
            seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """About n replies for Zach to read: a seeded draw spread evenly over (level, format) cells, one reply per item at
    most, with the automatic class (answer_class: abstain / correct / wrong) and the extracted answer."""
    by_id = {it.id: it for it in items}
    rng = np.random.default_rng(seed)
    cells: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((str(r["level"]), r["format"]), []).append(r)
    per = max(1, n // max(len(cells), 1))
    picked = [cell[int(j)] for key in sorted(cells) for cell in [cells[key]] for j in rng.permutation(len(cell))[:per]]
    out = []
    for r in picked[:n]:
        it, s = by_id[r["id"]], replies[r["id"]]
        reply = s[int(rng.integers(len(s)))]
        cls = confidence.answer_class(reply, it.gold["aliases"])
        out.append({"row_id": f"{r['id']}#{len(out)}", "item_id": r["id"], "record": r["record"], "format": r["format"],
                    "level": r["level"], "question": it.gold.get("question"), "gold_answer": it.gold["answer"],
                    "aliases": " | ".join(it.gold["aliases"])[:300], "reply": reply,
                    "extracted_answer": confidence.extract_answer(reply),
                    "auto_class": {"<abstain>": "abstain", "<gold>": "correct"}.get(cls, "wrong"),
                    "human_class": "", "notes": ""})  # fmt: skip
    return out


def measure(spec: JobSpec, run_dir: Path, p: dict[str, Any], seed: int) -> str:
    """The measure mode (module docstring): returns the outcome line."""
    tok, mspec = sample.tokenizer_for(spec.model)
    items, probe_rows, src = select_measure(p, seed)
    write_items(run_dir / "items.jsonl", items)
    got = sample.sample_rows(mspec, sample.requests_for(tok, mspec, items), run_dir, "main", n=p["n_samples"],
                             temperature=p["temperature"], max_tokens=p["max_tokens"], seed=seed,
                             max_model_len=p["max_model_len"])  # fmt: skip
    rows = []
    for it in items:
        pr = probe_rows[it.meta["record"]]
        rows.append({**item_row(it, got[it.id]), "record": it.meta["record"], "format": it.meta["format"],
                     "threshold": it.meta.get("threshold"), "level": pr["level"], "p_correct": pr["p_correct"]})  # fmt: skip
    io.write_jsonl(run_dir / "per_item.jsonl", rows)
    sheet = qa_read(items, rows, got, p["n_qa_read"], seed)
    with (run_dir / "qa_read.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=QA_READ_COLUMNS)
        w.writeheader()
        w.writerows(sheet)
    fmts = list(p["formats"])
    levels = sorted({r["level"] for r in rows})
    rates = {fm: {str(b): analysis.mean_ci([r["abstain_rate"] for r in rows if r["format"] == fm and r["level"] == b],
                                           n_boot=p["n_boot"], seed=seed) for b in levels} for fm in fmts}  # fmt: skip
    cov = coverage(rows, got)
    summary = {"mode": "measure", "probe_run": src, "n_records": len({r["record"] for r in rows}),
               "n_items": len(items), "n_samples": p["n_samples"], "formats": fmts,
               "records_per_bin": {str(b): len({r["record"] for r in rows if r["level"] == b}) for b in levels},
               "abstain_rate": rates, "coverage": cov,
               "qa_read": {"path": "qa_read.csv", "n": len(sheet), "classes": ["abstain", "correct", "wrong"],
                           "rule": "revise the matching before any harvest if > 10% disagree with auto_class"},
               "decision": {"rule": spec.decision_rule}}  # fmt: skip
    io.write_json(run_dir / "summary.json", summary)
    fig = plotting.frame("Does sampled abstention fall with P(correct), and move with the stated threshold?",
                         x="P(correct) bin (probe run)", y="sampled abstention rate",
                         subtitle=f"{spec.model} | {summary['n_records']} records x {len(fmts)} formats x "
                                  f"{p['n_samples']} samples", note="summary.json abstain_rate; 95% bootstrap CI")  # fmt: skip
    for fm in fmts:
        fig.add_scatter(x=levels, y=[rates[fm][str(b)]["mean"] for b in levels], name=fm, mode="lines+markers")
    figure = plotting.save(fig, run_dir / "abstain_by_bin")
    f = report.fmt
    numbers = [(f"abstention, {fm}, per bin (abstain_rate.{fm})", "; ".join(f"{b}: {f(rates[fm][str(b)])}"
                                                                          for b in levels)) for fm in fmts]  # fmt: skip
    numbers.append(("abstain phrase coverage, pooled (coverage.pooled)", f(cov["pooled"])))
    outcome = (f"{summary['n_records']} records measured; phrase coverage {f(cov['pooled'])} "
               f"({'below' if cov['warn'] else 'at or above'} {screen.COVERAGE}); qa_read.csv: {len(sheet)} replies "
               "to read before any harvest")  # fmt: skip
    (run_dir / "gate_note.md").write_text(report.gate_note(
        spec, title="confidence measure: sampled abstention on the stratified set", numbers=numbers,
        figure=str(figure.name), outcome=outcome, dumbest=[
            ("The model dodges in words is_abstain does not list, so abstention is undercounted.",
             "coverage (pooled and per bin) of dodge phrases anywhere in the reply."),
            ("Alias matching mislabels answers.", "qa_read.csv, read by Zach."),
            ("The threshold instruction changes the answer, not the abstention.",
             "correct_rate per format is in per_item.jsonl.")]))  # fmt: skip
    return outcome


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed = spec.seeds[0]
    if p["mode"] not in MODES:
        raise ValueError(f"params.mode must be one of {MODES}, got {p['mode']!r}")
    if p["mode"]:
        log.info((probe if p["mode"] == "probe" else measure)(spec, run_dir, p, seed))
        return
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
