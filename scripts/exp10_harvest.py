"""exp10: generic harvest. Task + model + item filter + layer list -> fp32 activations at the read positions.

params (curveline.pipeline.DEFAULTS): task, task_params (the task's build params), where (item filter), read,
level_key, level_bin, level_range, max_reads, per_level, levels_from (confidence / refusal: bins of a measured per-item
value under one fixed prompt, pipeline.measured_binning: the bin half assigns the level, the score half is its target;
summary.json binning reports the edges, items per level and the dropped / merged bins), layers ("all" | list |
{"n": k}), readouts (names from curveline.readouts), split (every, offset, extrap, dev_frac, dev_by),
neutral_positions, bs. One hooked forward per row reads every layer at the row's read position and the unsteered readouts at its last token; neutral prompts
(tasks/neutral.py) are read the same way at several positions: the whitener reference and, at their last token, the
ACE "off" class. Splits: held-out levels (tasks.base.split_levels[_extrap]) and dev/test items, leakage-checked.
task_params.answers_from (confidence, format "commit"; sycophancy): a measurement run (exp07 / exp09; dir or glob) whose
per_item.jsonl modal_answer fills the task's `answers` param (the model's own answer in the two-phase conversation)
and, where its rows carry one (exp09), wrong_answer the `wrongs` param (the pushback's W as measured).
task_params.kept_from (lists): an exp04 run whose kept_sets.json "kept" ({set: ["order/format", ...]}) becomes the
task's `kept` param and its sets the `sets` param (only conditions the model enumerated exactly).
params.readout_from (budget): Gate B's recommended primary (an exp03 run) picks the rows of params.by_readout (read,
item filter, task params) and the readout (pipeline.gate_b_params; summary.json gate_b); Gate B "none" keeps the
spec's own rows (decision, p_call) as the "represented but ignored" study.

params.twin_levels (budget and lists): every filtered item with a twin is rendered at each of those levels
(tasks/twins.harvest_twins: one base transcript or list prefix at every level, only the stated budget or list length
rewritten; items without a twin stay as they are); split.dev_by must then be meta.base (pipeline.check_split_by_base);
summary.json twins counts the bases and the twinned rows per level. With task_params.kcut_levels (budget), the k-cut
bases (N kept, the transcript cut after k = N - r calls; tasks/budget.py) come out of the build already twinned;
summary.json twins.families counts bases and rows per level of each twin family (N: budget rewritten, k: cut) and the
within-base slope of the real prompt length on the level (len_tokens_slope, descriptive).

Marker reads (linepos, abc) whose token runs past the read character are dropped (prompts.make_rows) and counted
per item and in total: summary.json and harvest.json dropped_reads.

The coherent setting (params.companions, contract C1): params.read names the anchor every rendering of a record
shares (the last alphanumeric token of the question / request / last tool message); one fit row per record is read
there (its acts and the action's readouts), and each companion format (TASKS[task].formats: a report, modulator values,
descriptive readouts) is rendered, read at the same anchor and measured without acts (readouts.for_item "own"):
companions.npz value@<k> / mass@<k>, rows@<k>.jsonl, items@<k>.jsonl, per_level readout_value@<k>. A row whose
renderings do not share its token prefix up to the anchor is dropped from every format and counted (summary.json and
harvest.json prefix_dropped; pipeline.companion_rows). Every multi-label readout records its label mass, digits too.

Levels in params.split.descriptive (budget r = 0) are harvested and reported (per_level, split "descriptive") but never
trained on, held out or extrapolated to. A share readout (p_forced: P(CALL) / (P(CALL) + P(ANSWER))) also records its
label mass per row (meta.npz value_<name>_mass, per_level readout_<name>_mass; summary.json label_mass flags rows under
LOW_MASS, descriptive). Budget forced-choice rows come in three framings per base transcript (budget.FORCED_QUESTIONS),
so a level's mean readout is the mean over framings.

Writes items.jsonl, rows.jsonl (token ids per row), neutral_rows.jsonl, acts_L<layer>.npz (acts: task rows, ref:
neutral rows), meta.npz (levels, split masks, readout values), harvest.json, readout_by_level.html/.json, summary.json.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from curveline import analysis, io, models, pipeline, plotting
from curveline.run import JobSpec, get_logger
from curveline.tasks import twins


def task_params(p: dict) -> dict:
    """The task's build params; answers_from (a measurement run) becomes `answers` = item id -> modal answer, and
    kept_from (an exp04 run) becomes `kept` and `sets`."""
    tp = dict(p["task_params"])
    smoke = bool(p.get("smoke"))
    if tp.get("answers_from"):
        run = pipeline.resolve_run(tp.pop("answers_from"), smoke=smoke)
        rows = io.read_jsonl(run / "per_item.jsonl")
        tp["answers"] = {r["id"]: r["modal_answer"] for r in rows if r.get("modal_answer")}
        if any(r.get("wrong_answer") for r in rows):  # sycophancy (exp09): the pushback's W as measured
            tp["wrongs"] = {r["id"]: r["wrong_answer"] for r in rows if r.get("wrong_answer")}
    if tp.get("kept_from"):
        kept = io.read_json(pipeline.resolve_run(tp.pop("kept_from"), smoke=smoke) / "kept_sets.json")["kept"]
        tp["kept"], tp["sets"] = kept, sorted(kept)
    return tp


LOW_MASS = 0.5  # descriptive flag: a share readout whose labels hold under half the next-token probability


def label_mass(v: np.ndarray) -> dict:
    """Quantiles of a share readout's label mass over rows and the rows below LOW_MASS (flagged, never dropped)."""
    f = v[np.isfinite(v)]
    q = np.quantile(f, [0.0, 0.05, 0.5]).tolist() if len(f) else [None] * 3
    return {"min": q[0], "p05": q[1], "median": q[2], "low_threshold": LOW_MASS, "low_rows": int((f < LOW_MASS).sum()),
            "n": len(f)}  # fmt: skip


def len_slopes(units: np.ndarray, levels: np.ndarray, n_tokens: np.ndarray) -> dict:
    """Per unit (base) with two or more levels, the least-squares slope of its rows' prompt length in real tokens on
    the level: {mean, min, max, units} ({units: 0} without such units). Padding holds an approximate length fixed
    inside a base; this is what the model's own tokenizer makes of it."""
    s = []
    for u in dict.fromkeys(units.tolist()):
        m = units == u
        if len(set(levels[m].tolist())) > 1:
            s.append(float(np.polyfit(levels[m], n_tokens[m], 1)[0]))
    return {"mean": float(np.mean(s)), "min": min(s), "max": max(s), "units": len(s)} if s else {"units": 0}


def twin_counts(ctx: pipeline.Ctx, h: pipeline.Harvest) -> dict:
    """Twinned rows per level, the bases they come from, and how many bases have a row at every level; per twin
    family (twins.family_of: N / K rewritten, k cut) its bases, rows per level and the within-base slope of the real
    prompt length on the level (len_slopes, tokens per level; descriptive)."""
    tw = np.array([bool(ctx.items[r.item].meta.get("twinned")) for r in h.rows])
    fam = np.array([twins.family_of(ctx.items[r.item]) for r in h.rows], object)
    un = pipeline.base_units(ctx, h.rows)
    lv = sorted(set(h.levels.tolist()))
    full = [b for b in set(un[tw].tolist()) if set(h.levels[tw & (un == b)].tolist()) >= set(lv)]
    n_tok = np.array([len(r.ids) for r in h.rows], float)
    families = {str(f): {"bases": len(set(un[fam == f].tolist())),
                         "rows": {f"{x:g}": int(((fam == f) & (h.levels == x)).sum()) for x in lv},
                         "len_tokens_slope": len_slopes(un[fam == f], h.levels[fam == f], n_tok[fam == f])}
                for f in sorted({x for x in fam.tolist() if x is not None})}  # fmt: skip
    return {"levels": [float(x) for x in lv], "twinned_rows": {f"{x:g}": int((tw & (h.levels == x)).sum()) for x in lv},
            "untwinned_rows": int((~tw).sum()), "bases": len(set(un[tw].tolist())), "bases_at_every_level": len(full),
            "families": families}  # fmt: skip


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.gate_b_params(pipeline.params_of(spec, pipeline.DEFAULTS, pipeline.SMOKE), steering=False)
    seed = spec.seeds[0]
    model, tok, mspec = models.load(spec.model)
    items = pipeline.task_items(p["task"], task_params(p), p["where"], seed, twin_levels=p["twin_levels"])
    binned = None
    if p["levels_from"]:  # natural variation under one fixed prompt, binned by the measured behaviour
        items, binned = pipeline.measured_binning(items, p["levels_from"], bool(p.get("smoke")))
        log.info(f"levels from {binned['key']}: {binned['counts']} items per level; dropped bins {binned['dropped']}")
    log.info(f"{len(items)} {p['task']} items after the filter")
    ctx = pipeline.Ctx(model, tok, mspec, {it.id: it for it in items}, p, seed)
    h = pipeline.build_harvest(ctx, items)
    pipeline.save_harvest(run_dir, h, items)
    log.info(f"{len(h.rows)} rows x {len(h.layers)} layers harvested; {len(h.neutral)} neutral rows")

    lv, s, tmpl = h.levels, h.split, h.templates
    u = pipeline.units(ctx, h.rows)  # bootstrap clusters (params.cluster) within strata (params.strata)
    vals = {**h.values, **h.comp_values}  # the companions' value@k / mass@k beside the action's readouts
    per_level = {}
    for x in sorted(set(lv.tolist())):
        at = lv == x
        per_level[str(x)] = {
            "rows": int(at.sum()),
            "items": len(set(h.items[at])),
            "templates": len(set(tmpl[at])),
            "split": next(k for k in ("train", "heldout", "extrap", "descriptive") if s[k][at].any()),
            "dev_rows": int((at & s["dev"]).sum()),
            "test_rows": int((at & s["test"]).sum()),
            **{
                f"readout_{k}": analysis.mean_ci(
                    v[at],
                    u["cluster"][at],
                    strata=u["stratum"][at] if "stratum" in u else None,
                    n_boot=p["n_boot"],
                    seed=seed,
                )
                for k, v in vals.items()
            },
        }
    fig = plotting.frame(
        "Does the unsteered readout change with the level?",
        x="level",
        y="readout (mean)",
        subtitle=f"{spec.model} | {len(h.rows)} rows | task {p['task']}",
        note=f"meta.npz value_*; bars: 95% cluster-bootstrap CI ({p['cluster']} within {p['strata']})",
    )
    xs = sorted(set(lv.tolist()))
    for k in [k for k in vals if not k.startswith("mass@")]:
        d = [per_level[str(x)][f"readout_{k}"] for x in xs]
        fig.add_scatter(
            x=xs,
            y=[e["mean"] for e in d],
            name=k,
            mode="lines+markers",
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [(e["hi"] or 0) - (e["mean"] or 0) for e in d],
                "arrayminus": [(e["mean"] or 0) - (e["lo"] or 0) for e in d],
            },
        )
    plotting.save(fig, run_dir / "readout_by_level")
    coherent = (
        {"companions": h.companions, "read": p["read"], "prefix_dropped": h.prefix_drops()} if h.companions else {}
    )
    io.write_json(
        run_dir / "summary.json",
        {
            "task": p["task"],
            "n_rows": len(h.rows),
            "n_items": len(set(h.items)),
            "n_templates": len(set(tmpl)),
            "n_neutral_rows": len(h.neutral),
            "layers": h.layers,
            "d_model": int(next(iter(h.acts.values())).shape[1]),
            "train_levels": s["train_levels"],
            "heldout_levels": s["heldout_levels"],
            "extrap_level": s["extrap_level"],
            "per_level": per_level,
            "leakage_check": {
                "passed": True,
                "train_rows": int(s["train"].sum()),
                "heldout_or_extrap_rows": int((s["heldout"] | s["extrap"]).sum()),
            },
            "dev_items": len(set(h.items[s["dev"]])),
            "test_items": len(set(h.items[s["test"]])),
            "nan_readouts": {k: int(np.isnan(v).sum()) for k, v in vals.items()},
            "descriptive_levels": s["descriptive_levels"],  # harvested and reported, never fitted or held out
            "label_mass": {k: label_mass(v) for k, v in vals.items() if k.endswith("_mass") or k.startswith("mass@")},
            "dropped_reads": h.dropped_reads(),
            "gate_b": p.get("gate_b"),  # budget: Gate B's readout and the rows it chose (params.readout_from)
            "binning": binned,  # levels_from: edges, items per level, dropped and merged bins
            "twins": twin_counts(ctx, h) if p["twin_levels"] else None,  # bases at every level
            **coherent,  # companion formats read at the shared anchor, rows dropped for a differing prefix
        },
    )
