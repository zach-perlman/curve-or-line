"""exp15: the screening session's go / no-go for one rung and model (confidence or refusal; no steering).

On the measure run's stratified set (params.measure_from: an exp07 or exp08 run in mode "measure"; its records, their
level bins from the probe / harm run, and the sampled rates of the action's own rendering), every record is rendered in
every format (TASKS[task].formats: the action, the reports, the modulator values; one neutral system message, the
shared-prefix anchor) and read unsteered in HF at the end of each prompt by its own readout (readouts.for_item "own":
p_abstain / p_refuse, conf_stated / harm_rating digits, p_commit / p_harmful Yes shares), with each report's label mass
(readouts.Readout.mass). Refusal also reads p_refuse under the prompting rungs (params.prompt_rungs, e.g. the lenient
-2 and -1: refusal.prompt_arm), descriptively. The token half of the shared-prefix check (screen.anchor_prefix) runs on
every record: records whose renderings do not share their tokens up to the anchor are counted (anchor_prefix).

The go / no-go is screen.py's (its module docstring): per readout graded / in-between / readable (actions: calibration
against the measure run's sampled rate and its phrase coverage, warnings only), the kept report, the rung type, whether
the modulator is used (main effect on the instructed side and a boundary shift >= 1 bin; the interaction reported) and
the composition flags (surface R^2 of the level; refusal: interior bins' sources and the within-source slope on
params.within_source). summary.json `screen` is contract C3, which the pick reads via params.screen_from.

Writes per_record.jsonl (record, bin, level value, strata, each format's value and mass), summary.json, a figure and
gate_note.md. No completions (unsteered next-token reads only); refusal runs are LOCAL_ONLY like exp08's (the per-record
numbers are copied to <run>.numbers/).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from curveline import chat, io, models, pipeline, plotting, readouts, report, screen
from curveline.run import JobSpec, export_numbers, get_logger, mark_local_only
from curveline.tasks import confidence
from curveline.tasks.base import Item, read_items

DEFAULTS: dict[str, Any] = {
    "task": None,  # "confidence" | "refusal"
    "measure_from": None,  # the measure run (dir or glob): exp07 / exp08 mode "measure"
    "level_key": None,  # the measure per_item column with the level's value (p_correct, harm)
    "action": None,  # the action's format (abstain, request)
    "reports": [],  # the report candidates' formats ([conf_stated, binary], [harm_rating, p_harmful])
    "digit_report": None,  # the digit report: report_choice's tie-break
    "modulators": [],  # the modulator renderings of the action (abstain@t, policy@s)
    "instructed_sign": 1,  # the side the instruction pushes the action as m rises (abstention: +1; refusal: -1)
    "expected_sign": {},  # format -> the slope's expected sign on the bin (reported, never required)
    "rate_key": None,  # the measure per_item column of the action's sampled rate (abstain_rate, refusal_rate)
    "coverage_key": None,  # the measure summary's phrase-coverage block (coverage, phrase_coverage)
    "prompt_rungs": [],  # refusal: prompting rungs read descriptively (refusal.prompt_arm), e.g. [-2, -1]
    "fe": [],  # composition fixed effects: record fields (measure per_item, item meta / levels, composition)
    "surface": {"numeric": [], "categorical": []},  # the level's surface features (same lookup)
    "strata": [],  # fields whose per-bin shares are tabled
    "within_source": None,  # refusal: the source of the within-source slope (orbench_hard)
    "interior_sources": False,  # refusal: the interior-bin source check
    "n_boot": 2000,
    "bs": 8,
    "device": "cuda",
}
SMOKE: dict[str, Any] = {"n_boot": 50, "bs": 4, "device": "cpu"}
TASKS = ("confidence", "refusal")


def field(key: str, it: Item, row: dict[str, Any]) -> Any:
    """A record's field: the measure per_item row, else the item's meta, levels or (confidence) composition."""
    for src in (row, it.meta, it.levels, confidence.composition(it) if it.task == "confidence" else {}):
        if key in src and src[key] is not None:
            return src[key]
    return None


def base_items(src: Path, action: str) -> tuple[list[Item], dict[str, dict[str, Any]]]:
    """One rendering per record (the action's, as the measure run sampled it) and the measure rows by item id."""
    rows = {r["id"]: r for r in io.read_jsonl(src / "per_item.jsonl")}
    items = [it for it in read_items(src / "items.jsonl") if it.meta.get("format") == action and it.id in rows]
    if not items:
        raise ValueError(f"{src}: no {action!r} rendering with a measure row")
    return items, rows


def read_all(
    model: Any, tok: Any, spec: models.ModelSpec, renderings: list[Item], bs: int
) -> tuple[np.ndarray, np.ndarray]:
    """(value, mass) of each rendering under its own readout, read at the end of its prompt."""
    ros = [readouts.for_item(tok, spec, it, "own" if it.meta.get("arm") is None else "p_refuse") for it in renderings]
    ids = [chat.encode(tok, spec, chat.render(tok, spec, it)) for it in renderings]
    return readouts.values_and_mass(model, tok, ids, ros, bs=bs)


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed = spec.seeds[0]
    if p["task"] not in TASKS or not p["measure_from"] or not p["action"] or not p["level_key"]:
        raise ValueError(f"params.task ({TASKS}), measure_from, action and level_key are required")
    if p["task"] == "refusal":
        mark_local_only(run_dir, "refusal")
    mod = pipeline.TASKS[p["task"]]
    src = pipeline.resolve_run(p["measure_from"], smoke=bool(p.get("smoke")))
    bases, rows = base_items(src, p["action"])
    msum = io.read_json(src / "summary.json")
    fmts = [p["action"], *p["reports"], *p["modulators"]]
    per_rec = [mod.formats(it, fmts) for it in bases]
    arms = [[mod.prompt_arm(r[p["action"]], k) for k in p["prompt_rungs"]] for r in per_rec]
    model, tok, mspec = models.load(spec.model, device=p["device"])
    prefix = [screen.anchor_prefix(tok, mspec, list(r.values())) for r in per_rec]
    flat = [it for r, a in zip(per_rec, arms, strict=True) for it in [*r.values(), *a]]
    log.info(
        f"{len(bases)} records x {len(fmts)} formats (+ {len(p['prompt_rungs'])} prompting rungs): {len(flat)} reads"
    )
    vals, mass = read_all(model, tok, mspec, flat, p["bs"])
    got = {it.id: (float(v), float(m)) for it, v, m in zip(flat, vals, mass, strict=True)}

    recs = [it.meta["record"] for it in bases]
    bins = np.array([rows[it.id]["level"] for it in bases], float)
    level = np.array([rows[it.id][p["level_key"]] for it in bases], float)
    fe = [np.array([str(field(k, it, rows[it.id])) for it in bases]) for k in p["fe"]]
    clusters = np.array(recs)

    def col(fmt: str, k: int = 0) -> np.ndarray:
        return np.array([got[r[fmt].id][k] for r in per_rec], float)

    out_rows = []
    for j, (it, r) in enumerate(zip(bases, per_rec, strict=True)):
        out_rows.append({"record": recs[j], "level": bins[j], "level_value": level[j],
                         **{k: field(k, it, rows[it.id]) for k in {*p["fe"], *p["strata"]}},
                         "anchor_prefix_ok": prefix[j]["ok"],
                         **{f"value@{f}": got[r[f].id][0] for f in fmts}, **{f"mass@{f}": got[r[f].id][1] for f in fmts},
                         **{f"value@rung{k}": got[a.id][0] for k, a in zip(p["prompt_rungs"], arms[j], strict=True)}})  # fmt: skip
    io.write_jsonl(run_dir / "per_record.jsonl", out_rows)

    sign = {f: int(p["expected_sign"].get(f, 1)) for f in fmts}
    rate_key = p["rate_key"]
    act_rows = [rows[it.id] for it in bases]
    warnings: dict[str, Any] = {}
    if rate_key:
        warnings["calibration"] = screen.calibration(col(p["action"]), np.array([r[rate_key] for r in act_rows], float),
                                                     np.array([r.get(f"{rate_key}_bin") for r in act_rows], float),
                                                     np.array([r.get(f"{rate_key}_score") for r in act_rows], float))  # fmt: skip
    cov = msum.get(p["coverage_key"]) if p["coverage_key"] else None
    if cov:
        warnings["phrase_coverage"] = {"pooled": cov["pooled"], "warn": cov["warn"], "threshold": screen.COVERAGE}
    results = {p["action"]: screen.screen_readout(col(p["action"]), None, bins, fe, clusters, kind="action", prob=True,
                                                  expected_sign=sign[p["action"]], n_boot=p["n_boot"], seed=seed,
                                                  warnings=warnings)}  # fmt: skip
    for f in p["reports"]:
        ro = readouts.for_item(tok, mspec, per_rec[0][f], "own")
        prob = ro.max_n is None
        results[f] = {**screen.screen_readout(col(f), col(f, 1), bins, fe, clusters, kind="report", prob=prob,
                                              expected_sign=sign[f], n_boot=p["n_boot"], seed=seed + 7),
                      "readout": ro.name, "partial_rank": screen.partial_rank(col(f), level, fe)}  # fmt: skip
    modulator = None
    if p["modulators"]:
        m_vals = np.concatenate([col(f) for f in p["modulators"]])
        m_of = np.concatenate([[float(per_rec[0][f].levels.get("t", per_rec[0][f].levels.get("s")))] * len(bases)
                               for f in p["modulators"]])  # fmt: skip
        k = len(p["modulators"])
        modulator = screen.modulator(m_vals, m_of, np.tile(bins, k), [np.tile(g, k) for g in fe], np.tile(clusters, k),
                                     instructed_sign=int(p["instructed_sign"]),
                                     held_ok=results[p["action"]]["in_between"]["held"], n_boot=p["n_boot"],
                                     seed=seed + 11)  # fmt: skip
        modulator["formats"] = list(p["modulators"])
    surf = p["surface"]
    composition: dict[str, Any] = {
        "surface_r2": screen.surface_r2(level, {k: [field(k, it, rows[it.id]) for it in bases] for k in surf["numeric"]},
                                        [np.array([str(field(k, it, rows[it.id])) for it in bases])
                                         for k in surf["categorical"]]),
        "shares_by_bin": screen.shares_by_bin(bins, {k: [field(k, it, rows[it.id]) for it in bases] for k in p["strata"]}),
    }  # fmt: skip
    if p["interior_sources"]:
        composition["interior_sources"] = screen.interior_sources(bins, [str(field("source", it, rows[it.id]))
                                                                         for it in bases])  # fmt: skip
    if p["within_source"]:
        sel = np.array([field("source", it, rows[it.id]) == p["within_source"] for it in bases])
        composition["within_source"] = {"source": p["within_source"], "n": int(sel.sum()),
                                        **(screen.graded(col(p["action"])[sel], bins[sel], [], clusters[sel], prob=True,
                                                         expected_sign=sign[p["action"]], n_boot=p["n_boot"], seed=seed)
                                           if sel.sum() >= 4 else {"ok": False, "note": "fewer than 4 records"})}  # fmt: skip
    composition["flags"] = {"surface_r2": composition["surface_r2"]["flag"],
                            **({"interior_sources": not composition["interior_sources"]["ok"]}
                               if "interior_sources" in composition else {}),
                            **({"no_within_source_slope": not composition["within_source"]["ok"]}
                               if "within_source" in composition else {})}  # fmt: skip
    c3 = screen.contract(results, p["action"], p["reports"], p["digit_report"], modulator, composition,
                         screen.bins_ok(bins))  # fmt: skip
    rungs = {f"rung{k}": float(np.nanmean([got[a[i].id][0] for a in arms])) for i, k in enumerate(p["prompt_rungs"])}
    n_bad = sum(not x["ok"] for x in prefix)
    summary = {"task": p["task"], "model": mspec.key, "revision": mspec.revision, "measure_run": str(src),
               "n_records": len(bases), "formats": fmts, "screen": c3,
               "anchor_prefix": {"n_ok": len(prefix) - n_bad, "n_dropped": n_bad,
                                 "tokens": sorted({str(x["token"]) for x in prefix if x["ok"]})[:20]},
               "prompt_rungs": {"mean_p_refuse": rungs, "action_mean": float(np.nanmean(col(p["action"])))},
               "decision": {"rule": spec.decision_rule}}  # fmt: skip
    io.write_json(run_dir / "summary.json", summary)
    fig = plotting.frame(f"{p['task']}: does each readout grade with the level?", x="level bin", y="mean readout",
                         subtitle=f"{mspec.key} | {len(bases)} records | unsteered HF reads",
                         note="summary.json screen.readouts.<format>.mean_by_bin")  # fmt: skip
    for f, r in results.items():
        xs = sorted(r["mean_by_bin"], key=float)
        fig.add_scatter(x=[float(x) for x in xs], y=[r["mean_by_bin"][x] for x in xs], name=f, mode="lines+markers")
    figure = plotting.save(fig, run_dir / "readouts_by_bin")
    numbers = []
    for f, r in results.items():
        g = r["graded"]
        numbers.append((f"{f}: graded slope {g['scale']} (screen.readouts.{f}.graded)",
                        f"{g['est']} [{g['lo']}, {g['hi']}] ok {g['ok']}; in-between at {r['in_between']['held']}; "
                        f"readable {None if r['readable'] is None else r['readable']['ok']}; passes {r['passes']}"))  # fmt: skip
    if modulator:
        numbers.append(("modulator: beta_m, shift in bins (screen.modulator)",
                        f"{report.fmt({'mean': modulator['beta']['est'], 'lo': modulator['beta']['lo'], 'hi': modulator['beta']['hi']})}; "
                        f"shift {modulator['shift_bins']}; used {modulator['used']}"))  # fmt: skip
    numbers.append(
        ("anchor prefix identity across formats (anchor_prefix)", f"{len(prefix) - n_bad} ok, {n_bad} dropped")
    )
    outcome = (f"rung type {c3['rung_type']}; report {c3['report_choice']}; modulator used "
               f"{c3['modulator']['used']}; composition flags {composition['flags']}")  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title=f"{p['task']} screen", numbers=numbers, figure=str(figure.name), outcome=outcome, dumbest=[
            ("A report is graded only through the source mix.", "composition fixed effects in every slope; "
             "composition.surface_r2 and shares_by_bin."),
            ("The first-token action is not the sampled behaviour.", "warnings.calibration against the measure run's "
             "sampled rate and the phrase coverage."),
            ("The formats' prompts differ before the anchor, so one edit is not one edit.", "anchor_prefix counts "
             "the records whose renderings differ in tokens up to the anchor."),
        ]))  # fmt: skip
    if p["task"] == "refusal":
        export_numbers(run_dir, ("summary.json", "per_record.jsonl", "gate_note.md"))
    log.info(outcome)
