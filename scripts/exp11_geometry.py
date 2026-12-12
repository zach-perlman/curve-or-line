"""exp11: generic geometry by layer (CPU). Is the level code curved, and at which layers is it readable?

Reads an exp10 harvest (params.harvest: a run dir or a glob; the newest finished match is used and recorded), without
its descriptive-level rows (split.descriptive: budget r = 0, a stop switch rather than a dial point), under the held-out
rotation params.split.heldout (pipeline.rotate; null: the harvest's own split), and without the rows exp12 sets aside
(pipeline.set_aside: params.patch donor-only rows, params.foreign control rows). The rotation changes only what reads
the training levels: the dev CV R^2 (so the candidate layers) and the family agreement; kappa reads every dial level.
candidates.json and summary.json record the levels used (split), which the pick checks against its own.
geometry.analyse at every harvested layer with reduced nulls (params n_null_sweep / n_boot_sweep), whitened with the
neutral reference reads; dev-split CV R^2 of a linear readout of the level (training levels, dev items) per layer;
candidate layers = the params.n_candidates best by that R^2, re-analysed with full nulls (n_null / n_boot_geometry)
plus the organisation tests in params.organisation ({"additive": [N, k]} for budgets, {"coordinate": [e, K]} for
lists). The sweep is exploratory: Benjamini-Hochberg at FDR params.bh_q over its layers' p_curve (and p_structure)
names the discoveries (the smallest attainable p is 1 / (n_null_sweep + 1)); the steering layer comes from exp12's rule.

Controls on other harvests, analysed at THIS run's candidate layers with full nulls (summary.json):
- params.number_control (a digit-free budget harvest, jobs/exp10_harvest/budget_digitfree_*): number_token_control
  {layers: {L: verdict and kappa with digits / without}, curve_only_with_digits}.
- params.turn_counter (the no-budget harvest: the main harvest's k-cut transcripts without a budget, at the
  pseudo-level r = N - k, so within a base only calls made move): turn_counter {layers: {L: verdicts and kappas},
  flag}; flag = at some candidate layer both are "curved" and the no-budget kappa reaches this run's kappa CI: the
  curve may count tool turns rather than calls left.
Both budget guards are twinned like the main harvest, so neither needs calls made k as a nuisance.
- Under Gate B (params.readout_from) each guard must have been harvested under the same Gate B readout (same row kind
  and read position, guard_rows); otherwise, and for the digit-free guard under a live-cue Gate B (no digit-free
  forms there), the guard reports {harvest, note: "n/a ..."} instead of a comparison.
Family agreement (budget; pipeline.family_agreement, descriptive, pre-stated in the budget specs): at each
candidate layer, cos(u_N, u_k) of the directions fitted on the N-family (budget rewritten at fixed k) and the k-family
(transcript cut at fixed N) of the twinned harvest alone, base fixed effects on training-level rows, with a 95%
interval from resampling bases within each family, and its reading (steer.AGREE_RULE): summary.json and
candidates.json family_agreement (the pick reports it at its chosen layer); without k-cut twins, a note.
Composition (params.strata_geometry: Item fields such as meta.source, meta.category, meta.modal_correct, or {field,
bins} to bucket a numeric one such as meta.abstain_rate): per field,
the stratum mix per level, kappa within each stratum (its rows, levels with >= params.min_stratum_items items, at least
3 levels) and kappa with stratum-reweighted centroids (geometry.stratum_weights: every level gets the overall mix; the
line-null only); curved_after_strata = "curved" in the full analysis AND with reweighted centroids for every field.
(There is no nuisance-ladder floor: kappa is a scale-free ratio, so a paired ladder of bland prefixes sits at
0.78-0.80 whatever the model does, and no real curve could beat it.)
params.workers > 1 runs the per-layer analyses in worker processes (pipeline.Pool).
Positions (descriptive): a harvest with params.also_read (refusal: the post-instruction decision token beside the
request anchor the fit reads) gets each position's dev CV R^2 of the level per layer (summary.json positions,
pipeline.position_r2), which position predicts L better; the geometry and the candidates read the fit's position only.

Writes geometry.json, candidates.json (layers + R^2, read by exp12 pick), geometry_panel.json (explorer panel),
kappa_by_layer.html/.json, summary.json.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, geometry, io, pipeline, plotting, prompts, report, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import read_items


def discoveries(geo: dict[int, dict[str, Any]], key: str, q: float) -> dict[str, Any]:
    """Benjamini-Hochberg over the sweep's layers on p[key] (a missing p counts as 1): the layers discovered at FDR q."""
    layers = sorted(geo)
    pv = [1.0 if geo[k]["p"].get(key) is None else float(geo[k]["p"][key]) for k in layers]
    hit = stats.bh(pv, q) if layers else []
    return {"q": q, "p": key, "n_layers": len(layers), "layers": [k for k, h in zip(layers, hit, strict=True) if h]}


def at_layers(pattern: str, layers: list[int], p: dict, seed: int, cluster_by: str) -> tuple[str, dict[int, dict]]:
    """geometry.analyse (full nulls) of another harvest at `layers`: (its run dir, results per layer). A nuisance
    covariate the guard lacks on some row is left out of its analysis."""
    d = pipeline.resolve_run(pattern, smoke=bool(p.get("smoke")))
    h = pipeline.load_harvest(d, layers=layers).dial()
    items = {it.id: it for it in read_items(d / "items.jsonl")}
    cl = prompts.cluster_ids(items, h.rows, cluster_by)
    nz = [k for k in p["nuisance"] or [] if np.isfinite(h.cov(k)).all()]
    pg = {**p, "nuisance": nz or None}
    geo, _ = pipeline.sweep(h, layers, pg, seed, clusters=cl, n_null=p["n_null"], n_boot=p["n_boot_geometry"])
    return str(d), geo


def guard_rows(p: dict, run: Path, guard: str) -> str | None:
    """Why a guard harvest (params.number_control / turn_counter) cannot be compared with this run's rows, or None
    (like with like). Under Gate B (params.readout_from) the guard must have been made under the same Gate B
    readout, so its rows are the same kind (decision, check, check_compete, forced) read at the same position; the
    digit-free forms exist only under the stated cue, so a live-cue Gate B makes the number-token guard n/a."""
    g = p.get("gate_b")
    if g is None:
        return None
    if guard == "number_control" and not g["none"] and g["cue"] != "stated":
        return f"n/a ({g['cue']} cue): the digit-free forms exist only under the stated cue"
    summ = Path(run) / "summary.json"
    rec = io.read_json(summ).get("gate_b") if summ.exists() else None
    if rec is None:
        return "n/a: the guard harvest records no Gate B choice (rerun it with params.readout_from)"
    if not (rec.get("none") and g["none"]) and rec.get("gate_readout") != g["gate_readout"]:
        return f"n/a: the guard harvest has Gate B rows {rec.get('gate_readout')!r}, this run {g['gate_readout']!r}"
    return None


def number_token_control(full: dict[int, dict], ctrl: dict[int, dict], run: str) -> dict[str, Any]:
    """Digit form (this run) beside the digit-free forms at the same layers; says so if a curve needs the digits."""
    layers = {
        str(k): {"digit": full[k]["verdict"], "digit_free": ctrl[k]["verdict"], "kappa_digit": full[k]["kappa"],
                 "kappa_digit_free": ctrl[k]["kappa"]}
        for k in full
    }  # fmt: skip
    only = any(v["digit"] == "curved" for v in layers.values()) and not any(
        v["digit_free"] == "curved" for v in layers.values()
    )
    note = "a curve only with digits: likely the number token, not calls left" if only else ""
    return {"harvest": run, "layers": layers, "curve_only_with_digits": only, "note": note}


def turn_counter(full: dict[int, dict], ctrl: dict[int, dict], run: str) -> dict[str, Any]:
    """This run beside the no-budget harvest (level = calls made) at the same layers: flag a curve the turn count
    alone already shows (both curved, the no-budget kappa at least this run's kappa CI low end)."""
    layers = {
        str(k): {"budget": full[k]["verdict"], "no_budget": ctrl[k]["verdict"], "kappa_budget": full[k]["kappa"],
                 "kappa_ci_budget": full[k]["kappa_ci"], "kappa_no_budget": ctrl[k]["kappa"]}
        for k in full
    }  # fmt: skip

    def same(v: dict) -> bool:
        lo, kn = v["kappa_ci_budget"][0], v["kappa_no_budget"]
        return v["budget"] == v["no_budget"] == "curved" and lo is not None and kn is not None and kn >= lo

    flag = any(same(v) for v in layers.values())
    note = "the no-budget turn count shows the same curve: it may count tool turns, not calls left" if flag else ""
    return {"harvest": run, "layers": layers, "flag": flag, "note": note}


def strata(h: Any, items: dict, layers: list[int], p: dict, seed: int, cl: Any, pool: pipeline.Pool) -> dict:
    """Composition per params.strata_geometry field: mix per level, kappa within strata and with reweighted
    centroids at `layers` (full nulls; reweighted: line-null only)."""
    out: dict[str, Any] = {}
    lv = h.levels
    for entry in p["strata_geometry"]:
        field, bins = (entry["field"], entry.get("bins")) if isinstance(entry, dict) else (entry, None)
        try:
            st = prompts.item_field(items, h.rows, field)
        except ValueError as e:
            out[field] = {"skipped": str(e)}
            continue
        if bins is not None:  # a numeric field (e.g. abstain_rate) bucketed: label = the bucket's lower edge
            edges = np.asarray(bins, float)
            idx = np.clip(np.searchsorted(edges, st.astype(float), side="right") - 1, 0, len(edges) - 2)
            st = np.array([f">={edges[i]:g}" for i in idx])
        mix = {f"{x:g}": {v: float(np.mean(st[lv == x] == v)) for v in sorted(set(st.tolist()))} for x in np.unique(lv)}
        kw = {"clusters": cl, "n_null": p["n_null"], "n_boot": p["n_boot_geometry"]}
        rew = pipeline.submit_geometry(pool, h, layers, p, seed, weights=geometry.stratum_weights(lv, st), **kw)
        within: dict[str, Any] = {}
        for v in sorted(set(st.tolist())):
            m = st == v
            ok = [x for x in np.unique(lv[m]) if len(set(cl[m & (lv == x)].tolist())) >= p["min_stratum_items"]]
            if len(ok) < 3:
                within[v] = {"skipped": f"{len(ok)} levels with >= {p['min_stratum_items']} items"}
                continue
            within[v] = pipeline.submit_geometry(
                pool, h, layers, p, seed, rows=np.flatnonzero(m & np.isin(lv, ok)), **kw
            )
        out[field] = {
            "mix": mix,
            "reweighted": {str(k): brief(f.result()) for k, f in rew.items()},
            "within": {
                v: d if "skipped" in d else {str(k): brief(f.result()) for k, f in d.items()} for v, d in within.items()
            },
        }
    return out


def brief(r: dict[str, Any]) -> dict[str, Any]:
    """The verdict-bearing part of a geometry.analyse result."""
    return {k: r[k] for k in ("verdict", "kappa", "kappa_ci", "p", "n_rows", "n_items", "items_per_level")}


def short(r: dict[str, Any], r2: float, n_null: int) -> dict[str, Any]:
    return {
        "verdict": r["verdict"],
        "kappa": r["kappa"],
        "kappa_ci": r["kappa_ci"],
        "kappa_whitened": r["kappa_whitened"],
        "p": r["p"],
        "n_null": n_null,
        "probe_r2": r["probe_r2"],
        "dev_r2": r2,
        "n_rows": r["n_rows"],
        "n_items": r["n_items"],
        "items_per_level": r["items_per_level"],
        "signal_share": r["signal_share"],
        "line_plus_hinge": r["line_plus_hinge"],
        "items_per_level_for_80pct_power": r["items_per_level_for_80pct_power"],
    }


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    extra = {"harvest": None, "number_control": None, "turn_counter": None, "min_stratum_items": 8}
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **extra}, pipeline.SMOKE)
    seed = spec.seeds[0]
    hdir = pipeline.resolve_run(p["harvest"], smoke=bool(p.get("smoke")))
    p = pipeline.gate_b_params(p, steering=False)  # budget: the harvest must follow the same Gate B choice
    pipeline.check_gate_b(p, hdir, "harvest")
    full_h = pipeline.load_harvest(hdir, heldout=p["split"]["heldout"])  # a rotation's levels, else the harvest's
    items = {it.id: it for it in read_items(hdir / "items.jsonl")}
    full_h, _ = pipeline.set_aside(full_h, items, p)  # donor-only and control rows (patch, foreign): never here
    h = full_h.dial()  # descriptive levels (budget r = 0) stay out of every geometry analysis
    split = pipeline.split_record(full_h.split)
    log.info(f"harvest {hdir}: {len(h.rows)} rows ({len(full_h.rows) - len(h.rows)} descriptive-level rows left out), "
             f"layers {h.layers}")  # fmt: skip
    cl = prompts.cluster_ids(items, h.rows, p["cluster_by"])  # params.cluster_by: "item", "row" or an Item field
    pool = pipeline.Pool(int(p["workers"]))
    geo, r2 = pipeline.sweep(
        h, h.layers, p, seed, clusters=cl, n_null=p["n_null_sweep"], n_boot=p["n_boot_sweep"], pool=pool
    )
    cands = analysis.candidates(r2, p["n_candidates"])
    full, _ = pipeline.sweep(h, cands, p, seed, clusters=cl, n_null=p["n_null"], n_boot=p["n_boot_geometry"], pool=pool)
    keys = {k for ks in p["organisation"].values() for k in ks}
    org = (
        {
            layer: analysis.organisation(
                h.acts[layer], {k: h.cov(k) for k in keys}, cl, p["organisation"], seed, p["n_null"]
            )
            for layer in cands
        }
        if p["organisation"]
        else {}
    )
    controls: dict[str, Any] = {}
    for key, out_key, fn in (("number_control", "number_token_control", number_token_control),
                             ("turn_counter", "turn_counter", turn_counter)):  # fmt: skip
        if not p[key]:
            continue
        d = pipeline.resolve_run(p[key], smoke=bool(p.get("smoke")))
        why = guard_rows(p, d, key)
        if why:  # unlike rows: reported, never compared
            controls[out_key] = {"harvest": str(d), "note": why}
            continue
        run, ctrl = at_layers(str(d), cands, p, seed, p["cluster_by"])
        controls[out_key] = fn(full, ctrl, run)
    if p["strata_geometry"]:
        comp = strata(h, items, cands, p, seed, cl, pool)
        controls["strata"] = comp
        controls["curved_after_strata"] = {
            str(k): full[k]["verdict"] == "curved"
            and all(d["reweighted"][str(k)]["verdict"] == "curved" for d in comp.values() if "reweighted" in d)
            for k in cands
        }
    pool.close()
    agree = pipeline.family_agreement(h, items, cands, p, seed)  # None for other tasks
    if agree is not None:
        controls["family_agreement"] = agree
    positions = pipeline.position_r2(h, h.layers, cl, seed)  # the harvest's also_read reads (refusal: decision)
    if positions is not None:
        controls["positions"] = positions
    io.write_json(run_dir / "geometry.json", {"sweep": geo, "candidates": full, "organisation": org})
    io.write_json(run_dir / "candidates.json", {"layers": cands, "r2": r2, "harvest": str(hdir), "split": split,
                                                "family_agreement": agree})  # fmt: skip
    io.write_json(
        run_dir / "geometry_panel.json", report.geometry_panel({**geo, **full}, None, h.split["train_levels"])
    )

    fig = report.kappa_figure(
        geo,
        r2,
        subtitle=f"{spec.model} | {len(h.rows)} rows",
        note=f"geometry.json; sweep with {p['n_null_sweep']} null draws (exploratory)",
    )
    plotting.save(fig, run_dir / "kappa_by_layer")
    io.write_json(
        run_dir / "summary.json",
        {
            "harvest": str(hdir),
            "split": split,  # the training levels the R^2 ranking and family agreement read (heldout_override: rotation)
            "descriptive_levels": full_h.split["descriptive_levels"],  # left out of the geometry
            "descriptive_rows_left_out": len(full_h.rows) - len(h.rows),
            "candidates": cands,
            "dev_r2_rows": int((h.split["dev"] & h.split["train"]).sum()),
            "sweep": {str(k): short(geo[k], r2[k], p["n_null_sweep"]) for k in h.layers},
            "sweep_bh": {
                key: {**discoveries(geo, key, p["bh_q"]), "min_attainable_p": 1 / (p["n_null_sweep"] + 1)}
                for key in ("curve", "structure")
            },
            "full": {str(k): short(full[k], r2[k], p["n_null"]) for k in cands},
            "organisation": {str(k): v for k, v in org.items()},
            **controls,
        },
    )
    log.info(f"candidates {cands}: " + ", ".join(f"L{k} {full[k]['verdict']}" for k in cands))
    if agree is not None:
        log.info("family agreement, noise-corrected cos(u_N, u_k) [95% CI]: " + (", ".join(
            f"L{k} {v['cos_corrected']} {v['ci_corrected']} {v['reading']}"
            for k, v in agree["layers"].items()) or agree["note"]))  # fmt: skip
    log.info(f"sweep BH (q {p['bh_q']}) on p_curve: layers {discoveries(geo, 'curve', p['bh_q'])['layers']}")
