"""exp11: generic geometry by layer (CPU). Is the level code curved, and at which layers is it readable?

Reads an exp10 harvest (params.harvest: a run dir or a glob; the newest finished match is used and recorded).
geometry.analyse at every harvested layer with reduced nulls (params n_null_sweep / n_boot_sweep), whitened with the
neutral reference reads; dev-split CV R^2 of a linear readout of the level (training levels, dev items) per layer;
candidate layers = the params.n_candidates best by that R^2, re-analysed with full nulls (n_null / n_boot_geometry)
plus the organisation tests in params.organisation ({"additive": [N, k]} for budgets, {"coordinate": [e, K]} for
lists). The sweep is exploratory: Benjamini-Hochberg at FDR params.bh_q over its layers' p_curve (and p_structure)
names the discoveries (the smallest attainable p is 1 / (n_null_sweep + 1)); the steering layer comes from exp12's rule.

Controls on other harvests, analysed at THIS run's candidate layers with full nulls (summary.json):
- params.number_control (a digit-free budget harvest, jobs/exp10_harvest/budget_digitfree_*): number_token_control
  {layers: {L: verdict and kappa with digits / without}, curve_only_with_digits} (decision 4 Dec, Zach).
- params.nuisance_floor (a nuisance-ladder harvest: prompt variants that do not change behaviour, as many as the
  levels; its level is the variant): kappa_floor {layers: {L: kappa, kappa_floor, beats_floor}}; beats_floor = this
  run's kappa CI lies above the nuisance kappa, and verdict_vs_floor is "curved" only then (clusters: the source
  item, params.cluster_by of the ladder = "template").

Writes geometry.json, candidates.json (layers + R^2, read by exp12 pick), geometry_panel.json (explorer panel),
kappa_by_layer.html/.json, summary.json.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from curveline import analysis, io, pipeline, plotting, prompts, report, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import read_items


def discoveries(geo: dict[int, dict[str, Any]], key: str, q: float) -> dict[str, Any]:
    """Benjamini-Hochberg over the sweep's layers on p[key] (a missing p counts as 1): the layers discovered at FDR q."""
    layers = sorted(geo)
    pv = [1.0 if geo[k]["p"].get(key) is None else float(geo[k]["p"][key]) for k in layers]
    hit = stats.bh(pv, q) if layers else []
    return {"q": q, "p": key, "n_layers": len(layers), "layers": [k for k, h in zip(layers, hit, strict=True) if h]}


def at_layers(pattern: str, layers: list[int], p: dict, seed: int, cluster_by: str) -> tuple[str, dict[int, dict]]:
    """geometry.analyse (full nulls) of another harvest at `layers`: (its run dir, results per layer)."""
    d = pipeline.resolve_run(pattern, smoke=bool(p.get("smoke")))
    h = pipeline.load_harvest(d, layers=layers)
    items = {it.id: it for it in read_items(d / "items.jsonl")}
    cl = prompts.cluster_ids(items, h.rows, cluster_by)
    geo, _ = pipeline.sweep(h, layers, p, seed, clusters=cl, n_null=p["n_null"], n_boot=p["n_boot_geometry"])
    return str(d), geo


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


def kappa_floor(full: dict[int, dict], floor: dict[int, dict], run: str) -> dict[str, Any]:
    """The nuisance ladder's kappa at each layer is the floor this run's kappa must beat (its CI above it)."""
    layers = {}
    for k in full:
        lo, f = full[k]["kappa_ci"][0], floor[k]["kappa"]
        beats = lo is not None and f is not None and lo > f
        layers[str(k)] = {"kappa": full[k]["kappa"], "kappa_ci": full[k]["kappa_ci"], "kappa_floor": f,
                          "beats_floor": beats,
                          "verdict_vs_floor": "curved" if full[k]["verdict"] == "curved" and beats else
                          ("curved below the nuisance floor" if full[k]["verdict"] == "curved" else full[k]["verdict"])}  # fmt: skip
    return {"harvest": run, "layers": layers}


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
    p = pipeline.params_of(
        spec, {**pipeline.DEFAULTS, "harvest": None, "number_control": None, "nuisance_floor": None}, pipeline.SMOKE
    )
    seed = spec.seeds[0]
    hdir = pipeline.resolve_run(p["harvest"], smoke=bool(p.get("smoke")))
    h = pipeline.load_harvest(hdir)
    log.info(f"harvest {hdir}: {len(h.rows)} rows, layers {h.layers}")
    items = {it.id: it for it in read_items(hdir / "items.jsonl")}
    cl = prompts.cluster_ids(items, h.rows, p["cluster_by"])  # params.cluster_by: "item", "row" or an Item field
    geo, r2 = pipeline.sweep(h, h.layers, p, seed, clusters=cl, n_null=p["n_null_sweep"], n_boot=p["n_boot_sweep"])
    cands = analysis.candidates(r2, p["n_candidates"])
    full, _ = pipeline.sweep(h, cands, p, seed, clusters=cl, n_null=p["n_null"], n_boot=p["n_boot_geometry"])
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
    if p["number_control"]:
        run, ctrl = at_layers(p["number_control"], cands, p, seed, p["cluster_by"])
        controls["number_token_control"] = number_token_control(full, ctrl, run)
    if p["nuisance_floor"]:
        run, floor = at_layers(p["nuisance_floor"], cands, p, seed, "template")
        controls["kappa_floor"] = kappa_floor(full, floor, run)
    io.write_json(run_dir / "geometry.json", {"sweep": geo, "candidates": full, "organisation": org})
    io.write_json(run_dir / "candidates.json", {"layers": cands, "r2": r2, "harvest": str(hdir)})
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
    log.info(f"sweep BH (q {p['bh_q']}) on p_curve: layers {discoveries(geo, 'curve', p['bh_q'])['layers']}")
