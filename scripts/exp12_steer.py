"""exp12: generic steering. Stage "pick" chooses the layer on dev items; stage "confirm" runs every arm at it.

pick (params.harvest, params.geometry: run dirs or globs): at each exp11 candidate layer, fit on dev training-level rows
and steer dev rows to training levels with the headline line (affine: ACE projection, only the u-coordinate set) over
the lambda grid; at the one lambda where its mean KL on neutral prompts reaches params.pick_kl, efficacy =
analysis.contrast_efficacy (how far readouts differ across targets as the target behaviours do, with the pull that
every target shares removed; nan if pick_kl is below the smallest lambda's KL); layer rule "earliest layer within
rule_frac of the max of dev CV R^2 x efficacy". It also freezes the comparison margin (analysis.margin: spec sesoi
half_gap x the mean behaviour gap between neighbouring training levels, unsteered dev rows), and at the chosen layer,
at params.size_kl (default the spec's largest KL budget), the confirm's size (pipeline.size_confirm: rows for 80% power
to show the dev affine - curve difference exceeds the margin, in [params.n_eval, all test rows]) and snap's
neighbour per confirm target (pipeline.choose_snap, on dev rows). -> chosen_layer.json (layer, harvest and geometry
dirs, margin, n_eval, sizing, snap); the human copies the layer into the confirm TEMPLATE (params.layer).

confirm (params.pick, params.layer): the harvest, geometry, margin, size (params.n_eval null) and snap neighbours come
from the pick run's chosen_layer.json, never from globs of their own, and params.layer must equal its layer; all are
checked before the model loads. Fit on
training-level rows (leakage-checked), then test rows at training levels are steered to every held-out level (and the
extrapolation level, analysed apart) by every arm in params.arms through one hook, layer and position rule:
unsteered; prompting (the task's prompt_arm, or the ladder rung params.prompt_rungs maps to the target bin); the
headline pair in one edit form, projections from the same reference: affine (the u-coordinate) and curve (the
centroids' PCA-span coordinates, toward the spline point); the curve's bounds and checks in that form: chord, snap
(the neighbouring training centroid the pick chose on dev rows), oracle (the true held-out centroid: a ceiling)
and curve_shuffled (the curve of a fit on shuffled labels: a negative control); the path-shape pair as replacement
points: line_point and curve_point; random (params.random_dirs directions, each affine's edit along a random unit
direction, run per target at the lambdas passes.calibrate keeps for the spec's KL budgets and the anchor on
params.calib_rows rows; analysis uses their median), all over params.lams, plus additive h + alpha v
(params.mults). Bootstrap units: params.cluster within params.strata. Readouts, error against the behaviour of real
items at the target level, KL on the task rows and on neutral prompts, top-1 accuracy on params.qa_items held-out
QA prompts (tasks/qa.py); off-line sufficiency / necessity against random subspaces (beyond_random above
params.patch_floor, default half the margin); persistence of the line_point, affine, curve and curve_point edits at
L+4 / L+8 (params.persistence); Spokes-style sensitivity along the curve path with the model cast to fp32.
summary.json finite_readouts: the share of rows with a finite readout per condition (usable iff its min >= 0.99).

Writes self_test.json and, for pick: chosen_layer.json, pick.json, layer_rule.html/.json, summary.json; for confirm:
frontier.npz (all conditions x rows), per_item.jsonl, neutral_kl.jsonl, table.json, patching.json, persistence.json,
examples.jsonl + examples.html (fixed-seed rows, chosen before any result), summary.json, then discreteness.json.
summary.json is written BEFORE the fp32 discreteness step (the model cast can run out of memory); that step's error,
if any, goes to discreteness.json and summary.json and never fails the run.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, io, models, pages, passes, pipeline, plotting, prompts, report
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import read_items

DEFAULTS = {"stage": "pick", "harvest": None, "geometry": None, "layer": None, "pick": None}


def confirm_inputs(p: dict) -> dict[str, Any]:
    """{harvest, geometry, pick, margin, n_eval, snap} of a confirm stage, from the pick run's chosen_layer.json (the
    margin, confirm size and snap neighbours it froze); raises before any model loads if params.layer is unset or
    differs from the pick's, if params name a harvest or geometry, or if params.n_eval is null and the pick froze
    none."""
    if p["layer"] is None:
        raise ValueError("params.layer is not set: copy the pick run's chosen_layer.json layer into the spec")
    if p["harvest"] or p["geometry"]:
        raise ValueError("confirm takes harvest and geometry from the pick run (params.pick), not from params")
    if not p["pick"]:
        raise ValueError("params.pick is not set: the pick run (dir or glob) whose chosen_layer.json froze the layer")
    pdir = pipeline.resolve_run(p["pick"], smoke=bool(p.get("smoke")))
    chosen = io.read_json(pdir / "chosen_layer.json")
    if int(p["layer"]) != int(chosen["layer"]):
        raise ValueError(f"params.layer {p['layer']} differs from {pdir}/chosen_layer.json layer {chosen['layer']}")
    if p["n_eval"] is None and chosen.get("n_eval") is None:
        raise ValueError(f"params.n_eval is null but {pdir}/chosen_layer.json froze no n_eval")
    return {"harvest": Path(chosen["harvest"]), "geometry": Path(chosen["geometry"]), "pick": pdir,
            "margin": chosen.get("margin"), "n_eval": chosen.get("n_eval"), "snap": chosen.get("snap")}  # fmt: skip


def finite_readouts(res: dict) -> dict:
    """Share of rows with a finite readout per condition ("arm|lam|target") and the minimum over conditions."""
    share = {
        f"{a}|{lam:g}|{t:g}": float(np.isfinite(v).mean())
        for a, lam, t, v in zip(res["arm"], res["lam"], res["target"], res["value"], strict=True)
    }
    return {"min": min(share.values()), "per_condition": share}


def run_pick(ctx: pipeline.Ctx, hdir: Path, gdir: Path, run_dir: Path, spec: JobSpec) -> None:
    cand = io.read_json(gdir / "candidates.json")
    h = pipeline.load_harvest(hdir, layers=cand["layers"])
    io.write_json(run_dir / "self_test.json", passes.self_test(ctx.model, ctx.tok, h.rows, h.layers[0]))
    out = pipeline.pick(
        ctx, h, {int(k): v for k, v in cand["r2"].items()}, margin_factor=spec.sesoi.get("half_gap", 0.5)
    )
    rule = out["rule"]
    kl = ctx.p["size_kl"] if ctx.p["size_kl"] is not None else max(spec.kl_budgets)
    size = pipeline.size_confirm(ctx, h, rule["layer"], kl=kl, margin_value=out["margin"]["value"])
    snap = pipeline.choose_snap(ctx, h, rule["layer"], kl=kl)
    out.update(sizing=size, snap=snap)
    io.write_json(
        run_dir / "chosen_layer.json",
        {
            "layer": rule["layer"],
            "how": rule["how"],
            "rule": spec.layer_rule,
            "harvest": str(hdir),
            "geometry": str(gdir),
            "margin": out["margin"],  # frozen here, before any confirm: the comparison margin (analysis.margin)
            "n_eval": size["n_eval"],  # rows for 80% power on the dev difference, in [params.n_eval, all test rows]
            "sizing": size,
            "snap": snap,  # snap's neighbour per confirm target, chosen on dev rows
        },
    )
    io.write_json(run_dir / "pick.json", out)
    layers = sorted(out["per_layer"])
    fig = plotting.frame(
        "Which layer does the pre-registered rule pick?",
        x="layer",
        y="score / R^2 / efficacy",
        subtitle=f"{spec.model} | {out['n_rows']} dev rows | affine arm at KL {ctx.p['pick_kl']}",
        note="pick.json; chosen = earliest layer within rule_frac of the max score",
    )
    for name, ys in (
        ("R^2 x efficacy", [rule["score"][k] for k in layers]),
        ("dev CV R^2", [rule["r2"][k] for k in layers]),
        ("affine efficacy", [out["per_layer"][k]["efficacy"] for k in layers]),
    ):
        fig.add_scatter(x=layers, y=ys, name=name, mode="lines+markers")
    plotting.save(fig, run_dir / "layer_rule")
    io.write_json(
        run_dir / "summary.json",
        {
            "stage": "pick",
            "chosen_layer": rule["layer"],
            "how": rule["how"],
            "per_layer": out["per_layer"],
            "n_rows": out["n_rows"],
            "margin": out["margin"],
            "n_eval": size["n_eval"],
            "sizing": size,
            "snap": snap,
            "harvest": str(hdir),
            "geometry": str(gdir),
        },
    )


def run_confirm(
    ctx: pipeline.Ctx, inputs: dict[str, Any], run_dir: Path, task: str, floor: float, budgets: list[float]
) -> None:
    p, log = ctx.p, get_logger("exp12_steer")
    hdir, gdir, pdir = inputs["harvest"], inputs["geometry"], inputs["pick"]
    layer = int(p["layer"])
    h = pipeline.load_harvest(hdir, layers=[layer])
    io.write_json(run_dir / "self_test.json", passes.self_test(ctx.model, ctx.tok, h.rows, layer))
    out = pipeline.confirm(ctx, h, layer, task, floor=floor, budgets=budgets, snap=inputs["snap"])
    res, rows = out["res"], out["rows"]
    pipeline.save_eval(run_dir / "frontier.npz", res)
    io.write_json(run_dir / "table.json", out["table"])
    io.write_json(run_dir / "patching.json", out["patching"])
    io.write_json(run_dir / "persistence.json", out["persistence"])
    io.write_jsonl(
        run_dir / "per_item.jsonl",
        (
            {
                "row": str(res["row"][i]),
                "template": str(res["template"][i]),
                "level": float(res["level"][i]),
                "arm": str(res["arm"][c]),
                "lam": float(res["lam"][c]),
                "target": float(res["target"][c]),
                "value": float(res["value"][c, i]),
                "error": float(res["error"][c, i]),
                "kl_task": float(res["kl_task"][c, i]),
            }
            for c in range(len(res["arm"]))
            for i in range(len(rows))
        ),
    )
    neutral = [h.neutral[i] for i in h.decision()]
    io.write_jsonl(
        run_dir / "neutral_kl.jsonl",
        (
            {
                "row": r.id,
                "template": r.template,
                "arm": str(res["arm"][c]),
                "lam": float(res["lam"][c]),
                "target": float(res["target"][c]),
                "kl": float(res["kl_neutral"][c, j]),
            }
            for c in range(len(res["arm"]))
            for j, r in enumerate(neutral)
        ),
    )
    rng = np.random.default_rng(ctx.seed)  # examples chosen by seed only, never by result
    ex = sorted(rng.permutation(len(rows))[: p["n_examples"]].tolist())
    nex = sorted(rng.permutation(len(neutral))[:2].tolist())
    shown = [
        *[{**e, "index": i} for i, e in zip(ex, report.examples(ctx.tok, [rows[i] for i in ex], "test"), strict=True)],
        *[
            {**e, "index": j}
            for j, e in zip(nex, report.examples(ctx.tok, [neutral[j] for j in nex], "neutral"), strict=True)
        ],
    ]
    io.write_jsonl(run_dir / "examples.jsonl", shown)
    top = {arm: float(np.nanmax(res["lam"][res["arm"] == arm])) for arm in set(res["arm"].tolist()) - {"prompting"}}
    for e in shown:
        if e["split"] == "test":
            e["readouts"] = {
                f"{a} lam {res['lam'][c]:g} -> {res['target'][c]:g}": float(res["value"][c, e["index"]])
                for c, a in enumerate(res["arm"].tolist())
                if a == "prompting" or res["lam"][c] == top[a]
            }
    pages.examples_page(
        run_dir / "examples.html",
        f"{task}: fixed-seed examples (layer {layer})",
        shown,
        intro="Rows chosen by seed before any result; readouts at the largest lambda of each arm, "
        "per target level (prompting: its one point).",
    )
    T = len(out["targets"])
    u = out["units"]
    summary = {
        "stage": "confirm",
        "layer": layer,
        "task": task,
        "harvest": str(hdir),
        "geometry": str(gdir),
        "pick": str(pdir),
        "n_fit_rows": out["n_fit"],
        "n_eval_rows": len(rows),
        "n_eval_templates": len(set(res["template"])),
        "targets": out["targets"],
        "heldout_levels": out["heldout_levels"],
        "extrap_level": out["extrap_level"],
        "anchor_kl": out["anchor_kl"],
        "arms": sorted(set(res["arm"].tolist())),
        "lams": p["lams"],
        "mults": p["mults"],
        "unsteered_error": analysis.mean_ci(
            res["error"][res["arm"] == "unsteered"].ravel(),
            np.tile(u["cluster"], T),
            strata=np.tile(u["stratum"], T) if "stratum" in u else None,
            n_boot=p["n_boot"],
            seed=ctx.seed,
        ),
        "bootstrap": {"cluster": p["cluster"], "strata": p["strata"], "n_clusters": len(set(u["cluster"]))},
        "margin": inputs["margin"],
        "n_eval": p["n_eval"],
        "snap": inputs["snap"],
        "random_dirs": p["random_dirs"],
        "random_lams": {d: sorted({float(x) for x in res["lam"][res["arm"] == d]}) for d in analysis.random_dirs(res)},
        "prompt_rungs": p["prompt_rungs"],
        "qa_items": len(res["qa_row"]),
        "persistence": out["persistence"],
        "finite_readouts": finite_readouts(res),
        "patching": out["patching"],
        "discreteness": {"status": "pending"},
        "fit": {"levels": out["fit"].levels, "k_pca": len(out["fit"].pca)},
        "leakage_check": {"passed": True},
        "kl_axis": p["kl_axis"],
    }
    io.write_json(run_dir / "summary.json", summary)  # before the fp32 step: a failure there cannot lose the run
    log.info(f"confirm at layer {layer}: {len(rows)} rows x {len(res['arm'])} conditions")
    d = p["discreteness"]
    try:
        ctx.model.float()  # fp32 from the hooked layer on (bf16 rounding dominates finite differences)
        di = prompts.per_level(prompts.levels_of(rows), d["rows"], ctx.seed, total=True)
        disc = passes.discreteness(
            ctx.model,
            ctx.tok,
            layer=layer,
            fit=out["fit"],
            rows=[rows[i] for i in di],
            ros=[out["ros"][i] for i in di],
            acts=h.acts[layer],
            per_step=d["per_step"],
            bs=p["bs"],
        )
        summary["discreteness"] = {"status": "ok", "dtype": disc["dtype"], "n_rows": disc["n_rows"]}
    except Exception as e:  # recorded, never fatal: the steering results are already on disk
        log.warning(f"discreteness step failed: {type(e).__name__}: {e}")
        disc = {"error": f"{type(e).__name__}: {e}"}
        summary["discreteness"] = {"status": "error", "error": disc["error"]}
    io.write_json(run_dir / "discreteness.json", disc)
    io.write_json(run_dir / "summary.json", summary)


def main(spec: JobSpec, run_dir: Path) -> None:
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    if p["stage"] not in ("pick", "confirm"):
        raise ValueError(f"params.stage must be 'pick' or 'confirm', got {p['stage']!r}")
    if p["stage"] == "confirm":
        inputs = confirm_inputs(p)  # every check before the model loads
        floor = pipeline.patch_floor(p, analysis.sesoi_of(spec, inputs["margin"]))
        if p["n_eval"] is None:  # the size the pick froze (chosen_layer.json n_eval)
            p["n_eval"] = inputs["n_eval"]
    else:
        smoke = bool(p.get("smoke"))
        inputs = {
            "harvest": pipeline.resolve_run(p["harvest"], smoke),
            "geometry": pipeline.resolve_run(p["geometry"], smoke),
        }
        floor = math.nan
    items = read_items(inputs["harvest"] / "items.jsonl")
    rungs_missing = p["prompt_rungs"] is None and "prompting" in p["arms"] and items[0].level_key == "measured"
    if p["stage"] == "confirm" and rungs_missing:  # natural-variation bins: the prompting arm needs a ladder rung
        raise ValueError("params.prompt_rungs is not set: a ladder rung per held-out bin (prompting arm)")
    model, tok, mspec = models.load(spec.model)
    ctx = pipeline.Ctx(model, tok, mspec, {it.id: it for it in items}, p, spec.seeds[0])
    if p["stage"] == "pick":
        run_pick(ctx, inputs["harvest"], inputs["geometry"], run_dir, spec)
    else:
        run_confirm(ctx, inputs, run_dir, items[0].task, floor, list(spec.kl_budgets))
