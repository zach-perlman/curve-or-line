"""exp12: generic steering. Stage "pick" chooses the layer on dev items; stage "confirm" runs every arm at it.

pick (params.harvest, params.geometry): at each exp11 candidate layer, fit on dev training-level rows and steer dev
rows to training levels with the calibrated line over the lambda grid; at the one lambda where the line's mean KL on
neutral prompts reaches params.pick_kl, efficacy = pipeline.contrast_efficacy (how far readouts differ across targets
as the target behaviours do, with the pull toward the task mean that every target shares removed; nan if pick_kl is
below the smallest lambda's KL); layer rule "earliest layer within rule_frac of the max of dev CV R^2 x efficacy" ->
chosen_layer.json, which the human copies into jobs/exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml (params.layer).

confirm (params.harvest, params.layer): fit on training-level rows (leakage-checked), then test rows at training
levels are steered to every held-out level (and the extrapolation level, analysed apart) by six arms through one hook,
layer and position rule: unsteered, prompting (the task's prompt_arm), random (offset norm = RMS of the training steps, every level; KL-matched in exp13),
calibrated line, affine (ACE projection: sets only the u-coordinate, h + lam (ref·u + s_ref(level) - h·u) u),
curve (spline through training centroids); line, curve and random as (1 - lam) h + lam target; all over params.lams,
plus additive h + alpha v (params.mults). Bootstrap units: params.cluster within params.strata. Readouts, error against
the behaviour of real items at the target level, KL on the task rows and on neutral prompts; off-line sufficiency /
necessity against random subspaces; Spokes-style sensitivity along the curve path with the model cast to fp32.

Writes self_test.json and, for pick: chosen_layer.json, pick.json, layer_rule.html/.json, summary.json; for confirm:
frontier.npz (all conditions x rows), per_item.jsonl, neutral_kl.jsonl, table.json, patching.json, examples.jsonl +
examples.html (fixed-seed rows, chosen before any result), summary.json, then discreteness.json. summary.json is
written BEFORE the fp32 discreteness step (the model cast can run out of memory); that step's error, if any, goes to
discreteness.json and summary.json and never fails the run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from curveline import io, models, pages, pipeline, plotting
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import read_items

DEFAULTS = {"stage": "pick", "harvest": None, "geometry": None, "layer": None}


def run_pick(ctx: pipeline.Ctx, hdir: Path, run_dir: Path, spec: JobSpec) -> None:
    gdir = pipeline.resolve_run(ctx.p["geometry"], smoke=bool(ctx.p.get("smoke")))
    cand = io.read_json(gdir / "candidates.json")
    h = pipeline.load_harvest(hdir, layers=cand["layers"])
    io.write_json(run_dir / "self_test.json", pipeline.self_test(ctx.model, ctx.tok, h.rows, h.layers[0]))
    out = pipeline.pick(ctx, h, {int(k): v for k, v in cand["r2"].items()})
    rule = out["rule"]
    io.write_json(
        run_dir / "chosen_layer.json",
        {
            "layer": rule["layer"],
            "how": rule["how"],
            "rule": spec.layer_rule,
            "harvest": str(hdir),
            "geometry": str(gdir),
        },
    )
    io.write_json(run_dir / "pick.json", out)
    layers = sorted(out["per_layer"])
    fig = plotting.frame(
        "Which layer does the pre-registered rule pick?",
        x="layer",
        y="score / R^2 / efficacy",
        subtitle=f"{spec.model} | {out['n_rows']} dev rows | line arm at KL {ctx.p['pick_kl']}",
        note="pick.json; chosen = earliest layer within rule_frac of the max score",
    )
    for name, ys in (
        ("R^2 x efficacy", [rule["score"][k] for k in layers]),
        ("dev CV R^2", [rule["r2"][k] for k in layers]),
        ("line efficacy", [out["per_layer"][k]["efficacy"] for k in layers]),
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
            "harvest": str(hdir),
            "geometry": str(gdir),
        },
    )


def run_confirm(ctx: pipeline.Ctx, hdir: Path, run_dir: Path, task: str) -> None:
    p, log = ctx.p, get_logger("exp12_steer")
    assert p["layer"] is not None, "params.layer is not set: copy the pick run's chosen_layer.json layer into the spec"
    layer = int(p["layer"])
    h = pipeline.load_harvest(hdir, layers=[layer])
    io.write_json(run_dir / "self_test.json", pipeline.self_test(ctx.model, ctx.tok, h.rows, layer))
    out = pipeline.confirm(ctx, h, layer, task)
    res, rows = out["res"], out["rows"]
    pipeline.save_eval(run_dir / "frontier.npz", res)
    io.write_json(run_dir / "table.json", out["table"])
    io.write_json(run_dir / "patching.json", out["patching"])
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
        *[
            {**e, "index": i}
            for i, e in zip(ex, pipeline.examples(ctx.tok, [rows[i] for i in ex], "test"), strict=True)
        ],
        *[
            {**e, "index": j}
            for j, e in zip(nex, pipeline.examples(ctx.tok, [neutral[j] for j in nex], "neutral"), strict=True)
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
        "unsteered_error": pipeline.mean_ci(
            res["error"][res["arm"] == "unsteered"].ravel(),
            np.tile(u["cluster"], T),
            strata=np.tile(u["stratum"], T) if "stratum" in u else None,
            n_boot=p["n_boot"],
            seed=ctx.seed,
        ),
        "bootstrap": {"cluster": p["cluster"], "strata": p["strata"], "n_clusters": len(set(u["cluster"]))},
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
        di = pipeline.spread(rows, d["rows"], ctx.seed)
        disc = pipeline.discreteness(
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
    hdir = pipeline.resolve_run(p["harvest"], smoke=bool(p.get("smoke")))
    items = read_items(hdir / "items.jsonl")
    model, tok, mspec = models.load(spec.model)
    ctx = pipeline.Ctx(model, tok, mspec, {it.id: it for it in items}, p, spec.seeds[0])
    if p["stage"] == "pick":
        run_pick(ctx, hdir, run_dir, spec)
    elif p["stage"] == "confirm":
        run_confirm(ctx, hdir, run_dir, items[0].task)
    else:
        raise ValueError(f"params.stage must be 'pick' or 'confirm', got {p['stage']!r}")
