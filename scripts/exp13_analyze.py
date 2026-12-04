"""exp13: generic analysis of an exp12 confirm run (CPU). At matched KL, is a line enough, or does the curve win?

Reads an exp12 confirm run (params.steer) and, for the geometry panel, an exp11 run (params.geometry, optional).
Per arm: the error-vs-KL frontier (KL on neutral prompts unless params.kl_axis says "task"), errors read at the spec's
kl_budgets plus "anchor" (the prompting arm's mean KL on neutral prompts, from the steer run), each row's error
interpolated between the two lambdas that bracket the budget. Paired per-(target, row) differences with the cluster
bootstrap over templates -> stats.decide with the spec's SESOI (points / 100 for rates, levels for counts): line vs
curve (primary), affine vs curve (the rival that matters), random / unsteered / prompting / additive vs line as
controls; Holm across params.family; share of pairs moved the wrong way; the extrapolation level apart.

Writes summary.json, frontier.html/.json, explorer.html (pages.explorer: examples, geometry, frontier, per item,
patching, discreteness, decision card), gate_note.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from curveline import io, pages, pipeline, plotting
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {"steer": None, "geometry": None}


def decision_text(a: dict[str, Any], budget: str) -> tuple[str, str]:
    """(result, verdict) lines for the decision card and the gate note."""
    cmp = a["by_budget"][budget]["comparisons"]
    lvc, avc = cmp.get("line_vs_curve", {}), cmp.get("affine_vs_curve", {})
    holm = {h["comparison"]: h for h in a.get("holm", [])}
    result = f"line - curve at {budget}: {pipeline.fmt(lvc)}; affine - curve: {pipeline.fmt(avc)}; Holm: " + ", ".join(
        f"{k} line_enough={v['line_enough']} curve_better={v['curve_better']}" for k, v in holm.items()
    )
    return result, f"{lvc.get('verdict', 'n/a')} (line vs curve); {avc.get('verdict', 'n/a')} (affine vs curve)"


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    seed = spec.seeds[0]
    sdir = pipeline.resolve_run(p["steer"], smoke=bool(p.get("smoke")))
    res = pipeline.load_eval(sdir / "frontier.npz")
    s12 = io.read_json(sdir / "summary.json")
    table = io.read_json(sdir / "table.json")
    sesoi = pipeline.sesoi_of(spec)
    budgets = pipeline.budgets_of(spec.kl_budgets, s12["anchor_kl"])
    main_budget = pipeline.primary(budgets, p["primary_budget"])
    family = [(c, b) for c, b in p["family"] if b in budgets]
    kw = {
        "budgets": budgets,
        "sesoi": sesoi,
        "table": table,
        "period": p["period"],
        "axis": p["kl_axis"],
        "n_boot": p["n_boot"],
        "seed": seed,
    }
    held = pipeline.subset(res, s12["heldout_levels"])
    a = pipeline.analyse_arms(held, family=family, **kw)
    ext = (
        pipeline.analyse_arms(pipeline.subset(res, [s12["extrap_level"]]), **kw)
        if s12["extrap_level"] is not None
        else None
    )
    result, verdict = decision_text(a, main_budget)

    fr = pipeline.frontier(held, p["kl_axis"])
    fig = pipeline.frontier_figure(
        fr,
        budgets,
        axis=p["kl_axis"],
        subtitle=f"{spec.model} | layer {res['layer']} | {len(res['row'])} rows x "
        f"{len(s12['heldout_levels'])} held-out levels",
        note=f"{sdir.name}/frontier.npz; dashed: KL budgets",
    )
    figure = plotting.save(fig, run_dir / "frontier")

    gdir = pipeline.resolve_run(p["geometry"], smoke=bool(p.get("smoke"))) if p["geometry"] else None
    panel = io.read_json(gdir / "geometry_panel.json") if gdir else None
    if panel:
        panel["layer"] = int(res["layer"])
    m = {
        arm: pipeline.at_budget(held, arm, budgets[main_budget], p["kl_axis"])
        for arm in a["by_budget"][main_budget]["arms"]
    }
    rows_ex = [r for r in io.read_jsonl(sdir / "examples.jsonl")]
    n_rows = len(held["row"])
    for r in rows_ex:
        if r["split"] != "neutral":
            T = sorted(set(held["target"].tolist()))
            r["readouts"] = {
                f"{arm} -> {t:g}": float(v["value"][k * n_rows + r["index"]])
                for arm, v in m.items()
                for k, t in enumerate(T)
            }
    disc_path = sdir / "discreteness.json"
    data = pipeline.explorer_data(
        meta={
            "model": spec.model,
            "layer": int(res["layer"]),
            "job": spec.id,
            "steer_run": sdir.name,
            "primary_budget": f"{main_budget} = {budgets[main_budget]:.4g} nats",
            "sesoi": sesoi,
        },
        examples=rows_ex,
        geometry_panel=panel,
        res=held,
        analysis=a,
        budget=main_budget,
        table=table,
        patch=io.read_json(sdir / "patching.json"),
        disc=io.read_json(disc_path) if disc_path.exists() else None,
        decision={
            "rule": spec.decision_rule,
            "result": result,
            "verdict": verdict,
            "links": {"job spec": f"jobs/{spec.exp}/{spec.id}.yaml", "VERIFIED cards": "VERIFIED.md"},
        },
        axis=p["kl_axis"],
    )
    pages.explorer(run_dir / "explorer.html", f"{spec.model}: line or curve? ({spec.id})", data)

    arms_at = a["by_budget"][main_budget]["arms"]
    io.write_json(
        run_dir / "summary.json",
        {
            "steer_run": str(sdir),
            "layer": int(res["layer"]),
            "sesoi": sesoi,
            "budgets": budgets,
            "primary_budget": main_budget,
            "heldout": a,
            "extrapolation": ext,
            "frontier": fr,
            "anchor_kl": s12["anchor_kl"],
            "patching": io.read_json(sdir / "patching.json"),
            "decision": {
                "rule": spec.decision_rule,
                "result": result,
                "verdict": verdict,
                "confirmatory": spec.confirmatory,
            },
        },
    )
    numbers = [
        (f"error at {main_budget}, {arm} (heldout.by_budget.{main_budget}.arms.{arm}.error)", pipeline.fmt(v["error"]))
        for arm, v in arms_at.items()
    ]
    numbers += [
        (f"moved the wrong way, {arm} (....{arm}.moved_wrong_way)", pipeline.fmt(v["moved_wrong_way"]))
        for arm, v in arms_at.items()
    ]
    numbers += [
        (f"{name} at {main_budget} (heldout.by_budget.{main_budget}.comparisons.{name})", pipeline.fmt(c))
        for name, c in a["by_budget"][main_budget]["comparisons"].items()
    ]
    numbers.append(("collateral: prompting arm's KL on neutral prompts (anchor_kl)", pipeline.fmt(s12["anchor_kl"])))
    pat = s12["patching"]["sufficiency"]
    numbers += [(f"patching {k} (patching.sufficiency.{k})", pipeline.fmt(v)) for k, v in pat.items()]
    (run_dir / "gate_note.md").write_text(
        pipeline.gate_note(
            spec,
            title=f"line or curve at held-out levels ({spec.id})",
            numbers=numbers,
            figure=str(figure.name),
            outcome=f"{verdict}. {result}",
            dumbest=[
                (
                    "Hook mismatch between arms.",
                    f"one hook for every arm; self_test.json of {sdir.name}: "
                    f"{io.read_json(sdir / 'self_test.json')['passed']}",
                ),
                (
                    "Held-out rows leaked into a fit.",
                    "pipeline.splits and confirm() call steer.leakage_check (run "
                    "would have raised); fit levels in the steer summary.",
                ),
                ("The curve wins only through its offset.", "affine_vs_curve is reported next to line_vs_curve."),
            ],
            extra=f"Extrapolation level {s12['extrap_level']} analysed apart: summary.json extrapolation.",
        )
    )
    log.info(f"{verdict} | {result}")
