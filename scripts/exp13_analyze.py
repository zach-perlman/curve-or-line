"""exp13: generic analysis of an exp12 confirm run (CPU). At matched KL, is a line enough, or does the curve win?

Reads an exp12 confirm run (params.steer) and, for the geometry panel, the exp11 run that run's pick used (its
summary.json "geometry", from chosen_layer.json: never a glob of its own).
Per arm: the error-vs-KL frontier (KL on neutral prompts unless params.kl_axis says "task"), errors read at the spec's
kl_budgets plus "anchor" (the prompting arm's mean KL on neutral prompts, from the steer run), each row's error
interpolated between the two lambdas that bracket the budget; a budget below an arm's smallest lambda's KL is
"unreached" (no verdict, nothing read toward the unsteered point). Paired per-(target, row) differences with the
cluster bootstrap (the steer run's clusters within strata; fewer than 30 clusters: the wider of that and a t interval
on cluster means) -> stats.decide with the margin (spec sesoi {half_gap: f}: f x the mean behaviour gap between
neighbouring training levels on unsteered dev rows, frozen by the pick; {points}/{levels}: a fixed SESOI): affine vs
curve (PRIMARY, one edit form: the line's u-coordinate against the curve's PCA-span coordinates, both projections
from the same reference) and line_point vs curve_point (secondary: does the path shape matter, both replacement
points), both behind the steerability gate (unsteered error minus the better arm's must exceed the margin, else
"not steerable"); a secondary "line enough" is descriptive and is not evidence against a curve (it missed the
planted helix); random (the median of its directions) / unsteered / prompting / additive vs affine and chord /
snap (the better neighbour, a best-case bound) / curve_shuffled / oracle vs curve as controls (labelled "<y> beats
<x>" / "equivalent"); prompting minus the best steering arm; each arm's distance to the prompting arm's readout on
the same row (to_prompting); QA accuracy per arm beside the KL; Holm across params.family (the primary set); share
of pairs moved the wrong way; the extrapolation level apart; per gated comparison the rows needed for a 90% CI of
width 2 x margin (equivalence) and for 80% power to show the observed difference exceeds the margin (superiority).
Positive control (params.gate_a, an exp01 run): a "line enough" stands only if that run's months comparison
(tasks.months.positive_control) is "curve better" at its own margin; otherwise it reads "undetermined: positive
control not passed" (analysis.positive_control).

Writes summary.json, frontier.html/.json, explorer.html (pages.explorer: examples, geometry, frontier, per item,
patching, discreteness, decision card), gate_note.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, io, pages, pipeline, plotting, report, stats
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {"steer": None, "gate_a": None}
FAMILY_ARMS = {k: analysis.COMPARISONS[k] for k in analysis.GATED}


def sizing(res: dict[str, Any], m: dict[str, dict[str, Any]], sesoi: float, seed: int) -> dict[str, Any]:
    """Two sizings per gated comparison from this run's paired differences at the budget of `m` (analysis.arms_at).
    Equivalence (rows_for_ci_width): rows (and (target, row) pairs) for a 90% CI of width 2 x SESOI, so that "line
    enough" is reachable (stats.n_for_ci_width: assumes more rows bring more clusters, so with a fixed template count
    it is optimistic). Superiority (rows_for_superiority): rows for 80% power to show the observed difference exceeds
    the SESOI (analysis.superiority_rows; None when it does not exceed it)."""
    T, n = len(set(res["target"].tolist())), len(res["row"])
    out: dict[str, Any] = {"width": 2 * sesoi, "level": 0.90, "pilot_rows": n}
    sup: dict[str, Any] = {"power": 0.8, "pilot_rows": n}
    for name, (x, y) in FAMILY_ARMS.items():
        if x not in m or y not in m:
            continue
        mx, my = m[x], m[y]
        d = mx["error"] - my["error"]
        ok = np.isfinite(d)
        if ok.sum() < 2:
            out[name] = sup[name] = {"note": "fewer than two finite pairs at this budget (unreached?)"}
            continue
        st = None if mx["stratum"] is None else mx["stratum"][ok]
        pairs = stats.n_for_ci_width(d[ok], 2 * sesoi, mx["cluster"][ok], strata=st, seed=seed)
        out[name] = {"pairs": pairs, "rows": math.ceil(pairs / T), "pilot_pairs": int(ok.sum())}
        sup[name] = analysis.superiority_rows(d.reshape(T, n), sesoi, T)
    return {"equivalence": out, "superiority": sup}


def gate_a_run(pattern: str | None, smoke: bool) -> Path | None:
    """The Gate A run (exp01) whose months positive control gates "line enough"; None (logged, so "line enough" cannot
    stand) when params.gate_a is unset or no finished run matches it yet."""
    try:
        return pipeline.resolve_run(pattern, smoke=smoke) if pattern else None
    except FileNotFoundError as e:
        get_logger("exp13_analyze").warning(f"no Gate A run ({e}): no positive control, so no 'line enough'")
        return None


def decision_text(a: dict[str, Any], budget: str) -> tuple[str, str]:
    """(result, verdict) lines for the decision card and the gate note: the primary comparison first."""
    cmp = a["by_budget"][budget]["comparisons"]
    prim, sec = cmp.get("affine_vs_curve", {}), cmp.get("line_point_vs_curve_point", {})
    holm = {h["comparison"]: h for h in a.get("holm", [])}
    result = (
        f"affine - curve (primary) at {budget}: {report.fmt(prim)}; line_point - curve_point (secondary): "
        f"{report.fmt(sec)}; Holm (primary set): "
        + ", ".join(f"{k} line_enough={v['line_enough']} curve_better={v['curve_better']}" for k, v in holm.items())
    )
    verdict = (
        f"{prim.get('verdict', 'n/a')} (affine vs curve, primary); "
        f"{sec.get('verdict', 'n/a')} (line_point vs curve_point, secondary: descriptive, not evidence against a curve)"
    )
    return result, verdict


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    seed = spec.seeds[0]
    sdir = pipeline.resolve_run(p["steer"], smoke=bool(p.get("smoke")))
    res = pipeline.load_eval(sdir / "frontier.npz")
    s12 = io.read_json(sdir / "summary.json")
    table = io.read_json(sdir / "table.json")
    sesoi = analysis.sesoi_of(spec, s12.get("margin"))
    gdir_a = gate_a_run(p["gate_a"], bool(p.get("smoke")))
    gate_a = io.read_json(gdir_a / "summary.json") if gdir_a else None
    budgets = analysis.budgets_of(spec.kl_budgets, s12["anchor_kl"])
    main_budget = analysis.primary(budgets, p["primary_budget"])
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
    held = analysis.subset(res, s12["heldout_levels"])
    a = analysis.analyse_arms(held, family=family, **kw)
    control = {**analysis.positive_control(a, gate_a), "run": str(gdir_a) if gdir_a else None}
    ext = (
        analysis.analyse_arms(analysis.subset(res, [s12["extrap_level"]]), **kw)
        if s12["extrap_level"] is not None
        else None
    )
    if ext is not None:
        analysis.positive_control(ext, gate_a)
    result, verdict = decision_text(a, main_budget)
    m = analysis.arms_at(held, budgets[main_budget], p["kl_axis"])
    sized = sizing(held, m, sesoi, seed)
    need = sized["equivalence"]

    fr = analysis.frontier(held, p["kl_axis"])
    fig = report.frontier_figure(
        fr,
        budgets,
        axis=p["kl_axis"],
        subtitle=f"{spec.model} | layer {res['layer']} | {len(res['row'])} rows x "
        f"{len(s12['heldout_levels'])} held-out levels",
        note=f"{sdir.name}/frontier.npz; dashed: KL budgets",
    )
    figure = plotting.save(fig, run_dir / "frontier")

    gdir = s12.get("geometry")  # the geometry run the pick used (exp12 confirm, from chosen_layer.json)
    panel = io.read_json(Path(gdir) / "geometry_panel.json") if gdir else None
    if panel:
        panel["layer"] = int(res["layer"])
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
    data = report.explorer_data(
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
        m=m,
    )
    pages.explorer(run_dir / "explorer.html", f"{spec.model}: line or curve? ({spec.id})", data)

    at_main = a["by_budget"][main_budget]["arms"]
    io.write_json(
        run_dir / "summary.json",
        {
            "steer_run": str(sdir),
            "layer": int(res["layer"]),
            "sesoi": sesoi,
            "margin": s12.get("margin"),
            "positive_control": control,
            "budgets": budgets,
            "primary_budget": main_budget,
            "heldout": a,
            "extrapolation": ext,
            "frontier": fr,
            "anchor_kl": s12["anchor_kl"],
            "rows_for_ci_width": need,
            "rows_for_superiority": sized["superiority"],
            "patching": io.read_json(sdir / "patching.json"),
            "persistence": s12.get("persistence"),
            "decision": {
                "rule": spec.decision_rule,
                "result": result,
                "verdict": verdict,
                "confirmatory": spec.confirmatory,
            },
        },
    )
    numbers = [
        (f"margin (sesoi; margin from the pick: {s12.get('margin')})", f"{sesoi:.4g}"),
        (f"positive control, months at its own margin (positive_control; {control['run']})",
         f"{control['verdict']} -> {'passed' if control['passed'] else 'NOT passed: line enough cannot stand'}"),
    ]  # fmt: skip
    numbers += [
        (f"error at {main_budget}, {arm} (heldout.by_budget.{main_budget}.arms.{arm}.error)", report.fmt(v["error"]))
        for arm, v in at_main.items()
    ]
    numbers += [
        (f"QA accuracy at {main_budget}, {arm} (....{arm}.qa_accuracy)", report.fmt(v["qa_accuracy"]))
        for arm, v in at_main.items()
        if v.get("qa_accuracy")
    ]
    numbers += [
        (f"moved the wrong way, {arm} (....{arm}.moved_wrong_way)", report.fmt(v["moved_wrong_way"]))
        for arm, v in at_main.items()
    ]
    numbers += [
        (
            f"distance to the prompting arm's readout, same row, {arm} (....{arm}.to_prompting)",
            report.fmt(v["to_prompting"]),
        )
        for arm, v in at_main.items()
        if v.get("to_prompting")
    ]
    if "snap" in at_main and "chosen" in at_main["snap"]:
        numbers.append(("snap: the better neighbour per target (....snap.chosen)", str(at_main["snap"]["chosen"])))
    numbers += [
        (f"{name} at {main_budget} (heldout.by_budget.{main_budget}.comparisons.{name})", report.fmt(c))
        for name, c in a["by_budget"][main_budget]["comparisons"].items()
    ]
    numbers += [
        (
            f"steerability gate for {name}: unsteered - better arm (heldout.by_budget.{main_budget}.comparisons."
            f"{name}.steerability)",
            report.fmt(c["steerability"]) + f", steerable={c['steerability']['steerable']}",
        )
        for name, c in a["by_budget"][main_budget]["comparisons"].items()
        if "steerability" in c
    ]
    pmb = a["by_budget"][main_budget]["prompting_minus_best"]
    numbers.append(
        (
            f"prompting minus the best steering arm ({pmb['best'] if pmb else 'n/a'}) "
            f"(heldout.by_budget.{main_budget}.prompting_minus_best)",
            report.fmt(pmb),
        )
    )
    numbers += [
        (f"rows needed for a 90% CI of width 2 x SESOI, {k} (rows_for_ci_width.{k})", str(v.get("rows", v)))
        for k, v in need.items()
        if k in FAMILY_ARMS
    ]
    numbers += [
        (f"rows for 80% power that {k} exceeds the SESOI (rows_for_superiority.{k}; None: not above it)",
         str(v.get("rows", v)))
        for k, v in sized["superiority"].items()
        if k in FAMILY_ARMS
    ]  # fmt: skip
    numbers.append(("collateral: prompting arm's KL on neutral prompts (anchor_kl)", report.fmt(s12["anchor_kl"])))
    pat = s12["patching"]["sufficiency"]
    numbers += [(f"patching {k} (patching.sufficiency.{k})", report.fmt(v)) for k, v in pat.items()]
    (run_dir / "gate_note.md").write_text(
        report.gate_note(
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
                    "prompts.splits and confirm() call steer.leakage_check (run "
                    "would have raised); fit levels in the steer summary.",
                ),
                (
                    '"Line enough" only because neither arm steers, or the budget sits below the lambda grid.',
                    "steerability gate (unsteered minus the better arm's error > SESOI, else 'not steerable') and "
                    "budgets below the smallest lambda's KL give 'unreached', not a verdict.",
                ),
            ],
            extra=f"Extrapolation level {s12['extrap_level']} analysed apart: summary.json extrapolation.",
        )
    )
    log.info(f"{verdict} | {result}")
