"""exp13: generic analysis of an exp12 confirm run (CPU). Is a line enough at each held-out level, or does the curve win?

Reads an exp12 confirm (or explore) run (params.steer) and, for the geometry panel, the exp11 run that run's pick used.
Per arm: the error-vs-KL frontier (KL on the params.kl_axis rows: the task prompts by default; neutral prompts are
reported beside), errors read at the spec's kl_budgets plus "anchor" (the prompting arm's mean KL on those rows, from
the steer run), each row's error interpolated between the two lambdas that bracket the budget; a budget below an
arm's smallest lambda's KL is "unreached"; an arm capped at lambda 1 below the budget is compared "within budget", not
matched. The primary pair, affine vs curve (one edit form; the curve's span contains the line's direction, so they
differ only off the line), and its scope / source variants get a verdict PER HELD-OUT LEVEL (margin: half that
level's behaviour step to its nearest training level, frozen by the pick) and pooled (the mean margin), each behind,
in order (review 4): "unreached" (a budget below the lambda grid), the in-between test (else "no in-between target"),
the edit-scope pre-check at lambda 1 (the full oracle edit must move behaviour by the margin, else "edit too local"),
the steerability gate (contrast efficacy over the targets, else "not steerable") and, for the line side ("line
enough" and "line better" alike), the line hitting the target (affine - oracle within the margin, else "both miss the
target"). Shuffled-curve sanity check per budget: if curve_shuffled does not do worse than the curve (lower 95% bound
of their error difference <= 0), that budget's results become "invalid: shuffled curve not worse". Discreteness
(exp12's dev-row test) is shown beside every curve verdict ("curve better (discrete-like)"; label), never gating.
Controls (random, unsteered, prompting vs affine; chord, snap, curve_shuffled, oracle vs curve; oracle_shift vs
oracle; snap vs oracle) are labelled "<y> beats <x>" / "equivalent". Holm across params.family on the pooled verdicts
(line enough: p_equiv; line better: p_line_better; curve better: p_superior). Positive control
(params.positive_control = {source, run}: an exp01 run and its task, review 5): pipeline.controls_at re-reads that
run's `source` comparison at THIS rung's primary budget; the line side stands only if it reads "curve better" there
and its planted arc is curved. source "months": Gate A's months on the model's own exp01 run (confidence, refusal);
"linepos": line position on the Gemma-2-9B exp01 run (a real countdown, curved from layer 15), for the countdown
rungs (budget, lists), since damage matching penalises curve edits and months' strong circle could pass where a
mild countdown bend would read "line enough". Patch sufficiency (review 5): "curve
better" stands only if the steer run's patch test passed (patching.json beyond_random: the off-line part beats
norm-matched random steps by the floor), else "curve better (off-line part not sufficient)", not conclusive in exp14
(analysis.patch_sufficiency). First-token proxies: the sampled
verdict when the proxy is not calibrated (sampled.json); with params.sampled set in the steer run but sampled.json
missing or failed, the primary verdicts read "undetermined: sampled check missing" (review 5). Refusal: params.correction (exp08's measure run with hand
labels, guard_accuracy.json) adds Rogan-Gladen corrected rates per held-out level and per sampled arm beside the raw
guard rates (guard_correction; verdicts unchanged). Budget: params.readout_from (Gate B) must match the steer run's
and refuses Gate B "none". Per-template estimates with leave-one-template-out verdicts (stratum = template for
budgets) at every budget; the extrapolation level apart; in confirmatory specs a missing in-between test or edit-scope
pre-check (None) reads "undetermined: check missing" (review 5); sizing per gated pair (rows for a 90% CI of width 2 x
margin; rows for 80% superiority power).

Writes summary.json, frontier.html/.json, explorer.html, gate_note.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, io, pages, pipeline, plotting, report, stats
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {"steer": None, "positive_control": {"source": "months", "run": None}, "correction": None}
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


def power_report(s12: dict[str, Any], a: dict[str, Any], budget: str) -> dict[str, Any]:
    """Review 6: the held-out levels flagged UNDERPOWERED in advance (the pick's power: margin < 2.9 predicted SEs of
    affine - curve at the confirm's size; s12 power), and beside it the observed ratio margin / SE per level at the
    primary budget (SE from the 90% interval's width / 3.29; descriptive). Never changes a verdict."""
    adv = s12.get("power") or {}
    obs = {}
    for h, d in a["by_budget"][budget].get("per_level", {}).items():
        c = d.get("affine_vs_curve", {})
        lo, hi = (c.get("ci90") or [None, None])[:2]
        se = (hi - lo) / (2 * 1.645) if lo is not None and hi is not None else None
        obs[str(h)] = stats.tost_power(c.get("sesoi"), se)
    return {"advance": adv.get("per_level"), "underpowered_levels": adv.get("underpowered_levels"),
            "rule": adv.get("rule", "no advance flag: the pick predates review 6"), "observed": obs}  # fmt: skip


def control_run(pattern: str | None, smoke: bool) -> Path | None:
    """The exp01 run whose positive control (params.positive_control) gates the line side; None (logged, so the line
    side cannot stand) when params.positive_control.run is unset or no finished run matches it yet."""
    try:
        return pipeline.resolve_run(pattern, smoke=smoke) if pattern else None
    except FileNotFoundError as e:
        get_logger("exp13_analyze").warning(f"no positive-control run ({e}): so no 'line enough' / 'line better'")
        return None


def decision_text(a: dict[str, Any], budget: str) -> tuple[str, str]:
    """(result, verdict) lines for the decision card and the gate note: the primary pair per level, then pooled."""
    entry = a["by_budget"][budget]
    prim = entry["comparisons"].get("affine_vs_curve", {})
    levels = {h: d.get("affine_vs_curve", {}) for h, d in entry.get("per_level", {}).items()}
    holm = {h["comparison"]: h for h in a.get("holm", [])}
    result = (
        f"affine - curve at {budget}: "
        + "; ".join(f"level {h}: {report.fmt(c)} -> {c.get('label', c.get('verdict', 'n/a'))}" for h, c in levels.items())
        + f"; pooled: {report.fmt(prim)}; Holm (primary set): "
        + ", ".join(f"{k} line_enough={v['line_enough']} line_better={v['line_better']} curve_better={v['curve_better']}"
                    for k, v in holm.items())
    )  # fmt: skip
    verdict = (
        ", ".join(f"level {h}: {c.get('label', c.get('verdict', 'n/a'))}" for h, c in levels.items())
        + f" | pooled: {prim.get('label', prim.get('verdict', 'n/a'))} ({prim.get('kl', 'n/a')} KL)"
    )
    return result, verdict


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    seed = pipeline.one_seed(spec)
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    sdir = pipeline.resolve_run(p["steer"], smoke=bool(p.get("smoke")))
    p = pipeline.gate_b_params(p, steering=True)  # budget: refuses when Gate B recommended none
    pipeline.check_gate_b(p, sdir, "steer run")
    res = pipeline.load_eval(sdir / "frontier.npz")
    s12 = io.read_json(sdir / "summary.json")
    table = io.read_json(sdir / "table.json")
    mg = s12.get("margin") or {}
    sesoi = analysis.sesoi_of(spec, mg)
    pc = p["positive_control"]
    if pc.get("source") not in pipeline.CONTROL_SOURCES:
        raise ValueError(f"params.positive_control.source must be one of {pipeline.CONTROL_SOURCES}, got {pc}")
    gdir_a = control_run(pc.get("run"), bool(p.get("smoke")))
    budgets = analysis.budgets_of(spec.kl_budgets, s12["anchor_kl"])
    main_budget = analysis.primary(budgets, p["primary_budget"], strict=spec.confirmatory)  # raises if missing
    family = [(c, b) for c, b in p["family"] if b in budgets]
    kw = {
        "budgets": budgets,
        "sesoi": sesoi,
        "margins": {float(k): v for k, v in mg.get("per_level", {}).items()},
        "in_between": {float(k): v.get("ok") for k, v in mg.get("in_between", {}).items()},
        "table": table,
        "period": p["period"],
        "axis": p["kl_axis"],
        "n_boot": p["n_boot"],
        "seed": seed,
    }
    held = analysis.subset(res, s12["heldout_levels"])
    # confirmatory: a missing in-between test or pre-check blocks a result; the extrapolation level (outside the
    # training range, where the in-between test does not apply) is analysed without that rule
    a = analysis.analyse_arms(held, family=family, strict=spec.confirmatory, **kw)
    samp_path = sdir / "sampled.json"
    sampled = analysis.sampled_override(
        a, io.read_json(samp_path) if samp_path.exists() else None, main_budget, n_boot=p["n_boot"], seed=seed,
        required=bool(s12.get("sampled_required")),
    )  # fmt: skip
    control = analysis.positive_control(
        a,
        pipeline.controls_at(
            gdir_a, budgets[main_budget], p["kl_axis"], source=pc["source"], n_boot=min(p["n_boot"], 2000), seed=seed
        ),
    )
    ext = (
        analysis.analyse_arms(analysis.subset(res, [s12["extrap_level"]]), **kw)
        if s12["extrap_level"] is not None
        else None
    )
    if ext is not None:
        analysis.positive_control(ext, control)
    patch = io.read_json(sdir / "patching.json")
    sufficiency = analysis.patch_sufficiency(a, patch)  # "curve better" needs the off-line part to be sufficient
    if ext is not None:
        analysis.patch_sufficiency(ext, patch)
    disc = s12.get("discreteness") or {}
    for block in (a, ext):  # beside every curve verdict, never gating
        if block is not None:
            analysis.label_discreteness(block, disc.get("verdict") if disc.get("status") == "ok" else None)
    corr = None
    if p["correction"]:  # refusal: hand-label (Rogan-Gladen) correction of the guard rates, reported beside
        try:
            cdir = pipeline.resolve_run(p["correction"], smoke=bool(p.get("smoke")))
        except FileNotFoundError:  # descriptive only: a missing measure run leaves the raw rates
            cdir = None
        ga = io.read_json(cdir / "guard_accuracy.json") if cdir and (cdir / "guard_accuracy.json").exists() else None
        corr = analysis.guard_correction(ga, io.read_json(samp_path) if samp_path.exists() else None,
                                         s12["heldout_levels"])  # fmt: skip
    result, verdict = decision_text(a, main_budget)
    m = analysis.arms_at(held, budgets[main_budget], p["kl_axis"])
    sized = sizing(held, m, sesoi, seed)
    power = power_report(s12, a, main_budget)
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
            "patch_sufficiency": sufficiency,
            "k_forced": s12.get("k_forced"),  # True: no off-line PC above noise, one forced in (degenerate comparison)
            "sampled": sampled,
            "guard_correction": corr,
            "budgets": budgets,
            "primary_budget": main_budget,
            "heldout": a,
            "extrapolation": ext,
            "frontier": fr,
            "anchor_kl": s12["anchor_kl"],
            "rows_for_ci_width": need,
            "underpowered": power,  # review 6: UNDERPOWERED held-out levels (in advance, from the pick) and observed
            "rows_for_superiority": sized["superiority"],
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
        (f"margin (sesoi; margin from the pick: {s12.get('margin')})", f"{sesoi:.4g}"),
        (f"positive control, {pc['source']} re-read at this rung's primary budget (positive_control; "
         f"{control.get('run')})",
         f"{(control.get('tasks') or {}).get(pc['source'], {}).get('verdict')}, planted arc "
         f"{(control.get('tasks') or {}).get(pc['source'], {}).get('planted_arc')} -> "
         f"{'passed' if control['passed'] else 'NOT passed: line enough cannot stand'}"),
        ("sampled check of the first-token proxy (sampled; steer run's sampled.json)", sampled["note"]),
        ("held-out levels UNDERPOWERED in advance: margin < 2.9 predicted SEs, 80% TOST power (underpowered; the "
         "pick's power)", str(power["underpowered_levels"]) if power["advance"] is not None else power["rule"]),
        ("curve span dimension forced (k_forced; the pick's chosen_layer.json)",
         f"{s12.get('k_forced')}" + (": NO off-line PC above noise, one forced in, so line vs curve is degenerate"
                                     if s12.get("k_forced") else "")),
        ("patch sufficiency, off-line part beyond norm-matched random by the floor (patch_sufficiency; patching.json "
         "beyond_random)", f"{sufficiency['note']} -> "
         f"{'curve better can stand' if sufficiency['passed'] else 'curve better reads ' + analysis.NOT_SUFFICIENT}"),
        *([("refusal rates per held-out level, raw guard vs hand-label corrected (guard_correction.targets)",
            "; ".join(f"level {h}: raw {report.fmt(v['raw'])}, corrected {report.fmt(v['corrected'])} "
                      f"(pooled labels {report.fmt(v['corrected_pooled'])})" for h, v in corr["targets"].items()))]
          if corr and "targets" in corr else []),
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
            f"level {h}: {name} (heldout.by_budget.{main_budget}.per_level.{h}.{name}; margin {c.get('sesoi')})",
            f"{report.fmt(c)} -> {c['verdict']} (raw {c.get('raw_verdict')}; pre-check {c.get('precheck', {}).get('ok')}, "
            f"in-between {c.get('in_between')}, line hits target {c.get('hits_target', {}).get('ok')}, {c.get('kl')} KL)",
        )
        for h, d in a["by_budget"][main_budget].get("per_level", {}).items()
        for name, c in d.items()
    ]
    numbers += [
        (
            f"steerability gate for {name}: {c['steerability'].get('gate')} (heldout.by_budget.{main_budget}."
            f"comparisons.{name}.steerability)",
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
    numbers.append((f"anchor: prompting arm's KL on the {p['kl_axis']} rows (anchor_kl)", report.fmt(s12["anchor_kl"])))
    for kind in ("sufficiency", "necessity"):  # sufficiency gates (beyond_random); necessity is descriptive
        pat = s12["patching"].get(kind) or {}
        numbers += [(f"patching {k} (patching.{kind}.{k}; {pat.get('role', '')})", report.fmt(v))
                    for k, v in pat.items() if isinstance(v, dict)]  # fmt: skip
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
                    '"Line enough" only because neither arm steers, nothing lies between the neighbours, or both miss.',
                    "pre-check (oracle moves behaviour by the margin), in-between test, contrast-efficacy gate and "
                    "affine - oracle within the margin, per level; budgets below the lambda grid give 'unreached'.",
                ),
            ],
            extra=f"Extrapolation level {s12['extrap_level']} analysed apart: summary.json extrapolation.",
        )
    )
    log.info(f"{verdict} | {result}")
