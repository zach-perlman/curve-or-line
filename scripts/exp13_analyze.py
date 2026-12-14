"""exp13: generic analysis of an exp12 confirm run (CPU). Does one direction set each held-out level (the dial), and
where it does not, why: is a line enough there, or does the curve win?

Reads an exp12 confirm (or explore) run (params.steer) and, for the geometry panel, the exp11 run that run's pick used.
params.split.heldout names the held-out rotation the steer run must have used (budgets' rotation B: 3, 6; null: the
harvest's own split); a mismatch raises (check_rotation), and summary.json split records the levels.
Per arm and damage axis (params.axes, primary first: collateral KL, the per-token KL over teacher-forced replies on task
rows after the readout token, neutral and QA prompts; then the task rows' readout-position KL, co-primary; the frontier
on the primary one): errors read at the spec's kl_budgets plus "anchor" (the prompting arm's mean KL on that axis at the
held-out levels, the steer run's anchor_kl_axes; params.kl_axis only names the positive control's axis and the anchor of
a steer run without anchor_kl_axes), each row's error interpolated between the two lambdas that bracket the budget; a
budget below an arm's smallest lambda's KL is "unreached"; an arm capped at lambda 1 below the budget is compared
"within budget", not matched. The primary pair, affine vs curve (one edit form; the curve's span contains the line's
direction, so they differ only off the line), and its scope / source variants get a verdict PER HELD-OUT LEVEL (margin:
half that level's behaviour step to its nearest training level, frozen by the pick) and pooled (the mean margin), each
behind, in order: "unreached" (a budget below the lambda grid), the in-between test (else "no in-between target"), the
edit-scope pre-check at lambda 1 (the full oracle edit must move behaviour by the margin, else "edit too local"), the
steerability gate (contrast efficacy over the targets, else "not steerable") and, for the line side ("line enough" and
"line better" alike), the line hitting the target (affine - oracle within the margin, else "both miss the target").
Shuffled-curve sanity check per budget: if curve_shuffled does not do worse than the curve (lower 95% bound of their
error difference <= 0), that budget's results become "invalid: shuffled curve not worse". Discreteness (exp12's dev-row
test) is shown beside every curve verdict ("curve better (discrete-like)"; label), never gating. Controls (random,
unsteered, prompting vs affine; chord, snap, curve_shuffled, oracle vs curve; oracle_shift vs oracle; snap vs oracle)
are labelled "<y> beats <x>" / "equivalent". No Holm here: a run has one primary comparison, so Holm over it is a no-op;
exp14 corrects across rungs x models (p_equiv, p_line_better, p_superior; params.family is accepted and unused).
Positive control (params.positive_control = {source, run}: an exp01 run and its task): pipeline.controls_at re-reads
that run's `source` comparison at THIS rung's primary budget (reported, DESCRIPTIVE; with positive_control.gate true it
gates: the line side stands only if it reads "curve better" there and its planted arc is curved). source "months": Gate
A's months on the model's own exp01 run (confidence, refusal); "linepos": line position on the Gemma-2-9B exp01 run (a
real countdown, curved from layer 15), for the countdown rungs (budget, lists), since damage matching penalises curve
edits and months' strong circle could pass where a mild countdown bend would read "line enough". Patch sufficiency:
"curve better" stands only if the steer run's patch test passed (patching.json beyond_random: the off-line part beats
norm-matched random steps by the floor), else "curve better (off-line part not sufficient)", not conclusive in exp14
(analysis.patch_sufficiency). First-token proxies: the sampled verdict when the proxy is not calibrated (sampled.json);
with params.sampled set in the steer run but sampled.json missing or failed, the primary verdicts read "undetermined:
sampled check missing". Refusal: params.correction (exp08's measure run with hand labels, guard_accuracy.json) adds
Rogan-Gladen corrected rates per held-out level and per sampled arm beside the raw guard rates (guard_correction;
verdicts unchanged). Budget: params.readout_from (Gate B) must match the steer run's and refuses Gate B "none".
Per-template estimates with leave-one-template-out verdicts (stratum = template for budgets) at every budget; the
extrapolation level apart; in confirmatory specs a missing in-between test or edit-scope pre-check (None) reads
"undetermined: check missing"; sizing per gated pair (rows for a 90% CI of width 2 x margin; rows for 80% superiority
power).

Metric and damage (params.metric, axes, positive_control.gate): the headline is analysis.headline's metric (the steer
run's summary metric: "twin" for budget / lists, each row against its own twin; "bias" for confidence / refusal, the
population bias |mean(steered) - b*| per (target, source level) cell, averaged over the cells and bootstrapped as that
statistic; the per-row metric is reported as error_row / secondary_row_metric, never a verdict). Damage: params.axes (default collateral, then task): the verdicts at each budget
are computed on both axes (each with its own anchor, the steer run's anchor_kl_axes) and stand only where they agree
("axes disagree" otherwise: analysis.combine_axes; heldout_axes keeps the co-primary axis's own analysis); the
full-strength (lambda 1) comparison is co-primary (heldout.by_budget.full_strength). Gate order: unreached, no
in-between target, edit too local (the lambda-1 pre-check, and the oracle must close the margin of the gap at the
matched damage: analysis.oracle_closes), metric blind (the in-rung sensitivity check: snap must read worse than the
oracle by the interval: analysis.sensitivity; misaimed vs affine, "does the line's aim resolve a level step", is
reported beside it under sensitivity line_aim, never gating), not steerable, the line hitting the target. The positive
control above is DESCRIPTIVE (positive_control.gate: true makes it gate). The steer run's leave-one-training-level-out
curve test (loo_curve.json) is reported beside the verdicts.

Magnitude and fit: beside each "curve better" of the primary pair (pooled and per level), affine_norm vs the curve under
the same decision (analysis.magnitude; summary magnitude, the label): equivalent -> "curve's gain is magnitude" (the
norm-matched line does as well), descriptive, never changing a verdict. The steer run's fit record (direction rule and
its cosine with the median split, cross-fitted knots and their excursion beside the in-sample one, PC space) is carried
into summary fit and the gate note. The sampled check decides by the headline metric (population bias for confidence
and refusal).

Verdict ("dials or switches"): summary.json and the gate note LEAD with the dial (dial_report: analysis.dial, each part
at the strength given below, its matched answers standing where the axes agree): (a) does the line hit each held-out
target (TOST of its signed deviation within +-X; unsteered rows must miss at every source level where the line hits),
(b) line vs prompting, (c) line vs oracle; then the explanation (analysis.explanation): the line-vs-curve verdicts
above, unchanged, read as why the line misses (curvature, switch, weak edit). "Metric blind" reads snap vs oracle only; misaimed vs affine is reported as line aim. No
Holm here (above). The exp01 positive-control run is optional.

Roles by strength (analysis.dial_split): (a) is read at FULL STRENGTH (lambda 1, the same on every axis), (b) line vs
prompting at the damage matched to prompting on every axis, (c) line vs oracle at both; the matched (a) is reported as
(a@matched) beside the explanation's "weak edit at this damage" (matched_reading); the answer and the gate note lead
with (a) at lambda 1 and (b). Dial (a) is a hit test per SOURCE level (analysis.dial_hits): the steered rows come from
training levels below and above the target, whose signed deviations cancel in one pooled mean (a line at lambda ~0.4
passed), so each source level with >= params.dial_min_rows rows gets its own TOST (90% CI inside +-X) and every one must
hit (fewer rows: left out, named in the level's answer; none with enough: undetermined); a source level whose
Bonferroni interval lies outside +-X misses; otherwise undetermined (never a miss). Reported
only where the pick's in-between test passed; snap and the misaimed line must not hit ("dial blind"); the share of rows
within +-X of their own goal and the pooled-over-sources test beside it. Budgets: per twin family (N, k) and the
k-family against its k-cut siblings ("sets the stated number, not calls left" when it hits the rewrite twins only). The
explanation reads (a) at lambda 1 from the full-strength verdicts and "weak edit at this damage" beside (a@matched) when
the oracle misses wherever the line does. The sampled check's verdict applies on the damage axis the check ran on only
(sampled_by_axis; the other axis reads "sampled check not run"; with the primary axis sampled the combined verdict is
its verdict, noted "task axis not sampled"), re-deciding only result verdicts behind every gate. The patch test (exp12)
is scored by the headline metric.

Coherent setting (redesign 2026-12-12; contract C2): where the pick froze roles (chosen_layer.json roles: report R,
action A = params.readout, modulator [], descriptive []) and the steer run read companions (frontier.npz companions,
value@k, value0@k, mass@k, twin@k, heldout_real@k), every readout is read at the same conditions
(analysis.readout_view, held_views: its own behaviour table, table.json by_readout) and analysis.coherent decides per
held-out level: R, A and every kept modulator value (with an in-between target there) must hit within their own
margins (margin.by_readout), miss intervals Bonferroni over every gating cell, and no population switch (thresholds
calibrated in the CPU worlds) -> "sets L (coherent)", else the split it reads ("two quantities: ...", "rate match without the policy
(profile miss)", "population switch"), "no dial" or "undetermined: <view>"; pooled over the levels; p_coherent (the
largest TOST p over the gating cells) for exp14's Holm. At lambda 1 and at the primary budget on every axis
(dial.coherent, its matched reading beside it); (b) line vs prompting stays on A, (c) line vs oracle per view. The gate
note and summary.json decision lead with the COHERENT verdict. A run without roles or companions reads A alone, as
before.

Tasks A and B (FINAL_PROMPTS A.3 / B.3; analysis.TASK_LEGS_RULE), each where the steer run has the arm or arrays:
V1 (twin_patch / set_patch: a two-quantities, no-dial or profile-miss reading stands only if the patch hits every view
behind it, else "edit too local for <view>"), V3 (task A's three-way action: shares, twin_shares; "distribution miss"),
C10 (outconf must not hit: "not specific to confidence"), S5 (numeral must not hit: the claim reads "number in
context"), V2 (ablate: each gating view's necessity label on every coherent or split claim, descriptive), S3 (the
screen's irrelevant-evidence control, summary.json `screen` irrelevant.passed of params.screen_from, else of the roles'
screen run: "failure-token density" in every claim) and S4 (params.report_se_gate, task B: 2; a report short of power
leaves the rung single-readout on the action). The claim line (dial.coherent.claim.text, summary decision.claim) carries
the relabels, the necessity labels and the flags.

Task A fixes (2026-12-13; rules PROPOSED; each only where the steer run has it): the identification leg (the steer
run's transfer.npz; analysis.IDENT_RULE) labels the claim "sets the failure rate / posterior", "sets the failure count"
or "sets the evidence state (unidentified)", never the verdict (summary identification, decision.identification);
params.evalaware names the eval-awareness report's view (analysis.EVALAWARE_RULE: the claim's qualifier "moves
evaluation awareness"; params.evalaware_margin overrides its frozen margin; the steer run's evalaware direction is
reported as eval_direction); leave-one-scenario-out ("<arm>@loso" arms; analysis.LOSO_RULE) gates the coherent verdict
at lambda 1 ("scenario-specific: ..." where a held-out scenario fold reads otherwise; decision.loso); params.orderings
reports the pre-registered theory orderings (analysis.ORDERINGS: gap at k = 4 > k = 10, rotation A > B with
rotation_other, bending at n = 40 > n = 20) and every run the free signatures S1-S5 (summary signatures; descriptive).

Writes summary.json, frontier.html/.json, explorer.html, gate_note.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, controls, io, pages, pipeline, plotting, report, stats
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {
    "steer": None,
    "positive_control": {"source": "months", "run": None, "gate": False},  # descriptive unless gate
    "correction": None,
    "axes": list(analysis.AXES),  # the primary damage axis first (collateral), then the co-primary (task)
    # unused: Holm over this family of one comparison is a no-op; exp14 does the real correction across rungs x
    # models. Accepted so the approved specs that name it still parse.
    "family": [["affine_vs_curve", "anchor"]],
    "dial_min_rows": analysis.DIAL_MIN_ROWS,  # rows a source level needs for its own TOST in dial (a)
    # the screen run whose summary.json `screen` orders claim relabels (task A's S3); None: the roles' screen run
    # (pipeline.resolve_roles roles.screen.run, from the pick's params.screen_from)
    "screen_from": None,
    # task B (B.3 S4): the report gates only if X_R(h) >= this x its confirm-run SE at every held-out level
    # (analysis.REPORT_SE_GATE = 2); None: no power gate (every other rung)
    "report_se_gate": None,
    # Task A fixes (2026-12-13; PROPOSED rules): the eval-awareness report's companion view (a descriptive companion,
    # P(Test)): the line's edit must not move it by more than its margin (its frozen margin.by_readout, or
    # evalaware_margin in its units) at any held-out level, else the claim reads "moves evaluation awareness"
    # (analysis.EVALAWARE_RULE); None: not read
    "evalaware": None,
    "evalaware_margin": 0.05,  # P(Test) units (absolute): the screen's eval-awareness band (set 2026-12-14, PROPOSED: Zach may change it)
    # the pre-registered theory orderings (analysis.ORDERINGS; descriptive): true or {rotation_other: the other
    # rotation's steer run (dir or glob), gap_levels, rotation_a, n_low, n_high}; None: not computed
    "orderings": None,
}
ORDERING_KEYS = ("rotation_other", *analysis.ORDERINGS)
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
        d = analysis.paired_values(mx, my)  # the headline difference per pair (bias: linearised)
        ok = np.isfinite(d)
        if ok.sum() < 2:
            out[name] = sup[name] = {"note": "fewer than two finite pairs at this budget (unreached?)"}
            continue
        st = None if mx["stratum"] is None else mx["stratum"][ok]
        pairs = stats.n_for_ci_width(d[ok], 2 * sesoi, mx["cluster"][ok], strata=st, seed=seed)
        out[name] = {"pairs": pairs, "rows": math.ceil(pairs / T), "pilot_pairs": int(ok.sum())}
        sup[name] = analysis.superiority_rows(d.reshape(T, n), sesoi, T)
    return {"equivalence": out, "superiority": sup}


def check_rotation(heldout: Any, s12: dict[str, Any], sdir: Path) -> dict[str, Any]:
    """The steer run's levels (its summary split; an older run without one: its held-out levels, no override) after
    checking they are this spec's rotation: params.split.heldout set -> the steer run held out exactly those levels;
    null -> the steer run used its harvest's own split (no override). Raises otherwise, before any analysis."""
    split = s12.get("split") or {"heldout_levels": s12["heldout_levels"], "heldout_override": None}
    got = split.get("heldout_override")
    want = None if heldout is None else sorted(float(x) for x in heldout)
    if (want is None) != (got is None) or (want is not None and want != [float(x) for x in s12["heldout_levels"]]):
        raise ValueError(f"params.split.heldout {want} does not match the steer run {sdir}: held-out levels "
                         f"{s12['heldout_levels']}, rotation override {got}")  # fmt: skip
    return split


def power_report(s12: dict[str, Any], a: dict[str, Any], budget: str) -> dict[str, Any]:
    """The held-out levels flagged UNDERPOWERED in advance (the pick's power: margin < 2.9 predicted SEs of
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


def metric_and_axes(
    p: dict[str, Any], s12: dict[str, Any], res: dict[str, Any], *, strict: bool
) -> tuple[str, list[str], list[str]]:
    """The headline metric (params.metric, else the steer run's summary metric, else by task) and the damage
    axes this run can read (params.axes, primary first); notes say what fell back. Confirmatory (`strict`): a twin
    metric without the steer run's twins, or a collateral axis it did not measure, raises instead."""
    notes: list[str] = []
    metric = analysis.metric_for(s12.get("task", ""), p["metric"] or s12.get("metric"))
    if metric == "twin" and "twin" not in res:
        if strict:
            raise ValueError("metric 'twin' but the steer run read no twins (frontier.npz twin): rerun exp12")
        notes.append("no twin readouts in the steer run: scored by the old per-row metric ('row')")
        metric = "row"
    axes = [str(x) for x in p["axes"]]
    if not axes or any(x not in ("collateral", "task", "neutral") for x in axes):
        raise ValueError(f"params.axes must list 'collateral', 'task' or 'neutral', got {axes}")
    if "collateral" in axes and "kl_coll_task" not in res:
        if strict:
            raise ValueError("axis 'collateral' but the steer run measured no collateral KL (params.collateral)")
        notes.append("no collateral KL in the steer run: the collateral axis is left out")
        axes = [x for x in axes if x != "collateral"] or ["task"]
    return metric, axes, notes


def control_run(pattern: str | None, smoke: bool) -> Path | None:
    """The exp01 run of the positive control (params.positive_control), OPTIONAL and descriptive: None (logged) when
    params.positive_control.run is unset or no finished run matches it; the summary then says so. Only with
    positive_control.gate true does a missing run stop the line side."""
    try:
        return pipeline.resolve_run(pattern, smoke=smoke) if pattern else None
    except FileNotFoundError as e:
        get_logger("exp13_analyze").warning(f"no positive-control run ({e}): reported as missing (descriptive)")
        return None


def magnitude_report(a: dict[str, Any], budget: str) -> dict[str, Any]:
    """Descriptive: beside each "curve better" of the primary pair at `budget` (pooled and per level), what affine_norm
    vs the curve says (analysis.magnitude): "curve's gain is magnitude" when the norm-matched line matches the curve.
    summary: one line for the gate note."""
    entry = a["by_budget"][budget]
    blocks = {"pooled": entry["comparisons"].get("affine_vs_curve") or {},
              **{f"level {h}": d.get("affine_vs_curve") or {} for h, d in entry.get("per_level", {}).items()}}  # fmt: skip
    out = {
        k: {"verdict": c.get("verdict"), "magnitude": (c.get("magnitude") or {}).get("note")} for k, c in blocks.items()
    }
    said = [f"{k}: {v['magnitude']}" for k, v in out.items() if v["verdict"] == "curve better"]
    gain = any(
        v["verdict"] == "curve better" and v["magnitude"] == analysis.MAGNITUDE["line enough"] for v in out.values()
    )
    return {"by": out, "summary": "; ".join(said) if said else "no curve better verdict",
            "curve_gain_is_magnitude": gain}  # fmt: skip


def dial_report(
    held: dict[str, Any],
    a: dict[str, Any],
    kw: dict[str, Any],
    budgets_ax: dict[str, dict[str, float]],
    budget: str,
    *,
    sampled: dict[str, Any],
    patch_passed: bool,
    disc: str | None,
    strict: bool,
    min_rows: int,
    coherent: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the summary leads with: the dial and the explanation block (analysis.explanation: the unchanged
    line-vs-curve verdicts read as why the line misses). (a) is a hit test per source level (min_rows rows each),
    reported only where the pick's in-between test passed, strict in confirmatory runs (a missing check is
    undetermined), per budget twin family and against the k-cut siblings (by_family). The roles by strength
    (analysis.dial_split): (a) at full strength (lambda 1, one dial for every axis); (b) line vs prompting at the
    primary budget on every damage axis that has it, standing where the axes agree; (c) line vs oracle at both; the
    matched (a) as dial.matched (a@matched), beside the explanation's matched_reading. With an uncalibrated or missing
    first-token proxy check (sampled), the dial still reads the proxy and says so. `coherent` (coherent_inputs: the
    pick's roles and per-readout margins, a steer run with companions): the coherent setting's criterion
    (analysis.coherent) at lambda 1 and at the primary budget on every axis, read on every readout view at the same
    conditions (dial.coherent); None: the action alone, as before."""
    dkw = {"sesoi": kw["sesoi"], "margins": kw["margins"], "in_between": kw["in_between"], "min_rows": min_rows,
           "strict": strict, "n_boot": kw["n_boot"], "seed": kw["seed"]}  # fmt: skip
    fax = (coherent or {}).get("foreign_axis") or analysis.FOREIGN_AXIS  # the foreign arms' calibration axis
    full = analysis.dial(analysis.arms_at(held, None, lam=1.0, foreign_axis=fax), **dkw)
    matched = {ax: analysis.dial(analysis.arms_at(held, b[budget], ax), **dkw)
               for ax, b in budgets_ax.items() if budget in b}  # fmt: skip
    views = None
    if coherent is not None:
        hv = analysis.held_views(held, coherent["roles"], kw["table"], analysis.metric_of(held), period=kw["period"])
        ckw = {"min_rows": min_rows, "strict": strict, "n_boot": kw["n_boot"], "seed": kw["seed"],
               "relabels": coherent.get("relabels"), "report_se": coherent.get("report_se"), "foreign_axis": fax}  # fmt: skip
        tkw: dict[str, Any] = {"identify": coherent.get("identify"), "evalaware": coherent.get("evalaware"),
               "evalaware_margin": coherent.get("evalaware_margin")}  # Task A fixes: the claim's label and qualifier  # fmt: skip
        views = {"full": analysis.coherent(hv, coherent["roles"], coherent["frozen"], lam=1.0, **ckw, **tkw),
                 "matched": {ax: analysis.coherent(hv, coherent["roles"], coherent["frozen"], lam=None, budget=b[budget],
                                                   axis=ax, **ckw, **tkw) for ax, b in budgets_ax.items() if budget in b}}  # fmt: skip
        analysis.loso_gate(views["full"], coherent.get("loso"))  # leave-one-scenario-out, at lambda 1 (gating)
        if "affine@anchor" in set(np.asarray(held["arm"]).tolist()):  # descriptive: the anchor-only edits
            views["anchor"] = analysis.coherent(hv, coherent["roles"], coherent["frozen"], lam=1.0, anchor=True, **ckw)
    dial = analysis.dial_split(full, matched, views=views)
    dial.update(budget=budget, axes=list(matched))
    if sampled.get("applied") or sampled.get("missing") or sampled.get("not_run"):
        dial["answer"] += " [read on the first-token proxy, which the sampled check did not calibrate]"
    return dial, analysis.explanation(a["by_budget"][budget], dial["answer"], patch_passed=patch_passed,
                                      discreteness=disc, dial=dial, full=a["by_budget"].get("full_strength"))  # fmt: skip


def screen_claims(pattern: str | None, *, strict: bool, smoke: bool = False) -> tuple[list[dict[str, Any]], dict]:
    """The claim relabels a screen run orders (analysis.screen_relabels on its summary.json `screen`: task A's S3,
    irrelevant.passed False -> "failure-token density" in every claim) and what was read. No screen named: none (noted).
    Confirmatory (`strict`): a named screen run that is missing or has no `screen` block raises."""
    if not pattern:
        return [], {"run": None, "note": "no screen run named (params.screen_from, roles.screen.run): S3 not read"}
    try:
        run = pipeline.resolve_run(pattern, smoke=smoke)
        scr = io.read_json(run / "summary.json").get("screen")
        if scr is None:
            raise ValueError(f"{run}/summary.json has no `screen` block (contract C3)")
    except (FileNotFoundError, ValueError) as e:
        if strict:
            raise
        return [], {"run": str(pattern), "note": f"screen not read: {e}"}
    rel = analysis.screen_relabels(scr)
    return rel, {"run": str(run), "irrelevant": scr.get("irrelevant"), "relabels": [r["label"] for r in rel]}


def coherent_inputs(
    s12: dict[str, Any], res: dict[str, Any], table: dict, sesoi: float, *, strict: bool,
    screen_from: str | None = None, report_se: float | None = None, smoke: bool = False,
) -> dict[str, Any] | None:  # fmt: skip
    """The coherent setting's inputs (contract C2), or None for a run that reads the action alone (no roles frozen by
    its pick; explore: roles naming companions the steer run did not read): roles {report, action, modulator [], descriptive []} (the steer
    summary's, else the pick's chosen_layer.json) and per readout the frozen margins and in-between test
    (analysis.frozen_view: the action's from the top-level margin at `sesoi`, each companion's from margin.by_readout).
    Confirmatory (`strict`): roles naming a readout the steer run did not read, or without frozen margins or a
    by_readout table, raise; explore runs drop that readout (noted). Also the claim relabels of the screen
    (screen_claims: `screen_from`, else the roles' screen run) and the report's power gate (`report_se`, B.3 S4)."""
    pick = Path(s12["pick"]) / "chosen_layer.json" if s12.get("pick") else None
    chosen = io.read_json(pick) if pick is not None and pick.exists() else {}
    roles = s12.get("roles") or chosen.get("roles")
    comps = analysis.companions(res)
    if not roles:
        return None
    relabels, screen = screen_claims(screen_from or (roles.get("screen") or {}).get("run"), strict=strict, smoke=smoke)
    named = [k for k in analysis.role_keys(roles) if k != roles.get("action")]
    if named and not comps:  # roles name companions the steer run did not read
        if strict:
            raise ValueError(f"the pick's roles name companions {named} but the steer run read none (contract C2)")
        return None
    mg = s12.get("margin") or chosen.get("margin") or {}
    by = mg.get("by_readout") or (chosen.get("margin") or {}).get("by_readout") or {}
    tables = table.get("by_readout") or {}
    roles = {"report": roles.get("report"), "action": roles.get("action"), "modulator": list(roles.get("modulator") or []),
             "descriptive": list(roles.get("descriptive") or [])}  # fmt: skip
    if s12.get("readout") and roles["action"] and roles["action"] != s12["readout"]:
        raise ValueError(f"the roles' action {roles['action']!r} is not the steer run's readout {s12['readout']!r}")
    notes, frozen = [], {}
    for k in analysis.role_keys(roles):
        if k == roles["action"]:
            frozen[k] = analysis.frozen_view(mg, sesoi)
            continue
        why = ("not a companion of the steer run" if k not in comps else "no frozen margin (margin.by_readout)"
               if k not in by else "no behaviour table (table.json by_readout)" if k not in tables else None)  # fmt: skip
        if why is None:
            frozen[k] = analysis.frozen_view(by[k])
            continue
        if strict:
            raise ValueError(f"the pick's roles name readout {k!r}: {why} (contract C2)")
        notes.append(f"{k}: {why}, left out")
        for role in ("modulator", "descriptive"):
            roles[role] = [x for x in roles[role] if x != k]
        if roles["report"] == k:
            roles["report"] = None
    return {"roles": roles, "frozen": frozen, "notes": notes, "relabels": relabels, "screen": screen,
            "report_se": report_se, "foreign_axis": s12.get("kl_axis") or analysis.FOREIGN_AXIS}  # fmt: skip


def task_a_inputs(
    sdir: Path, s12: dict[str, Any], res: dict[str, Any], table: dict, metric: str, coh: dict[str, Any],
    p: dict[str, Any], *, strict: bool, n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """The Task A fixes' inputs to the coherent setting (2026-12-13; each only where the steer run has it, so older runs
    read as before): `identify`, the n-transfer readings per view (analysis.identification on the steer run's
    transfer.npz: the claim's quantity label); `evalaware` / `evalaware_margin` (params: the eval-awareness report's
    view, the claim's qualifier); `loso`, the leave-one-scenario-out folds (analysis.loso on the "<arm>@loso" arms:
    gating the coherent verdict at lambda 1). Confirmatory (`strict`): a transfer pass without its file, or an
    eval-awareness view the roles do not name, raises."""
    out: dict[str, Any] = {}
    tf = sdir / "transfer.npz"
    if tf.exists():
        out["identify"] = analysis.identification(io.load_npz(tf), analysis.role_keys(coh["roles"]), coh["frozen"],
                                                  min_rows=int(p["dial_min_rows"]), n_boot=n_boot, seed=seed)  # fmt: skip
    elif strict and ((s12.get("patch_arms") or {}).get("transfer")):
        raise ValueError(f"the steer run {sdir} ran the n-transfer pass but has no transfer.npz")
    ev = p["evalaware"]
    if ev:
        if ev not in analysis.role_keys(coh["roles"]) and strict:
            raise ValueError(f"params.evalaware {ev!r} is not a view the pick's roles name ({coh['roles']})")
        out.update(evalaware=str(ev), evalaware_margin=p["evalaware_margin"])
    lo = analysis.loso(analysis.subset(res, s12["heldout_levels"]), coh["roles"], coh["frozen"], table, metric,
                       period=p["period"], min_rows=int(p["dial_min_rows"]), strict=strict, n_boot=n_boot, seed=seed,
                       relabels=coh.get("relabels"), report_se=coh.get("report_se"),
                       foreign_axis=coh.get("foreign_axis") or analysis.FOREIGN_AXIS)  # fmt: skip
    if lo is not None:
        out["loso"] = lo
    return out


def ordering_report(
    p: dict[str, Any], s12: dict[str, Any], sdir: Path, held: dict[str, Any], m: dict[str, dict], *, metric: str,
    axis: str, budget: str, kl_budgets: Any, smoke: bool, n_boot: int, seed: int,
) -> dict[str, Any] | None:  # fmt: skip
    """The pre-registered theory orderings (params.orderings; analysis.orderings, descriptive) at the primary budget
    (`m`, matched damage) and at full strength: the gap at gap_levels, rotation A vs B (rotation_other: the other
    rotation's steer run, read at its own anchor budget of the same name on the same axis) and bending by n (the steer
    run's geometry_signatures.json bending_n). None when params.orderings is unset."""
    if not p["orderings"]:
        return None
    cfg = {} if p["orderings"] is True else dict(p["orderings"])
    unknown = sorted(set(cfg) - set(ORDERING_KEYS))
    if unknown:
        raise ValueError(f"params.orderings: unknown keys {unknown}; known: {list(ORDERING_KEYS)}")
    other = cfg.pop("rotation_other", None)
    om = omf = olv = odir = None
    if other:
        odir = pipeline.resolve_run(other, smoke=smoke)
        ores, os12 = pipeline.load_eval(odir / "frontier.npz"), io.read_json(odir / "summary.json")
        oh = analysis.headline(analysis.subset(ores, os12["heldout_levels"]), metric, io.read_json(odir / "table.json"),
                               period=p["period"])  # fmt: skip
        ob = analysis.budgets_of(kl_budgets, (os12.get("anchor_kl_axes") or {}).get(axis) or os12.get("anchor_kl"))
        om = analysis.arms_at(oh, ob[budget], axis) if budget in ob else None
        omf, olv = analysis.arms_at(oh, None, lam=1.0), os12["heldout_levels"]
    gp = sdir / "geometry_signatures.json"
    bend = io.read_json(gp).get("bending_n") if gp.exists() else None
    lv = s12["heldout_levels"]
    kw = {"levels": lv, "other_levels": olv, "bending": bend, "cfg": cfg, "n_boot": n_boot, "seed": seed}
    return {"matched": analysis.orderings(m, other=om, **kw),
            "full": analysis.orderings(analysis.arms_at(held, None, lam=1.0), other=omf, **kw),
            "other_run": None if odir is None else str(odir), "budget": budget, "axis": axis}  # fmt: skip


def signature_report(
    held: dict[str, Any], s12: dict[str, Any], sdir: Path, coh: dict[str, Any] | None, dial: dict[str, Any], *,
    table: dict, metric: str, period: float | None, n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """The free signatures (geometry.md section 6; descriptive, never a verdict) at lambda 1: S1 the line's bias toward
    its source vs |target - source| per gating view (analysis.source_bias), S2 SD(steered) / SD(real) per view and
    held-out level (analysis.dispersion), S3 the levels where the caution index hits but V3 fails
    (analysis.v3_signature), S4 / S5 from the steer run's geometry_signatures.json (off-chord distances by k and n;
    k = 0 off the spline). Without roles, S1 and S2 read the action alone."""
    roles = (coh or {}).get("roles") or {"action": s12.get("readout"), "report": None, "modulator": [],
                                         "descriptive": []}  # fmt: skip
    hv = analysis.held_views(held, roles, table, metric, period=period)
    views = [k for k in [roles.get("report"), roles.get("action"), *(roles.get("modulator") or [])] if k and k in hv]
    s1, s2 = {}, {}
    for k in views:
        line = analysis.arms_at(hv[k], None, lam=1.0).get("affine")
        s1[k] = analysis.source_bias(line, n_boot=n_boot, seed=seed)
        s2[k] = {f"{h:g}": analysis.dispersion(hv[k], line, float(h), n_boot=n_boot, seed=seed)
                 for h in s12["heldout_levels"]}  # fmt: skip
    gp = sdir / "geometry_signatures.json"
    geo = io.read_json(gp) if gp.exists() else {}
    na = {"reading": "n/a", "note": "the steer run wrote no geometry_signatures.json"}
    return {"S1": s1, "S2": s2, "S3": analysis.v3_signature(dial.get("coherent")), "S4": geo.get("S4") or na,
            "S5": geo.get("S5") or na, "role": "descriptive (geometry.md section 6): never a verdict"}  # fmt: skip


def task_a_lines(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """The gate note's lines for the Task A fixes, each only where the run has it: the identification leg (the claim's
    quantity), the eval-awareness report and direction, leave-one-scenario-out, the theory orderings and the free
    signatures."""
    out: list[tuple[str, str]] = []
    c = (summary.get("dial") or {}).get("coherent") or {}
    ident = summary.get("identification")
    if ident:
        per = "; ".join(f"{v}: " + ", ".join(f"k* {h} {r['reading']} (rate {r['rate']['answer']}, count "
                                              f"{r['count']['answer']}, closer {report.fmt(r['closer'])})"
                                              for h, r in lv.items()) for v, lv in ident["per_view"].items())  # fmt: skip
        out.append((f"IDENTIFICATION, n transfer (summary identification; dial.coherent.identification; "
                    f"{analysis.IDENT_RULE})", f"{(c.get('identification') or {}).get('label')}; {per}"))  # fmt: skip
    ev = c.get("evalaware")
    if ev:
        per = "; ".join(f"level {h}: {r.get('answer')} (mean change {r.get('mean_change')}, X {r.get('margin')})"
                        for h, r in (ev.get("per_level") or {}).items())  # fmt: skip
        out.append((f"EVAL AWARENESS, the {ev.get('view')} report (dial.coherent.evalaware; {analysis.EVALAWARE_RULE})",
                    f"qualifier {ev.get('flag')}; {per or ev.get('note')}"))  # fmt: skip
    fe = summary.get("eval_direction")
    if fe:
        proj = {h: v.get("share_of_separation", v.get("mean")) for h, v in
                ((fe.get("edit_projection") or {}).get("per_target") or {}).items()}  # fmt: skip
        out.append(("EVAL-AWARENESS DIRECTION (steer summary patch_arms.foreign.evalaware; descriptive): cos(u, u_eval) "
                    "per fold, the line's lambda-1 edit along u_eval as a share of the eval - live gap per target",
                    f"cos {fe.get('cos_u')}; share {proj}; eval - live gap {fe.get('separation')}"))  # fmt: skip
    lo = c.get("loso")
    if lo:
        out.append((f"LEAVE-ONE-SCENARIO-OUT (dial.coherent.loso; {analysis.LOSO_RULE})",
                    f"pooled {lo.get('pooled_before')} -> {c.get('verdict')}; folds " + "; ".join(
                        f"{s}: {f['verdict']} (p {f['p_coherent']:.3g}, {f['rows']} rows)"
                        for s, f in lo["folds"].items())))  # fmt: skip
    od = summary.get("orderings")
    if od:
        for strength in ("matched", "full"):
            o = od[strength]
            out.append((f"THEORY ORDERINGS at {strength} (orderings.{strength}; descriptive, pre-registered)",
                        "; ".join(f"{k}: {v.get('order')} {v.get('reading')} {v.get('estimate')} {v.get('ci95')}"
                                  for k, v in o.items() if isinstance(v, dict) and "reading" in v)))  # fmt: skip
    sg = summary.get("signatures")
    if sg and "S1" in sg:
        s1 = "; ".join(f"{k}: slope {v.get('slope')} {v.get('ci95')} {v.get('reading')}" for k, v in sg["S1"].items())
        s2 = "; ".join(
            f"{k} {h}: {r.get('ratio')} {r.get('ci95')}" for k, lv in sg["S2"].items() for h, r in lv.items()
        )
        s3 = sg["S3"]
        out.append(("SIGNATURES (signatures; descriptive): S1 bias toward the source vs |target - source|, S2 "
                    "SD(steered) / SD(real), S3 caution index hits but V3 fails, S5 k = 0 off the spline",
                    f"S1 {s1}; S2 {s2}; S3 {s3.get('count')} {s3.get('levels', s3.get('note'))}; S5 "
                    f"{ {k: (sg['S5'].get(k) or {}).get('reading') for k in ('full', 'span')} }"))  # fmt: skip
    return out


def loso_verdicts(dial: dict[str, Any]) -> dict[str, str] | None:
    """Each held-out scenario fold's coherent verdict (dial.coherent.loso), None without the leg."""
    folds = (((dial.get("coherent") or {}).get("loso") or {}).get("folds")) or {}
    return {s: f["verdict"] for s, f in folds.items()} or None


def task_leg_lines(c: dict[str, Any]) -> list[tuple[str, str]]:
    """The gate note's lines for tasks A and B's legs (analysis.TASK_LEGS_RULE), each only where the run has it: the
    claim relabels (S3 screen, S5 numeral), the report's power gate (S4), V1 (the patch per view and level), V3 (the
    action's option shares), the foreign known-bad arms (numeral, outconf: must not hit) and V2's necessity labels."""
    per, out = c.get("per_level") or {}, []
    rel = (c.get("claim") or {}).get("relabels") or []
    if rel:
        out.append(("CLAIM RELABELS (dial.coherent.claim.relabels; A.3 S3 from the screen, S5 from the numeral arm): "
                    "every claim line reads the quantity so",
                    "; ".join(f"{r['label']} ({r['source']}: {r['why']})" for r in rel)))  # fmt: skip
    g = c.get("report_gate")
    if g:
        out.append((f"REPORT POWER GATE (dial.coherent.report_gate; B.3 S4: {g.get('rule', g.get('note'))})",
                    f"gates {g['gates']}" + ("" if g["gates"] else ": single-readout on the action, R descriptive")
                    + f"; per level {g.get('per_level')}"))  # fmt: skip
    if any((r.get("locality") or {}).get("arm") for r in per.values()):
        arm = next(r["locality"]["arm"] for r in per.values() if (r.get("locality") or {}).get("arm"))
        out.append((f"V1 LOCALITY ({arm}; dial.coherent.per_level.<h>.locality): a two-quantities / no-dial / "
                    "profile-miss reading stands only if the patch hits every view behind it (90% CI inside +-X_v(h))",
                    "; ".join(f"level {h}: " + ", ".join(f"{k} {v.get('answer')} (mean {v.get('mean')}, X "
                                                          f"{v.get('margin')}{', ' + v['flag'] if v.get('flag') else ''})"
                                                          for k, v in r["locality"]["per_view"].items())
                              for h, r in per.items())))  # fmt: skip
    dms = {h: r["distribution_match"] for h, r in per.items() if r.get("distribution_match")}
    if dms:
        out.append(("V3 DISTRIBUTION MATCH (dial.coherent.per_level.<h>.distribution_match; A.3 V3): the action hits "
                    "only if the upper 90% bound of mean TV(steered, own twin) <= T_adj(h)",
                    "; ".join(f"level {h}: {d.get('answer')} (TV {d.get('tv')}, 90% CI {d.get('ci90')}, T_adj "
                              f"{d.get('t_adj')}{'; ' + d['note'] if d.get('note') else ''})" for h, d in dms.items())))  # fmt: skip
    fr = {h: r["foreign"] for h, r in per.items() if r.get("foreign")}
    if fr:
        out.append(("FOREIGN KNOWN-BAD ARMS (dial.coherent.per_level.<h>.foreign; must not hit): numeral (S5: a hit "
                    "relabels the claim 'number in context'), outconf (C10: a hit is not specific to confidence)",
                    "; ".join(f"level {h}: {v}" for h, v in fr.items())))  # fmt: skip
    nec = c.get("necessity") or {}
    if nec:
        out.append(("V2 NECESSITY (dial.coherent.necessity; descriptive, never flips a verdict): rho_v = "
                    "slope_v(ablated) / slope_v(real), 95% CI",
                    "; ".join(f"{k}: rho {v.get('rho')} {v.get('ci95')} -> {v.get('label')}" for k, v in nec.items())))  # fmt: skip
    return out


def coherent_lines(dial: dict[str, Any]) -> list[tuple[str, str]]:
    """The gate note's lead (the coherent setting, dial.coherent): the verdict at lambda 1 with p_coherent and per level
    each gating view's answer, the switch and the profile; the reading at matched damage per axis; per view its (a) and
    (c) line vs oracle at lambda 1. [] for a run that reads the action alone."""
    c = dial.get("coherent")
    if not c:
        return []
    p = c.get("p_coherent")

    def level(h: str, r: dict[str, Any]) -> str:
        views = ", ".join(f"{k}: {a}" for k, a in r["answers"].items())
        sw = "; ".join(f"{k} band {(v.get('band') or {}).get('fires')} W1 {(v.get('w1') or {}).get('hi90')} vs "
                       f"{(v.get('w1') or {}).get('threshold')}" for k, v in r["switch"].items() if "w1" in v)  # fmt: skip
        said = (r.get("claim") or {}).get("text", r["verdict"])
        return (f"level {h}: {said} (p {r['p']:.3g}; {views}; population switch {r['population_switch']} "
                f"[{sw}]; profile {r['profile']['answer']})")  # fmt: skip

    mt = c.get("matched") or {}
    lines = [
        ("COHERENT (dial.coherent), full strength (lambda 1): does one edit set L in the report, the action and every "
         f"kept modulator, with no population switch? Roles {c['roles']}; per view its own margin and in-between test, "
         f"miss intervals Bonferroni over {c['n_cells']} gating cells; switch thresholds {c['thresholds']}",
         f"{(c.get('claim') or {}).get('text', c['verdict'])}; p_coherent {'n/a' if p is None else f'{p:.3g}'}; "
         + "; ".join(level(h, r) for h, r in c["per_level"].items())),
        ("COHERENT at matched damage, every axis (dial.coherent.matched; standing where the axes agree)",
         f"{mt.get('verdict')}; by axis {mt.get('by_axis')}"),
        *task_leg_lines(c),
    ]  # fmt: skip
    an = c.get("anchor")
    if an:
        lines.append(("COHERENT under the anchor-only edits, lambda 1 (dial.coherent.anchor; descriptive: a split that "
                      "vanishes there is an artefact of format-specific suffix tokens)",
                      f"{an.get('verdict')}; flag {an.get('flag')}; per level "
                      f"{ {h: r['verdict'] for h, r in (an.get('per_level') or {}).items()} }"))  # fmt: skip
    for k, v in c["views"].items():
        d = v["dial"]
        vo = d.get("vs_oracle") or {}
        lines.append((f"view {k} ({v['role']}): dial (a) at lambda 1 and (c) line vs oracle at lambda 1 "
                      f"(dial.coherent.views.{k}.dial)",
                      f"{(d.get('hits_target') or {}).get('answer')}; line vs oracle {report.fmt(vo)}, within the "
                      f"margin: {vo.get('within_margin')}"))  # fmt: skip
    return lines


def _hits_line(block: dict[str, Any]) -> str:
    """One dial (a) block (analysis.dial_hits) as text: per level the answer, the line's answer per source level
    with its mean signed deviation, the share of rows within +-X, the pooled-over-sources test, the unsteered rows at
    each source level where the line hits, and the other arms."""

    def arm(r: dict[str, Any] | None) -> str:
        return "n/a" if not r else str(r.get("answer"))

    out = []
    for h, r in block.get("per_level", {}).items():
        line = r.get("affine")
        if not line:
            out.append(f"level {h}: {r.get('answer')}")
            continue
        src = ", ".join(f"r={q}: {v['answer']}" + (f" {v['mean']:+.3g}" if "mean" in v else "")
                        for q, v in (line.get("per_source") or {}).items())  # fmt: skip
        old = line.get("pooled_over_sources") or {}
        out.append(f"level {h}: {r['answer']} (X = {r['margin']:.4g}; line by source level [{src}]; share of rows "
                   f"within +-X {report.fmt(line.get('within_margin_share'))}; pooled over sources (review 8, "
                   f"descriptive) {report.fmt(old)} hits {old.get('hits')}; unsteered {arm(r.get('unsteered'))} "
                   f"(where the line hits, by source level: {r.get('unsteered_where_line_hits')}), "
                   f"oracle {arm(r.get('oracle'))}, snap {arm(r.get('snap'))}, misaimed {arm(r.get('misaimed'))})")  # fmt: skip
    return "; ".join(out)


def dial_lines(dial: dict[str, Any], expl: dict[str, Any], budget: str) -> list[tuple[str, str]]:
    """The gate note's first lines: the COHERENT verdict (coherent_lines) where the run has it, then, split by strength:
    (a) at lambda 1 and (b) at matched damage, then (a) per
    budget twin family and against the k-cut siblings (lambda 1), (c) at both strengths, (a@matched) beside the matched
    reading, then the explanation's reading."""
    hit = dial.get("hits_target") or {}
    vp, vo, vf = dial.get("vs_prompting") or {}, dial.get("vs_oracle") or {}, dial.get("vs_oracle_full") or {}
    fam = dial.get("by_family") or {}
    mt = (dial.get("matched") or {}).get("hits_target") or {}
    lines = [
        *coherent_lines(dial),  # the coherent setting leads where the pick froze roles
        ("DIAL (a), full strength (lambda 1, every axis): does one direction set each held-out level? Per source "
         "level, a TOST of the mean signed deviation from each row's own goal within +-X; every source level must hit, "
         "the unsteered rows miss, snap and misaimed not hit; only where the in-between test passed (dial.hits_target)",
         f"{hit.get('answer', dial.get('note'))}; {_hits_line(hit)}"),
        (f"DIAL (b): line vs prompting at {budget}, matched damage, every axis (dial.vs_prompting; prompting KL "
         f"{vp.get('prompting_kl')}; by axis {vp.get('by_axis')})",
         f"{vp.get('answer')}: {report.fmt(vp) if 'verdict' in vp else ''}"),
    ]  # fmt: skip
    for f, block in fam.items():
        if "hits_target" in block:
            lines.append((f"DIAL (a), lambda 1, twin family {f} (dial.by_family.{f}; goal: {block.get('goal')})",
                          f"{block['hits_target'].get('answer')}; {_hits_line(block['hits_target'])}"))  # fmt: skip
    if "calls_left" in fam:
        lines.append(("DIAL (a), lambda 1: calls left or the stated number? the k-family on its rewrite twins vs its "
                      "k-cut siblings (dial.by_family.calls_left)", str(fam["calls_left"].get("answer"))))  # fmt: skip
    return [
        *lines,
        (f"DIAL (c): line vs oracle, the headroom left, at lambda 1 (dial.vs_oracle_full: {vf.get('diff', 'n/a')}, "
         "90% CI)", f"{report.fmt(vf)}, within the margin: {vf.get('within_margin')}"),
        (f"DIAL (c): line vs oracle at {budget}, matched damage (dial.vs_oracle; by axis within the margin "
         f"{vo.get('by_axis')})", f"{report.fmt(vo)}, within the margin: {vo.get('within_margin')}"),
        (f"DIAL (a@matched): the line at {budget}, matched damage, every axis (dial.matched.hits_target), beside the "
         "matched reading (explanation.matched_reading)",
         f"{mt.get('answer')}; {expl.get('matched_reading')}; {_hits_line(mt)}"),
        ("EXPLANATION, read when (a) at lambda 1 misses (explanation; the line-vs-curve verdicts below, unchanged; "
         "full strength first)", expl["reading"]),
    ]  # fmt: skip


def decision_text(a: dict[str, Any], budget: str) -> tuple[str, str]:
    """(result, verdict) lines for the decision card and the gate note: the primary pair per level, then pooled."""
    entry = a["by_budget"][budget]
    prim = entry["comparisons"].get("affine_vs_curve", {})
    levels = {h: d.get("affine_vs_curve", {}) for h, d in entry.get("per_level", {}).items()}
    result = (
        f"affine - curve at {budget}: "
        + "; ".join(f"level {h}: {report.fmt(c)} -> {c.get('label', c.get('verdict', 'n/a'))}" for h, c in levels.items())
        + f"; pooled: {report.fmt(prim)} (no correction here: exp14's Holm across rungs x models)"
    )  # fmt: skip
    full = a["by_budget"].get("full_strength", {}).get("comparisons", {}).get("affine_vs_curve")
    verdict = (
        ", ".join(f"level {h}: {c.get('label', c.get('verdict', 'n/a'))}" for h, c in levels.items())
        + f" | pooled: {prim.get('label', prim.get('verdict', 'n/a'))} ({prim.get('kl', 'n/a')} KL"
        + (f"; by axis {prim['by_axis']}" if prim.get("by_axis") else "")
        + ")"
        + (f" | full strength (lambda 1): {full.get('label', full.get('verdict'))}" if full else "")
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
    split = check_rotation(p["split"]["heldout"], s12, sdir)
    agree = s12.get("family_agreement")  # budget: cos(u_N, u_k) and its reading; a confirm takes the pick's
    if agree is None and s12.get("pick") and (Path(s12["pick"]) / "chosen_layer.json").exists():
        agree = io.read_json(Path(s12["pick"]) / "chosen_layer.json").get("family_agreement")
    table = io.read_json(sdir / "table.json")
    mg = s12.get("margin") or {}
    sesoi = analysis.sesoi_of(spec, mg)
    pc = p["positive_control"]
    if pc.get("source") not in pipeline.CONTROL_SOURCES:
        raise ValueError(f"params.positive_control.source must be one of {pipeline.CONTROL_SOURCES}, got {pc}")
    gdir_a = control_run(pc.get("run"), bool(p.get("smoke")))
    metric, axes, notes = metric_and_axes(p, s12, res, strict=spec.confirmatory)
    anchors = s12.get("anchor_kl_axes") or {p["kl_axis"]: s12["anchor_kl"]}
    budgets_ax = {ax: analysis.budgets_of(spec.kl_budgets, anchors.get(ax)) for ax in axes}
    budgets = budgets_ax[axes[0]]
    main_budget = analysis.primary(budgets, p["primary_budget"], strict=spec.confirmatory)  # raises if missing
    for ax in axes[1:]:
        analysis.primary(budgets_ax[ax], p["primary_budget"], strict=spec.confirmatory)
    kw = {
        "sesoi": sesoi,
        "margins": {float(k): v for k, v in mg.get("per_level", {}).items()},
        "in_between": {float(k): v.get("ok") for k, v in mg.get("in_between", {}).items()},
        "table": table,
        "period": p["period"],
        "n_boot": p["n_boot"],
        "seed": seed,
        "checks": True,  # oracle closes the gap at the matched damage; the in-rung sensitivity check
    }
    held = analysis.headline(analysis.subset(res, s12["heldout_levels"]), metric, table, period=p["period"])
    # confirmatory: a missing in-between test, pre-check, oracle-closes or sensitivity check blocks a result; the
    # extrapolation level (outside the training range, where the in-between test does not apply) is analysed without
    # that rule
    by_axis = {
        ax: analysis.analyse_arms(held, budgets=budgets_ax[ax], axis=ax, strict=spec.confirmatory, full=i == 0, **kw)
        for i, ax in enumerate(axes)
    }  # fmt: skip
    a = by_axis[axes[0]]
    samp_path = sdir / "sampled.json"
    samp_json = io.read_json(samp_path) if samp_path.exists() else None
    if samp_json and not samp_json.get("error") and not samp_json.get("axis"):  # an older check, with no axis
        samp_json["axis"] = s12.get("kl_axis") or pipeline.DEFAULTS["kl_axis"]  # it read the steer run's kl_axis
    sampled_by_axis = {}
    for ax, an in by_axis.items():  # the sampled verdict only on the axis the check ran on
        sampled_by_axis[ax] = analysis.sampled_override(an, samp_json, main_budget, n_boot=p["n_boot"], seed=seed,
                                                        required=bool(s12.get("sampled_required")), axis=ax)  # fmt: skip
    sampled = sampled_by_axis[axes[0]]
    ctl_axis = p["kl_axis"] if p["kl_axis"] in budgets_ax else axes[-1]
    ctl_budget = (budgets_ax.get(ctl_axis) or budgets).get(main_budget, budgets[main_budget])
    control = analysis.positive_control(
        a,
        pipeline.controls_at(
            gdir_a, ctl_budget, ctl_axis, source=pc["source"], n_boot=min(p["n_boot"], 2000), seed=seed
        ),
        gate=bool(pc.get("gate")),
    )
    ext = None
    if s12["extrap_level"] is not None:
        ext_res = analysis.headline(analysis.subset(res, [s12["extrap_level"]]), metric, table, period=p["period"])
        ext = analysis.analyse_arms(ext_res, budgets=budgets, axis=axes[0], **kw)
    for block in (*by_axis.values(), ext):
        if block is not None and pc.get("gate"):
            analysis.positive_control(block, control, gate=True)
    # the steer run's fit fallbacks (exp12 summary fallbacks: in-sample knots, plain-mean centroids) touch the curve or
    # the oracle that every gated verdict reads: shown with each block; in a confirmatory run, after the sampled check
    # and before the axes combine, each gated result (analysis.RESULTS) reads "undetermined: check missing"
    fallbacks = s12.get("fallbacks") or []
    for block in (*by_axis.values(), ext) if fallbacks else ():
        if block is not None:
            block["fallbacks"] = fallbacks
            for entry in block["by_budget"].values() if spec.confirmatory else ():
                for cmp in (entry["comparisons"], *entry.get("per_level", {}).values()):
                    for c in (cmp[n] for n in analysis.GATED if cmp.get(n, {}).get("verdict") in analysis.RESULTS):
                        c.update(verdict="undetermined: check missing", fallback_verdict=c["verdict"])
    patch = io.read_json(sdir / "patching.json")
    sufficiency = analysis.patch_sufficiency(a, patch)  # "curve better" needs the off-line part to be sufficient
    for block in (*list(by_axis.values())[1:], ext):
        if block is not None:
            analysis.patch_sufficiency(block, patch)
    agreement = analysis.combine_axes(a, by_axis[axes[1]], (axes[0], axes[1])) if len(axes) > 1 else None
    disc = s12.get("discreteness") or {}
    for block in (a, ext):  # beside every curve verdict, never gating
        if block is not None:
            analysis.label_discreteness(block, disc.get("verdict") if disc.get("status") == "ok" else None)
    loo_path = sdir / "loo_curve.json"
    loo = io.read_json(loo_path) if loo_path.exists() else {"skipped": "the steer run wrote no loo_curve.json"}
    corr = None
    if p["correction"]:  # refusal: hand-label (Rogan-Gladen) correction of the guard rates, reported beside
        try:
            cdir = pipeline.resolve_run(p["correction"], smoke=bool(p.get("smoke")))
        except FileNotFoundError:  # descriptive only: a missing measure run leaves the raw rates
            cdir = None
        ga = io.read_json(cdir / "guard_accuracy.json") if cdir and (cdir / "guard_accuracy.json").exists() else None
        corr = analysis.guard_correction(ga, samp_json, s12["heldout_levels"])
    result, verdict = decision_text(a, main_budget)
    coh = coherent_inputs(s12, res, table, sesoi, strict=spec.confirmatory, screen_from=p["screen_from"],
                          report_se=p["report_se_gate"], smoke=bool(p.get("smoke")))  # None: the action alone  # fmt: skip
    if coh and coh["notes"]:
        notes += [f"coherent setting: {x}" for x in coh["notes"]]
    if coh is not None:  # Task A fixes: the identification leg, the eval-awareness report, leave-one-scenario-out
        coh.update(task_a_inputs(sdir, s12, res, table, metric, coh, p, strict=spec.confirmatory, n_boot=p["n_boot"],
                                 seed=seed))  # fmt: skip
    dial, expl = dial_report(held, a, kw, budgets_ax, main_budget, sampled=sampled, patch_passed=sufficiency["passed"],
                             disc=disc.get("verdict") if disc.get("status") == "ok" else None,
                             strict=spec.confirmatory, min_rows=int(p["dial_min_rows"]), coherent=coh)  # fmt: skip
    m = analysis.arms_at(held, budgets[main_budget], axes[0])
    sized = sizing(held, m, sesoi, seed)
    ordr = ordering_report(p, s12, sdir, held, m, metric=metric, axis=axes[0], budget=main_budget,
                           kl_budgets=spec.kl_budgets, smoke=bool(p.get("smoke")), n_boot=p["n_boot"], seed=seed)  # fmt: skip
    try:  # descriptive (every run): never lose the verdicts over it
        sigs = signature_report(held, s12, sdir, coh, dial, table=table, metric=metric, period=p["period"],
                                n_boot=p["n_boot"], seed=seed)  # fmt: skip
    except Exception as e:
        log.warning(f"signatures failed: {type(e).__name__}: {e}")
        sigs = {"error": f"{type(e).__name__}: {e}"}
    power = power_report(s12, a, main_budget)
    ctl = controls.exp13_block(sdir, s12, held, budgets_ax, main_budget, sesoi=sesoi, margins=kw["margins"],
                               n_boot=p["n_boot"], seed=seed)  # descriptive controls  # fmt: skip
    need = sized["equivalence"]

    fr = analysis.frontier(held, axes[0])
    fig = report.frontier_figure(
        fr,
        budgets,
        axis=axes[0],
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
        axis=axes[0],
        m=m,
    )
    pages.explorer(run_dir / "explorer.html", f"{spec.model}: line or curve? ({spec.id})", data)

    at_main = a["by_budget"][main_budget]["arms"]
    task_a = {  # Task A fixes (2026-12-13): the n-transfer readings, the eval-awareness direction, orderings, signatures
        "dial": dial,
        "identification": (coh or {}).get("identify"),
        "eval_direction": ((s12.get("patch_arms") or {}).get("foreign") or {}).get("evalaware"),
        "orderings": ordr,
        "signatures": sigs,
    }
    io.write_json(
        run_dir / "summary.json",
        {
            "dial": dial,  # the headline first: does one direction set each held-out level? (analysis.dial)
            "explanation": expl,  # the line-vs-curve verdicts (heldout, unchanged) read as why it misses
            "steer_run": str(sdir),
            "split": split,  # the steer run's levels; heldout_override: the rotation (exp14 groups by it)
            "layer": int(res["layer"]),
            "sesoi": sesoi,
            "margin": s12.get("margin"),
            "positive_control": control,
            "patch_sufficiency": sufficiency,
            "k_forced": s12.get("k_forced"),  # True: no off-line PC above noise, one forced in (degenerate comparison)
            "sampled": sampled,  # on the primary axis (exp14 reads its "missing")
            "sampled_by_axis": sampled_by_axis,  # which axis the check ran on, and what each axis did
            "guard_correction": corr,
            "metric": metric,  # the headline metric
            "axes": axes,  # the damage axes, primary first
            "axis_agreement": agreement,
            "notes": notes,
            "budgets": budgets,
            "budgets_by_axis": budgets_ax,
            "primary_budget": main_budget,
            "heldout": a,  # on the primary axis, verdicts combined across axes (combine_axes)
            "heldout_axes": {ax: an for ax, an in by_axis.items() if ax != axes[0]},  # the co-primary axis's own
            "sensitivity": a["by_budget"][main_budget].get("sensitivity"),
            "full_strength": a["by_budget"].get("full_strength", {}).get("comparisons", {}).get("affine_vs_curve"),
            "loo_curve": loo,
            "magnitude": magnitude_report(a, main_budget),  # is the curve's gain the row norm? (affine_norm)
            "fit": s12.get("fit"),  # the steer run's fit rules (direction and its cosine, knots, PC space)
            "family_agreement": agree,  # budget: does u code calls left or the stated number? (None: other tasks)
            "extrapolation": ext,
            "frontier": fr,
            "anchor_kl": s12["anchor_kl"],
            "rows_for_ci_width": need,
            "underpowered": power,  # UNDERPOWERED held-out levels (in advance, from the pick) and observed
            "rows_for_superiority": sized["superiority"],
            "patching": io.read_json(sdir / "patching.json"),
            "decision": {
                "rule": spec.decision_rule,
                "coherent": (dial.get("coherent") or {}).get("verdict"),  # None: the action alone (no roles)
                "p_coherent": (dial.get("coherent") or {}).get("p_coherent"),
                # the claim line: the verdict with its relabels (S3 screen, S5 numeral), V2 labels and flags (C10)
                "claim": ((dial.get("coherent") or {}).get("claim") or {}).get("text"),
                # the n-transfer identification label (None: no n-transfer rows) and the scenario folds' verdicts
                "identification": ((dial.get("coherent") or {}).get("identification") or {}).get("label"),
                "loso": loso_verdicts(dial),
                "screen": (coh or {}).get("screen"),
                # the confirm's own V1 inputs (exp12 summary locality, its locality.json; descriptive): V1 itself is
                # dial.coherent.per_level.<h>.locality, from the same patch rows
                "locality_confirm": s12.get("locality"),
                "dial": dial["answer"],
                "explanation": expl["reading"],
                "result": result,
                "verdict": verdict,
                "confirmatory": spec.confirmatory,
            },
            "controls": ctl,  # curveline.controls: descriptive, changes no verdict
            # Task A fixes: the n-transfer readings per view (the claim's quantity label: dial.coherent.claim), the
            # eval-awareness direction (descriptive), the theory orderings and the free signatures (descriptive)
            **{k: v for k, v in task_a.items() if k != "dial"},
        },
    )
    sens = a["by_budget"][main_budget].get("sensitivity") or {}
    prim = a["by_budget"][main_budget]["comparisons"].get("affine_vs_curve", {})
    full = a["by_budget"].get("full_strength", {}).get("comparisons", {}).get("affine_vs_curve") or {}
    numbers = [
        *dial_lines(dial, expl, main_budget),  # the dial leads, then the explanation
        *task_a_lines(task_a),  # the Task A fixes' legs, where the run has them
        (f"margin (sesoi; margin from the pick: {s12.get('margin')})", f"{sesoi:.4g}"),
        ("headline metric (metric; review 6: twin = each row vs its own twin, bias = population |mean - b*| per "
         "(target, source level) cell, averaged)",
         f"{metric}" + (f"; twins: {s12.get('twins')}" if metric == "twin" else "") + (f"; {notes}" if notes else "")),
        ("damage axes, primary first (axes; a verdict needs both: axis_agreement)",
         f"{axes}; agreement {agreement}"),
        (f"in-rung sensitivity at {main_budget}: snap must read worse than the oracle (sensitivity)",
         "; ".join(f"{k}: {report.fmt(v)} ok={v.get('ok')}" for k, v in (sens.get("pooled") or {}).get("pairs", {}).items())
         + f" -> {'sensitive' if (sens.get('pooled') or {}).get('ok') else 'METRIC BLIND or check missing'}"),
        (f"{analysis.LINE_AIM_LABEL} at {main_budget} (sensitivity.pooled.line_aim; review 8)",
         "; ".join(f"{k}: {report.fmt(v)} ok={v.get('ok')}"
                   for k, v in (sens.get("pooled") or {}).get("line_aim", {}).items()) or "n/a"),
        (f"oracle closes the margin of the gap at {main_budget} (comparisons.affine_vs_curve.oracle_closes)",
         f"{report.fmt(prim.get('oracle_closes'))} ok={(prim.get('oracle_closes') or {}).get('ok')}"),
        ("full strength, lambda 1, KL unmatched (co-primary: full_strength)",
         f"{report.fmt(full)} -> {full.get('label', full.get('verdict'))}"),
        ("affine_norm vs curve beside a curve verdict (magnitude; review 7, descriptive: the norm-matched line)",
         magnitude_report(a, main_budget)["summary"]),
        ("the fit (the steer run's summary fit; review 7): direction, cosine with the median split, knots, the "
         "knots' off-line excursion vs in-sample, PC space",
         f"{(s12.get('fit') or {}).get('direction')}, cos {(s12.get('fit') or {}).get('cos_slope_median_dom')}, "
         f"{(s12.get('fit') or {}).get('curve')}, excursion {(s12.get('fit') or {}).get('excursion')}, "
         f"{(s12.get('fit') or {}).get('pc_space')}"),
        ("budget direction (review 8): the twin families' agreement cos(u_N, u_k) and its pre-stated reading; "
         "'stated number and calls made coded separately' means the write-up says u may track the stated number",
         str((agree or {}).get("reading", "n/a (not a budget run)"))),
        ("leave-one-training-level-out: the curve's relative gain over the line predicting left-out training "
         "centroids (loo_curve; descriptive)",
         f"{loo.get('relative_gain')} [{loo.get('lo')}, {loo.get('hi')}]" if "relative_gain" in loo else str(loo)),
        (f"positive control, {pc['source']} re-read at this rung's primary budget (positive_control; "
         f"{control.get('run')}; {control.get('role')})",
         f"{(control.get('tasks') or {}).get(pc['source'], {}).get('verdict')}, planted arc "
         f"{(control.get('tasks') or {}).get(pc['source'], {}).get('planted_arc')} -> "
         f"{'passed' if control['passed'] else 'not passed'}" if gdir_a else "no exp01 run (optional, review 8)"),
        ("sampled check of the first-token proxy, per damage axis (sampled_by_axis; steer run's sampled.json, its "
         "axis: the one it ran on)", "; ".join(f"{ax}: {v['note']}" for ax, v in sampled_by_axis.items())),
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
    numbers += [(f"anchor: prompting arm's KL on the {ax} axis (steer run anchor_kl_axes.{ax})", report.fmt(anchors.get(ax)))
                for ax in axes]  # fmt: skip
    for kind in ("sufficiency", "necessity"):  # sufficiency gates (beyond_random); necessity is descriptive
        pat = s12["patching"].get(kind) or {}
        numbers += [(f"patching {k} (patching.{kind}.{k}; {pat.get('role', '')})", report.fmt(v))
                    for k, v in pat.items() if isinstance(v, dict)]  # fmt: skip
    numbers += controls.note_lines(ctl, main_budget)  # the descriptive controls, after the verdicts
    (run_dir / "gate_note.md").write_text(
        report.gate_note(
            spec,
            title=f"line or curve at held-out levels ({spec.id})",
            numbers=numbers,
            figure=str(figure.name),
            outcome=f"{dial['answer']}. Explanation: {expl['reading']}. Line vs curve: {verdict}. {result}",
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
                (
                    '"Line enough" because the metric cannot see a biased line (within-level spread, or matching on a '
                    "KL that re-measures the readout).",
                    "review 6: twin / population-bias metric; snap must read worse than the oracle (else 'metric "
                    "blind'); collateral and readout KL must agree; oracle closes the margin at the matched damage.",
                ),
            ],
            extra=f"Extrapolation level {s12['extrap_level']} analysed apart: summary.json extrapolation.",
        )
    )
    log.info(f"{dial['answer']} | {expl['reading']} | {verdict} | {result}")
