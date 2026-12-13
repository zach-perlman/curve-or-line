"""exp12: generic steering. Stage "pick" chooses the layer on dev items; stage "confirm" runs every arm at it; stage
"explore" (exploratory specs, jobs/explore/) is a quick confirm at a given layer with the margins computed on the spot.

pick, first (CPU, before the model loads): the in-between precheck (pipeline.in_between_precheck: analysis.in_between
on the harvested unsteered readout per level, the same test the pick freezes in its margins). If no held-out level has
an in-between target, the pick stops there (stop_pick: chosen_layer.json with layer None and `stopped`, summary.json,
gate_note.md "no in-between target in the unsteered readout: ..."), and a confirm from it is refused (confirm_inputs);
a smoke run records the precheck and runs on (toy rows say nothing about a middle). chosen_layer.json `precheck`.
pick (params.harvest, params.geometry: run dirs or globs): at each exp11 candidate layer, fit on dev training-level rows
(the curve's span dimension by the noise rule, pipeline.curve_k) and steer dev rows to training levels with the affine
and the curve arm over the lambda grid; at the one lambda where the mean KL on the params.kl_axis rows (task prompts by
default) reaches the pick budget (pipeline.pick_budget: params.pick_kl "anchor" = the dev anchor, the prompting arm's KL
on dev rows, else 0.2 nats), efficacy = the better arm's analysis.contrast_efficacy (neutral between line and curve);
layer rule "earliest layer within rule_frac of the max of dev CV R^2 x efficacy", runner-up reported; the same rule at
params.pick_kl_secondary (0.05 nats) is reported (chosen_layer.json secondary), never used. It also freezes the margins
(analysis.margin: per held-out / extrapolation level, spec sesoi half_gap x its behaviour step to the nearest training
level on unsteered dev rows; pooled = their mean), the in-between test per held-out level (analysis.in_between), the
curve dimension k, and at the chosen layer, at params.size_kl (default: the dev anchor, the prompting arm's KL on dev
rows, pipeline.dev_anchor; without one SIZE_FALLBACK_KL = 0.2 nats), the confirm's size (pipeline.size_confirm) and
snap's neighbour per confirm target (pipeline.choose_snap, on dev rows), and each held-out level's advance TOST power
(pipeline.power_flags: UNDERPOWERED iff its margin < 2.9 predicted SEs) and the prompting arm's rungs
(pipeline.resolve_prompt_rungs). -> chosen_layer.json; the human copies the layer into the confirm TEMPLATE
(params.layer). Budget: chosen_layer.json and summary.json carry exp11's family agreement (candidates.json
family_agreement: cos(u_N, u_k) and its reading) at the chosen layer, summary.json per candidate layer too
(pipeline.agreement_at; descriptive, computed by exp11, never by the pick).

Rotation (params.split.heldout, budgets' rotation B: held out 3, 6): pick and confirm re-derive the train / held-out
masks of the same harvest (pipeline.rotate; dev / test bases, extrapolation and descriptive levels kept); the pick
checks that its exp11 run used the same levels and freezes them (chosen_layer.json split), and the confirm refuses
other held-out levels than its pick's.

confirm (params.pick, params.layer): the harvest, geometry, margins, k, size (params.n_eval null) and snap neighbours
come from the pick run's chosen_layer.json, never from globs of their own, and params.layer must equal its layer; all
are checked before the model loads. Fit on training-level rows (leakage-checked), then test rows at training levels are
steered to every held-out level (and the extrapolation level, analysed apart) by every arm in params.arms through one
hook, layer and position rule: unsteered; prompting (the task's prompt_arm, or the ladder rung the pick's prompt_rungs
maps to the target bin: the pick resolves params.prompt_rungs {from: a ladder run} and freezes it in chosen_layer.json;
a confirm spec's own mapping must match it); the headline pair in one edit form, projections from the same reference:
affine (the u-coordinate) and curve (the span [u, off-line centroid PCs], toward the spline point: curve contains line);
chord, snap (the dev-chosen neighbour), oracle (the true held-out centroid in the curve's span: a ceiling), oracle_shift
(the full-space centroid shift) and curve_shuffled (negative control); random (params.random_dirs directions, each
affine's edit along a random unit direction, run per target at the lambdas passes.calibrate keeps for the spec's KL
budgets and the anchor); with params.scope the edit-scope variants (affine / curve / oracle at layers L..L+4 x the last
3 tokens) and with params.source the source-token variants. Readouts, error against the behaviour of real items at the
target level, KL on the task rows and on neutral prompts, top-1 accuracy on params.qa_items held-out QA prompts
(tasks/qa.py); the patch test on every eval row (passes.patching: off-line swap on top of the affine edit against
norm-matched random steps; beyond_random above params.patch_floor, default half the pooled margin). Then the
Spokes-style discreteness test on DEV rows in the model's own dtype (pipeline.discreteness_dev; its failure is recorded,
never fatal). summary.json finite_readouts: the share of rows with a finite readout per condition (usable iff its min >=
0.99).

Metric: the confirm also reads each eval row's TWIN at every target when the headline metric is "twin" (budget, lists:
frontier.npz twin [targets, rows], twin_target; summary twins: the share of rows with one), adds the misaimed arm
(affine aimed at the snap neighbour: exp13's in-rung sensitivity check), measures collateral KL (params.collateral:
per-token KL over teacher-forced unsteered replies on task, neutral and QA rows; frontier.npz kl_coll_task /
kl_coll_neutral / kl_coll_qa; summary collateral: rows, tokens and the suffix tokens it cost) with the prompting arm's
anchor on every axis (summary anchor_kl_axes), and runs the leave-one-training-level-out curve test on the fit rows
(loo_curve.json; analysis.loo_curve, descriptive). The pick's sizing and snap choice score dev rows by the same headline
metric (pipeline.dev_eval scored).

Fit: every fit follows params direction (default "slope", the least-squares slope of the centroids on the level;
"median_dom" the median split, its cosine with the slope in summary fit), curve_fit (default "crossfit": the curve's
knots from one cluster half projected on the other half's basis; "insample"), pc_space ("raw"; "spike_whitened": the
off-line PCs chosen after the neutral-reads spike whitener), fit_fe / fit_nuisance (base or stratum fixed effects and
nuisance covariates out of the centroids); pipeline.fit_kw. Where bases span levels (twinned budgets and lists) the rows
steered are whole bases. Pick and confirm are two-fold cross-fitted by unit (pipeline.crossfit; the base where bases
span levels, else the bootstrap cluster, as for confidence and refusal items at one level each): each half of the
steered units is scored by arms fitted on every other training row of the pool (the pick: dev rows; the confirm:
params.fit_on), the other half's included, its own units left out (pipeline.fit_mask_without); summary crossfit gives
the sizes per fold and summary leakage_check the check that no evaluated row or unit is in its fold's fit
(pipeline.crossfit_leakage; a confirmatory confirm raises on a failure); the reported fit (summary fit, loo_curve,
discreteness) is fold 0's. Summary fallbacks lists every fit rule the confirm's fits and oracle targets fell back from
(pipeline.note_fallback: in-sample knots, plain-mean centroids), which a confirmatory exp13 reads; fallbacks_descriptive
the descriptive steps' own. The confirm adds affine_norm (params.affine_norm: affine, then each row's norm scaled toward
the target level's; exp13 reads "curve's gain is magnitude" off it), and a twinned harvest's twins are read off its own
rows (twin_values).

Patch test and sampled check: the patch test is scored by the headline metric (patching.json metric; twin: each patch
row's own twins, bias: the population bias), the per-row metric beside it (patching.json sufficiency_row, never gating);
the sampled check reads affine and curve at the PRIMARY damage axis's anchor (collateral where measured:
pipeline.sampled_axis) and records the axis, budget and lambdas it read (sampled.json axis, budget_name, lams) and its
draws (cost; the task axis would add 2H draws on 1 + 3H, over the +30% cap, so it is not drawn), since exp13 applies its
verdict on that axis only. frontier.npz family (each eval row's twin family) and, for the budget's k-family, sibling
[targets, rows] / sibling_target: each k-cut row's sibling read off the harvest (the same base, N kept, cut to the
target; summary siblings: the share found), which exp13's dial scores the k-family against beside its rewrite twins.

Controls (descriptive except the prompting arm's aim). The pick aims the prompting arm by the readout the dial scores,
on dev rows: the budget note's phrasing among budget.ARM_NOTES (pipeline.aim_phrasing, params prompt_phrasing "pick";
the confirm takes chosen_layer.json's) and a ladder rule's rung per held-out bin (pipeline.aim_rungs, params.prompt_aim
"readout"; the ladder's own mapping kept as by_ladder); and reports read vs write directions at the chosen layer
(pipeline.read_write: cos(u, the readout's unembedding contrast) and ridge probes). The confirm adds the random_pc arm
(params.random_pc_dirs; steer.RANDOM_PC), the patch test's inside_pc8 null, and the passes of curveline.descriptive:
steered generation for budgets (steered_generation.json) and the confidence -> refusal cross-talk (crosstalk.json,
first-token p_refuse only); exp13 reads them (curveline.controls).

The coherent setting (params.companions, read at the anchor the harvest shares; contract C2). Pick: the roles come
from params.screen_from (a screen run's summary.json `screen`, contract C3: report_choice, modulator {used, kept},
rung_type; or params.roles, explore and tests) and are frozen in chosen_layer.json roles {action, report, modulator,
descriptive, companions, gating, screen}; a screen that dropped the rung (rung_type "drop") stops the pick before the
model loads. The gating companions (the report, the kept modulator values) take the same affine and curve edits on
the same dev rows, and the layer rule reads, per arm, the MINIMUM over the gating views of contrast efficacy (pick.json
per_layer efficacy_min and efficacy_by_readout), then the better arm. margin.by_readout freezes every view's margins
and in-between test (pipeline.view_margins). Confirm: the pick's roles and companions (a spec's own companions must
match; screen_from / roles refused); frontier.npz companions, value@k / mass@k / error@k [C, n] (nan outside
passes.COMPANION_ARMS), value0@k [n], twin@k [T, n] (twin metric), heldout_real(@k) / _level / _cluster / _row [m]
(test rows at the held-out levels) and the arms affine@anchor / oracle@anchor (params.anchor_arms; on with
companions); table.json by_readout (every view's behaviour table); summary.json roles, companions (names and cost).

Anchor locality, necessity and foreign controls (FINAL_PROMPTS A.3 S5 / S6 / V1 / V2, B.3 S7 / V1 / V2, B.4 C10; off
unless set). params.patch (twin_patch / set_patch): the pick runs the patch on dev training-level rows toward their
donors at every layer it considers, in the action and every gating view (pipeline.locality: the 90% CI of the mean
signed deviation from the donor's own readout inside the view's frozen margin, per source level for twins; set_patch
also pooled over donor levels), and its layer rule reads only the layers where every view hits at every held-out level
(pick.json per_layer locality; chosen_layer.json locality); none: chosen_layer.json layer None and `stopped` "edit
too local (anchor): ..." (stop_local), and a confirm from it is refused. The confirm runs the patch as an arm in every
view (frontier.npz arm twin_patch / set_patch, patch_goal and patch_goal@k [C, n]: the donor's own readout) and writes
locality.json (V1's inputs at the chosen layer, descriptive). params.ablate adds arm "ablate" (necessity, V2);
params.foreign one arm per name (numeral, outconf: the line's schedule along a direction fitted on its own control rows
only, its lambdas also bracketing the line's KL at lambda 1 per target). summary.json patch_arms: their pairs, donors,
memory estimate (memory.patch_bytes), ablation rows and foreign fits. Donor-only rows (set_patch's set M) and
kind-"rows" control rows are set aside from the harvest before the precheck, the pick and the confirm
(pipeline.set_aside), as in exp11.

Task A fixes (2026-12-13; off unless set, so older specs run as before). params.transfer: the n-transfer rows (n = 40
records) are set aside like control rows; the confirm applies the line's lambda-1 edit toward each held-out k* to them
in every view and writes transfer.npz with each row's rate- and count-matched twins (pipeline.transfer_pass; exp13's
identification leg). params.loso: the line, snap and misaimed arms refitted per meta.scenario without it, run at lambda
1 as "<arm>@loso" in every view (pipeline.loso_patches; frontier.npz scenario, heldout_real_scenario; summary
patch_arms.loso with its leakage check). params.foreign evalaware (the preset: the eval-cue pairs' eval - live
difference of means, arm false: fitted, never steered along); every foreign direction gets patch_arms.foreign.<name>
.edit_projection (the line's lambda-1 edit along it). params.geometry_signatures ("auto": where bases span levels):
geometry_signatures.json (S4 off-chord distances by k and n, S5 k = 0 off the spline, bending by n). The pick records
chosen_layer.json aside_filters, and a confirm that would set aside other rows is refused.

Writes self_test.json and, for pick: chosen_layer.json, pick.json, layer_rule.html/.json, summary.json; for confirm /
explore: frontier.npz (all conditions x rows), per_item.jsonl, neutral_kl.jsonl, table.json, patching.json,
loo_curve.json, examples.jsonl + examples.html (fixed-seed rows, chosen before any result), summary.json, then
discreteness.json. A refusal run with the sampled check is LOCAL_ONLY (sampled.json holds completions); its numbers go
beside the run dir (run.numbers_dir, pulled by scripts/box.sh): sampled.json without the completions and copies of
NUMBER_FILES.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, controls, descriptive, io, models, pages, passes, pipeline, plotting, report
from curveline.run import JobSpec, export_numbers, get_logger, mark_local_only, write_numbers
from curveline.tasks.base import read_items

# geometry_signatures: the free S4 / S5 / bending signatures (pipeline.geometry_signatures; descriptive, CPU) after
# the confirm: "auto" = where the eval bases span levels (twinned designs: budget, lists, task A), true / false forced
DEFAULTS = {"stage": "pick", "harvest": None, "geometry": None, "layer": None, "pick": None,
            "geometry_signatures": "auto"}  # fmt: skip
SIZE_FALLBACK_KL = pipeline.PICK_FALLBACK_KL  # nats: sizing and snap budget without a dev anchor
SCREEN_DROP = "drop"  # the screen's rung_type that drops a rung (contract C3): the pick stops before steering
STAGES = ("pick", "confirm", "explore")
NUMBER_FILES = ("summary.json", "table.json", "patching.json", "per_item.jsonl", "neutral_kl.jsonl", "frontier.npz",
                "discreteness.json", "self_test.json", "transfer.npz",
                "geometry_signatures.json")  # a LOCAL_ONLY confirm's completion-free files  # fmt: skip


def confirm_inputs(p: dict) -> dict[str, Any]:
    """{harvest, geometry, pick, margin, n_eval, snap, k_pca, k_forced, sampled_margin, prompt_rungs, power} of a
    confirm stage, from the pick run's chosen_layer.json (the margin, confirm size, snap neighbours, prompting rungs and
    advance TOST power it froze; prompt_rungs: the pick's mapping, else the spec's own); raises before any model loads
    if params.layer is unset or differs from the pick's, if params.split.heldout gives other held-out levels than the
    pick froze (chosen_layer.json split; a pick without one: the harvest's own), if params name a harvest or geometry,
    if params.n_eval is null
    and the pick froze none, or if params.prompt_rungs is a rule or differs from the pick's mapping. prompt_phrasing:
    the pick's (chosen_layer.json prompt_phrasing.value; 0, the default note, from a pick that froze none); a spec's
    own int must match it. roles and companions: the pick's (chosen_layer.json roles; the coherent setting); a spec's
    own params.companions must equal them, params.screen_from and params.roles are refused."""
    stopped = pick_stopped(p)
    if stopped:
        when = "" if stopped.startswith(pipeline.EDIT_TOO_LOCAL) else " before steering"  # the locality gate: after
        raise ValueError(f"the pick run stopped{when}, so no confirm runs: {stopped}")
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
    fz, rot = chosen.get("split") or {}, (p.get("split") or {}).get("heldout")
    if rot is not None or fz.get("heldout_override") is not None:  # else both the harvest's own
        want = pipeline.rotated_levels(Path(chosen["harvest"]), rot)
        frozen = fz.get("heldout_levels") or pipeline.rotated_levels(Path(chosen["harvest"]), None)
        if [float(x) for x in frozen] != want:
            raise ValueError(f"params.split.heldout gives held-out levels {want}, but {pdir}/chosen_layer.json froze "
                             f"{frozen}: a confirm keeps its pick's rotation")  # fmt: skip
    if p["n_eval"] is None and chosen.get("n_eval") is None:
        raise ValueError(f"params.n_eval is null but {pdir}/chosen_layer.json froze no n_eval")
    if isinstance(p["prompt_rungs"], dict) and "from" in p["prompt_rungs"]:
        raise ValueError("confirm takes params.prompt_rungs from the pick (chosen_layer.json), not a rule of its own")
    rungs = (chosen.get("prompt_rungs") or {}).get("mapping")
    own = None if p["prompt_rungs"] is None else {str(k): v for k, v in p["prompt_rungs"].items()}
    if rungs is not None and own is not None and own != rungs:
        raise ValueError(f"params.prompt_rungs {own} differs from {pdir}/chosen_layer.json prompt_rungs {rungs}")
    phr = (chosen.get("prompt_phrasing") or {}).get("value")  # the pick's phrasing (None: no phrasings)
    if p["prompt_phrasing"] != "pick" and phr is not None and int(p["prompt_phrasing"]) != int(phr):
        raise ValueError(f"params.prompt_phrasing {p['prompt_phrasing']} differs from {pdir}/chosen_layer.json "
                         f"prompt_phrasing {phr}")  # fmt: skip
    phrasing = phr if phr is not None else 0 if p["prompt_phrasing"] == "pick" else int(p["prompt_phrasing"])
    proxy = p["readout"] in pipeline.PROXY_READOUTS and (p["sampled"] or {}).get("target_field")
    if proxy and not chosen.get("sampled_margin"):
        raise ValueError(f"params.sampled.target_field is set but {pdir}/chosen_layer.json froze no sampled_margin: "
                         "the pick spec needs params.sampled.target_field too")  # fmt: skip
    roles = chosen.get("roles")
    if p["screen_from"] or p["roles"]:
        raise ValueError(
            "confirm takes the roles from the pick (chosen_layer.json roles), not params.screen_from / roles"
        )
    aside = chosen.get("aside_filters")  # a pick that recorded them: the confirm sets aside the same rows
    if aside is not None and io.dumps(aside) != io.dumps(pipeline.aside_filters(p)):
        raise ValueError(f"the confirm sets aside the rows {pipeline.aside_filters(p)} but its pick ({pdir}) set aside "
                         f"{aside}: give the pick the same params.patch / foreign / transfer, so no row the confirm "
                         "sets aside was in the pick's fits")  # fmt: skip
    frozen = list((roles or {}).get("companions") or [])
    if p["companions"] and list(p["companions"]) != frozen:
        raise ValueError(f"params.companions {list(p['companions'])} differ from the companions the pick froze "
                         f"({pdir}/chosen_layer.json roles: {frozen})")  # fmt: skip
    return {"harvest": Path(chosen["harvest"]), "geometry": Path(chosen["geometry"]), "pick": pdir,
            "margin": chosen.get("margin"), "n_eval": chosen.get("n_eval"), "snap": chosen.get("snap"),
            "k_pca": chosen.get("k_pca"), "k_forced": chosen.get("k_forced"),
            "sampled_margin": chosen.get("sampled_margin"), "prompt_rungs": rungs if rungs is not None else own,
            "power": chosen.get("power"), "prompt_phrasing": phrasing, "roles": roles, "companions": frozen}  # fmt: skip


def pick_stopped(p: dict) -> str | None:
    """The `stopped` note of the pick run params.pick names (its chosen_layer.json: the in-between precheck found no
    in-between target), else None (no pick named or found yet: confirm_inputs reports that itself)."""
    if not p["pick"]:
        return None
    try:
        pdir = pipeline.resolve_run(p["pick"], smoke=bool(p.get("smoke")))
    except FileNotFoundError:
        return None
    f = pdir / "chosen_layer.json"
    return io.read_json(f).get("stopped") if f.exists() else None


def pick_inputs(p: dict) -> dict[str, Path]:
    """{harvest, geometry} of a pick stage: each glob resolves to its own newest finished run, so they are checked to
    belong together: candidates.json's `harvest` (written by the exp11 run) must be the harvest used here, and its
    held-out levels (candidates.json split; an exp11 run without one: the harvest's own) those of this pick's rotation
    (params.split.heldout); raises before any model loads."""
    smoke = bool(p.get("smoke"))
    hdir, gdir = pipeline.resolve_run(p["harvest"], smoke), pipeline.resolve_run(p["geometry"], smoke)
    cand = io.read_json(gdir / "candidates.json")
    named = cand.get("harvest")
    if named is None or Path(named).resolve() != Path(hdir).resolve():
        raise ValueError(
            f"{gdir}/candidates.json was computed on harvest {named}, but params.harvest resolves to {hdir}: point "
            "params.harvest and params.geometry at runs that belong together"
        )
    cs, rot = cand.get("split") or {}, (p.get("split") or {}).get("heldout")
    if rot is not None or cs.get("heldout_override") is not None:  # else both the harvest's own
        want = pipeline.rotated_levels(hdir, rot)
        got = cs.get("heldout_levels") or pipeline.rotated_levels(hdir, None)
        if [float(x) for x in got] != want:
            raise ValueError(f"{gdir} chose its candidate layers with held-out levels {got}, this pick holds out {want} "
                             "(params.split.heldout): point params.geometry at the exp11 run of the same rotation")  # fmt: skip
    return {"harvest": hdir, "geometry": gdir}


def finite_readouts(res: dict, by_design: tuple[str, ...] = ()) -> dict:
    """Share of rows with a finite readout per condition ("arm|lam|target") and the minimum over conditions;
    `by_design`: arms whose rows without an edit read nan on purpose (a patch arm's rows without a donor at a target),
    left out of the minimum (their shares are still listed)."""
    share = {
        f"{a}|{lam:g}|{t:g}": float(np.isfinite(v).mean())
        for a, lam, t, v in zip(res["arm"], res["lam"], res["target"], res["value"], strict=True)
    }
    kept = [v for k, v in share.items() if k.split("|", 1)[0] not in by_design]
    return {"min": min(kept, default=math.nan), "per_condition": share,
            **({"by_design": list(by_design)} if by_design else {})}  # fmt: skip


def stop_pick(
    spec: JobSpec,
    p: dict,
    inputs: dict[str, Any],
    h: pipeline.Harvest,
    pre: dict,
    run_dir: Path,
    outcome: str | None = None,
) -> None:
    """The pick stops before steering (pipeline.in_between_precheck found no held-out level with an in-between target
    in the harvested unsteered readout; or `outcome`: the screen dropped the rung, pre["roles"] its roles):
    chosen_layer.json with layer None and `stopped` (the note; confirm_inputs refuses a confirm from it), summary.json
    and gate_note.md with the precheck per level. No model is loaded."""
    rec = {"stage": "pick", "readout": p["readout"], "stopped": pre["note"], "precheck": pre, "layer": None,
           "harvest": str(inputs["harvest"]), "geometry": str(inputs["geometry"]),
           "split": pipeline.split_record(h.split), **({"roles": pre["roles"]} if pre.get("roles") else {})}  # fmt: skip
    io.write_json(run_dir / "chosen_layer.json", rec)
    io.write_json(run_dir / "summary.json", {**rec, "chosen_layer": None})
    numbers = [(f"in-between test, held-out level {k:g} (precheck.in_between.{k:g})",
                f"ok {v.get('ok')}" + (f", steps {v['steps']}, threshold {v['threshold']:.3g}" if v.get("steps") else
                                       f" ({v.get('note')})")) for k, v in pre["in_between"].items()]  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title=f"{spec.id}: stopped before steering", numbers=numbers, figure="none (no steering ran)",
        outcome=outcome or f"STOPPED: {pre['note']}. No layer is chosen and no confirm runs; the rung reads "
                           "\"switch-like: no in-between target\" for this readout.",
        dumbest=[("The harvest's levels are too coarse or too few rows per level to show a middle.",
                  "summary.json precheck.in_between per level: rows and steps; harvest summary per_level."),
                 ("The readout, not the behaviour, is flat (phrase coverage, a first token that misses).",
                  "compare the measured target (levels.measured_value) per level with the readout's."),
                 ("A rotation or split mistake put the wrong levels in the bracket.",
                  "summary.json split: train and held-out levels as the harvest froze them.")]))  # fmt: skip
    get_logger("exp12_steer").warning(f"pick stopped before steering: {pre['note']}")


def stop_local(
    spec: JobSpec, p: dict, hdir: Path, gdir: Path, h: pipeline.Harvest, out: dict, pre: dict | None, run_dir: Path
) -> None:
    """The pick stops after steering: the locality gate (params.patch; pipeline.locality, A.3 S6 / B.3 S7) passed at
    no layer. chosen_layer.json with layer None and `stopped` ("edit too local (anchor): ..."; confirm_inputs refuses a
    confirm from it), the locality per layer, the frozen margins and roles; pick.json, summary.json and gate_note.md."""
    loc = {str(k): v["locality"] for k, v in out["per_layer"].items()}
    rec = {"stage": "pick", "readout": p["readout"], "stopped": out["stopped"], "layer": None, "harvest": str(hdir),
           "geometry": str(gdir), "split": pipeline.split_record(h.split), "margin": out["margin"], "precheck": pre,
           "locality": loc, "rule": out["rule"], **({"roles": out["roles"]} if "roles" in out else {})}  # fmt: skip
    io.write_json(run_dir / "chosen_layer.json", rec)
    io.write_json(run_dir / "pick.json", out)
    io.write_json(run_dir / "summary.json", {**rec, "chosen_layer": None, "per_layer": out["per_layer"],
                                             "fallbacks": []})  # fmt: skip
    numbers = [(f"locality at layer {k} (locality.{k}.views.<view>.per_level)",
                ", ".join(f"{view}: {'pass' if v['passed'] else 'miss'}" for view, v in x["views"].items())
                or str(x.get("note"))) for k, x in loc.items()]  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title=f"{spec.id}: {pipeline.EDIT_TOO_LOCAL}", numbers=numbers, figure="none (no layer chosen)",
        outcome=f"STOPPED: {out['stopped']}. No layer is chosen and no confirm runs; a decision-position variant is "
                "exploratory only.",
        dumbest=[("The donors are not the rows they should be (wrong record, format or level).",
                  "pick.json per_layer.<layer>.locality: n_pairs; the harvest's meta.record / meta.format per row."),
                 ("The margins are too tight for the dev rows' noise (too few pairs per source level).",
                  "locality.<layer>.views.<view>.per_level.<h>.per_source: n, ci90 against the margin."),
                 ("The patched rows' readouts were read on the wrong format.",
                  "the view names in locality against roles.gating; the donor's own value (patch goal).")]))  # fmt: skip
    get_logger("exp12_steer").warning(f"pick stopped after steering: {out['stopped']}")


def run_pick(
    ctx: pipeline.Ctx,
    hdir: Path,
    gdir: Path,
    run_dir: Path,
    spec: JobSpec,
    pre: dict | None = None,
    roles: dict | None = None,
) -> None:
    cand = io.read_json(gdir / "candidates.json")
    h = pipeline.load_harvest(hdir, layers=cand["layers"], heldout=ctx.p["split"]["heldout"])  # the rotation's levels
    h, aside = pipeline.set_aside(h, ctx.items, ctx.p)  # donor-only and control rows: never in the pick's fits
    io.write_json(run_dir / "self_test.json", passes.self_test(ctx.model, ctx.tok, h.rows, h.layers[0]))
    rungs = pipeline.resolve_prompt_rungs(ctx, h)  # before the pick: its dev anchor needs the prompting arm
    phrasing = pipeline.aim_phrasing(ctx, h)  # the budget note's phrasing, on dev rows, before the anchor
    out = pipeline.pick(
        ctx, h, {int(k): v for k, v in cand["r2"].items()}, margin_factor=spec.sesoi.get("half_gap", 0.5), roles=roles,
        aside=aside,
    )  # fmt: skip
    if out.get("stopped"):  # the locality gate: no layer where the patch lands every gating view
        stop_local(spec, ctx.p, hdir, gdir, h, out, pre, run_dir)
        return
    rule = out["rule"]
    anchor = out["pick_kl"]["dev_anchor"]  # computed once, by the pick budget
    if ctx.p["size_kl"] is not None:
        kl, how = float(ctx.p["size_kl"]), "params.size_kl"
    elif anchor is not None:
        kl, how = anchor["mean"], "dev anchor (the prompting arm's KL on dev rows)"
    else:
        kl, how = SIZE_FALLBACK_KL, f"fallback {SIZE_FALLBACK_KL:g} nats (no dev anchor)"
    size = pipeline.size_confirm(ctx, h, rule["layer"], kl=kl, margin_value=out["margin"]["value"])
    snap = pipeline.choose_snap(ctx, h, rule["layer"], kl=kl)
    power = pipeline.power_flags(size, out["margin"])  # UNDERPOWERED held-out levels, in advance
    out.update(sizing=size, snap=snap, size_kl={"value": kl, "how": how, "dev_anchor": anchor}, power=power)
    k = pipeline.curve_k(ctx, h, rule["layer"])
    try:  # descriptive: u vs the readout's own direction and ridge probes (dev rows); never fatal
        rw = pipeline.read_write(ctx, h, rule["layer"])
    except Exception as e:
        get_logger("exp12_steer").warning(f"read_write failed: {type(e).__name__}: {e}")
        rw = {"error": f"{type(e).__name__}: {e}"}
    sampled_mg = pipeline.sampled_margin(ctx, h, spec.sesoi.get("half_gap", 0.5))  # sampled-check margins, dev rows
    agree = cand.get("family_agreement")  # budget: exp11's cos(u_N, u_k) and its reading
    agree_at = pipeline.agreement_at(agree, rule["layer"])
    agree_summary = None if agree is None else {"chosen": agree_at, "per_layer": agree["layers"], "rule": agree["rule"]}
    chosen_locality: dict = {}
    if "locality" in rule:
        at = out["per_layer"][rule["layer"]]["locality"]
        chosen_locality = {"locality": {**at, "passed_layers": rule["locality"]["passed_layers"]}}
    io.write_json(
        run_dir / "chosen_layer.json",
        {
            "layer": rule["layer"],
            "runner_up": rule["runner_up"],  # the next-best layer by the same score (a sensitivity check)
            "how": rule["how"],
            "rule": spec.layer_rule,
            "pick_kl": {k: v for k, v in out["pick_kl"].items() if k != "dev_anchor"},  # the rule's KL
            "secondary": out["secondary"],  # the rule at 0.05 nats: reported, never used
            "harvest": str(hdir),
            "geometry": str(gdir),
            "split": pipeline.split_record(h.split),  # the levels (rotation) frozen; the confirm checks them
            "margin": out["margin"],  # frozen before any confirm: margins per level, pooled value, in-between test
            "precheck": pre,  # the in-between precheck before steering (passed, or a smoke run that ran on)
            "k_pca": k["k"],  # the curve's span dimension (u included), by the noise rule on dev rows
            "k_forced": bool(k.get("k_forced")),  # no off-line PC above noise: one forced in, a degenerate comparison
            "k_rule": k,
            "n_eval": size["n_eval"],  # rows for 80% power on the dev difference, in [params.n_eval, all test rows]
            "deff": size["deff"],  # the dev clusters' design effect the size includes
            "sizing": size,
            "power": power,  # per held-out level, margin < 2.9 predicted SEs = UNDERPOWERED (reported)
            "size_kl": out["size_kl"],  # the budget sizing and snap used: the dev anchor, else 0.2 nats
            "snap": snap,  # snap's neighbour per confirm target, chosen on dev rows
            "sampled_margin": sampled_mg,  # first-token proxies: the sampled-unit margins on dev rows (else None)
            "prompt_rungs": rungs,  # natural-variation rungs: the prompting arm's ladder rung per held-out bin
            "prompt_phrasing": phrasing,  # the prompting arm's phrasing (budget), chosen on dev rows
            "family_agreement": agree_at,  # budget: exp11's at this layer, with its pre-stated reading
            "read_write": rw,  # cos(u, the readout's unembedding contrast; ridge probes), descriptive
            # the coherent setting: {action, report, modulator, descriptive, companions, gating, screen} (C2, C3)
            **({"roles": out["roles"]} if "roles" in out else {}),
            # params.patch: the locality gate at the chosen layer (per view and held-out level) and the passing layers
            **chosen_locality,
            # the Item filters of the rows this pick set aside (donor-only, foreign-control, n-transfer rows): the
            # confirm must set aside the same rows (confirm_inputs), so none of them was in the pick's fits
            "aside_filters": pipeline.aside_filters(ctx.p),
        },
    )
    io.write_json(run_dir / "pick.json", out)
    layers = sorted(out["per_layer"])
    fig = plotting.frame(
        "Which layer does the pre-registered rule pick?",
        x="layer",
        y="score / R^2 / efficacy",
        subtitle=f"{spec.model} | {out['n_rows']} dev rows | better of affine / curve at KL "
        f"{out['pick_kl']['value']:.3g} ({out['pick_kl']['how']})",
        note="pick.json; chosen = earliest layer within rule_frac of the max score",
    )
    for name, ys in (
        ("R^2 x efficacy", [rule["score"][k] for k in layers]),
        ("dev CV R^2", [rule["r2"][k] for k in layers]),
        ("efficacy (better arm)", [out["per_layer"][k]["efficacy"] for k in layers]),
        ("affine efficacy", [out["per_layer"][k]["efficacy_affine"] for k in layers]),
        ("curve efficacy", [out["per_layer"][k]["efficacy_curve"] for k in layers]),
    ):
        fig.add_scatter(x=layers, y=ys, name=name, mode="lines+markers")
    plotting.save(fig, run_dir / "layer_rule")
    io.write_json(
        run_dir / "summary.json",
        {
            "stage": "pick",
            "readout": ctx.p["readout"],
            "gate_b": ctx.p.get("gate_b"),
            "chosen_layer": rule["layer"],
            "runner_up": rule["runner_up"],
            "how": rule["how"],
            "pick_kl": out["pick_kl"],
            "secondary": out["secondary"],
            "k_pca": k,
            "per_layer": out["per_layer"],
            "n_rows": out["n_rows"],
            "crossfit": out.get("crossfit"),  # the dev fit and evaluation sizes per fold
            "margin": out["margin"],
            "precheck": pre,
            "n_eval": size["n_eval"],
            "sizing": size,
            "power": power,
            "size_kl": out["size_kl"],
            "snap": snap,
            "prompt_rungs": rungs,
            "prompt_phrasing": phrasing,
            "read_write": rw,
            "harvest": str(hdir),
            "geometry": str(gdir),
            "split": pipeline.split_record(h.split),
            "family_agreement": agree_summary,  # budget: chosen and candidate layers (None: other tasks)
            "fallbacks": ctx.fallbacks,  # every fit rule that fell back in the pick (pipeline.note_fallback)
            **({"roles": out["roles"]} if "roles" in out else {}),
        },
    )


def run_confirm(
    ctx: pipeline.Ctx, inputs: dict[str, Any], run_dir: Path, task: str, floor: float, budgets: list[float]
) -> None:
    p, log = ctx.p, get_logger("exp12_steer")
    hdir, gdir, pdir = inputs["harvest"], inputs["geometry"], inputs["pick"]
    layer = int(p["layer"])
    scope = [layer + j for j in range(int(p["scope"].get("layers", 5)))] if p["scope"] else []
    have = set(io.read_json(hdir / "harvest.json")["layers"])
    h = pipeline.load_harvest(hdir, layers=sorted(ly for ly in {layer, *scope} if ly in have),
                              heldout=p["split"]["heldout"])  # the pick's rotation (checked: confirm_inputs)  # fmt: skip
    h, aside = pipeline.set_aside(h, ctx.items, p)  # donor-only and control rows: donors and foreign fits only
    pipeline.resolve_prompt_rungs(ctx, h)  # the pick's mapping (confirm); explore may resolve a rule here
    if p["prompt_phrasing"] == "pick":  # explore only (a confirm takes the pick's): chosen here on dev rows
        pipeline.aim_phrasing(ctx, h)
    io.write_json(run_dir / "self_test.json", passes.self_test(ctx.model, ctx.tok, h.rows, layer))
    if inputs.get("margin") is None:  # explore: the margins and k from this harvest's dev rows, here
        fr = pipeline.margin(h.values[p["readout"]][h.split["dev"] & h.split["train"]],
                             h.levels[h.split["dev"] & h.split["train"]], h.split["train_levels"], 0.5, p["target"],
                             [*h.split["heldout_levels"], *([h.split["extrap_level"]] if h.split["extrap_level"] is not None else [])])  # fmt: skip
        fr["in_between"] = pipeline.in_between(h.values[p["readout"]], h.levels, pipeline.units(ctx, h.rows)["cluster"],
                                               h.split["train_levels"], h.split["heldout_levels"], p["target"])  # fmt: skip
        if inputs.get("roles") is not None:  # every view's margins, here (explore: no pick froze them)
            tg = [
                *h.split["heldout_levels"],
                *([h.split["extrap_level"]] if h.split["extrap_level"] is not None else []),
            ]
            fr["by_readout"] = pipeline.view_margins(ctx, h, fr, 0.5, tg, inputs["roles"]["companions"])
        inputs["margin"] = fr
        floor = pipeline.patch_floor(p, fr["value"])
    out = pipeline.confirm(ctx, h, layer, task, floor=floor, budgets=budgets, snap=inputs["snap"],
                           roles=inputs.get("roles"), aside=aside)  # fmt: skip
    res, rows = out["res"], out["rows"]
    pcfg = pipeline.patch_cfg(p)
    loc = None
    if pcfg is not None:  # V1's inputs at the chosen layer, from the patch arm's own conditions (descriptive)
        views = [None, *pipeline.gating_views(inputs.get("roles"))]
        loc = pipeline.locality_from_res(ctx, res, inputs["margin"], views, out["heldout_levels"], pcfg)
        io.write_json(run_dir / "locality.json", loc)
    pipeline.save_eval(run_dir / "frontier.npz", res)
    if out.get("transfer") is not None:  # the identification leg's n-transfer rows (exp13 reads it)
        io.save_npz(run_dir / "transfer.npz", **{k: np.asarray(v) for k, v in out["transfer"].items()})
    table = out["table"] if out["companions"] is None else {**out["table"], "by_readout": out["tables"]}
    io.write_json(run_dir / "table.json", table)
    io.write_json(run_dir / "patching.json", out["patching"])
    loo = loo_curve(ctx, h, layer, out["fit"], out["fit_mask"])
    io.write_json(run_dir / "loo_curve.json", loo)
    geo = geometry_signatures(ctx, h, aside, layer, out, run_dir)
    tw = {float(t): k for k, t in enumerate(res.get("twin_target", []))}  # each row's twin per target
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
                "error": float(res["error"][c, i]),  # the per-row metric, a secondary
                "kl_task": float(res["kl_task"][c, i]),
                **({"twin": float(res["twin"][tw[float(res["target"][c])], i])} if tw else {}),
                **({"kl_coll_task": float(res["kl_coll_task"][c, i])} if "kl_coll_task" in res else {}),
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
    arms_block: dict[str, Any] = {}
    if out.get("patch_arms"):
        brief = None if loc is None else {"passed": loc["passed"], "arm": loc["arm"], "file": "locality.json"}
        arms_block = {"patch_arms": out["patch_arms"], "locality": brief}
    summary = {
        "stage": p["stage"],
        "readout": p["readout"],
        "gate_b": p.get("gate_b"),
        "confirmatory": bool(p.get("confirmatory_spec")),
        "sampled_required": bool(p["sampled"]),  # exp13: without a usable sampled.json the proxy verdicts cannot stand
        "layer": layer,
        "task": task,
        "harvest": str(hdir),
        "geometry": str(gdir) if gdir else None,
        "pick": str(pdir) if pdir else None,
        "n_fit_rows": out["n_fit"],  # fold 0's fit (crossfit has every fold's)
        "crossfit": out["crossfit"],  # two-fold cross-fitting by unit, fit and evaluation sizes per fold
        "n_eval_rows": len(rows),
        "n_eval_templates": len(set(res["template"])),
        "targets": out["targets"],
        "heldout_levels": out["heldout_levels"],
        "extrap_level": out["extrap_level"],
        "split": pipeline.split_record(h.split),  # the levels; heldout_override: the rotation (exp13, exp14)
        "anchor_kl": out["anchor_kl"],
        "anchor_kl_axes": out["anchor_kl_axes"],  # the prompting arm's KL on every axis (exp13's anchors)
        "metric": out["metric"],  # the headline metric exp13 scores by
        "twins": out["twins"],
        "siblings": out.get("siblings"),  # budget: k-cut siblings per k-family row (exp13's dial)
        "collateral": out["collateral"],
        "loo_curve": {k: loo.get(k) for k in ("relative_gain", "lo", "hi", "skipped")},
        "kl_axis": p["kl_axis"],
        "arms": sorted(set(res["arm"].tolist())),
        "lams": p["lams"],
        "unsteered_error": analysis.mean_ci(
            res["error"][res["arm"] == "unsteered"].ravel(),
            np.tile(u["cluster"], T),
            strata=np.tile(u["stratum"], T) if "stratum" in u else None,
            n_boot=p["n_boot"],
            seed=ctx.seed,
        ),
        "bootstrap": {"cluster": p["cluster"], "strata": p["strata"], "n_clusters": len(set(u["cluster"]))},
        "margin": inputs["margin"],
        "power": inputs.get("power"),  # the pick's advance TOST power per held-out level
        "n_eval": p["n_eval"],
        "snap": inputs["snap"],
        "k": out["k"],
        "k_forced": inputs.get("k_forced") if inputs.get("k_forced") is not None else out["k"].get("k_forced"),
        "scope_layers": out["scope_layers"],
        "source": out["source"],
        "random_dirs": p["random_dirs"],
        "random_lams": {d: sorted({float(x) for x in res["lam"][res["arm"] == d]}) for d in analysis.random_dirs(res)},
        "random_pc_lams": {d: sorted({float(x) for x in res["lam"][res["arm"] == d]}) for d in controls.pc_dirs(res)},
        "prompt_rungs": p["prompt_rungs"],
        "prompt_phrasing": p["prompt_phrasing"],  # the prompting arm's phrasing (budget ARM_NOTES; else None)
        "qa_items": len(res["qa_row"]),
        "finite_readouts": finite_readouts(res, (pcfg["arm"],) if pcfg is not None else ()),
        "patching": out["patching"],
        "discreteness": {"status": "pending"},
        "fit": pipeline.fit_summary(out["fit"]),  # direction rule and cosine, knots, excursions, halves
        # no evaluated row or cross-fit unit in its fold's fit (pipeline.crossfit_leakage; confirmatory: raised if not)
        "leakage_check": out["crossfit"]["leakage_check"],
        # the confirm's fits and oracle targets that fell back (in-sample knots, plain-mean centroids:
        # pipeline.note_fallback); a confirmatory exp13 reads every verdict they touch as "undetermined: check missing"
        "fallbacks": out["fallbacks"],
        # params.patch / ablate / foreign (anchor locality, necessity, foreign controls): their pairs, donors, memory,
        # dev rows and fits (out patch_arms), and the patch arm's locality per view at the held-out levels
        **arms_block,
        # Task A fixes (2026-12-13): the free geometry signatures (S4, S5, bending by n; geometry_signatures.json)
        "geometry_signatures": geo,
        # the coherent setting (C2): the pick's roles, the companions run and their cost, the anchor-only arms
        **(
            {"roles": inputs.get("roles"), "companions": out["companions"], "anchor_arms": out["anchor_arms"]}
            if out["companions"] is not None or inputs.get("roles") is not None
            else {}
        ),
    }
    io.write_json(run_dir / "summary.json", summary)  # before discreteness: its failure cannot lose the run
    log.info(f"{p['stage']} at layer {layer}: {len(rows)} rows x {len(res['arm'])} conditions")
    try:
        disc = pipeline.discreteness_dev(ctx, h, layer, out["fit"])
        summary["discreteness"] = {k: disc[k] for k in ("verdict", "dtype", "n_rows", "step_over_rounding")}
        summary["discreteness"]["status"] = "ok"
    except Exception as e:  # recorded, never fatal: the steering results are already on disk
        log.warning(f"discreteness step failed: {type(e).__name__}: {e}")
        disc = {"error": f"{type(e).__name__}: {e}"}
        summary["discreteness"] = {"status": "error", "error": disc["error"]}
    io.write_json(run_dir / "discreteness.json", disc)
    if p["sampled"]:
        summary["sampled"] = sampled(ctx, h, out, budgets, inputs["margin"], run_dir, inputs.get("sampled_margin"))
    for name, fn in (("steered_generation", descriptive.steered_generation), ("crosstalk", descriptive.crosstalk)):
        summary[name] = descriptive_pass(name, fn, ctx, h, out, budgets, run_dir)  # budget / confidence
    # the descriptive steps' own (discreteness, steered generation): reported, never read by exp13
    summary["fallbacks_descriptive"] = [f for f in ctx.fallbacks if f not in out["fallbacks"]]
    io.write_json(run_dir / "summary.json", summary)
    if (run_dir / "LOCAL_ONLY.txt").exists():  # refusal: the run dir stays on the box; its numbers go beside it
        export_numbers(run_dir, NUMBER_FILES)


def geometry_signatures(
    ctx: pipeline.Ctx, h: pipeline.Harvest, aside: pipeline.Harvest | None, layer: int, out: dict, run_dir: Path
) -> dict[str, Any]:
    """pipeline.geometry_signatures at the confirm's layer and fold 0's fit (descriptive, CPU) -> geometry_signatures.json;
    params.geometry_signatures "auto" runs it where the eval bases span levels; a failure is recorded, never fatal. The
    summary keeps its status, file and the S5 / bending readings."""
    want = ctx.p.get("geometry_signatures", "auto")
    if want == "auto":
        rows = out["rows"]
        want = pipeline.spans_levels(pipeline.base_units(ctx, rows), pipeline.levels_of(rows))
    if not want:
        return {"status": "off"}
    try:
        geo = pipeline.geometry_signatures(ctx, h, aside, layer, out["fit"],
                                           n_boot=min(int(ctx.p["n_boot"]), pipeline.GEOMETRY_BOOT))  # fmt: skip
    except Exception as e:  # descriptive: never lose the steering results over it
        get_logger("exp12_steer").warning(f"geometry signatures failed: {type(e).__name__}: {e}")
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}
    io.write_json(run_dir / "geometry_signatures.json", geo)
    return {"status": "ok", "file": "geometry_signatures.json",
            "S5": {k: (geo.get("S5") or {}).get(k, {}).get("reading") for k in ("full", "span")},
            "bending_n": (geo.get("bending_n") or {}).get("reading")}  # fmt: skip


def descriptive_pass(
    name: str, fn: Any, ctx: pipeline.Ctx, h: pipeline.Harvest, out: dict, budgets: list[float], run_dir: Path
) -> dict | None:
    """One descriptive pass of curveline.descriptive (steered generation for budgets, the confidence -> refusal
    cross-talk) -> <name>.json; None when off or not this task; a failure is recorded, never fatal (the steering
    results are on disk). The summary keeps its budget, notes and cost counts."""
    try:
        got = fn(ctx, h, out, budgets)
    except Exception as e:
        get_logger("exp12_steer").warning(f"{name} failed: {type(e).__name__}: {e}")
        got = {"error": f"{type(e).__name__}: {e}"}
    if got is None:
        return None
    io.write_json(run_dir / f"{name}.json", got)
    return {k: got.get(k) for k in ("budget", "error", "note", "skipped", "notes", "work", "alpha") if k in got}


def loo_curve(ctx: pipeline.Ctx, h: pipeline.Harvest, layer: int, fit: Any, mask: np.ndarray) -> dict:
    """analysis.loo_curve on the confirm's fit rows (`mask`: training levels, params.fit_on, without the evaluated
    bases) at the frozen layer and span dimension, clusters as the bootstrap's (params.cluster), the fit's rules
    (direction, knots, PC space; pipeline.fit_kw); a failure is recorded, never fatal."""
    p = ctx.p
    try:
        rows = [h.rows[i] for i in np.flatnonzero(mask)]
        cl = pipeline.units(ctx, rows)["cluster"]
        kw = pipeline.fit_kw(ctx, rows, layer, h)
        return analysis.loo_curve(h.acts[layer][mask], h.levels[mask], cl, k_pca=len(fit.pca),
                                  n_boot=min(int(p["n_boot"]), 200), seed=ctx.seed, fit_kw=kw)  # fmt: skip
    except Exception as e:  # descriptive: never lose the steering results over it
        get_logger("exp12_steer").warning(f"loo_curve failed: {type(e).__name__}: {e}")
        return {"error": f"{type(e).__name__}: {e}"}


def sampled(
    ctx: pipeline.Ctx,
    h: pipeline.Harvest,
    out: dict,
    budgets: list[float],
    mg: dict,
    run_dir: Path,
    frozen: dict | None = None,
) -> dict:
    """A7: the sampled check of a first-token proxy (pipeline.sampled_check) at the primary budget, to sampled.json;
    a failure is recorded, never fatal (the steering results are on disk); exp13 then reads the primary verdicts as
    "undetermined: sampled check missing" (summary sampled_required) and exp14 leaves the run out of Holm. It runs
    on the primary damage axis (pipeline.sampled_axis: collateral where measured, with its own anchor), so exp13's
    primary axis has a sampled verdict; the co-primary task axis is not drawn (sampled.json cost)."""
    axis = pipeline.sampled_axis(ctx, out)
    anchor = (out.get("anchor_kl_axes") or {}).get(axis, out["anchor_kl"])
    named = analysis.budgets_of(budgets, anchor)
    name = analysis.primary(named, ctx.p["primary_budget"])
    local = mark_local_only(run_dir, next(iter(ctx.items.values())).task)  # sampled.json holds completions ("examples")
    try:
        samp = pipeline.sampled_check(ctx, h, out, named[name], sesoi=mg.get("value"), frozen=frozen, axis=axis) or {
            "note": "not a proxy"
        }
    except Exception as e:  # recorded, never fatal
        get_logger("exp12_steer").warning(f"sampled check failed: {type(e).__name__}: {e}")
        samp = {"error": f"{type(e).__name__}: {e}"}
    samp["budget_name"] = name
    io.write_json(run_dir / "sampled.json", samp)
    if local:  # sampled.json without its completions, beside the run dir (box.sh pull copies it)
        write_numbers(run_dir, "sampled.json", without_examples(samp))
    return {k: samp.get(k) for k in ("budget_name", "budget", "axis", "lams", "cost", "calibrated", "calibration",
                                     "errors", "error", "note")}  # fmt: skip


def without_examples(samp: dict) -> dict:
    """sampled.json minus every arm's "examples" (its completions): rates, proxies, rows, calibration, verdicts."""
    arms = {k: {f: v for f, v in a.items() if f != "examples"} for k, a in (samp.get("arms") or {}).items()}
    return {**{k: v for k, v in samp.items() if k != "examples"}, **({"arms": arms} if "arms" in samp else {})}


def explore_inputs(p: dict) -> dict[str, Any]:
    """Stage explore: params.harvest and params.layer (a number, or "best" = the exp11 candidate with the highest dev
    CV R^2 from params.geometry); margins, k and snap are computed in the run from its dev rows (no pick)."""
    smoke = bool(p.get("smoke"))
    hdir = pipeline.resolve_run(p["harvest"], smoke)
    gdir = pipeline.resolve_run(p["geometry"], smoke) if p["geometry"] else None
    if p["layer"] == "best":
        if gdir is None:
            raise ValueError('params.layer "best" needs params.geometry (an exp11 run)')
        r2 = io.read_json(gdir / "candidates.json")["r2"]
        p["layer"] = int(max(r2, key=lambda k: -math.inf if r2[k] is None else r2[k]))
    if p["layer"] is None:
        raise ValueError("stage explore needs params.layer (a number or 'best')")
    if p["n_eval"] is None:
        p["n_eval"] = 200
    return {"harvest": hdir, "geometry": gdir, "pick": None, "margin": None, "snap": None, "k_pca": None}


def main(spec: JobSpec, run_dir: Path) -> None:
    seed = pipeline.one_seed(spec)  # raises before any model loads
    p = pipeline.gate_b_params(pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE),
                               steering=True)  # fmt: skip
    if p["stage"] not in STAGES:
        raise ValueError(f"params.stage must be one of {STAGES}, got {p['stage']!r}")
    p["confirmatory_spec"] = spec.confirmatory
    floor = math.nan
    inputs: dict[str, Any]
    if p["stage"] == "confirm":
        inputs = confirm_inputs(p)  # every check before the model loads
        floor = pipeline.patch_floor(p, analysis.sesoi_of(spec, inputs["margin"]))
        if p["n_eval"] is None:  # the size the pick froze (chosen_layer.json n_eval)
            p["n_eval"] = inputs["n_eval"]
        if p["k_pca"] == "auto" and inputs["k_pca"] is not None:  # the dimension the pick froze
            p["k_pca"] = int(inputs["k_pca"])
        p["prompt_rungs"] = inputs["prompt_rungs"]  # the pick's, else the spec's own
        p["prompt_phrasing"] = inputs["prompt_phrasing"]  # the pick's phrasing (0 from a pick that froze none)
        p["companions"] = inputs["companions"]  # the pick's (checked: confirm_inputs)
    elif p["stage"] == "explore":
        inputs = explore_inputs(p)
    else:
        inputs = dict(pick_inputs(p))  # the geometry run must be of this harvest
    pipeline.check_gate_b(p, inputs["harvest"], "harvest")
    items = read_items(inputs["harvest"] / "items.jsonl")
    rungs_missing = p["prompt_rungs"] is None and "prompting" in p["arms"] and items[0].level_key == "measured"
    if p["stage"] == "confirm" and rungs_missing:  # natural-variation bins: the prompting arm needs a ladder rung
        raise ValueError("params.prompt_rungs is not set: a ladder rung per held-out bin (prompting arm)")
    pre, roles = None, None
    if p["stage"] == "pick":  # the in-between precheck: CPU, before the model loads and any steering forward
        h0 = pipeline.load_harvest(inputs["harvest"], layers=[], heldout=p["split"]["heldout"])
        roles = pipeline.resolve_roles(p, smoke=bool(p.get("smoke")))  # the screen's, frozen by this pick
        if roles is not None:
            missing = [k for k in roles["companions"] if k not in h0.companions]
            if missing:
                raise ValueError(f"params.companions {missing} are not in the harvest {inputs['harvest']} "
                                 f"(it read {h0.companions})")  # fmt: skip
        if roles is not None and roles.get("rung_type") == SCREEN_DROP:
            stop_pick(spec, p, inputs, h0, {"note": f"the screen dropped the rung ({roles['screen']['run']})",
                                            "in_between": {}, "roles": roles}, run_dir,
                      outcome="STOPPED: the screening session dropped this rung (no readout passed its go / no-go, or "
                              "too few bins); no layer is chosen and no confirm runs.")  # fmt: skip
            return
        h0, _ = pipeline.set_aside(h0, {it.id: it for it in items}, p)  # donor-only and control rows out
        pre = pipeline.in_between_precheck(h0, {it.id: it for it in items}, p, seed)
        if not pre["ok"] and not p.get("smoke"):
            stop_pick(spec, p, inputs, h0, pre, run_dir)
            return
        if not pre["ok"]:  # a smoke run's toy rows say nothing about a middle: it runs on, so the steering path runs
            get_logger("exp12_steer").warning(f"smoke: the precheck would stop this pick ({pre['note']})")
    elif p["stage"] == "explore":
        roles = pipeline.resolve_roles(p, smoke=bool(p.get("smoke")))
        inputs["roles"] = roles
    model, tok, mspec = models.load(spec.model)
    ctx = pipeline.Ctx(model, tok, mspec, {it.id: it for it in items}, p, seed)
    if p["stage"] == "pick":
        run_pick(ctx, inputs["harvest"], inputs["geometry"], run_dir, spec, pre, roles)
    else:
        run_confirm(ctx, inputs, run_dir, items[0].task, floor, list(spec.kl_budgets))
