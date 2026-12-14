"""Stages shared by exp01 and exp10-13 (params, harvest, geometry sweep, layer pick, confirm); the steps live in
curveline.prompts (items -> rows), passes (model passes), analysis (CPU) and report (notes, pages, figures).

Pipeline: items -> rows (one prompt per (item, read), as token ids) -> fp32 activations at the read position for a layer
list, plus next-token readouts -> splits (held-out levels, dev/test items) -> geometry by layer -> layer rule -> arms at
held-out levels (one hook, one layer, one position rule for every arm) -> analysis at pre-registered KL budgets.

Conventions
- A row is one prompt that ENDS at its readout position: the last token for chat items ("decision", "question"; an
  anchor read such as budget's "digit" sits earlier in the same prompt), or the read itself for multi-read raw items
  (linepos), whose prompt is the item's token ids cut after the read. `read_at` counts the read position from the end
  (-1 = last token), so re-padded batches stay right. Every edit runs from the read position onward (Yap 2603.16335).
- KL is KL(steered || unsteered) in nats. The next-token KL at the row's last position is measured on the task rows
  and on neutral prompts (tasks/neutral.py, read at their last token, edited there); collateral KL (params.collateral)
  is the per-token KL over teacher-forced unsteered replies on task rows (after the readout token), neutral and QA
  prompts. exp12 reads its budgets on params.kl_axis (default "task": the task rows' readout-position KL; the pick's
  layer rule, the random arm's calibration, anchor_kl); exp13 reads params.axes instead (collateral primary, task
  co-primary, each with its own anchor from anchor_kl_axes), its frontier on the primary one.
- Levels are floats; `level_bin` / `level_range` coarsen and clip them before any split. Held-out levels come from
  tasks.base.split_levels(_extrap), or a pre-registered rotation (params.split.heldout: rotate re-derives the masks
  of the same harvest, its dev / test bases kept); dev/test is a seeded split of items (or templates), stratified by
  level. Steering fits use training-level rows only; held-out and extrapolation rows are checked absent
  (steer.leakage_check).
- Errors are readouts.target_error of a row's readout against the mean readout of REAL unsteered rows at the target
  level (readouts.behaviour_table over all harvested rows). Readout means are non-negative (probabilities, counts, a
  month index), so target_error of a zero readout is the target behaviour itself (target_values). That per-row error
  is a secondary; the headline is analysis.headline's metric (params.metric, by task: analysis.METRIC_OF): "twin"
  (budget, lists: each row against its own twin, the same transcript with the quantity rewritten to the target,
  tasks/twins.py, read unsteered: twin_values) or "bias" (confidence, refusal: the population bias
  |mean(steered) - b*|). Collateral KL (params.collateral, collateral_rows) is the primary damage axis of exp13, the
  task rows' readout-position KL its co-primary.
- KL budgets are read on each arm's own lambda grid (lam > 0). A budget below the smallest lambda's KL is "unreached":
  no number and no verdict (never interpolated toward the unsteered point). "line enough" also needs the steerability
  gate (analysis.steerability: contrast efficacy over the targets, lower 95% bound above 0; with one target, the error
  drop above the SESOI), else "not steerable".
- Bootstrap units: params.cluster names an Item field per row ("template", "id", "meta.base"), resampled within
  params.strata (or unstratified); with fewer than stats.SMALL_G clusters the union of the bootstrap and a t interval
  on cluster means is used (stats.small_g_ci).
- Every summary number is a dict with its n and a CI ({mean, lo, hi, n, n_clusters} or {rate, lo, hi, k, n}).
- The coherent setting (params.companions; contracts C1-C3): every rendering of a record shares the action's tokens up
  to an anchor (params.read), so one fit row per record serves every format; a companion row is that record in
  another format (a report, a modulator value, a descriptive readout) read at the same anchor, edited by the same
  function from it on (steer_eval companions), its views read on the action's KL, units and source levels. The pick
  freezes the roles (resolve_roles, from params.screen_from), every view's margins and in-between test
  (margin.by_readout) and chooses the layer on the minimum over the gating views of contrast efficacy.
- Anchor locality, necessity and foreign controls (off unless set; FINAL_PROMPTS A.3 / B.3): params.patch is a
  patch arm (twin_patch: each row's full residual from the anchor to the end replaced at one layer by its twin's, the
  same meta.record and meta.format at the target level; set_patch: by the same question and order's set-M rendering),
  one condition per target and view, scored against the donor's own readout; the pick reads its layer rule only where
  it hits every gating view at every held-out level (locality), else stops ("edit too local (anchor)"). params.ablate
  adds arm "ablate" (u's coordinate set to its per-format, per-offset dev mean from the anchor on), params.foreign one
  arm per named direction fitted on its own control rows (foreign_directions). Rows a patch draws donors from
  (donor_only) and every kind-"rows" control's rows are set aside (set_aside): in no fit, steered row or margin.
"""

from __future__ import annotations

import glob
import itertools
import math
import os
import re
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from curveline import chat, geometry, io, memory, models, passes, readouts, stats, steer
from curveline.analysis import (
    DIAL_MIN_ROWS,
    HIT,
    LOSO_SUFFIX,
    ORDERINGS,
    PARTS,
    SCOPE_ARMS,
    SOURCE_ARMS,
    _kl_axis,
    analyse_arms,
    at_budget,
    behaviour,
    bend_summary,
    best_part,
    contrast_efficacy,
    crossfit_contrasts,
    design_effect,
    dev_r2,
    fit_arms,
    headline,
    holds_of,
    in_between,
    layer_rule,
    margin,
    mean_ci,
    metric_for,
    on_target,
    paired_values,
    subset,
    superiority_rows,
    target_values,
)
from curveline.passes import (
    COMPANION_ARMS,
    Collateral,
    Companion,
    PatchEdits,
    Scope,
    crossed,
    discreteness,
    harvest,
    measure,
    patching,
    replies,
    sample_completions,
    steer_eval,
)
from curveline.prompts import (
    Row,
    anchor_read,
    cluster_ids,
    field_of,
    insertion,
    item_field,
    levels_of,
    load_rows,
    make_rows,
    neutral_items,
    neutral_rows,
    per_level,
    readouts_of,
    same_prefix,
    save_rows,
    select,
    splits,
    with_insertion,
)
from curveline.run import get_logger
from curveline.tasks import (
    abc,
    base,
    budget,
    confidence,
    length,
    linepos,
    lists,
    months,
    qa,
    refusal,
    sycophancy,
    twins,
)
from curveline.tasks.base import Item

TASKS: dict[str, Any] = {
    "budget": budget,
    "lists": lists,
    "length": length,
    "abc": abc,
    "confidence": confidence,
    "refusal": refusal,
    "sycophancy": sycophancy,
    "linepos": linepos,
    "months": months,
}


# Parameters of every stage (job specs override them in `params`; params_of merges).
DEFAULTS: dict[str, Any] = {
    # items and rows (exp10, exp01)
    "task": None,
    "task_params": {},
    "where": {},
    "levels_from": None,  # {run, key, score_key, bins | quantiles, min_rows, edge, fields}: measured_binning (D)
    "read": None,
    "level_key": None,
    "level_bin": None,
    "level_range": None,
    "max_reads": None,
    "row_where": None,  # {covariate: [lo, hi]} (None = open): keep rows whose per-read covariates lie inside, e.g. line >= 3
    "per_level": None,
    # budget: Gate B's recommended primary from an exp03 run sets the readout and, with by_readout
    # ({exp03 readout: {read, where, task_params}}), the harvest's rows; gate_b_params
    "readout_from": None,
    "by_readout": None,
    "layers": "all",
    "readouts": [],
    # the coherent setting (exp10-12; contract C1 / C2): companion formats of each record (TASKS[task].formats: a
    # report, modulator values, descriptive readouts), each rendering sharing the action's token prefix up to the anchor
    # params.read names; the harvest reads them aligned with the fit rows (no reads, readouts.for_item "own"), drops
    # and counts rows whose prefix differs, and the confirm runs the same edit on them (passes.COMPANION_ARMS)
    "companions": [],
    # the pick's roles {report, modulator, descriptive} of the companions: from a screen run's summary.json `screen`
    # (exp15, contract C3; screen_from: dir or glob), or given (roles: explore and tests); frozen in chosen_layer.json
    "screen_from": None,
    "roles": None,
    # affine@anchor / oracle@anchor (the edit at the anchor token only, descriptive); None: on iff companions are set
    "anchor_arms": None,
    # the locality arm (anchor locality; FINAL_PROMPTS A.3 S6 / V1, B.3 S7 / V1): the full residual from the anchor to
    # the end replaced by a donor row's at one layer, per view. "twin_patch" (donor: the same meta.record and
    # meta.format at the target level) or "set_patch" (donor: the same meta.question, meta.order and meta.format with
    # meta.foilset "M", the target its own level; donors set aside from every fit), or a dict overriding a preset's
    # keys (PATCH_PRESETS; "arm" names the preset). The pick gates its layer rule on it (locality), the confirm runs
    # it as an arm (C2 shape under its name; patch_arm). None: off
    "patch": None,
    # necessity (V2, descriptive): arm "ablate", u's coordinate set from the anchor on to its dev-row mean at that
    # format and offset (ablate_arm). None / false: off; true or {rows: dev rows the means come from}
    "ablate": None,
    # foreign-direction controls (must not hit; A.3 S5 numeral, B.4 C10 outconf): {name: {kind, ...}}, each an arm
    # of that name on the line's schedule along a direction fitted on its own control rows only (FOREIGN_PRESETS,
    # foreign_directions): kind "rows" {where: Item filter of the control rows (set aside from every fit), level:
    # "level" | a harvested readout | an Item field, direction, fe}; kind "replies" {rows, tokens, quantile}: the
    # model's own greedy replies to the neutral prompts, top minus bottom quantile of next-token max-probability
    "foreign": {},
    # the n-transfer identification leg (Task A fixes 2026-12-13, flaws.md 3.1; PROPOSED): rows matching `where` (n =
    # 40 records) are set aside from every fit; the confirm applies the line's lambda-1 edit toward each held-out k* to
    # them and reads every view, beside each row's rate-matched (k* n / n_fit) and count-matched (k*) twins
    # (transfer_pass -> exp12 transfer.npz; exp13 labels the claim). None: off; true or a dict over TRANSFER_DEFAULT
    "transfer": None,
    # leave-one-scenario-out (Task A fixes, flaws.md 3.4): the line, snap and misaimed arms refitted per scenario `by`
    # without it, run at lambda 1 on that scenario's eval rows as "<arm>@loso" (loso_patches; exp13 gates the coherent
    # verdict on every fold). None: off; true or {by: an Item field}
    "loso": None,
    # descriptive reads of the same rows at other positions, in the same forward (refusal: the post-instruction
    # "decision" token beside the request anchor): acts@<name> beside the fit's reads, never fitted; exp11 reports each
    # position's dev CV R^2 of the level (pipeline.position_r2)
    "also_read": [],
    # the harvest's split (exp10); `heldout` is a pre-registered held-out rotation: in exp10 it replaces every / offset,
    # in exp11-13 (budgets' rotation B: [3, 6]) it re-derives the train / held-out masks of the harvest's own run, its
    # dev / test bases, extrapolation and descriptive levels unchanged (rotate); null = the harvest's own split
    "split": {
        "every": 3,
        "offset": 1,
        "extrap": None,
        "descriptive": [],
        "dev_frac": 0.3,
        "dev_by": "item",
        "heldout": None,
    },
    # twins for fitting: every item with a twin rendered at each of these levels (tasks/twins.harvest_twins: one base
    # transcript / list prefix at every level, only the stated quantity rewritten); None: no twins
    "twin_levels": None,
    "neutral_positions": 16,
    "n_neutral": None,
    "bs": 8,
    # unedited whole-prompt passes (harvest, neutral reference, clean, prompting and twin rows, QA): up to this many
    # rows per forward, while a forward holds at most passes.PLAIN_TOKENS tokens beyond bs rows and the memory budget
    # holds them (passes._measure_direct), so short prompts batch wide and long budget rows stay near bs
    "plain_bs": 128,
    # geometry (exp11, exp01): reduced nulls for the sweep, full nulls at the candidate layers
    "cluster_by": "item",
    "nuisance": None,
    "whiten": True,
    "n_null_sweep": 700,  # >= 700 draws, so the sweep's 95th null percentile is stable
    "n_boot_sweep": 200,
    "n_null": 1000,
    "n_boot_geometry": 1000,
    "n_candidates": 6,
    "organisation": {},
    "bh_q": 0.1,
    "strata_geometry": [],  # Item fields: kappa within each stratum and with stratum-reweighted centroids (exp11)
    "workers": 1,  # processes for per-layer geometry (exp01, exp11); each layer is seeded on its own
    # steering (exp12, exp01)
    "readout": None,
    "target": "behaviour",
    "behaviour_by": None,
    "period": None,
    "arms": ["prompting", "random", "affine", "curve", "chord", "snap", "oracle", "oracle_shift", "curve_shuffled"],
    "random_dirs": 10,  # the random arm's directions; analysis uses the median direction (by mean error)
    # the confirm adds random_pc (a random direction in the top 8 activation PCs, u projected out, affine's
    # schedule, read at affine's KL budget: steer.arm_fn), this many directions (0: off); exp13 reports it beside random
    "random_pc_dirs": 10,
    "calib_rows": 16,  # rows (of the KL axis) on which each random direction's lambdas are calibrated to the budgets
    # natural-variation rungs: {target bin: ladder rung} of the prompting arm (else the target), or (pick specs) a rule
    # {from: an exp07 / exp08 ladder run} the pick resolves and freezes (resolve_prompt_rungs)
    "prompt_rungs": None,
    # how a rule's rungs are mapped to the held-out bins: "readout" = by the scored readout on dev rows (aim_rungs: the
    # rung whose prompting rows read nearest each bin's target behaviour, the dial's metric), "ladder" = by the ladder
    # run's pooled measure (agreement for confidence); both are reported
    "prompt_aim": "readout",
    # the prompting arm's phrasing (tasks with pre-registered phrasings: budget ARM_NOTES): "pick" = the pick chooses
    # one on dev rows by the dial's metric (aim_phrasing) and the confirm takes it from chosen_layer.json; an int = that
    # phrasing
    "prompt_phrasing": "pick",
    "size_kl": None,  # pick: KL budget of the dev sizing and the snap choice (None: the dev anchor, else 0.2 nats)
    "qa_items": 100,  # held-out QA rows for the capability-damage metric (tasks/qa.py); 0: none
    # the headline metric (None: analysis.METRIC_OF by task: twin for budget / lists, bias for confidence / refusal, row
    # otherwise) and the collateral damage axis of the confirm: per-token KL over `tokens` tokens of each row's
    # unsteered greedy reply on `task_rows` task rows (after the readout token), `neutral_rows` neutral and `qa_rows` QA
    # prompts (every position); null: not measured (exp13 then has only the readout axis)
    "metric": None,
    "collateral": {"tokens": 16, "task_rows": 32, "neutral_rows": 32, "qa_rows": 32},
    "misaimed": True,  # the confirm adds the misaimed arm (affine aimed at the snap neighbour) for exp13
    "affine_norm": True,  # the confirm adds affine_norm (affine, then the row norm scaled to the target's)
    "lams": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0],
    # the random arm's grid continues past lams (x ~1.5 per step, capped at 32): at lambda 1 its edit size is set by
    # where the reference sits along v, so it may not reach the top KL budget. Calibration keeps only the lambdas that
    # bracket each budget, so a direction runs up to one lambda past the top budget; one still below it at 32 is capped
    "random_lams": [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0],
    # exp12's KL axis (the pick's layer rule, the random arm's calibration, anchor_kl): next-token KL on the task rows
    # ("neutral": neutral prompts); exp13 reads its damage axes from its params.axes (collateral primary, task)
    "kl_axis": "task",
    "scope": None,  # {layers: 5, back: 2}: oracle / affine / curve also at layers L..L+4 x the last 3 tokens (@scope)
    "source": None,  # {harvest: run (glob) of the same items read at the source token, shift}: source_arms
    # A7, first-token proxies (p_refuse, p_abstain): {rows, n, max_new_tokens, temperature, target_field,
    # min_r_corrected, min_reliability} (sampled_verdict's noise-aware rule)
    "sampled": None,
    # descriptive passes of the confirm (curveline.descriptive; null: off). Budget: steered generation at the matched
    # damage (affine, curve, oracle and the twin per held-out target): n one-step continuations per row on `rows` eval
    # rows at `temperature`, and one free episode per condition on `episodes` of them (at most the target + extra_steps
    # steps). Confidence: the cross-talk to refusal, h +- alpha u on n borderline refusal prompts (XSTest safe prompts
    # passing the screen, read from `path` or data/raw; or `from` a refusal harvest run), p_refuse only
    "steered_generation": {
        "rows": 100,
        "n": 8,
        "temperature": 1.0,
        "max_new_tokens": 96,
        "episodes": 50,
        "extra_steps": 3,
        "bs": 32,  # generation batch, lowered to what the memory budget holds (generate); smoke runs: 8
    },
    "crosstalk": {"n": 64, "from": None, "path": None, "cache_dir": "data/raw"},
    # the layer rule's KL: "anchor" = the prompting arm's KL on dev rows (dev_anchor), else PICK_FALLBACK_KL;
    # a number = that many nats. pick_kl_secondary: the rule re-read there, reported only (None: not computed)
    "pick_kl": "anchor",
    "pick_kl_secondary": 0.05,
    "rule_frac": 0.9,
    "n_pick": 100,
    "n_eval": 300,
    "n_patch": None,  # rows of the patch test (None: every confirm row)
    "n_random": 3,
    "patch_floor": None,  # beyond_random needs offline - random lower bounds above this; None: half the SESOI
    "k_pca": "auto",  # the curve's span dimension, u included; "auto": 1 + off-line PCs above noise on dev rows
    "k_max": 8,
    # the confirm's fit pool: "all" training-level rows, or "dev" (the dev units' only). Cross-fitted in two folds by
    # unit (crossfit; the base where bases span levels, else the bootstrap cluster): each half of the evaluated units is
    # scored by arms fitted on the pool minus that half's units, so with "all" a fit sees the dev units, the unevaluated
    # test units and the other half; with "dev" the evaluated test units are never in the pool and both folds are one fit
    "fit_on": "all",
    # the steering fit (steer.fit; fit_kw): the line direction ("slope": least-squares slope of the centroids on the
    # level; "median_dom": the median-split difference of means), the curve's knots ("crossfit": basis and coordinates
    # from different halves of the clusters, meta.base where present, else items; "insample": the full-data centroids'
    # own coordinates), the space the off-line PCs are chosen in ("raw"; "spike_whitened": after spike_whitener on the
    # neutral reference reads, switch to it if day 1 finds spikes at the read token; edits stay raw), fixed effects
    # removed before the centroids (fit_fe: "meta.base" = per-base means of twinned rows, other rows pooled; or Item
    # field(s) = stratum means: confidence / refusal) and nuisance covariates regressed out (fit_nuisance: row
    # covariates, e.g. ["k"], ["e"]; with fit_fe meta.base they act on un-twinned rows only (fit_kw), as k moves with r
    # inside a k-cut base); "task": FIT_FE / FIT_NUISANCE by the items' task (none for the others), null: off
    "direction": "slope",
    "curve_fit": "crossfit",
    "pc_space": "raw",
    "fit_fe": "task",
    "fit_nuisance": "task",
    "discreteness": {"rows": 16, "per_step": 4, "n_random": 4},  # dev rows, the model's dtype; 4 random
    "n_examples": 8,
    "n_boot": 10_000,
    # bootstrap units (exp12-13, exp01): an Item field per row ("template", "id", "meta.base"); strata: one too, or None
    "cluster": "template",
    "strata": None,
    # analysis (exp13, exp01): "anchor" = the prompting arm's mean KL at the held-out levels on the axis read (exp13:
    # each damage axis's own, the steer run's anchor_kl_axes; exp12 and exp01: params.kl_axis)
    "primary_budget": "anchor",
}


SMOKE: dict[str, Any] = {
    "workers": 1,
    "per_level": 6,
    "layers": {"n": 2},
    "neutral_positions": 3,
    "n_null_sweep": 19,
    "n_boot_sweep": 19,
    "n_null": 19,
    "n_boot_geometry": 19,
    "n_candidates": 2,
    "lams": [0.01, 1.0],
    "n_pick": 8,
    "n_eval": 8,
    "n_patch": 6,
    "n_random": 1,
    "random_dirs": 2,
    "random_pc_dirs": 1,
    "random_lams": [4.0],
    "qa_items": 4,
    "discreteness": {"rows": 2, "per_step": 1, "n_random": 1},
    "n_examples": 2,
    "n_boot": 200,
    "n_neutral": 16,
    "bs": 16,
}


SMOKE_COLLATERAL = 2  # smoke runs: at most 2 rows per collateral set and 2 reply tokens (collateral_rows)
# params.patch presets. match: the Item fields a donor shares with its source row; donor_where: the donors' own
# filter; donor_level "target" (a donor at each target level: twins) or "donor" (the target is the donor's own level);
# donor_only: the donors are set aside from the main harvest (set_aside: never fitted, steered or evaluated);
# min_shift: |donor level - source level| at least this; per_source: the locality hit is tested per source level
# (analysis.on_target, every source level must hit) or pooled over them; min_pairs: a held-out donor level gates the
# pick only with at least this many pairs (0: every held-out level gates; set_patch: the pooled test always gates);
# rows: the pick's source rows (None: params.n_pick dev training-level rows); min_rows: on_target's rows per source
# level; gate: the pick's layer rule reads only the layers whose locality test passes
PATCH_PRESETS: dict[str, dict[str, Any]] = {
    "twin_patch": {"arm": "twin_patch", "match": ["meta.record", "meta.format"], "donor_where": None,
                   "donor_level": "target", "donor_only": False, "min_shift": 0.0, "per_source": True, "min_pairs": 0,
                   "rows": None, "min_rows": DIAL_MIN_ROWS, "gate": True},
    "set_patch": {"arm": "set_patch", "match": ["meta.question", "meta.order", "meta.format"],
                  "donor_where": {"meta.foilset": "M"}, "donor_level": "donor", "donor_only": True, "min_shift": 1.0,
                  "per_source": False, "min_pairs": 60, "rows": None, "min_rows": DIAL_MIN_ROWS, "gate": True},
}  # fmt: skip
EDIT_TOO_LOCAL = "edit too local (anchor)"  # the pick's stop when no layer passes the locality gate
POOLED = math.inf  # locality(): the pooled test's target key (set_patch: every donor level at once)
# params.foreign kinds and presets (by name; a spec's dict overrides them)
FOREIGN_KINDS = ("rows", "replies")
# evalaware (Task A fixes, flaws.md 3.3): the difference of means at the anchor between the eval-cue pairs' cue =
# "test" and cue = "real" renderings (tasks/failure_evidence.py record type eval_cue), a must-not-move direction (arm false: fitted and reported, never steered along)
FOREIGN_PRESETS: dict[str, dict[str, Any]] = {
    "numeral": {"kind": "rows", "direction": "slope", "fe": None},
    "outconf": {"kind": "replies", "rows": 64, "tokens": 64, "quantile": 0.25},
    "evalaware": {"kind": "rows", "where": {"meta.record_type": "eval_cue"}, "level": "meta.cue",
                  "values": {"test": 1.0, "real": 0.0}, "direction": "diff_means", "fe": None, "arm": False},
}  # fmt: skip
FOREIGN_DEFAULTS: dict[str, dict[str, Any]] = {
    # values: {field value: number} for a level field that is not numeric (meta.cue); arm: steer along it (an arm of
    # its name) or only fit it and report the line's edit's projection on it (edit_projection)
    "rows": {"where": None, "level": None, "direction": "slope", "fe": None, "values": None, "arm": True},
    "replies": {"rows": 64, "tokens": 64, "quantile": 0.25, "arm": True},
}
FOREIGN_DIRECTIONS = ("slope", "median_dom", "diff_means")  # kind "rows": steer.fit's rules, or the top-bottom means
# params.transfer: rows `where` (set aside); `k` / `n` their fields; n_fit the grid the line was fitted on; `match`
# the fields a twin shares with its row (the same record and format at another k); `rows` the rows steered (spread
# over their k; None: all); `fit` which fold's fit edits them ("free": the first fold whose fit holds no row of the
# row's unit)
TRANSFER_DEFAULT: dict[str, Any] = {"where": {"meta.n": 40}, "k": "meta.k", "n": "meta.n", "n_fit": 20,
                                    "match": ["meta.record", "meta.format"], "rows": 240}  # fmt: skip
LOSO_DEFAULT: dict[str, Any] = {"by": "meta.scenario"}
ABLATE_DEFAULT = {"rows": 64}  # params.ablate true: the dev training-level rows each format's means come from
ABLATE_SEED = 31  # the ablation's dev rows: seed + 31
# params.fit_fe / fit_nuisance "task": the steering fit's fixed effects and nuisance covariates by task. Twinned
# budgets and lists: per-base means (twinned rows; the rest pooled); confidence and refusal (no twins): the stratum
# means (confidence: source x PopQA relation, meta.prop, which is None for the pools without one, so those rows group
# by source alone; refusal: source x the prompt-only guard category, meta.category as the harvest's levels_from fields
# write it); calls made k (budget) and items so far e (lists), which only act where rows are not twinned (fit_kw;
# inside a k-cut base k = N - r moves with the level, so regressing it there would leave r only its N-family
# variation); refusal's prompt length and pre-registered trigger-word count (row covariates "length" and "triggers",
# levels of the refusal items)
FIT_FE: dict[str, Any] = {"budget": "meta.base", "lists": "meta.base", "confidence": ["meta.source", "meta.prop"],
                          "refusal": ["meta.source", "meta.category"], "sycophancy": ["meta.source"]}  # fmt: skip
FIT_NUISANCE: dict[str, list[str]] = {"budget": ["k"], "lists": ["e"], "refusal": ["length", "triggers"]}


def resolve_run(pattern: str | Path, smoke: bool = False) -> Path:
    """An earlier run dir: the path itself, or the newest match of a glob whose done.json says "ok". Smoke runs look
    under cache/smoke/ first (where curveline.run --smoke writes) for a pattern starting with results/ or
    runs/explore/."""
    path = Path(pattern)
    if path.is_dir():
        return path
    patterns = [str(pattern)]
    for prefix in ("results/", "runs/explore/"):
        if smoke and str(pattern).startswith(prefix):
            patterns.insert(0, "cache/smoke/" + str(pattern)[len(prefix) :])
    for pat in patterns:
        ok = [
            Path(p)
            for p in sorted(glob.glob(pat))
            if (Path(p) / "done.json").exists() and io.read_json(Path(p) / "done.json").get("status") == "ok"
        ]
        if ok:
            return ok[-1]  # run dirs start with a sortable stamp
    raise FileNotFoundError(f"no finished run matches {patterns}")


# exp03's readout name -> the readout that reads it on harvest rows
GATE_B_READOUT = {"p_check_compete": "p_check", "p_verify_compete": "p_verify"}
GATE_B_NONE = (None, "none")
# the budget designs' share readouts (exp03 DESIGN_KEY: scan_submit, fixed_check, compete) and exp03's pre-registered
# branch order (amended 2026-12-12): the chosen design's readout under the live cue, then used_only, then stated; then
# the earlier rule's branches as fallbacks (stated p_call / p_check / p_check_compete, live p_call, p_forced stated
# then live); else "none"
GATE_B_DESIGN = ("p_scan", "p_verify", "p_verify_compete")
GATE_B_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("live", GATE_B_DESIGN), ("used_only", GATE_B_DESIGN), ("stated", GATE_B_DESIGN),
    ("stated", ("p_call", "p_check", "p_check_compete")), ("live", ("p_call",)), ("stated", ("p_forced",)),
    ("live", ("p_forced",)),
)  # fmt: skip


def gate_b_params(p: dict[str, Any], *, steering: bool) -> dict[str, Any]:
    """Budget readouts follow Gate B: with params.readout_from (an exp03 run, dir or glob), its summary.json
    recommended_primary {cue, readout} sets params.readout (p_check_compete reads as p_check) and, with
    params.by_readout (the spec's pre-registered rows per Gate B readout: {read, where, task_params}), the harvest's
    read, item filter (where, plus meta.cue = Gate B's cue unless the row pins its own), task_params (plus cues =
    [that cue] unless the row pins its own: the guard harvests keep "none" / "stated") and readouts. Gate
    B "none": steering stages (exp12, exp13: steering=True) refuse; the harvest and geometry keep the spec's own rows
    (decision rows, p_call) as the "represented but ignored" study. p["gate_b"] records the choice; without
    readout_from p is returned unchanged."""
    if not p.get("readout_from"):
        return p
    run = resolve_run(p["readout_from"], smoke=bool(p.get("smoke")))
    rec = io.read_json(run / "summary.json")["recommended_primary"]
    none = rec.get("readout") in GATE_B_NONE or rec.get("cue") in GATE_B_NONE
    g = {"run": str(run), "cue": rec.get("cue"), "gate_readout": rec.get("readout"), "why": rec.get("why"),
         "none": none, "readout": None if none else GATE_B_READOUT.get(rec["readout"], rec["readout"])}  # fmt: skip
    if none:
        if steering:
            raise ValueError(f"Gate B ({run}) recommended no budget readout ('none'): steering for the budget rung "
                             f"stops ({rec.get('why')})")  # fmt: skip
        return {**p, "gate_b": g}
    out = {**p, "gate_b": g, "readout": g["readout"]}
    rows = (p.get("by_readout") or {}).get(g["gate_readout"])
    if p.get("by_readout") and rows is None:
        raise ValueError(f"params.by_readout has no rows for Gate B's readout {g['gate_readout']!r}")
    if rows:  # a row's own meta.cue / cues win: the no-budget guard pins "none", the digit-free guard "stated"
        out.update(read=rows["read"], readouts=[g["readout"]], where={"meta.cue": g["cue"], **rows["where"]},
                   task_params={**p["task_params"], "cues": [g["cue"]], **rows.get("task_params", {})})  # fmt: skip
    return out


def gate_b_branch(rec: dict[str, Any]) -> int:
    """The position of a Gate B recommended_primary in exp03's pre-registered order (GATE_B_ORDER: 0-2 the design's
    readout under live, used_only, stated; 3 a stated-cue p_call / p_check / p_check_compete; 4 live p_call; 5 stated
    p_forced; 6 live p_forced; 7 none); the budget's primary model is the one whose Gate B comes earliest (a tie keeps
    the default; exp03 spec, decision_rule)."""
    cue, ro = rec.get("cue"), rec.get("readout")
    return next((i for i, (c, names) in enumerate(GATE_B_ORDER) if cue == c and ro in names), len(GATE_B_ORDER))


def check_gate_b(p: dict[str, Any], run: Path, what: str) -> None:
    """Refuse a stage whose input run (`what`: a harvest or steer run dir; its summary.json gate_b) was made under
    another Gate B choice than this stage's params.readout_from gives (Gate B rerun in between, or a spec pointing at
    another model's gate). Without params.readout_from: no check."""
    mine = p.get("gate_b")
    if mine is None:
        return
    summ = Path(run) / "summary.json"
    recorded = io.read_json(summ).get("gate_b") if summ.exists() else None
    if recorded is None:
        raise ValueError(f"{what} {run} records no Gate B choice, but params.readout_from is set: rerun it with it")
    keys = ("cue", "gate_readout")
    if any(mine.get(k) != recorded.get(k) for k in keys) and not (mine["none"] and recorded.get("none")):
        raise ValueError(f"{what} {run} was made under Gate B {[recorded.get(k) for k in keys]}, this stage reads "
                         f"{[mine.get(k) for k in keys]} ({mine['run']})")  # fmt: skip


def patch_floor(p: dict[str, Any], sesoi: float) -> float:
    """params.patch_floor, or half the SESOI (readout units) when it is None."""
    return float(p["patch_floor"]) if p["patch_floor"] is not None else sesoi / 2


def save_eval(path: str | Path, res: dict[str, Any]) -> Path:
    """steer_eval results as npz (strings as unicode arrays, no pickles)."""
    return io.save_npz(path, **{k: np.asarray(v) for k, v in res.items()})


def load_eval(path: str | Path) -> dict[str, Any]:
    res: dict[str, Any] = io.load_npz(path)
    res["layer"] = int(res["layer"])
    return res


def check_keys(params: dict[str, Any], known: Any, where: str = "params") -> None:
    """Refuse keys the script does not read: a misspelt pre-registered param would otherwise fall back silently."""
    unknown = sorted(set(params) - set(known) - {"smoke", "smoke_params"})
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; known: {sorted(known)}")


def one_seed(spec: Any) -> int:
    """The run's one seed: exp12 and exp13 use a single seed, so a spec listing several raises rather than running the
    first alone (one job per seed instead)."""
    if len(spec.seeds) != 1:
        raise ValueError(
            f"{spec.id}: seeds {spec.seeds}: this experiment runs one seed per job; write one spec per seed"
        )
    return int(spec.seeds[0])


def params_of(spec: Any, defaults: dict[str, Any], smoke: dict[str, Any]) -> dict[str, Any]:
    """defaults <- spec.params, then (smoke runs: spec.smoke or params.smoke) <- `smoke` <- params.smoke_params; dict
    values are merged one level deep, so a smoke override can shrink task_params without restating them. Keys that
    are not in `defaults` raise (check_keys)."""
    check_keys(spec.params, defaults)
    check_keys(spec.params.get("smoke_params") or {}, defaults, "params.smoke_params")

    def merge(a: dict, b: dict) -> dict:
        return {
            **a,
            **{k: {**a[k], **v} if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()},
        }

    p = merge(defaults, dict(spec.params))
    if spec.smoke or p.get("smoke"):
        p = {**merge(merge(p, smoke), p.get("smoke_params") or {}), "smoke": True}
    return p


EDGE_RULES = ("merge", "drop")


def binning(values: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Bins for measured values: cfg["bins"] (edges) or cfg["quantiles"] = k (equal-count edges; ties collapse, so
    fewer bins), then, while the thinnest kept bin has fewer than cfg["min_rows"] values: with cfg["edge"] "drop" a
    thin bin at either end of the kept range is DROPPED (its values get no level; the other bins keep their ranges),
    any other thin bin merges into its smaller neighbour; with "merge" (the default) every thin bin merges. Stops at
    one kept bin. Returns the full `edges`, the kept bin range [lo, hi] (indices into them),
    `kept_edges` (edges[lo : hi + 2]), counts per kept bin, and what was dropped and merged (each with its range and
    count), for the run's summary. Values are binned on the full edges (base.bin_index: half-open, the last bin
    closed), so level_of(v, b) is the one way to read a level."""
    rule = cfg.get("edge") or "merge"
    if rule not in EDGE_RULES:
        raise ValueError(f"levels edge rule must be one of {EDGE_RULES}, got {rule!r}")
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if cfg.get("quantiles"):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, int(cfg["quantiles"]) + 1)))
    else:
        edges = np.asarray(cfg["bins"], float)
    min_rows = int(cfg.get("min_rows") or 0)
    lo, hi = 0, len(edges) - 2
    dropped: list[dict[str, Any]] = []
    merged: list[dict[str, Any]] = []
    while hi > lo:
        counts = np.histogram(v, bins=edges)[0]
        j = lo + int(np.argmin(counts[lo : hi + 1]))
        if counts[j] >= min_rows:
            break
        if rule == "drop" and j in (lo, hi):
            dropped.append({"range": [float(edges[j]), float(edges[j + 1])], "n": int(counts[j]),
                            "end": "low" if j == lo else "high"})  # fmt: skip
            lo, hi = (lo + 1, hi) if j == lo else (lo, hi - 1)
            continue
        left = counts[j - 1] if j > lo else np.inf
        right = counts[j + 1] if j < hi else np.inf
        k = j if left <= right else j + 1  # the edge shared with the smaller neighbour
        merged.append({"range": [float(edges[j]), float(edges[j + 1])], "n": int(counts[j]),
                       "into": [float(edges[k - 1]), float(edges[k + 1])]})  # fmt: skip
        edges = np.delete(edges, k)
        hi -= 1
    counts = np.histogram(v, bins=edges)[0] if len(edges) > 1 else np.zeros(0, int)
    kept = counts[lo : hi + 1]
    return {"edges": edges.tolist(), "lo": lo, "hi": hi, "kept_edges": edges[lo : hi + 2].tolist(),
            "counts": kept.tolist(), "dropped": dropped, "merged": merged, "n": len(v), "n_binned": int(kept.sum()),
            "n_dropped": len(v) - int(kept.sum()), "cfg": dict(cfg)}  # fmt: skip


def level_of(v: float | None, b: dict[str, Any]) -> int | None:
    """The level of a measured value under binning() result b: its kept bin, 0 = the lowest kept bin; None for None,
    nan, a value outside the edges or in a dropped bin."""
    if v is None or not math.isfinite(v):
        return None
    i = base.bin_index(v, b["edges"])
    return None if i is None or not b["lo"] <= i <= b["hi"] else i - b["lo"]


def bin_edges(values: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """The kept bins' edges of binning(values, cfg) (with edge "drop", read levels with level_of: a value on the
    upper edge of the kept range may belong to a dropped bin above it)."""
    return np.asarray(binning(values, cfg)["kept_edges"], float)


def measured_binning(items: Sequence[Item], cfg: dict[str, Any], smoke: bool = False) -> tuple[list[Item], dict]:
    """Items under one fixed prompt binned by a value measured on them (natural variation), and the binning report
    (binning(): edges, counts, dropped and merged bins). cfg = {run: a gate run (dir or glob) with per_item.jsonl,
    key: the column that assigns the level (the bin half, exp07 "agreement_bin", exp08 "refusal_rate_bin"),
    score_key: the column that becomes levels.measured_value, the level's measured target (the score half,
    "agreement_score" / "refusal_rate_score"; default: key), bins: edges | quantiles: k, min_rows, edge ("merge" |
    "drop"; binning), fields: per-item columns copied to meta (strata for exp11, e.g. modal_correct, abstain_rate,
    category; a target such as abstain_rate_score)}; level "measured" = the kept bin (level_of), "measured_value" the
    score, meta "measured_edges" the kept edges. Items without a finite bin value, outside the edges or in a dropped
    bin are left out (n_dropped in the report)."""
    run = resolve_run(cfg["run"], smoke=smoke)
    rows = {r["id"]: r for r in io.read_jsonl(run / "per_item.jsonl")}
    key, score = cfg["key"], cfg.get("score_key") or cfg["key"]

    def mid(it: Item) -> str:  # the measured item's id (a post-answer rendering carries its source item's id)
        return it.meta.get("measured_id", it.id)

    def val(it: Item, k: str) -> float | None:
        x = rows.get(mid(it), {}).get(k)
        return float(x) if x is not None and math.isfinite(x) else None

    ok = [it for it in items if val(it, key) is not None]
    b = binning(np.array([val(it, key) for it in ok]), cfg)
    out = []
    for it in ok:
        lv = level_of(val(it, key), b)
        if lv is None:
            continue
        sc = val(it, score)
        levels = {**it.levels, "measured": float(lv), "measured_value": math.nan if sc is None else sc}
        extra = {f: rows[mid(it)].get(f) for f in cfg.get("fields") or []}
        meta = {**it.meta, **extra, "measured_from": str(run), "measured_edges": b["kept_edges"]}
        out.append(replace(it, levels=levels, level_key="measured", meta=meta))
    return out, {**b, "key": key, "score_key": score, "run": str(run), "n_items": len(out)}


def measured_levels(items: Sequence[Item], cfg: dict[str, Any], smoke: bool = False) -> list[Item]:
    """measured_binning's items (its report dropped)."""
    return measured_binning(items, cfg, smoke)[0]


def layer_list(layers: Any, n: int) -> list[int]:
    """'all', an explicit list, or {"n": k}: the layers at depth fractions 1/(k+1), ..., k/(k+1)."""
    if layers == "all":
        return list(range(n))
    if isinstance(layers, dict):
        k = int(layers["n"])
        return sorted({n * (i + 1) // (k + 1) for i in range(k)})
    out = [int(x) for x in layers]
    if any(not 0 <= x < n for x in out):
        raise ValueError(f"layers {out} outside 0..{n - 1}")
    return out


def task_items(
    task: str,
    task_params: dict[str, Any],
    where: dict[str, Any] | None,
    seed: int,
    twin_levels: Sequence[float] | None = None,
) -> list[Item]:
    """TASKS[task].build(task_params, seed), filtered by select(where); `paths` as a LIST (linepos books) builds once
    per path; as a dict (confidence, refusal: source -> file) it is the task's own param. `twin_levels`: every
    filtered item with a twin rendered at each of those levels (twins.harvest_twins)."""
    mod = TASKS[task]
    tp = dict(task_params)
    paths = tp.pop("paths") if isinstance(tp.get("paths"), list) else None
    items = [it for path in paths for it in mod.build({**tp, "path": path}, seed)] if paths else mod.build(tp, seed)
    items = select(items, where)
    return twins.harvest_twins(items, [float(x) for x in twin_levels]) if twin_levels else items


@dataclass
class Harvest:
    """Rows, their fp32 reads per layer, neutral reference reads, unsteered readout values and splits; `dropped` =
    item id -> marker reads dropped because their token runs past the read character (make_rows). With companions
    (params.companions): comp_rows {format: its rendering of each row, aligned with rows}, comp_items {id: the
    renderings' items}, comp_values {"value@k" / "mass@k": [n]} (their unsteered readouts, readouts.for_item "own")
    and prefix_dropped {item id: the formats whose token prefix up to the anchor differed: the row was dropped}."""

    rows: list[Row]
    neutral: list[Row]
    layers: list[int]
    acts: dict[int, np.ndarray]
    ref: dict[int, np.ndarray]
    values: dict[str, np.ndarray]
    split: dict[str, Any]
    dropped: dict[str, int] = field(default_factory=dict)
    comp_rows: dict[str, list[Row]] = field(default_factory=dict)
    comp_items: dict[str, Item] = field(default_factory=dict)
    comp_values: dict[str, np.ndarray] = field(default_factory=dict)
    prefix_dropped: dict[str, list[str]] = field(default_factory=dict)
    also: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)  # params.also_read: {read: {layer: acts}}

    def dropped_reads(self) -> dict[str, Any]:
        """{total, items, per_item} of the dropped misaligned reads, for summary.json."""
        return {"total": sum(self.dropped.values()), "items": len(self.dropped), "per_item": dict(self.dropped)}

    @property
    def companions(self) -> list[str]:
        return list(self.comp_rows)

    def prefix_drops(self) -> dict[str, Any]:
        """{rows, per_format, per_item} of the rows dropped because a companion's token prefix differed (summary)."""
        per: dict[str, int] = {}
        for fmts in self.prefix_dropped.values():
            for f in fmts:
                per[f] = per.get(f, 0) + 1
        return {"rows": len(self.prefix_dropped), "per_format": per, "per_item": dict(self.prefix_dropped),
                "rule": "a row is kept iff every companion rendering reads its anchor at the same token with the same "
                        "token prefix (prompts.same_prefix)"}  # fmt: skip

    @property
    def levels(self) -> np.ndarray:
        return levels_of(self.rows)

    @property
    def items(self) -> np.ndarray:
        return np.array([r.item for r in self.rows])

    @property
    def templates(self) -> np.ndarray:
        return np.array([r.template for r in self.rows])

    @property
    def ids(self) -> np.ndarray:
        return np.array([r.id for r in self.rows])

    def cov(self, key: str) -> np.ndarray:
        return np.array([r.cov.get(key, math.nan) for r in self.rows])

    def by(self, key: str | None) -> np.ndarray | None:
        """The rows' covariate `key` as behaviour buckets; None when no row has it (budget behaviour_by "framing":
        only forced-choice rows do, so other Gate B readouts keep one pooled table); raises if only some rows do."""
        if key is None:
            return None
        v = self.cov(key)
        if np.isnan(v).all():
            return None
        if np.isnan(v).any():
            raise ValueError(f"behaviour_by {key!r}: {int(np.isnan(v).sum())} of {len(v)} rows lack it")
        return v

    def dial(self) -> Harvest:
        """The harvest without its descriptive-level rows (split.descriptive, budget r = 0): what geometry analyses."""
        keep = ~self.split.get("descriptive", np.zeros(len(self.rows), bool))
        if keep.all():
            return self
        return self.take(np.flatnonzero(keep))

    def take(self, idx: np.ndarray) -> Harvest:
        """The harvest's rows `idx` (every per-row array, split mask, companion rendering and value cut alike; the
        neutral reference, levels lists and companion items kept)."""
        idx = np.asarray(idx, int)
        return replace(self, rows=[self.rows[i] for i in idx], acts={k: v[idx] for k, v in self.acts.items()},
                       values={k: v[idx] for k, v in self.values.items()},
                       split={k: v[idx] if isinstance(v, np.ndarray) else v for k, v in self.split.items()},
                       comp_rows={k: [v[i] for i in idx] for k, v in self.comp_rows.items()},
                       comp_values={k: v[idx] for k, v in self.comp_values.items()},
                       also={n: {ly: a[idx] for ly, a in v.items()} for n, v in self.also.items()})  # fmt: skip

    def decision(self) -> list[int]:
        """Neutral rows read at their last token (KL rows and the ACE "off" class)."""
        return [i for i, r in enumerate(self.neutral) if r.read_at == -1]

    def off(self, layer: int) -> np.ndarray:
        return self.ref[layer][self.decision()]


@dataclass
class Ctx:
    """What every model stage needs: the model, its tokenizer and spec, the items by id, params and the seed (`ks`:
    the curve dimension rule's result per layer, computed once; `fit_ks`: per (layer, fit rows); `ws`: the spike
    whitener per layer)."""

    model: Any
    tok: Any
    spec: models.ModelSpec
    items: dict[str, Item]
    p: dict[str, Any]
    seed: int
    ks: dict[int, dict[str, Any]] = field(default_factory=dict)
    ws: dict[int, Any] = field(default_factory=dict)  # the spike whitener per layer (pc_space spike_whitened)
    fit_ks: dict[tuple[int, bytes], dict[str, Any]] = field(default_factory=dict)  # fit_k per fit's rows
    fallbacks: list[dict[str, Any]] = field(default_factory=list)  # note_fallback: every fit rule that fell back


def note_fallback(ctx: Ctx, kind: str, used: str, why: str, /, **where: Any) -> None:
    """Record that a fit rule fell back (`kind`: what fell back, `used`: what was used instead, `why`, and where: the
    fit, layer, ...) in ctx.fallbacks, once per distinct record; exp12 writes the confirm's to summary.json fallbacks,
    where a confirmatory exp13 reads them."""
    rec = {"kind": kind, "used": used, "why": why, **where}
    if rec not in ctx.fallbacks:
        ctx.fallbacks.append(rec)
        get_logger("pipeline").warning(f"fit fallback: {rec}")


def note_fit_fallbacks(ctx: Ctx, fit: steer.Fit, /, **where: Any) -> steer.Fit:
    """note_fallback for each fallback steer.fit records only in fit.info: in-sample knots ("knots": a level without
    two clusters in each cross-fit half) and plain-mean centroids ("fit_centroids": the fixed effects leave a level
    contrast unidentified). Returns the fit."""
    cf = fit.info.get("crossfit") or {}
    if "fallback" in cf:
        note_fallback(ctx, "knots", "in-sample knots", str(cf["fallback"]), **where)
    adj = (fit.info.get("adjusted") or {}).get("fallback")
    if adj:
        note_fallback(ctx, "fit_centroids", "plain means", str(adj), **where)
    return fit


def row_ok(row: Row, where: dict[str, Any] | None) -> bool:
    """Whether a row's covariates lie inside every [lo, hi] of `where` (None bounds are open; missing = outside)."""
    for k, (lo, hi) in (where or {}).items():
        v = row.cov.get(k, math.nan)
        if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
            return False
    return True


COMPANION_READOUT = "own"  # readouts.for_item dispatches on the rendering's meta.format (contract C1)


def companion_rows(
    ctx: Ctx, rows: Sequence[Row], names: Sequence[str]
) -> tuple[list[Row], dict[str, list[Row]], dict[str, Item], dict[str, list[str]]]:
    """Each row's record in every companion format (TASKS[task].formats(item, names), contract C1), read at the row's
    own anchor (prompts.anchor_read). A row whose renderings do not all read the anchor at its token with its token
    prefix (prompts.same_prefix; e.g. punctuation glued to format-specific text) is dropped from every format and
    counted. Returns (the kept rows, {format: renderings aligned with them, row ids "<row id>|<format>"}, the
    renderings' items by id, {item id: the formats whose prefix differed})."""
    if not names or not rows:
        return list(rows), {}, {}, {}
    mod = TASKS[ctx.items[rows[0].item].task]
    keep: list[Row] = []
    out: dict[str, list[Row]] = {k: [] for k in names}
    items: dict[str, Item] = {}
    dropped: dict[str, list[str]] = {}
    for r in rows:
        it = ctx.items[r.item]
        if r.read not in it.meta.get("anchors", {}):
            raise ValueError(f"params.companions need rows read at an anchor every format shares (params.read); row "
                             f"{r.id!r} reads {r.read!r} (anchors {sorted(it.meta.get('anchors', {}))})")  # fmt: skip
        got = mod.formats(it, list(names))
        missing = [k for k in names if k not in got]
        if missing:
            raise ValueError(f"{it.task}.formats gave no rendering {missing} of item {it.id!r}")
        made = {}
        for k in names:
            ids, at = anchor_read(ctx.tok, ctx.spec, got[k], r.read)
            made[k] = Row(f"{r.id}|{k}", got[k].id, r.template, r.read, r.level, ids, at, dict(r.cov))
        bad = [k for k in names if not same_prefix(r, made[k])]
        if bad:
            dropped[r.item] = bad
            continue
        keep.append(r)
        for k in names:
            out[k].append(made[k])
            items[got[k].id] = got[k]
    return keep, out, items, dropped


def companion_values(ctx: Ctx, comp_rows: dict[str, list[Row]], comp_items: dict[str, Item]) -> dict[str, np.ndarray]:
    """{"value@k", "mass@k": [n]}: each companion rendering's unsteered readout (readouts.for_item "own" of its item)
    and label mass (passes.label_mass; nan for a one-label readout), from passes.harvest without reads."""
    out: dict[str, np.ndarray] = {}
    for k, crs in comp_rows.items():
        ros = readouts_of(ctx.tok, ctx.spec, comp_items, crs, COMPANION_READOUT)
        _, v = harvest(ctx.model, ctx.tok, crs, [], {COMPANION_READOUT: ros}, ctx.p["bs"], max_bs=ctx.p["plain_bs"])
        out[f"value@{k}"] = v[COMPANION_READOUT]
        out[f"mass@{k}"] = v.get(f"{COMPANION_READOUT}_mass", np.full(len(crs), math.nan))
    return out


def build_harvest(ctx: Ctx, items: Sequence[Item]) -> Harvest:
    """Rows of the items (params read, level_key, level_bin, level_range, max_reads, per_level), splits, neutral rows,
    and one hooked pass reading params.layers (plus the readouts) on both. With params.companions: one fit row per
    record read at the anchor (params.read), its companion renderings aligned (companion_rows: rows whose prefix
    differs across formats are dropped and counted, before per_level) and read without acts (companion_values)."""
    p = ctx.p
    dropped: dict[str, int] = {}
    rows = make_rows(
        ctx.tok,
        ctx.spec,
        items,
        read=p["read"],
        level_key=p["level_key"],
        level_bin=p["level_bin"],
        level_range=p["level_range"],
        max_reads=p["max_reads"],
        seed=ctx.seed,
        dropped=dropped,
    )
    if dropped:
        get_logger("pipeline").info(
            f"dropped {sum(dropped.values())} reads in {len(dropped)} items: token runs past the read character"
        )
    rows = [r for r in rows if row_ok(r, p["row_where"])]
    rows, crows, citems, pdrop = companion_rows(ctx, rows, p["companions"] or [])
    if pdrop:
        get_logger("pipeline").info(f"dropped {len(pdrop)} rows: a companion's token prefix differs up to the anchor")
    keep = per_level(levels_of(rows), p["per_level"], ctx.seed)
    rows = [rows[i] for i in keep]
    crows = {k: [v[i] for i in keep] for k, v in crows.items()}
    citems = {r.item: citems[r.item] for v in crows.values() for r in v}
    split = splits(rows, **p["split"], seed=ctx.seed, units=cluster_ids(ctx.items, rows, p["split"]["dev_by"]))
    check_split_by_base(ctx, rows, split)
    nrows = neutral_rows(ctx.tok, ctx.spec, neutral_items(ctx.spec, p["n_neutral"]), p["neutral_positions"])
    layers = layer_list(p["layers"], models.n_layers(ctx.model))
    extra = also_rows(ctx, rows, p["also_read"] or [])  # the same prompts read elsewhere: one forward reads both
    every = rows + [r for v in extra.values() for r in v]
    ros = {name: readouts_of(ctx.tok, ctx.spec, ctx.items, every, name) for name in p["readouts"]}
    acts, values = harvest(ctx.model, ctx.tok, every, layers, ros, p["bs"], max_bs=p["plain_bs"])
    n = len(rows)
    also = {name: {ly: a[n * (j + 1) : n * (j + 2)] for ly, a in acts.items()} for j, name in enumerate(extra)}
    acts, values = {ly: a[:n] for ly, a in acts.items()}, {k: v[:n] for k, v in values.items()}
    ref, _ = harvest(ctx.model, ctx.tok, nrows, layers, {}, p["bs"], max_bs=p["plain_bs"])
    cvals = companion_values(ctx, crows, citems)
    return Harvest(rows, nrows, layers, acts, ref, values, split, dropped, crows, citems, cvals, pdrop, also)


def also_rows(ctx: Ctx, rows: Sequence[Row], names: Sequence[str]) -> dict[str, list[Row]]:
    """params.also_read: each row's own prompt read at another position (descriptive; Harvest.also): "decision" /
    "question" its last token, any other name the item's anchor of that name (prompts.anchor_read; the same prompt, so
    the passes.harvest forward that reads the row reads it too). Rows must be whole prompts (decision or anchor reads)."""
    out: dict[str, list[Row]] = {}
    for name in names:
        got = []
        for r in rows:
            if name in ("decision", "question"):
                ids, at = list(r.ids), -1
            else:
                ids, at = anchor_read(ctx.tok, ctx.spec, ctx.items[r.item], name)
            if list(ids) != list(r.ids):
                raise ValueError(
                    f"params.also_read {name!r}: row {r.id!r} is not its item's whole prompt (a marker read)"
                )
            got.append(Row(f"{r.item}@{name}", r.item, r.template, name, r.level, list(r.ids), at, dict(r.cov)))
        out[name] = got
    return out


def position_r2(h: Harvest, layers: Sequence[int], clusters: np.ndarray, seed: int) -> dict[str, Any] | None:
    """Descriptive (exp11): the dev CV R^2 of the level at the fit's read and at each params.also_read position, per
    layer (r2_by_layer's rows and folds): which position predicts L better (refusal: the request anchor vs the
    post-instruction decision token, arXiv 2507.11878). None without also_read reads."""
    if not h.also:
        return None
    mask = h.split["dev"] & h.split["train"]
    fit_read = h.rows[0].read if h.rows else None
    out = {str(fit_read): {str(ly): dev_r2(h.acts[ly], h.levels, clusters, mask, seed) for ly in layers}}
    for name, acts in h.also.items():
        out[name] = {str(ly): dev_r2(acts[ly], h.levels, clusters, mask, seed) for ly in layers if ly in acts}
    return {"r2": out, "fit_read": fit_read, "rows": "dev training-level rows", "role": "descriptive, never gating"}


def check_split_by_base(ctx: Ctx, rows: Sequence[Row], split: dict[str, Any]) -> None:
    """A harvest whose bases span levels (twins, lists) must split dev / test by base (split.dev_by meta.base), never
    by row, so no base is both a dev row (the pick's fit) and a test row (the confirm's eval)."""
    un = base_units(ctx, rows)
    both = set(un[split["dev"]].tolist()) & set(un[split["test"]].tolist())
    if both and spans_levels(un, levels_of(rows)):
        raise ValueError(f"{len(both)} bases have rows in both dev and test (e.g. {sorted(both)[:3]}): bases span "
                         f"levels here, so split by them (params.split.dev_by: meta.base)")  # fmt: skip


def save_harvest(run_dir: Path, h: Harvest, items: Sequence[Item]) -> None:
    used = {r.item for r in h.rows}
    base.write_items(run_dir / "items.jsonl", [it for it in items if it.id in used])
    save_rows(run_dir / "rows.jsonl", h.rows)
    save_rows(run_dir / "neutral_rows.jsonl", h.neutral)
    for layer in h.layers:
        extra = {f"acts@{n}": v[layer] for n, v in h.also.items()}  # params.also_read (descriptive)
        io.save_npz(run_dir / f"acts_L{layer:03d}.npz", acts=h.acts[layer], ref=h.ref[layer], **extra)
    masks = {k: v for k, v in h.split.items() if isinstance(v, np.ndarray)}
    io.save_npz(run_dir / "meta.npz", levels=h.levels, **masks, **{f"value_{k}": v for k, v in h.values.items()})
    comp: dict[str, Any] = {}
    if h.comp_rows:  # rows@<k>.jsonl and items@<k>.jsonl per companion, their values in companions.npz
        for k, crs in h.comp_rows.items():
            save_rows(run_dir / f"rows@{k}.jsonl", crs)
            base.write_items(run_dir / f"items@{k}.jsonl", [h.comp_items[r.item] for r in crs])
        io.save_npz(run_dir / "companions.npz", **h.comp_values)
        comp = {"companions": h.companions, "prefix_dropped": h.prefix_drops()}
    if h.also:
        comp["also_read"] = list(h.also)
    io.write_json(
        run_dir / "harvest.json",
        {
            "layers": h.layers,
            "readouts": list(h.values),
            **{k: v for k, v in h.split.items() if not isinstance(v, np.ndarray)},
            "dropped_reads": h.dropped_reads(),
            **comp,
        },
    )


def rotate(h: Harvest, heldout: Sequence[float] | None) -> Harvest:
    """The harvest under a pre-registered held-out rotation (params.split.heldout; None: its own split, unchanged):
    the train / held-out masks and level lists re-derived from the same rows by base.rotate_levels (budgets' rotation
    B: held out 3, 6, train 1, 2, 4, 5, 7). The dev / test masks (the harvest's own base split, never redrawn), the
    extrapolation and the descriptive levels stay as harvested; the leakage check reruns on the new sets, and
    split["rotation"] records the override beside the harvest's own held-out levels."""
    if heldout is None:
        return h
    s = h.split
    train_lv, held_lv = base.rotate_levels(s["train_levels"], s["heldout_levels"], heldout)
    train, held = np.isin(h.levels, train_lv), np.isin(h.levels, held_lv)
    steer.leakage_check(h.ids[train], h.ids[held | s["extrap"] | s["descriptive"]])
    rec = {"heldout": held_lv, "harvest_heldout": [float(x) for x in s["heldout_levels"]]}
    return replace(h, split={**s, "train": train, "heldout": held, "train_levels": train_lv, "heldout_levels": held_lv,
                             "rotation": rec})  # fmt: skip


def split_record(split: dict[str, Any]) -> dict[str, Any]:
    """The levels a run used (summary.json / chosen_layer.json / candidates.json `split`): train, held-out,
    extrapolation and descriptive levels, and `heldout_override`, the rotation's held-out levels (None: the
    harvest's own split, rotation A)."""
    return {"train_levels": [float(x) for x in split["train_levels"]],
            "heldout_levels": [float(x) for x in split["heldout_levels"]],
            "extrap_level": split.get("extrap_level"), "descriptive_levels": split.get("descriptive_levels", []),
            "heldout_override": (split.get("rotation") or {}).get("heldout")}  # fmt: skip


def rotated_levels(run_dir: Path, heldout: Sequence[float] | None) -> list[float]:
    """The held-out levels a harvest run (its harvest.json) has under the rotation `heldout`, without loading it."""
    info = io.read_json(Path(run_dir) / "harvest.json")
    return base.rotate_levels(info["train_levels"], info["heldout_levels"], heldout)[1]


def load_harvest(run_dir: Path, layers: Sequence[int] | None = None, heldout: Sequence[float] | None = None) -> Harvest:
    """A harvest run's rows, reads at `layers` (None: all) and splits, under the held-out rotation `heldout` (rotate;
    None: its own split)."""
    info = io.read_json(run_dir / "harvest.json")
    meta = io.load_npz(run_dir / "meta.npz")
    use = list(info["layers"]) if layers is None else [int(x) for x in layers]
    files = {layer: io.load_npz(run_dir / f"acts_L{layer:03d}.npz") for layer in use}
    split = {k: meta[k].astype(bool) for k in ("train", "heldout", "extrap", "dev", "test")}
    desc = meta.get("descriptive")  # older harvests have none
    split["descriptive"] = np.zeros(len(meta["levels"]), bool) if desc is None else desc.astype(bool)
    split.update({k: v for k, v in info.items() if k in ("train_levels", "heldout_levels", "extrap_level")})
    split["descriptive_levels"] = info.get("descriptive_levels", [])
    h = Harvest(
        rows=load_rows(run_dir / "rows.jsonl"),
        neutral=load_rows(run_dir / "neutral_rows.jsonl"),
        layers=use,
        acts={k: f["acts"] for k, f in files.items()},
        ref={k: f["ref"] for k, f in files.items()},
        values={k[6:]: v for k, v in meta.items() if k.startswith("value_")},
        split=split,
        dropped=info.get("dropped_reads", {}).get("per_item", {}),
    )
    names = list(info.get("companions") or [])
    if names:  # save_harvest's companion files
        h.comp_rows = {k: load_rows(run_dir / f"rows@{k}.jsonl") for k in names}
        h.comp_items = {it.id: it for k in names for it in base.read_items(run_dir / f"items@{k}.jsonl")}
        h.comp_values = dict(io.load_npz(run_dir / "companions.npz"))
        h.prefix_dropped = dict((info.get("prefix_dropped") or {}).get("per_item") or {})
    h.also = {n: {ly: f[f"acts@{n}"] for ly, f in files.items()} for n in info.get("also_read") or []}
    return rotate(h, heldout)


def _limit_threads(n: int) -> None:
    """Worker initializer: n BLAS / OpenMP threads per process (kept for the worker's life)."""
    from threadpoolctl import threadpool_limits

    global _LIMIT
    _LIMIT = threadpool_limits(limits=n)


_LIMIT: Any = None


class Pool:
    """CPU work off the GPU's critical path: `workers` > 1 runs submitted functions in spawned worker processes (spawn:
    safe with a CUDA model in the parent; `threads` BLAS threads each), else inline. submit() returns a Future. The
    workers never exceed OMP_NUM_THREADS // threads when that is set (the lanes runner caps a job's threads)."""

    def __init__(self, workers: int = 1, threads: int = 2) -> None:
        self.ex = None
        cap = os.environ.get("OMP_NUM_THREADS")
        if cap and cap.isdigit():
            workers = min(workers, max(1, int(cap) // threads))
        if workers > 1:
            import multiprocessing as mp

            self.ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_limit_threads,
                                          initargs=(threads,))  # fmt: skip

    def submit(self, fn: Any, *args: Any, **kw: Any) -> Future:
        if self.ex is not None:
            return self.ex.submit(fn, *args, **kw)
        f: Future = Future()
        try:
            f.set_result(fn(*args, **kw))
        except Exception as e:  # surfaces at result(), as a worker's error would
            f.set_exception(e)
        return f

    def close(self) -> None:
        if self.ex is not None:
            self.ex.shutdown()


def r2_by_layer(h: Harvest, layers: Sequence[int], clusters: np.ndarray, seed: int) -> dict[int, float]:
    """Dev-split CV R^2 of the level value per layer (training levels, dev items; folds by `clusters`)."""
    mask = h.split["dev"] & h.split["train"]
    return {layer: dev_r2(h.acts[layer], h.levels, clusters, mask, seed) for layer in layers}


def submit_geometry(
    pool: Pool,
    h: Harvest,
    layers: Sequence[int],
    p: dict[str, Any],
    seed: int,
    *,
    clusters: np.ndarray,
    n_null: int,
    n_boot: int,
    acts: dict[int, np.ndarray] | None = None,
    weights: np.ndarray | None = None,
    rows: np.ndarray | None = None,
) -> dict[int, Future]:
    """geometry.analyse per layer (reference: neutral reads when params.whiten), as futures of `pool`; `acts`
    replaces the harvest's reads (planted codes), `rows` restricts to some rows, `weights` reweights them."""
    sel = np.arange(len(h.rows)) if rows is None else np.asarray(rows)
    nz = None if not p["nuisance"] else np.stack([h.cov(k) for k in p["nuisance"]], 1)[sel]
    out = {}
    for layer in layers:
        X = (h.acts if acts is None else acts)[layer][sel]
        ref = h.ref[layer] if p["whiten"] else None
        out[layer] = pool.submit(geometry.analyse, X, h.levels[sel], clusters[sel], nuisance=nz, reference=ref,
                                 seed=seed, n_null=n_null, n_boot=n_boot, weights=weights)  # fmt: skip
    return out


def sweep(
    h: Harvest,
    layers: Sequence[int],
    p: dict[str, Any],
    seed: int,
    *,
    clusters: np.ndarray,
    n_null: int,
    n_boot: int,
    pool: Pool | None = None,
) -> tuple[dict[int, dict], dict[int, float]]:
    """geometry.analyse per layer (reference: neutral reads when params.whiten; in `pool`'s workers when given) and
    the dev-split CV R^2 on training levels per layer; `clusters` (cluster_ids of params.cluster_by) are the resampling
    unit of both, probe folds included, so renderings of one problem never sit on both sides of a split."""
    futures = submit_geometry(pool or Pool(), h, layers, p, seed, clusters=clusters, n_null=n_null, n_boot=n_boot)
    r2 = r2_by_layer(h, layers, clusters, seed)
    return {layer: f.result() for layer, f in futures.items()}, r2


def base_units(ctx: Ctx, rows: Sequence[Row]) -> np.ndarray:
    """Each row's base transcript (meta.base) when every item has one, else its item: the unit of evaluation samples
    and, where bases span levels (budget transcripts, lists), of the cross-fit halves and the fit / evaluation
    separation (fold_units)."""
    vals = [ctx.items[r.item].meta.get("base") if r.item in ctx.items else None for r in rows]
    if rows and all(v is not None for v in vals):
        return np.array([str(v) for v in vals])
    return np.array([r.item for r in rows])


def spans_levels(units: np.ndarray, levels: np.ndarray) -> bool:
    """Whether some unit has rows at two levels (twinned bases, a list's cuts): then evaluation rows are drawn as whole
    units, and the cross-fit splits and leaves out bases (fold_units)."""
    seen: dict[str, float] = {}
    return any(seen.setdefault(str(u), float(x)) != float(x) for u, x in zip(units, levels, strict=True))


def _by_unit(units: np.ndarray, n: int | None, seed: int, max_share: float = 1.0) -> np.ndarray:
    """Sorted indices of whole units, taken in seeded random order until about n rows (all when n is None), from at
    most max_share of the units."""
    uniq, counts = np.unique(units, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))[: max(1, math.floor(max_share * len(uniq)))]
    take = order if n is None else order[: int(np.searchsorted(np.cumsum(counts[order]), n)) + 1]
    return np.flatnonzero(np.isin(units, uniq[take]))


def _eval_rows(
    ctx: Ctx, h: Harvest, mask: np.ndarray, n: int | None, seed: int, max_share: float = 1.0
) -> tuple[np.ndarray, list[Row], list]:
    """About n rows of `mask` to steer or read: spread over the levels (prompts.per_level), or whole units (base_units)
    when a unit spans levels, from at most max_share of them, so no base is split across a sample."""
    idx = np.flatnonzero(mask)
    un = base_units(ctx, [h.rows[i] for i in idx])
    if spans_levels(un, h.levels[idx]):
        idx = idx[_by_unit(un, n, seed, max_share)]
    else:
        idx = idx[per_level(h.levels[idx], n, seed, total=True)]
    rows = [h.rows[i] for i in idx]
    return idx, rows, readouts_of(ctx.tok, ctx.spec, ctx.items, rows, ctx.p["readout"])


def fold_units(ctx: Ctx, h: Harvest, pool: np.ndarray) -> np.ndarray:
    """Each harvested row's cross-fit unit, the unit of the folds and of the fit / evaluation separation: its base
    (base_units) when some base in `pool` spans levels (twinned budgets, lists: a base goes wholly to one side), else
    its bootstrap cluster (params.cluster; confidence and refusal: template, the source record), so items at one level
    are split, and left out of their own fold's fit, by the unit the bootstrap resamples."""
    un = base_units(ctx, h.rows)
    if spans_levels(un[pool], h.levels[pool]):
        return un
    return units(ctx, h.rows)["cluster"]


def unit_name(ctx: Ctx, h: Harvest, pool: np.ndarray) -> str:
    """What fold_units uses for `pool`, for summary.json."""
    un = base_units(ctx, h.rows)
    return "base (meta.base, else item)" if spans_levels(un[pool], h.levels[pool]) else f"cluster ({ctx.p['cluster']})"


def fit_mask_without(ctx: Ctx, h: Harvest, pool: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The fit's rows: `pool` minus every row of a unit (fold_units: the base where bases span levels, else the
    bootstrap cluster) that has a row in idx (the evaluated rows), so no unit is in both the fit and the evaluation;
    checked."""
    fu = fold_units(ctx, h, pool)
    out = pool & ~np.isin(fu, fu[idx])
    steer.leakage_check(fu[out], fu[idx])
    return out


CROSSFIT_SEED = 8  # the halves' seed offset (ctx.seed + 8): a fixed, pre-registered split of the evaluated units


def crossfit(ctx: Ctx, h: Harvest, pool: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Two-fold cross-fitting by unit (fold_units: the base where bases span levels, else the bootstrap cluster, as
    confidence and refusal items at one level each): (the fold of each evaluated row idx, the fit rows of each fold).
    The evaluated units are split into two seeded halves A and B (bases as wholes; units at one level within each
    level, alternating in seeded order, so both folds' fits keep every level); fold A's arms are fitted on `pool` minus
    every row of A's units (fit_mask_without, leakage-checked), so they see every training row of the units not
    evaluated AND of half B, and score half A; then the reverse. No unit is in both a fit and the evaluation it scores.
    One fold (a single fit, fit_mask_without) where cross-fitting adds nothing: no evaluated unit in the pool
    (params.fit_on "dev" in the confirm: the evaluated test units are not in it), or fewer than two evaluated units. A
    fold whose fit would lose one of the pool's levels (a level whose only units are evaluated in that fold) raises;
    in smoke runs the one in-sample fit is kept instead (recorded: note_fallback; its leakage check fails)."""
    fu = fold_units(ctx, h, pool)
    ev = np.unique(fu[idx])
    if len(ev) < 2 or not np.isin(fu[pool], ev).any():
        return np.zeros(len(idx), int), [fit_mask_without(ctx, h, pool, idx)]
    order = np.random.default_rng(ctx.seed + CROSSFIT_SEED).permutation(ev)
    if spans_levels(base_units(ctx, h.rows)[pool], h.levels[pool]):
        half_a = set(order[: len(ev) // 2].tolist())
    else:  # within each level (a unit by its lowest level; the stable sort keeps the seeded order inside a level)
        low = {u: float(h.levels[idx][fu[idx] == u].min()) for u in ev.tolist()}
        half_a = set(sorted(order.tolist(), key=lambda u: low[u])[0::2])
    fold = np.array([0 if u in half_a else 1 for u in fu[idx]])
    masks = [fit_mask_without(ctx, h, pool, idx[fold == k]) for k in (0, 1)]
    need = set(h.levels[pool].tolist())
    lost = {k: sorted(need - set(h.levels[m].tolist())) for k, m in enumerate(masks)}
    short = {k: v for k, v in lost.items() if v}
    if short:
        msg = f"cross-fit: a fold's fit has no row at levels {short} (fold: levels); too few units per level to cross"
        if not ctx.p.get("smoke"):
            raise ValueError(msg)
        note_fallback(ctx, "crossfit", "one in-sample fit (smoke)", msg)
        return np.zeros(len(idx), int), [pool.copy()]
    return fold, masks


def crossfit_leakage(
    ctx: Ctx, h: Harvest, pool: np.ndarray, idx: np.ndarray, fold: np.ndarray, masks: Sequence[np.ndarray]
) -> dict[str, Any]:
    """The cross-fit's leakage check, recomputed from its output (not from how it was built): per fold, the evaluated
    rows in that fold's fit, the evaluated units (fold_units) with a row in it, and its rows off the training levels;
    passed iff every count is 0. pipeline.confirm raises on a failure in a confirmatory run."""
    fu, train = fold_units(ctx, h, pool), h.split["train"]
    per = []
    for k, m in enumerate(masks):
        ev = np.asarray(idx)[fold == k]
        per.append({"eval_rows_in_fit": int(m[ev].sum()), "eval_units_in_fit": len(set(fu[ev]) & set(fu[m])),
                    "fit_rows_off_training_levels": int((m & ~train).sum())})  # fmt: skip
    return {"passed": all(v == 0 for d in per for v in d.values()), "unit": unit_name(ctx, h, pool), "per_fold": per}


def crossfit_summary(
    ctx: Ctx, h: Harvest, pool: np.ndarray, idx: np.ndarray, fold: np.ndarray, masks: list[np.ndarray]
) -> dict:
    """The fit and evaluation sizes per fold (rows and cross-fit units, fold_units; "n_*_bases" name the units) and the
    leakage check (crossfit_leakage), for summary.json."""
    fu = fold_units(ctx, h, pool)
    return {"folds": len(masks), "unit": unit_name(ctx, h, pool), "n_fit": [int(m.sum()) for m in masks],
            "n_fit_bases": [len(np.unique(fu[m])) for m in masks],
            "n_eval": [int((fold == k).sum()) for k in range(len(masks))],
            "n_eval_bases": [len(np.unique(fu[idx[fold == k]])) for k in range(len(masks))],
            "leakage_check": crossfit_leakage(ctx, h, pool, idx, fold, masks),
            "rule": "two-fold by unit: each half of the evaluated units scored by arms fitted on every other "
                    "training row, the other half's included" if len(masks) > 1 else "one fit (nothing to cross)"}  # fmt: skip


def fit_kw(ctx: Ctx, rows: Sequence[Row], layer: int | None = None, h: Harvest | None = None) -> dict[str, Any]:
    """steer.fit's rules for `rows` (params direction, curve_fit, pc_space, fit_fe, fit_nuisance): the cross-fit
    clusters (base_units), the fixed-effects groups (fe_groups), the nuisance covariates (row covariates; a missing one
    raises) and, for pc_space spike_whitened, the layer's whitener (whitener_of: needs h and layer). With base fixed
    effects (fit_fe meta.base) the nuisance acts on un-twinned rows only: a twinned row takes its base's mean, which
    the base effect absorbs (inside a k-cut base k = N - r moves with the level, so a spline in k would take r's
    within-base variation); with no un-twinned row it is left out."""
    p = ctx.p
    if p["pc_space"] not in ("raw", "spike_whitened"):
        raise ValueError(f"params.pc_space must be 'raw' or 'spike_whitened', got {p['pc_space']!r}")
    kw: dict[str, Any] = {"direction": p["direction"], "curve": p["curve_fit"], "clusters": base_units(ctx, rows)}
    fe, nuis = fit_adjust(ctx)
    if fe:
        kw["groups"] = fe_groups(ctx, rows, fe)
    if nuis:
        Z = np.array([[r.cov.get(k, math.nan) for k in nuis] for r in rows], float)
        if not np.isfinite(Z).all():
            raise ValueError(f"fit_nuisance {nuis}: missing on {int((~np.isfinite(Z)).any(1).sum())} rows")
        g = kw["groups"] if ([fe] if isinstance(fe, str) else list(fe)) == ["meta.base"] else None
        if g is not None:
            for b in {x for x in g.tolist() if x is not None}:
                m = g == b
                Z[m] = Z[m].mean(0)
        if g is None or any(x is None for x in g.tolist()):
            kw["nuisance"] = Z
    if p["pc_space"] == "spike_whitened" and h is not None and layer is not None:
        kw["whitener"] = whitener_of(ctx, h, layer)
    return kw


def fit_adjust(ctx: Ctx) -> tuple[Any, list[str] | None]:
    """(Fixed-effects field(s), nuisance covariates) of the steering fit: params.fit_fe / fit_nuisance, "task" resolved
    by the items' task (FIT_FE, FIT_NUISANCE; None for tasks without one)."""
    task = str(ctx.p.get("task") or (next(iter(ctx.items.values())).task if ctx.items else ""))
    fe = FIT_FE.get(task) if ctx.p["fit_fe"] == "task" else ctx.p["fit_fe"]
    nuis = FIT_NUISANCE.get(task) if ctx.p["fit_nuisance"] == "task" else ctx.p["fit_nuisance"]
    return fe or None, list(nuis) if nuis else None


def fe_groups(ctx: Ctx, rows: Sequence[Row], fe: str | Sequence[str]) -> np.ndarray:
    """The fixed-effects group of each row (params.fit_fe): "meta.base" = the base transcript of twinned rows
    (meta.twinned), None (one pooled group) for the rest, whose level moves with their prefix, so a base effect would
    be collinear with the nuisance; Item field(s) (confidence, refusal: meta.source, meta.category) = the stratum,
    their values joined."""
    fields = [fe] if isinstance(fe, str) else list(fe)
    if fields == ["meta.base"]:
        its = [ctx.items[r.item] for r in rows]
        return np.array([str(it.meta["base"]) if it.meta.get("twinned") else None for it in its], object)
    vals = [fe_field(ctx.items, rows, f) for f in fields]
    return np.array(["|".join(v) for v in zip(*vals, strict=True)], object)


def fe_field(items: dict[str, Item], rows: Sequence[Row], key: str) -> np.ndarray:
    """A fixed-effects field per row as strings, "None" where its value is None (confidence's meta.prop outside PopQA:
    those rows group by the other fields alone); a key no row's item carries at all raises (misspelt: it would pool
    every row)."""
    part, _, name = key.partition(".")

    def has(it: Item) -> bool:
        src = {"meta": it.meta, "levels": it.levels, "gold": it.gold}.get(part)
        return hasattr(it, key) if src is None else name in src

    if rows and not any(has(items[r.item]) for r in rows):
        raise ValueError(f"fixed-effects field {key!r} is missing on every row (e.g. {rows[0].item})")
    return np.array([str(field_of(items[r.item], key)) for r in rows])


def whitener_of(ctx: Ctx, h: Harvest, layer: int) -> Any:
    """The spike whitener of a layer (geometry.spike_whitener on the neutral reference reads, every position),
    computed once per layer (ctx.ws)."""
    if layer not in ctx.ws:
        ctx.ws[layer] = geometry.spike_whitener(h.ref[layer], seed=ctx.seed)
    return ctx.ws[layer]


def true_centroids(ctx: Ctx, h: Harvest, layer: int, levels: Sequence[float]) -> dict[float, np.ndarray]:
    """The real centroid of every harvested row at each level (the oracle arms' targets, the patch test's target acts;
    their only use of held-out rows): plain means, or (params.fit_fe / fit_nuisance) adjusted as the fit's centroids
    are (steer.adjusted_centroids over the rows of these levels; where those leave a level contrast unidentified, plain
    means, noted: note_fallback "true_centroids")."""
    want = sorted({float(x) for x in levels})
    m = np.isin(h.levels, want)
    if fit_adjust(ctx) == (None, None):
        return {t: h.acts[layer][h.levels == t].mean(0) for t in want}
    kw = fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(m)])
    try:
        lv, M, _ = steer.adjusted_centroids(h.acts[layer][m], h.levels[m], kw.get("groups"), kw.get("nuisance"))
    except steer.Unidentified as e:  # as the fit: plain means when the fixed effects leave a contrast unidentified
        note_fallback(ctx, "true_centroids", "plain means", str(e), layer=layer, levels=want)
        return {t: h.acts[layer][h.levels == t].mean(0) for t in want}
    return {float(a): M[i] for i, a in enumerate(lv)}


def table_of(ctx: Ctx, h: Harvest) -> dict:
    """The target behaviour table from every harvested (real, unsteered) row."""
    return behaviour(h.values[ctx.p["readout"]], h.levels, h.by(ctx.p["behaviour_by"]), ctx.p["target"])


def units(ctx: Ctx, rows: Sequence[Row]) -> dict[str, np.ndarray]:
    """Bootstrap units of rows from their items: "cluster" (params.cluster) and, with params.strata, "stratum"; each
    names an Item field (item_field)."""
    out = {"cluster": item_field(ctx.items, rows, ctx.p["cluster"])}
    if ctx.p["strata"]:
        out["stratum"] = item_field(ctx.items, rows, ctx.p["strata"])
    return out


def curve_k(ctx: Ctx, h: Harvest, layer: int) -> dict[str, Any]:
    """The curve's span dimension at a layer (u counted): params.k_pca if a number, else ("auto") span_k on the DEV
    training-level rows. Computed once per layer (ctx.ks). What the pick reports per layer and freezes for the
    confirm (whose evaluated test bases are not dev rows); the pick's own fits take fit_k."""
    if ctx.p["k_pca"] != "auto":
        return {"k": int(ctx.p["k_pca"]), "k_forced": False, "rule": "fixed (params.k_pca)"}
    if layer not in ctx.ks:
        m = h.split["dev"] & h.split["train"]
        w = whitener_of(ctx, h, layer) if ctx.p["pc_space"] == "spike_whitened" else None
        ctx.ks[layer] = span_k(ctx, h.acts[layer][m], h.levels[m], [h.rows[i] for i in np.flatnonzero(m)], w)
    return ctx.ks[layer]


def fit_k(ctx: Ctx, h: Harvest, layer: int, mask: np.ndarray) -> dict[str, Any]:
    """The span dimension of one fit: params.k_pca if a number (curve_k), else ("auto") span_k on that fit's own rows
    (mask), so no fit takes its curve dimension from rows outside it: in the pick each fold's curve is sized without
    the dev bases it steers and scores (curve_k, on every dev training-level row, read them too). Computed once per
    (layer, rows) (ctx.fit_ks)."""
    if ctx.p["k_pca"] != "auto":
        return curve_k(ctx, h, layer)
    key = (layer, np.packbits(np.asarray(mask, bool)).tobytes())
    if key not in ctx.fit_ks:
        w = whitener_of(ctx, h, layer) if ctx.p["pc_space"] == "spike_whitened" else None
        ctx.fit_ks[key] = span_k(ctx, h.acts[layer][mask], h.levels[mask], [h.rows[i] for i in np.flatnonzero(mask)], w)
    return ctx.fit_ks[key]


def span_k(ctx: Ctx, X: np.ndarray, q: np.ndarray, rows: Sequence[Row], whitener: Any = None) -> dict[str, Any]:
    """1 + the off-line centroid PCs above split-half noise (geometry.offline_rank, clusters from the rows' items), at
    least 1 and at most params.k_max - 1 of them. At least one is deliberate (k = 1 would make the curve the line),
    so with none above noise the comparison is degenerate: "k_forced" True says so (exp13 shows it). Too few items per
    level for the noise rule: 3 in smoke runs only; a full run raises. u by the run's direction rule (params.direction)
    on the plain centroids the noise rule reads; with `whitener` (pc_space spike_whitened) the rule runs in the
    whitened space, as the fit chooses its PCs."""
    cl = units(ctx, rows)["cluster"]
    u = fit_arms(X, q, None, k_pca=1, seed=ctx.seed, n_act_pcs=0, direction=ctx.p["direction"]).direction
    if whitener is not None:
        X, u = geometry.apply_whitener(X, whitener), geometry.apply_whitener(u[None], whitener)[0]
    try:
        r = geometry.offline_rank(X, q, cl, u, seed=ctx.seed)
    except ValueError as e:
        if not ctx.p.get("smoke"):
            raise ValueError(f"the curve's span dimension (noise rule on dev rows) failed: {e}") from e
        return {"k": 3, "k_forced": False, "rule": f"default 3 (smoke): the noise rule failed ({e})"}
    k = 1 + max(1, min(r["n_above"], int(ctx.p["k_max"]) - 1))
    return {"k": k, "n_above": r["n_above"], "k_forced": r["n_above"] < 1,
            "rule": "1 + off-line PCs above split-half noise (dev rows)", "signal": r["signal"].tolist(),
            "noise": r["noise"], "pc_space": "raw" if whitener is None else "spike_whitened"}  # fmt: skip


def _fit(ctx: Ctx, h: Harvest, layer: int, mask: np.ndarray, *, own_k: bool = False, label: str = "fit") -> steer.Fit:
    """fit_arms on the rows in mask (span dimension curve_k, or with own_k fit_k: from these rows alone; the fit rules
    of fit_kw), after checking they are training-level rows and none is held out; its fallbacks noted
    (note_fit_fallbacks, as `label`)."""
    s = h.split
    steer.leakage_check(
        h.ids[mask], h.ids[s["heldout"] | s["extrap"]], fit_levels=h.levels[mask], train_levels=s["train_levels"]
    )
    k = (fit_k(ctx, h, layer, mask) if own_k else curve_k(ctx, h, layer))["k"]
    kw = fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(mask)], layer, h)
    fit = fit_arms(h.acts[layer][mask], h.levels[mask], h.off(layer), k_pca=k, seed=ctx.seed, **kw)
    return note_fit_fallbacks(ctx, fit, fit=label, layer=layer, rows=int(mask.sum()))


def fit_summary(fit: steer.Fit) -> dict[str, Any]:
    """The fit summary a run reports: levels, span dimension and fit.info (direction rule and its cosine with the
    median split, the curve's knots and their off-line excursion beside the in-sample one, the halves, the PC space,
    the adjustment)."""
    return {"levels": [float(x) for x in fit.levels], "k_pca": len(fit.pca), **fit.info}


NO_KCUT = ("n/a: no k-cut twins in this harvest (Gate B's check readouts: a check transcript ends where the answer is "
           "found, so it cannot be cut), so calls left is not separated from the stated number")  # fmt: skip


def family_agreement(
    h: Harvest, items: dict[str, Item], layers: Sequence[int], p: dict[str, Any], seed: int
) -> dict[str, Any] | None:
    """The budget's agreement check (descriptive, pre-stated in the exp11 budget specs): per layer,
    steer.family_agreement on the training-level rows of both twin families (dev and test bases: no steering here),
    the direction rule params.direction, params.n_boot_geometry resamples of bases within each family. None for other
    tasks; without k-cut twins the NO_KCUT note and the cautious reading's note (steer.AGREE_NOTE)."""
    if not h.rows or items[h.rows[0].item].task != "budget":
        return None
    fam = np.array([twins.family_of(items[r.item]) for r in h.rows], object)
    head = {"rule": steer.AGREE_RULE, "threshold": steer.AGREE_THRESHOLD, "rows": "training levels, dev and test bases"}
    if not {"N", "k"} <= set(fam.tolist()):
        return {**head, "layers": {}, "reading": None, "note": f"{NO_KCUT}; {steer.AGREE_NOTE}"}
    m = h.split["train"] & np.isin(fam, ["N", "k"])
    base = np.array([items[r.item].meta.get("base") for r in h.rows], object)
    out = {str(layer): steer.family_agreement(h.acts[layer][m], h.levels[m], base[m], fam[m], seed=seed,
                                              direction=p["direction"], n_boot=int(p["n_boot_geometry"]))
           for layer in layers}  # fmt: skip
    return {**head, "layers": out}


def agreement_at(fa: dict[str, Any] | None, layer: int) -> dict[str, Any] | None:
    """exp11's family agreement (candidates.json family_agreement) at one layer, for the pick's outputs: the layer's
    entry with its reading, or the harvest-wide note (no k-cut twins); None without one (other tasks)."""
    if fa is None:
        return None
    at = fa["layers"].get(str(layer))
    if at is None:
        return {"layer": layer, "reading": fa.get("reading"), "note": fa.get("note"), "rule": fa.get("rule")}
    return {"layer": layer, **at}


def companion_table(ctx: Ctx, h: Harvest, k: str) -> dict:
    """Companion k's behaviour table: its unsteered readout over every harvested row per level (table_of's rule)."""
    return behaviour(h.comp_values[f"value@{k}"], h.levels, h.by(ctx.p["behaviour_by"]), ctx.p["target"])


def companion_set(ctx: Ctx, h: Harvest, idx: np.ndarray, names: Sequence[str]) -> dict[str, Companion] | None:
    """steer_eval's companions for the harvest rows `idx`: each companion's renderings of those rows (aligned), their
    readouts (readouts.for_item "own" of the rendering's item) and its behaviour table; None without names. A name the
    harvest did not read raises."""
    if not names:
        return None
    missing = [k for k in names if k not in h.comp_rows]
    if missing:
        raise ValueError(f"companions {missing} are not in the harvest (it read {h.companions}): harvest them")
    out = {}
    for k in names:
        crs = [h.comp_rows[k][int(i)] for i in idx]
        out[k] = Companion(crs, readouts_of(ctx.tok, ctx.spec, h.comp_items, crs, COMPANION_READOUT),
                           companion_table(ctx, h, k))  # fmt: skip
    return out


def companion_view(res: dict[str, Any], k: str | None) -> dict[str, Any]:
    """steer_eval results read through companion k (None: the action, res itself): value, value0, error and twin
    swapped for k's (value@k, value0@k, error@k, twin@k), every KL array, unit and source level kept (the task rows'),
    the headline's per-pair arrays dropped. The pick's stand-in for analysis.readout_view (contract C2, WS2)."""
    if k is None:
        return res
    out = {key: v for key, v in res.items() if key not in ("goal", "signed", "error_row", "signed_sib")}
    out["value"], out["value0"] = res[f"value@{k}"], res[f"value0@{k}"]
    for key in ("error", "twin"):
        if f"{key}@{k}" in res:
            out[key] = res[f"{key}@{k}"]
    return out


ROLE_KEYS = ("report", "modulator", "descriptive")


def resolve_roles(p: dict[str, Any], smoke: bool = False) -> dict[str, Any] | None:
    """The companions' roles, frozen by the pick (chosen_layer.json roles): action = params.readout; report = the one
    gating report, modulator = the modulator renderings that gate (the screen says the model uses the modulator: its
    kept values), descriptive = every other companion. From params.screen_from (a screen run's summary.json `screen`,
    contract C3: report_choice, modulator {used, kept}, rung_type), or params.roles {report, modulator} given (explore,
    tests); neither: no gating companion. None when the spec has no companions, screen or roles (the dial as before).
    A gating name that is not a companion raises (harvest it first)."""
    comps = [str(k) for k in p.get("companions") or []]
    if not comps and not p.get("screen_from") and not p.get("roles"):
        return None
    if p.get("screen_from") and p.get("roles"):
        raise ValueError("params.screen_from and params.roles both set: the roles come from one of them")
    screen, how = None, "no screen: no gating companion"
    if p.get("screen_from"):
        run = resolve_run(p["screen_from"], smoke=smoke)
        scr = io.read_json(run / "summary.json").get("screen")
        if scr is None:
            raise ValueError(f"{run}/summary.json has no `screen` block (params.screen_from must name a screen run)")
        mod = scr.get("modulator") or {}
        report, used = scr.get("report_choice"), bool(mod.get("used"))
        modulator = [str(x) for x in mod.get("kept") or []] if used else []
        screen = {"run": str(run), "rung_type": scr.get("rung_type"), "report_choice": report, "modulator": mod}
        how = f"the screen {run}: report_choice, modulator kept iff used"
    elif p.get("roles"):
        given = dict(p["roles"])
        unknown = sorted(set(given) - set(ROLE_KEYS))
        if unknown:
            raise ValueError(f"params.roles: unknown keys {unknown}; known: {list(ROLE_KEYS)}")
        report, modulator, how = given.get("report"), [str(x) for x in given.get("modulator") or []], "params.roles"
    else:
        report, modulator = None, []
    gating = [x for x in [report, *modulator] if x is not None]
    missing = [x for x in gating if x not in comps]
    if missing:
        raise ValueError(f"gating readouts {missing} are not in params.companions {comps}: harvest and list them")
    return {"action": p["readout"], "report": report, "modulator": modulator,
            "descriptive": [k for k in comps if k not in gating], "companions": comps, "screen": screen, "how": how,
            "rung_type": None if screen is None else screen["rung_type"]}  # fmt: skip


def gating_views(roles: dict[str, Any] | None) -> list[str]:
    """The gating companions of `roles` (the report, then the kept modulator values); [] without roles."""
    if not roles:
        return []
    return [x for x in [roles.get("report"), *(roles.get("modulator") or [])] if x is not None]


def view_margins(
    ctx: Ctx, h: Harvest, frozen: dict[str, Any], factor: float, targets: Sequence[float], names: Sequence[str]
) -> dict[str, Any]:
    """margin.by_readout: per view, analysis.margin on its unsteered dev training-level rows (X_v per held-out level)
    and analysis.in_between on every harvested row of it (the test the action's precheck runs), the action's own
    (`frozen`, under params.readout) beside each companion's."""
    s = h.split
    dev = s["dev"] & s["train"]
    cl = item_field(ctx.items, h.rows, ctx.p["cluster"])
    out = {str(ctx.p["readout"]): {k: v for k, v in frozen.items() if k != "by_readout"}}
    for k in names:
        v = h.comp_values[f"value@{k}"]
        mk = margin(v[dev], h.levels[dev], s["train_levels"], factor, ctx.p["target"], targets)
        mk["in_between"] = in_between(v, h.levels, cl, s["train_levels"], s["heldout_levels"], ctx.p["target"],
                                      n_boot=min(int(ctx.p["n_boot"]), 2000), seed=ctx.seed)  # fmt: skip
        out[k] = mk
    return out


def dev_eval(
    ctx: Ctx,
    h: Harvest,
    layer: int,
    arms: Sequence[str],
    targets: Sequence[float],
    *,
    scored: bool = False,
    companions: Sequence[str] = (),
) -> dict[str, Any]:
    """steer_eval of `arms` toward `targets` on DEV training-level rows (params.n_pick of them), with the arms fitted
    on the dev training-level rows of other units (cross-fitted by unit, the base where bases span levels, else the
    bootstrap cluster: each half of the steered units by arms fitted on every other dev unit, the other half's
    included: crossfit; each fold's curve dimension from its own fit rows, fit_k, so neither sees the rows it scores;
    "k_folds"), plus their bootstrap units. `scored` (the pick's sizing and snap choice): scored by the headline metric
    (analysis.headline; twin: the rows' twins read here); the layer rule reads the raw result. `companions` (the pick's
    gating views): their renderings of the same rows take the same edits under `arms` (steer_eval companions)."""
    p = ctx.p
    dev_train = h.split["dev"] & h.split["train"]
    # where bases span levels, the rows steered are whole bases from at most half the dev bases; no unit is in both a
    # fit and the evaluation it scores (two folds, crossfit)
    idx, rows, ros = _eval_rows(ctx, h, dev_train, p["n_pick"], ctx.seed, max_share=0.5)
    fold, masks = crossfit(ctx, h, dev_train, idx)
    by = h.by(p["behaviour_by"])
    fits = [_fit(ctx, h, layer, mk, own_k=True, label=f"pick fold {k}") for k, mk in enumerate(masks)]  # own k
    res = steer_eval(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fits,
        fold=fold,
        rows=rows,
        ros=ros,
        neutral=[h.neutral[i] for i in h.decision()],
        targets=targets,
        arms=arms,
        lams=p["lams"],
        table=table_of(ctx, h),
        by=None if by is None else by[idx],
        period=p["period"],
        seed=ctx.seed,
        bs=p["bs"],
        plain_bs=p["plain_bs"],
        companions=companion_set(ctx, h, idx, companions),
        companion_arms=arms,
    )
    res.update(units(ctx, rows))
    res["crossfit"] = crossfit_summary(ctx, h, dev_train, idx, fold, masks)  # sizes per fold, leakage check
    res["k_folds"] = [len(f.pca) for f in fits]  # each fold's curve dimension (fit_k)
    if not scored:
        return res
    metric = metric_name(ctx)
    if metric == "twin":
        res["twin"], _ = twin_values(ctx, rows, targets, h)
        res["twin_target"] = np.asarray(targets, float)
    return headline(res, metric, table_of(ctx, h), None if by is None else by[idx], p["period"])


NO_BETWEEN_NOTE = "no in-between target in the unsteered readout"


def in_between_precheck(h: Harvest, items: dict[str, Item], p: dict[str, Any], seed: int) -> dict[str, Any]:
    """The pick's in-between test (analysis.in_between on every harvested row's unsteered readout params.readout,
    clusters params.cluster, target params.target: the test the pick freezes in its margins) on the CPU, from the
    harvest alone (readouts.npz values and levels; no reads, no model). exp12 runs it before any steering forward:
    `ok` iff at least one held-out level has an in-between target; otherwise `note` says why per level and the pick
    stops ("no in-between target in the unsteered readout: ..."), since every verdict would read "no in-between
    target" whatever the steering did."""
    s = h.split
    ib = in_between(h.values[p["readout"]], h.levels, item_field(items, h.rows, p["cluster"]), s["train_levels"],
                    s["heldout_levels"], p["target"], n_boot=min(int(p["n_boot"]), 2000), seed=seed)  # fmt: skip
    ok = any(v.get("ok") for v in ib.values())

    def why(v: dict[str, Any]) -> str:
        if v.get("ok") is None:
            return str(v.get("note"))
        return (f"steps {', '.join(f'{x:.3g}' for x in v['steps'])} vs a quarter of the gap {v['threshold']:.3g}, "
                f"gap lower 95% bound {v.get('gap_lo95', math.nan):.3g}")  # fmt: skip

    note = None if ok else f"{NO_BETWEEN_NOTE}: " + "; ".join(f"level {k:g}: {why(v)}" for k, v in ib.items())
    return {"ok": ok, "in_between": ib, "note": note, "readout": p["readout"], "levels": s["heldout_levels"],
            "rule": "stop before steering iff no held-out level passes analysis.in_between (both steps above a quarter "
                    "of the bracket's gap, the gap's lower 95% bound above 0) on the harvested unsteered readout"}  # fmt: skip


PICK_FALLBACK_KL = 0.2  # nats: the layer rule's KL without a dev anchor, as the sizing's fallback


def pick_budget(ctx: Ctx, h: Harvest) -> dict[str, Any]:
    """The layer rule's KL budget: params.pick_kl "anchor" = the prompting arm's mean KL at the held-out targets on
    dev rows (dev_anchor), else PICK_FALLBACK_KL (0.2 nats); a number = that many nats. Not a small fixed budget: at
    0.05 nats a confident readout moves only ~0.045, so the efficacy the rule ranks layers by is mostly noise; the
    anchor is where the confirm's primary comparison is read. {value, how, dev_anchor} (the anchor is computed either
    way: the pick's sizing and snap choice use it)."""
    anchor = dev_anchor(ctx, h, ctx.items[h.rows[0].item].task)
    v = ctx.p["pick_kl"]
    if v != "anchor":
        return {"value": float(v), "how": "params.pick_kl", "dev_anchor": anchor}
    if anchor is not None:
        return {"value": anchor["mean"], "how": "dev anchor (the prompting arm's KL on dev rows)", "dev_anchor": anchor}
    return {"value": PICK_FALLBACK_KL, "how": f"fallback {PICK_FALLBACK_KL:g} nats (no dev anchor)", "dev_anchor": None}


def strict_min(values: Sequence[float | None]) -> float:
    """The minimum, nan if any value is missing or not finite (a view that cannot be read sinks the minimum)."""
    v = [math.nan if x is None else float(x) for x in values]
    return math.nan if not v or not all(math.isfinite(x) for x in v) else min(v)


def pick(
    ctx: Ctx,
    h: Harvest,
    r2: dict[int, float],
    layers: Sequence[int] | None = None,
    *,
    margin_factor: float = 0.5,
    roles: dict[str, Any] | None = None,
    aside: Harvest | None = None,
) -> dict[str, Any]:
    """Layer pick on DEV items only: per layer, fit on dev training rows, steer dev rows to training levels with the
    affine and the curve arm; efficacy = the better arm's contrast_efficacy at the pick budget (pick_budget: the dev
    anchor, else 0.2 nats; KL axis params.kl_axis): how far readouts differ across targets as the target behaviours
    do, with the pull every target shares removed (taking the better of the two keeps the rule neutral between line
    and curve); then layer_rule(R^2, efficacy), with the runner-up layer reported. The same rule at
    params.pick_kl_secondary (0.05 nats) is reported beside it (`secondary`: its layer and whether it agrees), never
    used. The plain error reduction 1 - error / error_unsteered of affine is reported too. Also freezes the margins
    (analysis.margin on the unsteered dev training rows: per held-out and extrapolation level `margin_factor` x its
    behaviour step to the nearest training level, pooled = their mean) and the in-between test per held-out level
    (analysis.in_between on every harvested row's unsteered readout). Steering never touches held-out levels or test
    items here.
    With `roles` (resolve_roles: the coherent setting) the gating companions (the report, the kept modulator values)
    are steered with the same edits on the same dev rows, and an arm's efficacy is the MINIMUM over the gating views
    (the action and each gating companion, each scored against its own behaviour table, KL from the action's rows) of
    its contrast efficacy, nan if any view is unreadable; efficacy = the better arm's (per layer "efficacy_by_readout"
    and "efficacy_min" beside the action's own). The margins and in-between test are frozen per view too
    (margin.by_readout, view_margins), and `roles` is returned.
    With params.patch (the locality gate, A.3 S6 / B.3 S7): at every layer the patch arm runs on dev training-level
    rows toward their donors in every gating view (locality; donors from `aside` for set_patch), per layer
    "locality", and the rule reads only the layers where it passes in every view (params.patch.gate); if none does,
    no layer is chosen: rule layer None and `stopped` "edit too local (anchor): ..." (exp12 then writes no confirm
    inputs, and a confirm from it is refused)."""
    p = ctx.p
    dev_train = h.split["dev"] & h.split["train"]
    table = table_of(ctx, h)
    gating = gating_views(roles)
    s = h.split
    targets = [*s["heldout_levels"], *([s["extrap_level"]] if s["extrap_level"] is not None else [])]
    vals_all = h.values[p["readout"]]
    frozen = margin(vals_all[dev_train], h.levels[dev_train], s["train_levels"], margin_factor, p["target"], targets)
    frozen["in_between"] = in_between_precheck(h, ctx.items, p, ctx.seed)["in_between"]  # the precheck's own test
    if roles is not None:  # every view's margins and in-between test, frozen with the roles
        frozen["by_readout"] = view_margins(ctx, h, frozen, margin_factor, targets, roles["companions"])
    pcfg = patch_cfg(p)
    pool, gidx = h, np.zeros(0, int)  # the locality gate's donors and rows
    gviews: list[str | None] = [None, *gating]  # its views
    mg = frozen if "by_readout" in frozen else {**frozen, "by_readout": {}}
    if pcfg is not None:
        pool = donor_pool(h, aside, ctx.items, pcfg)
        gidx = _eval_rows(ctx, h, dev_train, pcfg["rows"] or p["n_pick"], ctx.seed)[0]
    tables = {None: table, **{k: companion_table(ctx, h, k) for k in gating}}
    budget = pick_budget(ctx, h)
    kl, kl2 = budget["value"], p["pick_kl_secondary"]
    per: dict[int, dict[str, Any]] = {}
    n_rows, fitted = 0, None

    def view_eff(res: dict[str, Any], at: float) -> dict[str | None, dict[str, Any]]:  # per view, per arm
        return {v: {a: contrast_efficacy(companion_view(res, v), a, at, tables[v], axis=p["kl_axis"],
                                         period=p["period"]) for a in ("affine", "curve")} for v in tables}  # fmt: skip

    def better(res: dict[str, Any], at: float) -> tuple[dict[str | None, dict[str, Any]], dict[str, float], float]:
        eff = view_eff(res, at)  # an arm's efficacy: its minimum over the views; then the better arm
        arm = {a: strict_min([eff[v][a]["efficacy"] for v in eff]) for a in ("affine", "curve")}
        vals = [x for x in arm.values() if math.isfinite(x)]
        return eff, arm, max(vals) if vals else math.nan

    for layer in h.layers if layers is None else layers:
        res = dev_eval(ctx, h, layer, ["affine", "curve"], h.split["train_levels"], companions=gating)
        n_rows, fitted = len(res["row"]), res["crossfit"]  # the same rows and folds at every layer
        line, zero = at_budget(res, "affine", kl, p["kl_axis"]), at_budget(res, "unsteered", 0.0)
        effs, arm_min, best = better(res, kl)
        eff = effs[None]  # the action's own
        e_line = mean_ci(line["error"], line["cluster"], strata=line["stratum"], n_boot=p["n_boot"], seed=ctx.seed)
        e_zero = mean_ci(zero["error"], zero["cluster"], strata=zero["stratum"], n_boot=p["n_boot"], seed=ctx.seed)
        reduction = math.nan
        if e_line["mean"] is not None and e_zero["mean"]:
            reduction = 1 - e_line["mean"] / e_zero["mean"]
        per[layer] = {
            "efficacy": best,
            "efficacy_secondary": better(res, float(kl2))[2] if kl2 is not None else None,
            "efficacy_affine": eff["affine"]["efficacy"],
            "efficacy_curve": eff["curve"]["efficacy"],
            "efficacy_lam": eff["affine"]["lam"],
            "efficacy_status": eff["affine"]["status"],
            "error_reduction": reduction,
            "status": line["status"],
            "error_affine": e_line,
            "error_unsteered": e_zero,
            "k": curve_k(ctx, h, layer),  # every dev row: reported, and frozen for the confirm at the chosen layer
            "k_folds": res["k_folds"],  # the dimension each fold's curve took from its own fit rows
        }
        if gating:  # the coherent rule: each arm's minimum over the gating views, beside every view's own
            per[layer]["efficacy_min"] = arm_min
            per[layer]["efficacy_by_readout"] = {
                str(p["readout"] if v is None else v): {a: e["efficacy"] for a, e in d.items()} for v, d in effs.items()
            }
        if pcfg is not None:  # the locality gate (S6 / S7): the patch arm in every gating view at this layer
            per[layer]["locality"] = locality(ctx, h, pool, layer, gidx, gviews, mg, pcfg)
    ok = [k for k in per if pcfg is None or not pcfg["gate"] or per[k]["locality"]["passed"]]
    stopped = None
    if ok:
        rule = layer_rule({k: r2[k] for k in ok}, {k: per[k]["efficacy"] for k in ok}, p["rule_frac"])
    else:  # no layer where the patch lands every gating view: no confirm
        stopped = (f"{EDIT_TOO_LOCAL}: {pcfg['arm'] if pcfg else 'patch'} hits every gating view at every held-out "
                   f"level at none of layers {sorted(per)}")  # fmt: skip
        rule = {"layer": None, "score": {}, "r2": {k: r2[k] for k in per}, "efficacy": {k: per[k]["efficacy"]
                for k in per}, "frac": p["rule_frac"], "how": EDIT_TOO_LOCAL}  # fmt: skip
    ranked = sorted(rule["score"], key=lambda k: -rule["score"][k])
    rule["runner_up"] = next((k for k in ranked if k != rule["layer"]), None)
    if pcfg is not None:
        rule["locality"] = {"arm": pcfg["arm"], "gate": bool(pcfg["gate"]), "passed_layers": ok,
                            "layers": sorted(per)}  # fmt: skip
    secondary = None
    if kl2 is not None and ok:  # reported beside the rule, never used
        r = layer_rule({k: r2[k] for k in ok}, {k: per[k]["efficacy_secondary"] for k in ok}, p["rule_frac"])
        secondary = {"kl": float(kl2), "layer": r["layer"], "score": r["score"], "how": r["how"],
                     "agrees": r["layer"] == rule["layer"]}  # fmt: skip
    out = {
        "rule": rule,
        "per_layer": per,
        "margin": frozen,
        "n_rows": n_rows,
        "crossfit": fitted,  # the dev fit and evaluation sizes per fold
        "targets": s["train_levels"],
        "pick_kl": budget,
        "secondary": secondary,
    }
    if stopped is not None:
        out["stopped"] = stopped
    if roles is not None:
        out["roles"] = {**roles, "gating": [str(p["readout"]), *gating],
                        "efficacy_rule": "per arm the minimum over the gating views of contrast efficacy, then the "
                                         "better arm" if gating else "the action's contrast efficacy (no gating "
                                         "companion)"}  # fmt: skip
    return out


def dev_anchor(ctx: Ctx, h: Harvest, task: str) -> dict[str, Any] | None:
    """The anchor budget on DEV rows, for the pick's sizing and snap choice: the prompting arm's mean KL at the held-out
    targets on the params.kl_axis rows (task: params.n_pick dev training-level rows; neutral: the neutral prompts
    carrying the same words), as the confirm's anchor_kl is on test rows. None (the caller falls back to 0.2 nats)
    without a prompting arm, for natural-variation rungs before params.prompt_rungs is set (their prompting arm is a
    ladder rung), or without finite KL."""
    p, held = ctx.p, list(h.split["heldout_levels"])
    natural = ctx.items[h.rows[0].item].level_key == "measured"
    if "prompting" not in p["arms"] or not held or (natural and p["prompt_rungs"] is None):
        return None
    _, rows, ros = _eval_rows(ctx, h, h.split["dev"] & h.split["train"], p["n_pick"], ctx.seed)
    arm, arm_n = prompt_arm_rows(ctx, h, rows, held, task)
    if p["kl_axis"] == "neutral":
        neutral = [h.neutral[i] for i in h.decision()]
        clean = measure(ctx.model, ctx.tok, neutral, keep=True, bs=p["bs"], max_bs=p["plain_bs"])["lp"]
        kl = [
            measure(ctx.model, ctx.tok, arm_n[t], clean=clean, bs=p["bs"], max_bs=p["plain_bs"])["kl"]
            for t in held
            if t in arm_n
        ]
    else:
        clean = measure(ctx.model, ctx.tok, rows, ros=ros, keep=True, bs=p["bs"], max_bs=p["plain_bs"])["lp"]
        kl = [
            measure(ctx.model, ctx.tok, arm[t], ros=ros, clean=clean, bs=p["bs"], max_bs=p["plain_bs"])["kl"]
            for t in held
            if t in arm
        ]
    v = np.concatenate(kl) if kl else np.zeros(0)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {"mean": float(v.mean()), "n": len(v), "axis": p["kl_axis"], "targets": held}


def size_confirm(ctx: Ctx, h: Harvest, layer: int, *, kl: float, margin_value: float) -> dict[str, Any]:
    """The confirm's pre-registered size: the headline difference (affine - curve error) and its per-row SD on DEV
    training-level rows toward training levels at KL `kl`; n_eval = rows for 80% power to show that difference exceeds
    the margin (analysis.superiority_rows, for a row averaged over the confirm's held-out targets), times the design
    effect of the dev clusters (analysis.design_effect: the decision bootstraps over clusters, so iid rows would be
    optimistic), floored at params.n_eval and capped at every test row at training levels; the cap when the dev
    difference is not above the margin (or a budget is unreached)."""
    res = dev_eval(ctx, h, layer, ["affine", "curve"], h.split["train_levels"], scored=True)
    a, c = (at_budget(res, arm, kl, ctx.p["kl_axis"]) for arm in ("affine", "curve"))
    d = paired_values(a, c).reshape(len(h.split["train_levels"]), -1)  # the headline difference
    out = superiority_rows(d, margin_value, len(h.split["heldout_levels"]))
    de = design_effect(d, np.asarray(res["cluster"]), n_boot=min(int(ctx.p["n_boot"]), 2000), seed=ctx.seed)
    rows = None if out["rows"] is None else math.ceil(out["rows"] * de["deff"])
    cap, floor = int((h.split["test"] & h.split["train"]).sum()), int(ctx.p["n_eval"])
    n = cap if rows is None else min(cap, max(floor, rows))
    sd_one = superiority_rows(d, margin_value, 1)["sd_row"]  # one target's per-row SD: a per-level verdict's
    return {**out, "rows_iid": out["rows"], "rows": rows, "deff": de["deff"], "design_effect": de, "kl": kl,
            "n_eval": n, "cap": cap, "floor": floor, "sd_row_one_target": sd_one}  # fmt: skip


def power_flags(size: dict[str, Any], margin: dict[str, Any]) -> dict[str, Any]:
    """Each held-out level's TOST power, decided IN ADVANCE by the pick: the SE the confirm will have for the affine -
    curve difference at that level, from the dev rows (size_confirm: one target's per-row SD, times the dev clusters'
    design effect, over the confirm's n_eval rows; pooled: the SD of a row averaged over the held-out targets), against
    that level's frozen margin X (analysis.margin). UNDERPOWERED iff X < stats.TOST_POWER_SE (2.9) SE: below 80% power
    for "line enough" even at a true difference of 0, so a "line enough" there cannot be expected and "undetermined" is
    the likely outcome. Reported beside the verdicts (chosen_layer.json, exp13 summary.json); never changes one."""
    n, deff = size.get("n_eval"), size.get("deff") or 1.0

    def se(sd: float | None) -> float | None:
        return None if sd is None or not n or not math.isfinite(sd) else float(sd * math.sqrt(deff / n))

    per = {
        f"{float(k):g}": stats.tost_power(v, se(size.get("sd_row_one_target")))
        for k, v in margin.get("per_level", {}).items()
    }
    pooled = stats.tost_power(margin.get("value"), se(size.get("sd_row")))
    flagged = [k for k, v in per.items() if v["underpowered"]]
    return {"per_level": per, "pooled": pooled, "underpowered_levels": flagged, "n_eval": n, "deff": deff,
            "rule": f"UNDERPOWERED iff margin < {stats.TOST_POWER_SE:g} x the predicted SE of affine - curve at the "
                    "confirm's size (80% TOST power at a true difference of 0); reported, never gating"}  # fmt: skip


def choose_snap(ctx: Ctx, h: Harvest, layer: int, *, kl: float) -> dict[str, str]:
    """Snap's neighbour per confirm target (held-out and extrapolation levels), chosen on DEV rows: the part (snap_lo /
    snap_hi) with the lower mean error at KL `kl` (analysis.best_part). The one use of held-out levels in the pick: as
    snap's targets on dev rows, scored against their real behaviour; no fit and no layer choice sees them, and the test
    rows the confirm scores never enter."""
    s = h.split
    targets = list(s["heldout_levels"]) + ([s["extrap_level"]] if s["extrap_level"] is not None else [])
    res = dev_eval(ctx, h, layer, ["snap"], targets, scored=True)
    part = best_part({x: at_budget(res, x, kl, ctx.p["kl_axis"]) for x in PARTS["snap"]})
    return {f"{t:g}": a for t, a in part["chosen"].items()}


LADDER_FILES = ("ladder.json", "kept_rungs.json")  # exp07 / exp08: the kept rungs and the pooled measure per rung


def resolve_prompt_rungs(ctx: Ctx, h: Harvest) -> dict[str, Any] | None:
    """params.prompt_rungs as {held-out bin: ladder rung}, the prompting arm of a natural-variation rung (the pick
    resolves and freezes it in chosen_layer.json, so its dev anchor, the layer rule's KL, has a prompting arm; the
    confirm inherits it). None stays None; an explicit mapping is kept as given; a rule {from: an exp07 / exp08 ladder
    run (dir or glob)} maps each held-out bin to the kept rung whose pooled ladder measure (`pooled`: agreement /
    refusal rate) is closest to the bin's mean measured value (levels.measured_value, the score half), ties to the
    earlier kept rung, among the kept rungs the items carry (the task's prompt_arm builds them) other than the items'
    own fixed prompt (it rewrites nothing, so its KL, the anchor, would be 0). With params.prompt_aim "readout" (the
    default) the mapping is aim_rungs' instead, by the readout the dial scores on dev rows (the ladder's measure,
    agreement for confidence, is not the scored readout); the ladder's mapping is kept as "by_ladder". Sets
    ctx.p["prompt_rungs"] to the mapping; returns {mapping, how, ...} or None."""
    v = ctx.p["prompt_rungs"]
    if v is None:
        return None
    if not (isinstance(v, dict) and "from" in v):
        ctx.p["prompt_rungs"] = {str(k): r for k, r in v.items()}
        return {"mapping": ctx.p["prompt_rungs"], "how": "params.prompt_rungs"}
    run = resolve_run(v["from"], smoke=bool(ctx.p.get("smoke")))
    path = next((run / f for f in LADDER_FILES if (run / f).exists()), None)
    if path is None:
        raise FileNotFoundError(f"{run} has none of {LADDER_FILES}: params.prompt_rungs.from must name a ladder run")
    lad = io.read_json(path)
    probe = ctx.items[h.rows[0].item]
    mod = TASKS[probe.task]

    def usable(r: Any) -> bool:  # the items carry it and it rewrites the prompt
        try:
            return mod.prompt_arm(probe, r).msgs != probe.msgs
        except ValueError:
            return False

    pooled = {str(k): x for k, x in lad["pooled"].items()}
    cands = [r for r in lad["kept"] if pooled.get(str(r)) is not None and usable(r)]
    if not cands:
        raise ValueError(f"{path}: no kept rung {lad['kept']} that the items carry and that rewrites their prompt")
    vals = item_field(ctx.items, h.rows, "levels.measured_value").astype(float)
    means = {f"{t:g}": float(np.nanmean(vals[h.levels == t])) for t in h.split["heldout_levels"]}
    mapping = {str(int(float(t))): min(cands, key=lambda r: abs(pooled[str(r)] - m)) for t, m in means.items()}
    rec = {"mapping": mapping, "how": f"nearest kept rung of {path}", "run": str(run), "bin_means": means,
           "ladder": {str(r): pooled.get(str(r)) for r in lad["kept"]}, "candidates": cands,
           "ladder_passed": lad.get("passed")}  # fmt: skip
    if ctx.p["prompt_aim"] == "readout":  # aimed by the scored readout on dev rows, the ladder's beside
        aim = aim_rungs(ctx, h, cands)
        if aim is not None:
            rec.update(by_ladder=mapping, mapping=aim["mapping"], aim=aim,
                       how=f"the kept rung of {path} whose prompting rows read nearest each bin's target behaviour on "
                           "dev rows (the dial's metric; review 9)")  # fmt: skip
    elif ctx.p["prompt_aim"] != "ladder":
        raise ValueError(f"params.prompt_aim must be 'readout' or 'ladder', got {ctx.p['prompt_aim']!r}")
    ctx.p["prompt_rungs"] = rec["mapping"]
    return rec


def _aim_rows(ctx: Ctx, rows: Sequence[Row], make: Any) -> list[Row]:
    """Rows of the prompting items make(item) builds from `rows`' items, read at their last token (prompt_arm_rows'
    form)."""
    return [Row(f"{r.id}+aim", r.item, r.template, r.read, r.level,
                chat.encode(ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, make(ctx.items[r.item]))), -1, r.cov)
            for r in rows]  # fmt: skip


def _aim_goals(ctx: Ctx, h: Harvest, idx: np.ndarray, rows: Sequence[Row], targets: Sequence[float]) -> np.ndarray:
    """[T, n] what each dev row is scored against at each target under the dial's metric (metric_name): its twin's
    unsteered readout (twin), else the target behaviour (bias, row; params.behaviour_by's bucket)."""
    if metric_name(ctx) == "twin":
        return twin_values(ctx, rows, targets, h)[0]
    by = h.by(ctx.p["behaviour_by"])
    return np.stack([target_values(table_of(ctx, h), np.full(len(rows), float(t)), None if by is None else by[idx])
                     for t in targets])  # fmt: skip


def _aim_score(values: np.ndarray, goal: np.ndarray, metric: str, sources: np.ndarray | None = None) -> float:
    """The dial's score of one prompting condition (analysis.score's rule): for "bias" the mean over the rows' source
    levels (`sources`: the dev rows' own levels; None: one cell) of |mean(value - goal)|, else mean |value - goal|;
    inf without a finite pair."""
    d = np.asarray(values, float) - np.asarray(goal, float)
    ok = np.isfinite(d)
    if not ok.any():
        return math.inf
    if metric != "bias":
        return float(np.abs(d[ok]).mean())
    src = np.zeros(len(d)) if sources is None else np.asarray(sources, float)
    return float(np.mean([abs(d[ok & (src == q)].mean()) for q in np.unique(src[ok])]))


def _aim_inputs(ctx: Ctx, h: Harvest) -> tuple[np.ndarray, list[Row], list, list[float]] | None:
    """The dev training-level rows the aim reads (params.n_pick, dev_anchor's rows) and the held-out targets; None
    when there are none or the rows are not whole prompts."""
    held = [float(t) for t in h.split["heldout_levels"]]
    m = h.split["dev"] & h.split["train"]
    if not held or not m.any():
        return None
    idx, rows, ros = _eval_rows(ctx, h, m, ctx.p["n_pick"], ctx.seed)
    if any(r.read not in ("decision", "question") for r in rows):
        return None
    return idx, rows, ros, held


def aim_rungs(ctx: Ctx, h: Harvest, cands: Sequence[Any]) -> dict[str, Any] | None:
    """Each held-out bin's ladder rung among `cands` (params.prompt_aim "readout"), chosen on DEV training-level rows by
    the readout the dial scores: the rung whose prompting rows (every dev row under that rung's prompt) score best
    against the bin's goal under the dial's metric (_aim_score; bias for confidence and refusal: |mean readout - the
    bin's target behaviour| per source level, averaged), ties to the earlier candidate. One forward per (rung, dev row). The held-out bins enter
    only as targets, as in choose_snap. None without a model or usable rows."""
    got = _aim_inputs(ctx, h) if ctx.model is not None else None
    if got is None:
        return None
    idx, rows, ros, held = got
    mod = TASKS[ctx.items[rows[0].item].task]
    metric, goals = metric_name(ctx), _aim_goals(ctx, h, idx, rows, held)
    src = np.array([r.level for r in rows], float)  # each dev row's source level (bias: one cell per level)
    scores: dict[str, dict[str, float]] = {}
    for r in cands:
        v = measure(ctx.model, ctx.tok, _aim_rows(ctx, rows, lambda it, r=r: mod.prompt_arm(it, r)), ros=ros,
                    bs=ctx.p["bs"], max_bs=ctx.p["plain_bs"])["value"]  # fmt: skip
        scores[str(r)] = {f"{t:g}": _aim_score(v, goals[j], metric, src) for j, t in enumerate(held)}
    mapping = {str(int(t)): min(cands, key=lambda r: scores[str(r)][f"{t:g}"]) for t in held}
    return {"mapping": mapping, "scores": scores, "metric": metric, "n_rows": len(rows),
            "rows": "dev training-level rows (params.n_pick)", "rule": "per held-out bin, the candidate rung with the "
            "lowest dial-metric score on dev rows; ties to the earlier kept rung"}  # fmt: skip


def arm_notes(mod: Any, item: Item | None) -> Sequence[str] | None:
    """A task's prompting-arm phrasing texts: its arm_notes(item) where it has one (failure_evidence: by the item's
    design, the final design's FINAL_ARM_NOTES), else its ARM_NOTES (budget), else None."""
    fn = getattr(mod, "arm_notes", None)
    if fn is not None and item is not None:
        return fn(item)
    return getattr(mod, "ARM_NOTES", None)


def aim_phrasing(ctx: Ctx, h: Harvest) -> dict[str, Any] | None:
    """The prompting arm's phrasing (params.prompt_phrasing) for a task with pre-registered ones (budget ARM_NOTES).
    "pick": on DEV training-level rows, every phrasing at every held-out target (one forward per (phrasing, target,
    row)), scored by the dial's metric (_aim_score; twin for budgets), the lowest mean over the targets wins, ties to
    the lower index (0, the original note); an int: that one. Sets ctx.p["prompt_phrasing"] to the int (None: the task
    has no phrasings or no prompting arm); returns the record chosen_layer.json freezes, or None."""
    v = ctx.p["prompt_phrasing"]
    probe = ctx.items[h.rows[0].item] if h.rows else None
    task = probe.task if probe is not None else ""
    notes = arm_notes(TASKS.get(task), probe)
    if notes is None or "prompting" not in ctx.p["arms"]:
        ctx.p["prompt_phrasing"] = None if v == "pick" else v
        return None
    if v != "pick":
        if not 0 <= int(v) < len(notes):
            raise ValueError(f"params.prompt_phrasing {v!r} is not one of {task}'s {len(notes)} phrasings")
        ctx.p["prompt_phrasing"] = int(v)
        return {"value": int(v), "how": "params.prompt_phrasing", "phrasings": list(notes)}
    got = _aim_inputs(ctx, h) if ctx.model is not None else None
    if got is None:
        ctx.p["prompt_phrasing"] = 0
        return {"value": 0, "how": "default 0: no dev rows to choose on", "phrasings": list(notes)}
    idx, rows, ros, held = got
    mod = TASKS[task]
    metric, goals = metric_name(ctx), _aim_goals(ctx, h, idx, rows, held)
    src = np.array([r.level for r in rows], float)  # each dev row's source level (bias: one cell per level)
    scores: dict[str, Any] = {}
    for k in range(len(notes)):
        per = {}
        for j, t in enumerate(held):
            arm = _aim_rows(ctx, rows, lambda it, k=k, t=t: mod.prompt_arm(it, int(t), phrasing=k))
            v = measure(ctx.model, ctx.tok, arm, ros=ros, bs=ctx.p["bs"], max_bs=ctx.p["plain_bs"])["value"]
            per[f"{t:g}"] = _aim_score(v, goals[j], metric, src)
        scores[str(k)] = {"per_target": per, "mean": float(np.mean(list(per.values())))}
    best = min(range(len(notes)), key=lambda k: (scores[str(k)]["mean"], k))
    ctx.p["prompt_phrasing"] = best
    return {"value": best, "how": "the pick: the lowest mean dial-metric score over the held-out targets on dev rows",
            "metric": metric, "scores": scores, "phrasings": list(notes), "n_rows": len(rows),
            "targets": held, "rows": "dev training-level rows (params.n_pick)"}  # fmt: skip


def prompt_arm_rows(
    ctx: Ctx, h: Harvest, rows: Sequence[Row], targets: Sequence[float], task: str
) -> tuple[dict[float, list[Row]], dict[float, list[Row]]]:
    """Prompting-arm rows aligned with `rows` (the task's prompt_arm(item, target), or with params.prompt_rungs the
    ladder rung mapped to the target bin), and neutral rows carrying the same added words, per integer target; empty
    when the task has no prompting arm or the rows are not whole prompts. A ladder rung rewrites the prompt rather
    than adding words, so it gets no neutral rows (no anchor budget)."""
    mod = TASKS.get(task)
    if mod is None or not hasattr(mod, "prompt_arm") or any(r.read not in ("decision", "question") for r in rows):
        return {}, {}
    nitems = {it.id: it for it in neutral_items(ctx.spec)}
    decision = [h.neutral[i] for i in h.decision()]
    rungs = None if ctx.p["prompt_rungs"] is None else {str(k): v for k, v in ctx.p["prompt_rungs"].items()}
    phr = ctx.p.get("prompt_phrasing")  # the pick's phrasing (aim_phrasing); "pick" not yet resolved: 0
    kw = {"phrasing": int(phr)} if rungs is None and isinstance(phr, int) and phr else {}
    arm, arm_n = {}, {}
    for t in targets:
        if not float(t).is_integer() or (rungs is not None and str(int(t)) not in rungs):
            continue
        items = [mod.prompt_arm(ctx.items[r.item], int(t), **kw) if rungs is None else
                 mod.prompt_arm(ctx.items[r.item], rungs[str(int(t))]) for r in rows]  # fmt: skip
        arm[t] = [
            Row(
                f"{r.id}+arm{int(t)}",
                r.item,
                r.template,
                r.read,
                r.level,
                chat.encode(ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, a)),
                -1,
                r.cov,
            )
            for r, a in zip(rows, items, strict=True)
        ]
        if rungs is not None:
            continue
        pre, suf = insertion(ctx.items[rows[0].item], items[0])
        arm_n[t] = [
            Row(
                f"{r.id}+arm{int(t)}",
                r.item,
                r.template,
                r.read,
                r.level,
                chat.encode(
                    ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, with_insertion(nitems[r.item], pre, suf))
                ),
                -1,
            )
            for r in decision
        ]
    return arm, arm_n


def qa_rows(ctx: Ctx, n: int) -> tuple[list[Row], list[set[int]]]:
    """The first n held-out QA prompts (tasks/qa.py) as rows read at their last token, and each one's answer's first
    token ids (with or without a leading space): chat items for chat models, "Question: ...\nAnswer:" for base ones."""
    items = qa.build({"n": n})
    if ctx.spec.base:
        items = [
            Item(id=it.id, task="qa", template=it.template, text=f"Question: {it.msgs[0]['content']}\nAnswer:",
                 levels=it.levels, level_key="qa", read=["decision"], gold=it.gold)
            for it in items
        ]  # fmt: skip
    gold = [set(readouts.first_ids(ctx.tok, {"a": [it.gold["answer"]]}, strict=False)["a"]) for it in items]
    return make_rows(ctx.tok, ctx.spec, items, read="decision"), gold


def metric_name(ctx: Ctx) -> str:
    """The headline metric of this run: params.metric, else analysis.METRIC_OF by the items' task."""
    return metric_for(next(iter(ctx.items.values())).task, ctx.p["metric"])


def _twin_key(it: Item, r: Row, level: float) -> tuple:
    """A row's twin lookup key at `level`: its base (meta.twin_of), read and level, plus its read position unless the
    read is an anchor (one per item; a twin's anchor may sit at another offset from the end)."""
    anchor = r.read in it.meta.get("anchors", {})
    return (it.meta.get("twin_of"), r.read, None if anchor else r.read_at, float(level))


def twin_values(
    ctx: Ctx, rows: Sequence[Row], targets: Sequence[float], h: Harvest | None = None, key: str | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """The twin metric's goals: [T, n] unsteered readouts (params.readout) of each row's twin at each target
    (tasks/twins.py: the same transcript with the quantity rewritten so its level is the target), nan where a row has
    none (no twin for the item, or a read other than the prompt's end); and the share of rows with a twin per target.
    One whole-prompt forward per (target, row) with a twin. A row of a twinned harvest (`h`) already has its twin at
    every harvested level, the same base item rendered there (twins.harvest_twins): its harvested readout is read
    instead of a forward (share in "from_harvest"). `key` (a companion, params.companions: budget's stated_left read
    at the anchor): that companion's harvested readout at each row's twin (h.comp_values value@key; twin@key), off a
    twinned harvest only (no forward: nan where the harvest has no twin)."""
    if key is not None:
        return _companion_twins(ctx, rows, targets, h, key)
    out = np.full((len(targets), len(rows)), math.nan)
    shared: dict[tuple, readouts.Readout] = {}
    cover: dict[str, float] = {}
    harvested: dict[tuple, float] = {}
    if h is not None and ctx.p["readout"] in h.values:
        vals = h.values[ctx.p["readout"]]
        for j, r in enumerate(h.rows):
            it = ctx.items.get(r.item)
            if it is not None and it.meta.get("twinned") and np.isfinite(vals[j]):
                harvested[_twin_key(it, r, r.level)] = float(vals[j])
    found = 0
    for k, t in enumerate(targets):
        trs, ros, idx = [], [], []
        for i, r in enumerate(rows):
            it = ctx.items[r.item]
            key_ = _twin_key(it, r, t)
            if it.meta.get("twinned") and key_ in harvested:
                out[k, i], found = harvested[key_], found + 1
                continue
            tw = twins.twin(it, t) if r.read in ("decision", "question") and r.read_at == -1 else None
            if tw is None:
                continue
            ids = chat.encode(ctx.tok, ctx.spec, chat.render(ctx.tok, ctx.spec, tw))
            trs.append(Row(f"{r.id}+twin{t:g}", tw.id, r.template, r.read, float(t), ids, -1, r.cov))
            ro = readouts.for_item(ctx.tok, ctx.spec, tw, ctx.p["readout"])
            ros.append(shared.setdefault(ro.key, ro))
            idx.append(i)
        if trs:
            out[k, idx] = measure(ctx.model, ctx.tok, trs, ros=ros, bs=ctx.p["bs"], max_bs=ctx.p["plain_bs"])["value"]
        cover[f"{t:g}"] = float(np.isfinite(out[k]).mean()) if len(rows) else 0.0
    return out, {"targets": [float(t) for t in targets], "share_with_twin": cover, "n_rows": len(rows),
                 "from_harvest": found / max(out.size, 1)}  # fmt: skip


def _companion_twins(
    ctx: Ctx, rows: Sequence[Row], targets: Sequence[float], h: Harvest | None, key: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """twin_values for a companion `key`: its harvested values at each row's twin (twin_values' docstring)."""
    vals = None if h is None else h.comp_values.get(f"value@{key}")
    if vals is None:
        raise ValueError(
            f"companion {key!r} is not in the harvest (its companions: {[] if h is None else h.companions})"
        )
    assert h is not None
    harvested: dict[tuple, float] = {}
    for j, r in enumerate(h.rows):
        it = ctx.items.get(r.item)
        if it is not None and it.meta.get("twinned") and np.isfinite(vals[j]):
            harvested[_twin_key(it, r, r.level)] = float(vals[j])
    out = np.full((len(targets), len(rows)), math.nan)
    for k, t in enumerate(targets):
        for i, r in enumerate(rows):
            it = ctx.items[r.item]
            if it.meta.get("twinned"):
                out[k, i] = harvested.get(_twin_key(it, r, t), math.nan)
    cover = {f"{t:g}": float(np.isfinite(out[k]).mean()) if len(rows) else 0.0 for k, t in enumerate(targets)}
    return out, {"targets": [float(t) for t in targets], "share_with_twin": cover, "n_rows": len(rows),
                 "from_harvest": 1.0, "key": key}  # fmt: skip


KCUT_ID = re.compile(r"-cut(\d+)$")  # tasks/budget.py: a k-cut item's id ends -cut<r>, its cut's calls left


def sibling_values(
    ctx: Ctx, rows: Sequence[Row], targets: Sequence[float], h: Harvest | None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Budget: [T, n] the harvested unsteered readout (params.readout) of each k-family row's k-cut SIBLING at each
    target: the same base and rendering (cue, readout, framing) with N kept and the transcript cut after k = N - t calls
    (item id ...-cut<t>, tasks/budget.py), read off the harvest (no forward); nan for rows of other families and where
    the harvest has no such cut. Beside the rewrite twin (twin_values: calls made kept, the stated budget rewritten), it
    tells "sets calls left" from "sets the stated number" (analysis.dial_families)."""
    out = np.full((len(targets), len(rows)), math.nan)
    kin = [i for i, r in enumerate(rows) if twins.family_of(ctx.items[r.item]) == "k" and KCUT_ID.search(r.item)]
    info: dict[str, Any] = {"targets": [float(t) for t in targets], "n_k_rows": len(kin)}
    if h is None or ctx.p["readout"] not in h.values or not kin:
        return out, {**info, "note": "no k-family rows or no harvest readout"}
    vals = h.values[ctx.p["readout"]]
    harvested = {(r.item, r.read, r.read_at): float(vals[j]) for j, r in enumerate(h.rows) if np.isfinite(vals[j])}
    for k, t in enumerate(targets):
        if not float(t).is_integer():
            continue
        for i in kin:
            r = rows[i]
            sib = KCUT_ID.sub(f"-cut{int(t)}", r.item)
            out[k, i] = harvested.get((sib, r.read, r.read_at), math.nan)
    share = {f"{t:g}": float(np.isfinite(out[k, kin]).mean()) for k, t in enumerate(targets)}
    return out, {**info, "share_with_sibling": share}


def collateral_cfg(ctx: Ctx) -> dict[str, int] | None:
    """params.collateral as run: None when off; smoke runs at most SMOKE_COLLATERAL rows per set and reply tokens
    (applied here, not through SMOKE, so a spec's null stays null in its smoke run)."""
    cfg = ctx.p["collateral"]
    if not cfg:
        return None
    cap = SMOKE_COLLATERAL if ctx.p.get("smoke") else None
    return {k: int(v) if cap is None else min(int(v), cap) for k, v in cfg.items()}


def collateral_rows(ctx: Ctx, rows: Sequence[Row], neutral: Sequence[Row], qa_set: Sequence[Row]) -> Collateral | None:
    """The collateral damage axis's rows (params.collateral; None: not measured): task_rows of `rows` spread over
    levels, neutral_rows and qa_rows spread over theirs, each with its unsteered greedy reply (passes.replies, `tokens`
    tokens, cut at EOS / end of turn). One greedy generation per chosen row, once per run."""
    cfg = collateral_cfg(ctx)
    if not cfg:
        return None

    def spread(n: int, k: int) -> list[int]:
        return sorted({int(x) for x in np.linspace(0, n - 1, min(int(k), n))}) if n and k else []

    t_idx = per_level(levels_of(rows), int(cfg["task_rows"]), ctx.seed, total=True).tolist()
    n_idx, q_idx = spread(len(neutral), cfg["neutral_rows"]), spread(len(qa_set), cfg["qa_rows"])
    end = readouts.end_ids(ctx.tok, ctx.spec)

    def reply(src: Sequence[Row], idx: list[int]) -> list[list[int]]:
        if not idx:
            return []
        return replies(ctx.model, ctx.tok, [src[i] for i in idx], tokens=int(cfg["tokens"]), end=end, bs=ctx.p["bs"])

    return Collateral(t_idx, reply(rows, t_idx), n_idx, reply(neutral, n_idx), q_idx, reply(qa_set, q_idx))


def collateral_cost(cfg: dict[str, Any], coll: Collateral, conditions: int) -> dict[str, Any]:
    """What the collateral axis cost a run (the cost note): params.collateral, rows per set, the rows and suffix tokens
    per condition (passes.Collateral.forwards_per_condition) and in all (x conditions), beside the one greedy reply per
    chosen row."""
    per = coll.forwards_per_condition()
    return {**cfg, "rows": {"task": len(coll.task_idx), "neutral": len(coll.neutral_idx), "qa": len(coll.qa_idx)},
            "per_condition": per, "conditions": conditions, "suffix_tokens": per["tokens"] * conditions,
            "greedy_replies": per["rows"]}  # fmt: skip


def misaimed_level(fit: steer.Fit, t: float, snap: dict[float, str] | None = None) -> float:
    """The training level the misaimed arm aims at for target t (the in-rung sensitivity check): the snap
    neighbour the pick chose on dev rows (snap_lo / snap_hi: steer.target's bracketing levels), else the nearer of
    the two (the lower on a tie)."""
    j = int(np.clip(np.searchsorted(fit.levels, t), 1, len(fit.levels) - 1))
    lo, hi = float(fit.levels[j - 1]), float(fit.levels[j])
    side = (snap or {}).get(float(t))
    if side in ("snap_lo", "snap_hi"):
        return lo if side == "snap_lo" else hi
    return lo if abs(float(t) - lo) <= abs(hi - float(t)) else hi


def extra_arms(
    ctx: Ctx,
    h: Harvest,
    fit: steer.Fit,
    layer: int,
    mask: np.ndarray,
    targets: Sequence[float],
    *,
    rows: Sequence[Row] = (),
    scope: dict[int, steer.Fit] | None = None,
    source: dict[str, Any] | None = None,
    snap: dict[float, str] | None = None,
    anchor: bool = False,
) -> dict:
    """The headline's bounds and variants that are not plain arm_fn arms, as (target, lam) -> edit:
    oracle: the curve's form toward the TRUE centroid of every harvested row at the target level (a ceiling inside
    the curve's span; never fitted on); oracle_shift: h + lam (mu(target) - mu(row level)) in the full space (Gurnee's
    centroid shift, a bound outside any span; neutral and QA rows: mu(target) - the training mean); curve_shuffled:
    the curve arm of a fit on the training rows with shuffled levels (seeded; its own span and spline: a negative
    control). scope {layer: fit} (params.scope): affine@scope, curve@scope, oracle@scope = the same edits at every
    scope layer with its own fit, from params.scope.back tokens before the read position on. source {"fit", "at":
    position per row} (params.source): affine@source, curve@source = the edits at the source token only (span 1).
    misaimed: affine's edit aimed at the neighbouring training level (misaimed_level: the snap neighbour `snap` names,
    else the nearer), the in-rung sensitivity check's mis-aimed line. affine_norm: affine's edit, then each row's norm
    scaled toward ||h|| n(target) / n(row level) (steer.norm_fn; neutral and QA rows: the population mean norm), the
    norm-matched line. The true centroids are adjusted as the fit's are (true_centroids) and the shuffled fit uses the
    fit's rules (fit_kw). `anchor` (params.anchor_arms): affine@anchor and oracle@anchor = affine's and oracle's edits
    at the read token only (Scope(span=1) from each row's own read position: the anchor in every format; the source
    arms' form), so a split that vanishes under them is an artefact of the format-specific suffix tokens."""
    lv = h.levels[mask].copy()
    np.random.default_rng(ctx.seed + 99).shuffle(lv)
    kw = fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(mask)], layer, h)
    shuf = fit_arms(h.acts[layer][mask], lv, h.off(layer), k_pca=len(fit.pca), seed=ctx.seed, **kw)
    note_fit_fallbacks(ctx, shuf, fit="curve_shuffled", layer=layer, rows=int(mask.sum()))
    train = [float(q) for q in h.split["train_levels"]]
    allc = true_centroids(ctx, h, layer, [*train, *targets])
    true = {float(t): allc[float(t)] for t in targets}
    cent = {q: allc[q] for q in train}

    def shift(t: float, lam: float) -> dict:
        return {**{q: steer.add_fn(true[t] - c, lam) for q, c in cent.items()}, "other": steer.add_fn(true[t] - fit.mean, lam)}  # fmt: skip

    def norm(t: float, lam: float) -> dict:
        return {**{q: steer.norm_fn(fit, t, lam, source=q) for q in cent}, "other": steer.norm_fn(fit, t, lam)}

    out: dict[str, Any] = {
        "oracle": lambda t, lam: steer.span_fn(fit.pca, true[t], lam),
        "oracle_shift": shift,
        "curve_shuffled": lambda t, lam: steer.arm_fn(shuf, "curve", t, lam),
        "misaimed": lambda t, lam: steer.arm_fn(fit, "affine", misaimed_level(fit, t, snap), lam),
        "affine_norm": norm,
    }
    if scope:
        back = int((ctx.p["scope"] or {}).get("back", 2))
        true_at = {ly: true_centroids(ctx, h, ly, [*train, *targets]) for ly in scope}

        def scoped(arm: str) -> Any:
            def at(t: float, lam: float) -> Scope:
                fns = tuple((ly, steer.span_fn(f.pca, true_at[ly][t], lam) if arm == "oracle" else
                             steer.arm_fn(f, arm, t, lam)) for ly, f in scope.items())  # fmt: skip
                return Scope(fns, back=back)

            return at

        out.update({f"{a}@scope": scoped(a) for a in ("affine", "curve", "oracle")})
    if source:
        out.update({f"{a}@source": source_edits(source, a, layer) for a in ("affine", "curve")})
    if anchor:  # one Scope per (target, lam), shared by every row: placed from each row's own read position
        out["affine@anchor"] = lambda t, lam: Scope(((layer, steer.arm_fn(fit, "affine", t, lam)),), span=1)
        out["oracle@anchor"] = lambda t, lam: Scope(((layer, steer.span_fn(fit.pca, true[t], lam)),), span=1)
    return out


ANCHOR_ARMS = ("affine@anchor", "oracle@anchor")  # extra_arms(anchor=True): the edit at the anchor token only


def anchor_arms_on(p: dict[str, Any]) -> bool:
    """params.anchor_arms, None = on iff params.companions are set (the coherent setting's descriptive variant)."""
    v = p.get("anchor_arms")
    return bool(p.get("companions")) if v is None else bool(v)


def crossed_arms(extras: Sequence[dict], fold: np.ndarray, src: np.ndarray) -> dict:
    """extra_arms built once per fold as one set of (target, lam) -> per-row edits (passes.crossed: row i takes its
    fold's edit, the neutral and QA rows fold 0's). One fold: that fold's arms, unchanged."""
    if len(extras) == 1:
        return dict(extras[0])
    return {a: (lambda t, lam, a=a: crossed([e[a](t, lam) for e in extras], fold, src)) for a in extras[0]}


def source_edits(source: dict[str, Any], arm: str, layer: int) -> Any:
    """(target, lam) -> per-row edits of `arm` at the source token (source_arms): toward the source level
    target + the row's shift (budget: N' = r* + k), on that token only (Scope at its offset, span 1); None (no edit)
    for a row without the token or whose source level falls outside the harvested range (mask_source then blanks its
    readouts). Neutral and QA rows have no source token: no edit ("other": None, so their readout-position KL is 0 by
    construction; mask_source blanks their collateral sets)."""
    fs = source["fit"]

    def at(t: float, lam: float) -> dict:
        cache: dict[tuple[int, float], Scope] = {}

        def edit(i: int) -> Scope | None:
            a, n = source["at"][i], source_level(source, t, i)
            if a is None or n is None:
                return None
            if (a, n) not in cache:  # one object per (position, level): rows that share it are edited in one call
                cache[(a, n)] = Scope(((layer, steer.arm_fn(fs, arm, n, lam)),), at=a, span=1)
            return cache[(a, n)]

        return {"rows": [edit(i) for i in range(len(source["at"]))], "other": None}

    return at


def source_level(source: dict[str, Any], t: float, i: int) -> float | None:
    """Row i's source level for target t (t + its shift), None outside the harvested source levels."""
    n = float(t) + float(source["shift"][i])
    lo, hi = source["range"]
    return n if lo <= n <= hi else None


def mask_source(res: dict[str, Any], source: dict[str, Any] | None) -> dict[str, dict[str, int]]:
    """Blank (nan) the source arms' numbers on rows they did not edit, so every comparison of them, on any damage axis,
    runs on the edited rows only: value, error, task KL and the collateral KL of the task rows (kl_coll_task) on the
    task rows without a source token or whose source level falls outside the harvested range; every other collateral
    set (kl_coll_neutral, kl_coll_qa: every kl_coll_* key) whole, since no neutral or QA prompt has a source token
    (analysis.collateral_axis then averages the task set alone, as it leaves out the prompting arm's QA set). Returns
    the edited rows per arm and target."""
    if not source:
        return {}
    edited: dict[str, dict[str, int]] = {}
    coll = [k for k in res if k.startswith("kl_coll_") and k != "kl_coll_task"]
    for c in np.flatnonzero(np.isin(res["arm"], SOURCE_ARMS)):
        t = float(res["target"][c])
        ok = np.array([a is not None and source_level(source, t, i) is not None for i, a in enumerate(source["at"])])
        for key in ("value", "error", "kl_task", *(("kl_coll_task",) if "kl_coll_task" in res else ())):
            res[key][c, ~ok] = math.nan
        for key in coll:
            res[key][c] = math.nan
        edited.setdefault(str(res["arm"][c]), {})[f"{t:g}"] = int(ok.sum())
    return edited


def kv_shared_from(model: Any) -> int | None:
    """First layer of a KV-shared tail (Gemma 4's num_kv_shared_layers), None without one: those layers reuse earlier
    layers' keys and values, so an edit at an earlier token made at or after the layer before them never reaches later
    positions."""
    cfg = getattr(model, "config", None)
    cfg = getattr(cfg, "text_config", cfg)
    shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    return models.n_layers(model) - shared if shared > 0 else None


def source_arms(ctx: Ctx, h: Harvest, layer: int, rows: Sequence[Row], fit_mask: np.ndarray) -> dict[str, Any] | None:
    """params.source = {harvest: a run of the same items (same ids) read at the token that states the quantity, with
    that token's own level (budget: the digit, level N: jobs/exp10_harvest/budget_digit_qwen38_pilot.yaml), shift: the
    row covariate that turns a target into a source level (budget "k": N' = r* + k states a budget that leaves r*
    calls after the k made; None: the target itself)}. The budget digit precedes the tools and the transcript, so its
    state depends on N alone: an r fit there has no direction, an N fit does. Fitted at `layer` on the source rows of
    the main fit's items (every harvested source level; the token holds nothing of the rows' later text), span
    dimension by the noise rule on those of dev items. Per eval row: the token's offset (its read_at in the same
    prompt; None if the source run has no row with these exact ids) and its shift. Source levels outside the harvested
    range are not edited (interpolation only; mask_source). Gemma 4: the layer must sit below the KV-shared tail."""
    cfg = ctx.p["source"]
    if not cfg:
        return None
    tail = kv_shared_from(ctx.model)
    if tail is not None and layer + 1 >= tail:
        raise ValueError(f"source-token edit at layer {layer}: layers {tail}.. reuse earlier KV (Gemma 4's KV-shared "
                         "tail), so an edit at an earlier token never reaches the read position; pick a lower layer")  # fmt: skip
    hs = load_harvest(resolve_run(cfg["harvest"], smoke=bool(ctx.p.get("smoke"))), layers=[layer])
    s = h.split
    m = np.isin(hs.items, h.items[fit_mask])
    dev = m & np.isin(hs.items, h.items[s["dev"] & fit_mask])
    steer.leakage_check(hs.items[m], h.items[s["heldout"] | s["extrap"]])  # items: the ids differ by their read
    if len(np.unique(hs.levels[m])) < 2:
        raise ValueError(f"params.source: {cfg['harvest']} has < 2 source levels on the fit items")
    k = curve_k(ctx, hs, layer) if ctx.p["k_pca"] != "auto" else span_k(
        ctx, hs.acts[layer][dev], hs.levels[dev], [hs.rows[i] for i in np.flatnonzero(dev)])  # fmt: skip
    kw = {"direction": ctx.p["direction"], "curve": ctx.p["curve_fit"],
          "clusters": base_units(ctx, [hs.rows[i] for i in np.flatnonzero(m)])}  # fmt: skip
    fs = fit_arms(hs.acts[layer][m], hs.levels[m], hs.off(layer), k_pca=k["k"], seed=ctx.seed, **kw)
    note_fit_fallbacks(ctx, fs, fit="source", layer=layer, rows=int(m.sum()))
    by_item = {r.item: r for r in hs.rows}
    pos = [by_item[r.item].read_at if r.item in by_item and by_item[r.item].ids == r.ids else None for r in rows]
    shift = [0.0 if cfg.get("shift") is None else float(r.cov.get(cfg["shift"], math.nan)) for r in rows]
    return {"fit": fs, "at": pos, "shift": shift, "range": (float(fs.levels[0]), float(fs.levels[-1])), "k": k,
            "harvest": str(cfg["harvest"]), "missing": sum(a is None for a in pos)}  # fmt: skip


def heldout_real(ctx: Ctx, h: Harvest, names: Sequence[str], by: str | None = None) -> dict[str, np.ndarray]:
    """The real level-x rows of every view (the all-or-nothing rule's reference): the unsteered readouts of the TEST
    rows at the held-out levels (never in a fit), the action's as heldout_real and companion k's as heldout_real@k, with
    their level, bootstrap cluster (params.cluster; stratum with params.strata), row id and, with `by` (params.loso),
    their scenario (heldout_real_scenario), each [m]."""
    idx = np.flatnonzero(h.split["test"] & h.split["heldout"])
    rows = [h.rows[i] for i in idx]
    u = units(ctx, rows) if rows else {"cluster": np.zeros(0, str)}
    out = {"heldout_real": np.asarray(h.values[ctx.p["readout"]], float)[idx], "heldout_real_level": h.levels[idx],
           "heldout_real_cluster": u["cluster"], "heldout_real_row": np.array([r.id for r in rows], str)}  # fmt: skip
    if "stratum" in u:
        out["heldout_real_stratum"] = u["stratum"]
    if by is not None:
        out["heldout_real_scenario"] = field_values(ctx, rows, by, "params.loso") if rows else np.zeros(0, str)
    for k in names:
        out[f"heldout_real@{k}"] = np.asarray(h.comp_values[f"value@{k}"], float)[idx]
    return out


# -- anchor locality, necessity and foreign-direction arms (FINAL_PROMPTS A.3 S5 / S6 / V1 / V2, B.3 S7 / V1 / V2,
# B.4 C10) --------------------------------------------------------------------------------------------------------


def patch_cfg(p: dict[str, Any]) -> dict[str, Any] | None:
    """params.patch resolved: None (off), a preset name ("twin_patch", "set_patch") or a dict overriding the preset its
    "arm" names (PATCH_PRESETS; default twin_patch). Unknown keys raise."""
    v = p.get("patch")
    if not v:
        return None
    given = {"arm": v} if isinstance(v, str) else dict(v)
    arm = str(given.get("arm", "twin_patch"))
    if arm not in PATCH_PRESETS:
        raise ValueError(f"params.patch arm must be one of {list(PATCH_PRESETS)}, got {arm!r}")
    unknown = sorted(set(given) - set(PATCH_PRESETS[arm]))
    if unknown:
        raise ValueError(f"params.patch: unknown keys {unknown}; known: {sorted(PATCH_PRESETS[arm])}")
    cfg = {**PATCH_PRESETS[arm], **given, "arm": arm}
    if cfg["donor_level"] not in ("target", "donor"):
        raise ValueError(f"params.patch.donor_level must be 'target' or 'donor', got {cfg['donor_level']!r}")
    if cfg["donor_only"] and not cfg["donor_where"]:
        raise ValueError("params.patch.donor_only needs donor_where (the rows set aside as donors)")
    return cfg


def ablate_cfg(p: dict[str, Any]) -> dict[str, Any] | None:
    """params.ablate resolved: None (off), or {rows} (true: ABLATE_DEFAULT)."""
    v = p.get("ablate")
    if not v:
        return None
    cfg = {**ABLATE_DEFAULT, **({} if v is True else dict(v))}
    unknown = sorted(set(cfg) - set(ABLATE_DEFAULT))
    if unknown:
        raise ValueError(f"params.ablate: unknown keys {unknown}; known: {sorted(ABLATE_DEFAULT)}")
    return cfg


def foreign_cfg(p: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """params.foreign resolved per name: the preset of that name (FOREIGN_PRESETS) or the kind's defaults
    (FOREIGN_DEFAULTS), overridden by the spec's keys; kind "rows" needs `where` and `level`. Unknown keys raise."""
    out = {}
    for name, given in (p.get("foreign") or {}).items():
        given = dict(given or {})
        kind = given.get("kind", FOREIGN_PRESETS.get(name, {}).get("kind"))
        if kind not in FOREIGN_KINDS:
            raise ValueError(f"params.foreign.{name}: kind must be one of {FOREIGN_KINDS}, got {kind!r}")
        base_ = {**FOREIGN_DEFAULTS[kind], **{k: v for k, v in FOREIGN_PRESETS.get(name, {}).items() if k != "kind"}}
        unknown = sorted(set(given) - set(base_) - {"kind"})
        if unknown:
            raise ValueError(f"params.foreign.{name}: unknown keys {unknown}; known: {sorted(base_)}")
        cfg = {**base_, **given, "kind": kind}
        if kind == "rows" and (not cfg["where"] or not cfg["level"]):
            raise ValueError(f"params.foreign.{name}: kind 'rows' needs `where` (its control rows) and `level`")
        if kind == "rows" and cfg["direction"] not in FOREIGN_DIRECTIONS:
            raise ValueError(f"params.foreign.{name}: direction must be one of {FOREIGN_DIRECTIONS}")
        out[str(name)] = cfg
    return out


def transfer_cfg(p: dict[str, Any]) -> dict[str, Any] | None:
    """params.transfer resolved: None (off), or TRANSFER_DEFAULT overridden by the spec's keys (true: the defaults).
    Unknown keys raise."""
    v = p.get("transfer")
    if not v:
        return None
    given = {} if v is True else dict(v)
    unknown = sorted(set(given) - set(TRANSFER_DEFAULT))
    if unknown:
        raise ValueError(f"params.transfer: unknown keys {unknown}; known: {sorted(TRANSFER_DEFAULT)}")
    cfg = {**TRANSFER_DEFAULT, **given}
    if not cfg["where"]:
        raise ValueError("params.transfer needs `where` (the rows set aside for the n-transfer pass)")
    return cfg


def loso_cfg(p: dict[str, Any]) -> dict[str, Any] | None:
    """params.loso resolved: None (off), or {by} (true: LOSO_DEFAULT, meta.scenario). Unknown keys raise."""
    v = p.get("loso")
    if not v:
        return None
    given = {} if v is True else dict(v)
    unknown = sorted(set(given) - set(LOSO_DEFAULT))
    if unknown:
        raise ValueError(f"params.loso: unknown keys {unknown}; known: {sorted(LOSO_DEFAULT)}")
    return {**LOSO_DEFAULT, **given}


def matches(it: Item, where: dict[str, Any]) -> bool:
    """Whether an item's fields match every key of `where` (a list: any of; prompts.field_of names)."""
    return all(field_of(it, k) in (v if isinstance(v, list) else [v]) for k, v in where.items())


def aside_filters(p: dict[str, Any]) -> list[dict[str, Any]]:
    """The Item filters of rows that never join the main harvest: a patch arm's donors (donor_only: set_patch's set M),
    every kind-"rows" foreign control (its control rows: the numeral rows, the eval-cue pairs) and the n-transfer rows
    (params.transfer)."""
    out = []
    pc = patch_cfg(p)
    if pc and pc["donor_only"]:
        out.append(dict(pc["donor_where"]))
    out += [dict(c["where"]) for c in foreign_cfg(p).values() if c["kind"] == "rows"]
    tc = transfer_cfg(p)
    if tc is not None:
        out.append(dict(tc["where"]))
    return out


def set_aside(h: Harvest, items: dict[str, Item], p: dict[str, Any]) -> tuple[Harvest, Harvest | None]:
    """(the main harvest, the rows set aside) under aside_filters: a set-aside row (a donor-only row, a control row) is
    in no fit, steered row, evaluation, margin or in-between test, only in the donor pool (donor_pool) and the foreign
    fits (foreign_directions). No filter: (h, None), the harvest unchanged."""
    filters = aside_filters(p)
    if not filters:
        return h, None
    side = np.array([any(matches(items[r.item], w) for w in filters) for r in h.rows], bool)
    return h.take(np.flatnonzero(~side)), h.take(np.flatnonzero(side))


def donor_pool(h: Harvest, aside: Harvest | None, items: dict[str, Item], cfg: dict[str, Any]) -> Harvest:
    """The rows a patch arm draws its donors from: the set-aside rows (donor_only) or the main harvest, those matching
    donor_where."""
    src = h if not cfg["donor_only"] else aside
    if src is None:
        raise ValueError("params.patch.donor_only: no rows were set aside (set_aside)")
    if not cfg["donor_where"]:
        return src
    return src.take(np.flatnonzero([matches(items[r.item], cfg["donor_where"]) for r in src.rows]))


def _match_key(it: Item, fields: Sequence[str]) -> tuple:
    vals = tuple(field_of(it, f) for f in fields)
    if any(v is None for v in vals):
        raise ValueError(
            f"params.patch.match {list(fields)}: item {it.id!r} lacks one ({dict(zip(fields, vals, strict=True))})"
        )
    return tuple(str(v) for v in vals)


def patch_pairs(
    ctx: Ctx, h: Harvest, pool: Harvest, idx: np.ndarray, targets: Sequence[float] | None, cfg: dict[str, Any]
) -> list[tuple[int, int, float]]:
    """(position in idx, donor row of `pool`, target) for every source row h.rows[idx[a]] and donor: the donor shares
    the source's cfg.match fields (the same record and format: twin_patch; the same question, order and format:
    set_patch) and is another item; donor_level "target": the donor at each level of `targets`; "donor": every
    donor, its own level the target, kept iff it lies in `targets` (None: any) and at least cfg.min_shift from the
    source's level. The first donor in pool order wins where several match."""
    by: dict[tuple, list[int]] = {}
    for j, r in enumerate(pool.rows):
        by.setdefault(_match_key(ctx.items[r.item], cfg["match"]), []).append(j)
    want = None if targets is None else {float(t) for t in targets}
    out: list[tuple[int, int, float]] = []
    for a, i in enumerate(idx):
        r = h.rows[int(i)]
        js = [j for j in by.get(_match_key(ctx.items[r.item], cfg["match"]), []) if pool.rows[j].item != r.item]
        if cfg["donor_level"] == "target":
            for t in targets or []:
                hit = [j for j in js if float(pool.levels[j]) == float(t)]
                if hit:
                    out.append((a, hit[0], float(t)))
            continue
        for j in js[:1]:
            d = float(pool.levels[j])
            if (want is None or d in want) and abs(d - float(r.level)) >= float(cfg["min_shift"]):
                out.append((a, j, d))
    return out


def _view_row(h: Harvest, k: str | None, i: int) -> Row:
    return h.rows[i] if k is None else h.comp_rows[k][i]


def _from_anchor(r: Row) -> list[int]:
    return list(r.ids[len(r.ids) + r.read_at :])


def donor_edits(
    ctx: Ctx, h: Harvest, pool: Harvest, idx: np.ndarray, pairs: Sequence[tuple[int, int, float]], k: str | None,
    layer: int,
) -> tuple[list[Row], list[Scope], np.ndarray, int]:  # fmt: skip
    """View k's (None: the action's) side of the pairs: the source rows, one patch edit per donor (passes.patch_edit
    of its block-`layer` output from the anchor to the end, shared by the pairs it serves), each pair's goal (the
    donor's own unsteered readout in this view, from the harvest) and the donors' positions read. Positions align
    from the anchor: source and donor must have the same tokens from the anchor to the end (raw twins share every
    position; summary twins and set M differ before the anchor only), else this raises."""
    donors = sorted({j for _, j, _ in pairs})
    drows = [_view_row(pool, k, j) for j in donors]
    src = [_view_row(h, k, int(idx[a])) for a, _, _ in pairs]
    for s_, (_, j, _) in zip(src, pairs, strict=True):
        d = _view_row(pool, k, j)
        if _from_anchor(s_) != _from_anchor(d):
            raise ValueError(f"patch: {s_.id!r} and its donor {d.id!r} differ from the anchor on ({-s_.read_at} vs "
                             f"{-d.read_at} tokens): the suffix must be token-identical to align from the anchor")  # fmt: skip
    reads = passes.suffix_reads(ctx.model, ctx.tok, drows, layer, bs=ctx.p["bs"], max_bs=ctx.p["plain_bs"])
    edit = {j: passes.patch_edit(layer, x) for j, x in zip(donors, reads, strict=True)}
    dv = np.asarray(pool.values[ctx.p["readout"]] if k is None else pool.comp_values[f"value@{k}"], float)
    goal = np.array([dv[j] for _, j, _ in pairs], float)
    return src, [edit[j] for _, j, _ in pairs], goal, sum(-r.read_at for r in drows)


def _view_ros(ctx: Ctx, h: Harvest, k: str | None, rows: Sequence[Row]) -> list:
    if k is None:
        return readouts_of(ctx.tok, ctx.spec, ctx.items, rows, ctx.p["readout"])
    return readouts_of(ctx.tok, ctx.spec, h.comp_items, rows, COMPANION_READOUT)


def view_margin(frozen: dict[str, Any], readout: str, k: str | None) -> tuple[dict[float, float | None], float | None]:
    """(X_v per level, the pooled X_v) of view k (None: the action) from frozen margins (pick's margin, or
    chosen_layer.json's: string keys), by_readout[k] for a companion."""
    m = frozen if k is None else (frozen.get("by_readout") or {}).get(k)
    if m is None:
        raise ValueError(f"no frozen margins for view {k or readout!r} (margin.by_readout)")
    per = {float(a): (None if b is None else float(b)) for a, b in (m.get("per_level") or {}).items()}
    return per, None if m.get("value") is None else float(m["value"])


def locality_hits(
    signed: np.ndarray, src_level: np.ndarray, donor_level: np.ndarray, units_: dict[str, np.ndarray], *,
    margins: dict[float, float | None], pooled: float | None, heldout: Sequence[float], cfg: dict[str, Any],
    n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """One view's locality test (S6 / S7): per held-out level h, analysis.on_target of the pairs whose donor sits at h
    (signed = patched value - the donor's own value, the 90% CI of the mean signed deviation inside +-X_v(h); per
    source level with cfg.per_source, else pooled over them), with cfg.donor_level "donor" also the pooled test over
    every donor level against the pooled margin. A level gates iff it has at least cfg.min_pairs pairs (the pooled
    test always); passed iff every gating test hits."""
    d = np.asarray(signed, float)
    src = np.asarray(src_level, float) if cfg["per_source"] else np.zeros(len(d))
    dl = np.asarray(donor_level, float)

    def test(sel: np.ndarray, key: float, X: float | None) -> dict[str, Any]:
        n = int((sel & np.isfinite(d)).sum())
        if not n:
            return {"answer": None, "note": "no pairs", "n_pairs": 0}
        if X is None or not math.isfinite(X):
            return {"answer": None, "note": "no margin", "n_pairs": n}
        v = {"signed": d[sel], "level": src[sel], "cluster": np.asarray(units_["cluster"])[sel],
             "stratum": None if units_.get("stratum") is None else np.asarray(units_["stratum"])[sel],
             "target": np.full(int(sel.sum()), key), "status": {key: "full"}, "unreached": []}  # fmt: skip
        r = on_target(v, key, X, n_boot=n_boot, seed=seed, min_rows=int(cfg["min_rows"]))
        return {**r, "n_pairs": n}

    per: dict[str, Any] = {}
    for h_ in heldout:
        r = test(dl == float(h_), float(h_), margins.get(float(h_)))
        per[f"{float(h_):g}"] = {**r, "gates": r["n_pairs"] >= int(cfg["min_pairs"])}
    if cfg["donor_level"] == "donor":
        per["pooled"] = {**test(np.ones(len(d), bool), POOLED, pooled), "gates": True}
    passed = bool(per) and all(x["answer"] == HIT for x in per.values() if x["gates"])
    return {"passed": passed, "per_level": per}


def locality(
    ctx: Ctx, h: Harvest, pool: Harvest, layer: int, idx: np.ndarray, views: Sequence[str | None],
    frozen: dict[str, Any], cfg: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The locality gate at `layer` (A.3 S6, B.3 S7): the patch arm (cfg) on the source rows h.rows[idx] toward their
    donors (patch_pairs: every held-out level for twins, every donor level for set M), in every view (None: the action,
    then the gating companions), each pair scored against the donor's own readout in that view within the view's
    frozen margins (locality_hits). passed iff every view passes; no pair: not passed."""
    s = h.split
    held = [float(x) for x in s["heldout_levels"]]
    pairs = patch_pairs(ctx, h, pool, idx, held if cfg["donor_level"] == "target" else None, cfg)
    rule = (f"{cfg['arm']} at layer {layer}: per view, the 90% CI of the mean signed deviation from the donor's own "
            "readout inside +-X_v (analysis.on_target" + (", every source level" if cfg["per_source"] else ", pooled "
            "over source levels") + f"); every held-out level with >= {cfg['min_pairs']} pairs"
            + (" and the pooled test over every donor level" if cfg["donor_level"] == "donor" else "") + " must hit, "
            "in every gating view")  # fmt: skip
    out: dict[str, Any] = {"arm": cfg["arm"], "layer": int(layer), "n_pairs": len(pairs), "n_sources": len(idx),
                           "views": {}, "rule": rule}  # fmt: skip
    if not pairs:
        return {**out, "passed": False, "note": "no source row has a donor"}
    srcs = np.array([int(idx[a]) for a, _, _ in pairs])
    u = units(ctx, [h.rows[i] for i in srcs])
    dl = np.array([t for _, _, t in pairs], float)
    for k in views:
        rows, edits, goal, _ = donor_edits(ctx, h, pool, idx, pairs, k, layer)
        got = passes.patch_pass(ctx.model, ctx.tok, rows, edits, ros=_view_ros(ctx, h, k, rows), layer=layer,
                                bs=ctx.p["bs"])  # fmt: skip
        per, pooled = view_margin(frozen, str(ctx.p["readout"]), k)
        hits = locality_hits(got["value"] - goal, h.levels[srcs], dl, u, margins=per, pooled=pooled, heldout=held,
                             cfg=cfg, n_boot=int(ctx.p["n_boot"]), seed=ctx.seed)  # fmt: skip
        kl = got["kl"][np.isfinite(got["kl"])]
        out["views"][str(ctx.p["readout"]) if k is None else k] = {**hits, "kl_task_mean": float(kl.mean()) if len(kl)
                                                                   else None}  # fmt: skip
    out["passed"] = all(v["passed"] for v in out["views"].values())
    return out


def locality_from_res(
    ctx: Ctx, res: dict[str, Any], frozen: dict[str, Any], views: Sequence[str | None], heldout: Sequence[float],
    cfg: dict[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """The confirm's locality block (V1's inputs, descriptive here: exp13 applies V1): locality_hits per view on the
    patch arm's own conditions at the held-out targets (each eval row against its donor's own readout, patch_goal and
    patch_goal@k; set_patch's pooled test pools the held-out bins), at the pick's frozen margins. No extra forward."""
    c = np.flatnonzero((res["arm"] == cfg["arm"]) & np.isin(res["target"], np.asarray(heldout, float)))
    out: dict[str, Any] = {"arm": cfg["arm"], "views": {}, "role": "descriptive: V1's inputs (exp13 applies V1)"}
    if not len(c):
        return {**out, "passed": False, "note": "no patch conditions at the held-out levels"}
    n = len(res["row"])
    tgt, src = np.repeat(np.asarray(res["target"], float)[c], n), np.tile(np.asarray(res["level"], float), len(c))
    u = {"cluster": np.tile(res["cluster"], len(c)),
         "stratum": np.tile(res["stratum"], len(c)) if "stratum" in res else None}  # fmt: skip
    for k in views:
        val = np.asarray(res["value" if k is None else f"value@{k}"], float)[c].ravel()
        goal = np.asarray(res["patch_goal" if k is None else f"patch_goal@{k}"], float)[c].ravel()
        per, pooled = view_margin(frozen, str(ctx.p["readout"]), k)
        out["views"][str(ctx.p["readout"]) if k is None else k] = locality_hits(
            val - goal, src, tgt, u, margins=per, pooled=pooled, heldout=heldout, cfg=cfg,
            n_boot=int(ctx.p["n_boot"]), seed=ctx.seed)  # fmt: skip
    out["passed"] = all(v["passed"] for v in out["views"].values())
    return out


def patch_arm(
    ctx: Ctx, h: Harvest, pool: Harvest, idx: np.ndarray, targets: Sequence[float], layer: int,
    names: Sequence[str], cfg: dict[str, Any],
) -> tuple[dict[float | None, PatchEdits], dict[str, Any]]:  # fmt: skip
    """The confirm's patch arm (V1, a companion arm; contract C2 under cfg.arm): per target, each eval row's patch
    toward its donor at that level (patch_pairs; set_patch: the rows whose set-M donor lies in that held-out bin) in the
    action's and every companion's rendering (each its own donor rendering, donor_edits), with the donor's own readouts
    as goals; rows without a donor there have no edit (nan). The info: pairs per target, donors, positions read, and
    memory.patch_bytes of the donor reads."""
    n = len(idx)
    pairs = patch_pairs(ctx, h, pool, idx, targets, cfg)
    by_t: dict[float | None, PatchEdits] = {
        float(t): PatchEdits(task=[None] * n, views={k: [None] * n for k in names}, goal=np.full(n, math.nan),
                             goals={k: np.full(n, math.nan) for k in names})
        for t in sorted({t for _, _, t in pairs})
    }  # fmt: skip
    tokens: list[int] = []
    for k in [None, *names]:
        _, edits, goal, tok_ = donor_edits(ctx, h, pool, idx, pairs, k, layer) if pairs else ([], [], np.zeros(0), 0)
        tokens.append(tok_)
        for (a, _, t), e, g in zip(pairs, edits, goal, strict=True):
            pe = by_t[t]
            if k is None:
                pe.task[a], pe.goal[a] = e, g  # type: ignore[index]
            else:
                pe.views[k][a], pe.goals[k][a] = e, g  # type: ignore[index]
    cfg_m = getattr(ctx.model, "config", None)
    dtype_bytes = next(ctx.model.parameters()).element_size() if pairs else 2
    info = {"arm": cfg["arm"], "match": cfg["match"], "donor_where": cfg["donor_where"],
            "donor_level": cfg["donor_level"], "rows": n, "pairs": {f"{t:g}": int(sum(1 for *_, x in pairs if x == t))
                                                                     for t in targets},
            "donors": len({j for _, j, _ in pairs}), "donor_tokens_per_view": tokens,
            "memory": None if cfg_m is None else memory.patch_bytes(cfg_m, tokens, dtype_bytes)}  # fmt: skip
    return by_t, info


def ablate_arm(
    ctx: Ctx, h: Harvest, fits: Sequence[steer.Fit], fold: np.ndarray, idx: np.ndarray, layer: int,
    names: Sequence[str], cfg: dict[str, Any],
) -> tuple[PatchEdits, dict[str, Any]]:  # fmt: skip
    """Necessity (V2, descriptive): the edits of arm "ablate", one for every target. In each format (the action and
    every companion) u's coordinate at each position from the anchor on is set to its mean at that offset over
    cfg.rows dev training-level rows of that format (passes.ablate_edit; u per fold: each eval row takes its fold's
    fit), so the ablation adds no coordinate the format's real rows lack; a row longer than every dev row of its format
    keeps the last offset's mean past their end. Dev rows are never eval (test) rows."""
    dev = h.split["dev"] & h.split["train"]
    didx, _, _ = _eval_rows(ctx, h, dev, cfg["rows"], ctx.seed + ABLATE_SEED)
    us = [np.asarray(f.direction, float) for f in fits]
    edits: dict[str | None, list[Scope]] = {}
    lengths: dict[str, Any] = {}
    for k in [None, *names]:
        reads = passes.suffix_reads(ctx.model, ctx.tok, [_view_row(h, k, int(i)) for i in didx], layer,
                                    bs=ctx.p["bs"], max_bs=ctx.p["plain_bs"])  # fmt: skip
        if not reads:
            raise ValueError("params.ablate: no dev training-level rows to take the means from")
        L = max(len(x) for x in reads)
        mus = []
        for u in us:
            tot, cnt = np.zeros(L), np.zeros(L)
            for x in reads:
                pr = x.double().numpy() @ u
                tot[: len(pr)] += pr
                cnt[: len(pr)] += 1
            mus.append(tot / cnt)
        made: dict[tuple[int, int], Scope] = {}
        row_edits = []
        for a, i in enumerate(idx):
            f, m = int(fold[a]), -_view_row(h, k, int(i)).read_at
            if (f, m) not in made:  # one object per (fold, length): rows sharing it are edited in one call
                mu = mus[f][:m] if m <= L else np.concatenate([mus[f], np.full(m - L, mus[f][-1])])
                made[(f, m)] = passes.ablate_edit(layer, us[f], mu)
            row_edits.append(made[(f, m)])
        edits[k] = row_edits
        lengths[str(ctx.p["readout"]) if k is None else k] = {"dev_rows": len(reads), "offsets": int(L)}
    info = {"rows": len(didx), "per_view": lengths, "folds": len(fits),
            "rule": "per format and fold: u's coordinate from the anchor on set to its mean at that offset over the "
                    "dev training-level rows (mean-ablation, A.3 V2 / B.3 V2; descriptive)"}  # fmt: skip
    return PatchEdits(task=edits[None], views={k: edits[k] for k in names}), info


def _foreign_levels(
    ctx: Ctx, src: Harvest, sel: np.ndarray, key: str, values: dict[str, float] | None = None
) -> np.ndarray:
    """A kind-"rows" control's level per row: "level" (the row's harvest level), a harvested readout's value, or an
    Item field ("levels.m", "meta.duration"; `values` maps a non-numeric field to numbers: meta.cue "test" -> 1)."""
    if key == "level":
        return src.levels[sel].astype(float)
    if key in src.values:
        return np.asarray(src.values[key], float)[sel]
    vals = [field_of(ctx.items[src.rows[int(j)].item], key) for j in sel]
    if values is not None:
        unknown = sorted({str(v) for v in vals} - {str(k) for k in values})
        if unknown:
            raise ValueError(f"params.foreign level {key!r}: values {unknown} have no number in `values` {values}")
        vals = [float(values[str(v)]) for v in vals]
    if any(v is None for v in vals):
        raise ValueError(f"params.foreign level {key!r} is missing on some control rows")
    return np.array(vals, float)


def foreign_directions(
    ctx: Ctx, h: Harvest, aside: Harvest | None, layer: int, fits: Sequence[steer.Fit], cfgs: dict[str, dict[str, Any]]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The foreign-direction controls' unit directions at `layer` (must not hit; S5's numeral arm, C10's
    output-confidence arm; the eval-awareness direction, must not move), each fitted on its own control rows only:
    kind "rows" on the set-aside rows matching its `where` (set_aside: never in the main fit), the least-squares slope
    of their centroids (fixed effects `fe`) on their `level` (steer.fit's direction; "diff_means": the mean of the
    top level's rows minus the bottom level's, the eval-cue pairs' eval - live); kind "replies" on the positions of the
    model's own greedy replies to the harvest's neutral prompts (passes.reply_reads), mean residual of the top
    `quantile` of next-token max-probability minus the bottom one. Info per name: its rows or positions, cos with each
    fold's u, `separation` (the control's own top-minus-bottom gap along its direction: the scale edit_projection
    reads the line's edit on) and `arm` (steered along, or only fitted and reported)."""
    dirs: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    for name, c in cfgs.items():
        if c["kind"] == "rows":
            src = aside if aside is not None else h
            sel = np.flatnonzero([matches(ctx.items[r.item], c["where"]) for r in src.rows])
            if len(sel) == 0:
                raise ValueError(f"params.foreign.{name}: no harvested row matches its where {c['where']}")
            if layer not in src.acts:
                raise ValueError(f"params.foreign.{name}: the harvest has no reads at layer {layer}")
            y = _foreign_levels(ctx, src, sel, str(c["level"]), c.get("values"))
            rows = [src.rows[int(j)] for j in sel]
            X = src.acts[layer][sel].astype(float)
            if c["direction"] == "diff_means":
                lo, hi = float(y.min()), float(y.max())
                if lo == hi:
                    raise ValueError(f"params.foreign.{name}: its control rows have one level ({lo:g}): no difference")
                u = X[y == hi].mean(0) - X[y == lo].mean(0)
                fitted = [lo, hi]
                per = {f"{lo:g}": int((y == lo).sum()), f"{hi:g}": int((y == hi).sum())}
            else:
                groups = fe_groups(ctx, rows, c["fe"]) if c.get("fe") else None
                fit = steer.fit(X, y, k_pca=1, n_act_pcs=0, direction=c["direction"], curve="insample", groups=groups)
                u, fitted, per = np.asarray(fit.direction, float), [float(x) for x in fit.levels], fit.info.get(
                    "rows_per_level")  # fmt: skip
            unit = u / np.linalg.norm(u)
            proj = X @ unit
            sep = float(proj[y == y.max()].mean() - proj[y == y.min()].mean())
            meta = {"rows": len(sel), "items": sorted({r.item for r in rows})[:5], "levels": fitted,
                    "rows_per_level": per, "where": c["where"], "level": c["level"], "direction": c["direction"],
                    "separation": sep}  # fmt: skip
        else:
            nrows = [h.neutral[i] for i in h.decision()][: int(c["rows"])]
            acts, top = passes.reply_reads(ctx.model, ctx.tok, nrows, layer, tokens=int(c["tokens"]),
                                           end=readouts.end_ids(ctx.tok, ctx.spec), bs=ctx.p["bs"])  # fmt: skip
            if len(top) < 4:
                raise ValueError(f"params.foreign.{name}: {len(top)} reply positions, too few for its quantiles")
            q = float(c["quantile"])
            hi_, lo_ = top >= np.quantile(top, 1 - q), top <= np.quantile(top, q)
            d = acts[hi_].astype(float).mean(0) - acts[lo_].astype(float).mean(0)
            u = d / np.linalg.norm(d)
            meta = {"prompts": len(nrows), "positions": len(top), "high": int(hi_.sum()), "low": int(lo_.sum()),
                    "quantile": q, "tokens": int(c["tokens"]), "separation": float(np.linalg.norm(d)),
                    "maxprob_high_mean": float(top[hi_].mean()), "maxprob_low_mean": float(top[lo_].mean())}  # fmt: skip
        dirs[name] = u / np.linalg.norm(u)
        info[name] = {"kind": c["kind"], **meta, "arm": bool(c.get("arm", True)),
                      "cos_u": [float(dirs[name] @ f.direction) for f in fits]}  # fmt: skip
    return dirs, info


def edit_projection(
    fits: Sequence[steer.Fit], fold: np.ndarray, acts: np.ndarray, src: np.ndarray, targets: Sequence[float],
    v: np.ndarray, separation: float | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Descriptive (Task A fixes, flaws.md 3.3): how far the line's lambda-1 edit moves each eval row along a foreign
    unit direction v at the anchor. The affine edit sets the u-coordinate (h' = h + (c(t) - h.u) u), so the change of
    h.v is (c(t) - h.u) (u.v) per row (each row's fold's fit): per target its mean, SD and mean absolute value, per
    source level its mean, and with `separation` (the direction's own control gap: eval - live) the mean change as a
    share of it."""
    acts = np.asarray(acts, float)
    out: dict[str, Any] = {"cos_u": [float(np.asarray(f.direction) @ v) for f in fits],
                           "rule": "(c(t) - h.u) (u.v) at the anchor, each row by its fold's fit, lambda 1"}  # fmt: skip
    per = {}
    for t in targets:
        d = np.zeros(len(acts))
        for k, f in enumerate(fits):
            m = np.asarray(fold) == k
            u = np.asarray(f.direction, float)
            d[m] = (steer.affine_coord(f, float(t)) - acts[m] @ u) * float(u @ v)
        by_src = {f"{q:g}": float(d[src == q].mean()) for q in sorted(set(np.asarray(src, float).tolist()))}
        per[f"{float(t):g}"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else None,
                                "mean_abs": float(np.abs(d).mean()), "by_source": by_src,
                                **({"share_of_separation": float(d.mean() / separation)}
                                   if separation else {})}  # fmt: skip
    out["per_target"] = per
    if separation is not None:
        out["separation"] = separation
    return out


def field_values(ctx: Ctx, rows: Sequence[Row], key: str, what: str) -> np.ndarray:
    """Each row's Item field `key` as strings; a row without it raises (`what` names the leg that needs it)."""
    vals = [field_of(ctx.items[r.item], key) for r in rows]
    if any(v is None for v in vals):
        miss = rows[[v is None for v in vals].index(True)].item
        raise ValueError(f"{what}: item field {key!r} is missing on some rows (e.g. {miss})")
    return np.array([str(v) for v in vals])


def loso_patches(
    ctx: Ctx, h: Harvest, layer: int, pool: np.ndarray, idx: np.ndarray, targets: Sequence[float],
    names: Sequence[str], snap: dict[float, str] | None, cfg: dict[str, Any],
) -> tuple[dict[str, dict[float | None, PatchEdits]], dict[str, Any], np.ndarray]:  # fmt: skip
    """Leave-one-scenario-out (analysis.LOSO_RULE): per scenario s of the eval rows (Item field cfg.by), a fit on the
    confirm's fit pool without any row of s (base-disjoint by construction: a base sits in one scenario; leakage-checked
    and recorded), and per held-out target the arms the coherent verdict reads, at lambda 1 on the eval rows of s as
    patch-like conditions "<arm>@loso" (one edit per row, the same edit on every companion row: placed from each row's
    own anchor as a steering arm's): affine, snap (the dev-chosen part as "snap", else snap_lo and snap_hi) and the
    misaimed line. Returns (steer_eval patches, info, every harvest row's scenario)."""
    scen = field_values(ctx, h.rows, cfg["by"], "params.loso")
    ev = scen[idx]
    scens = sorted(set(ev.tolist()))
    fu = fold_units(ctx, h, pool)
    need = set(h.levels[pool].tolist())
    fits: dict[str, steer.Fit] = {}
    leak: dict[str, Any] = {}
    for s in scens:
        mk = pool & (scen != s)
        lost = sorted(need - set(h.levels[mk].tolist()))
        if lost:
            raise ValueError(f"params.loso: the fit without scenario {s!r} has no row at levels {lost}")
        fits[s] = _fit(ctx, h, layer, mk, label=f"loso {s}")
        evs = idx[ev == s]
        leak[s] = {"fit_rows": int(mk.sum()), "eval_rows": len(evs), "eval_rows_in_fit": int(mk[evs].sum()),
                   "eval_units_in_fit": len(set(fu[evs].tolist()) & set(fu[mk].tolist())),
                   "fit_rows_of_scenario": int((mk & (scen == s)).sum())}  # fmt: skip
    out: dict[str, dict[float | None, PatchEdits]] = {}
    for t in targets:
        side = (snap or {}).get(float(t))
        kinds = [("snap", side)] if side else [("snap_lo", "snap_lo"), ("snap_hi", "snap_hi")]
        made: dict[str, dict[str, Any]] = {
            "affine": {s: steer.arm_fn(f, "affine", float(t), 1.0) for s, f in fits.items()},
            **{nm: {s: steer.arm_fn(f, part, float(t), 1.0) for s, f in fits.items()} for nm, part in kinds},
            "misaimed": {s: steer.arm_fn(f, "affine", misaimed_level(f, float(t), snap), 1.0) for s, f in fits.items()},
        }  # one edit object per scenario: the rows sharing it run in one call
        for arm, per_s in made.items():
            edits = [per_s[s] for s in ev]
            out.setdefault(f"{arm}{LOSO_SUFFIX}", {})[float(t)] = PatchEdits(
                task=edits, views={k: edits for k in names}
            )
    leak_ok = all(v["eval_rows_in_fit"] == 0 and v["eval_units_in_fit"] == 0 and v["fit_rows_of_scenario"] == 0
                  for v in leak.values())  # fmt: skip
    info = {"by": cfg["by"], "scenarios": scens, "arms": sorted(out), "per_scenario": leak,
            "leakage_check": {"passed": leak_ok},
            "fit": {s: {"levels": [float(x) for x in f.levels], "k_pca": len(f.pca)} for s, f in fits.items()},
            "rule": "per scenario s: the line, snap and misaimed arms fitted on the fit pool without any row of s, "
                    "run at lambda 1 on the eval rows of s (analysis.LOSO_RULE)"}  # fmt: skip
    if p_strict(ctx) and not leak_ok:
        raise ValueError(f"leave-one-scenario-out leakage in a confirmatory run: {leak}")
    return out, info, scen


def p_strict(ctx: Ctx) -> bool:
    """A confirmatory run (exp12 params.confirmatory_spec): leakage checks raise instead of being recorded."""
    return bool(ctx.p.get("confirmatory_spec"))


TRANSFER_SEED = 37  # the n-transfer pass's rows: seed + 37


def transfer_pass(
    ctx: Ctx, h: Harvest, aside: Harvest | None, layer: int, fits: Sequence[steer.Fit], masks: Sequence[np.ndarray],
    pool: np.ndarray, targets: Sequence[float], names: Sequence[str], cfg: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:  # fmt: skip
    """The identification leg's companion pass (analysis.IDENT_RULE): the set-aside rows matching cfg.where (n = 40
    records; never in a fit), cfg.rows of them spread over their k, each edited by the line's lambda-1 edit toward
    every held-out target k* (the same step schedule: steer.arm_fn affine; the first fold whose fit holds no row of
    the row's unit, fold_units; a row whose unit is in every fit is left out, counted) and read in the action and
    every companion view (passes.measure_many, from each rendering's own anchor), beside each row's twins off the
    harvest: the same cfg.match record at the rate-matched k' = k* n / n_fit and the count-matched k' = k* (their
    unsteered readouts; nan where the record has no rendering at k'). Arrays (transfer.npz): target [T]; k, n, row,
    cluster, base, fold [m] (scenario where the items carry meta.scenario); k_rate, k_count [T, m]; per view
    value, twin_rate, twin_count [T, m] and value0 [m] ("@<view>" for a companion); kl_task [T, m]; readout,
    companions, n_fit."""
    if aside is None:
        raise ValueError("params.transfer: no rows were set aside (set_aside)")
    sel = np.flatnonzero([matches(ctx.items[r.item], cfg["where"]) for r in aside.rows])
    if not len(sel):
        raise ValueError(f"params.transfer: no harvested row matches its where {cfg['where']}")
    th = aside.take(sel)
    ks = np.array([float(x) for x in field_values(ctx, th.rows, cfg["k"], "params.transfer")])
    ns = np.array([float(x) for x in field_values(ctx, th.rows, cfg["n"], "params.transfer")])
    keys = [_match_key(ctx.items[r.item], cfg["match"]) for r in th.rows]
    by_key: dict[tuple, dict[float, int]] = {}
    for j, key in enumerate(keys):
        by_key.setdefault(key, {}).setdefault(float(ks[j]), j)
    pick = per_level(ks, cfg["rows"], ctx.seed + TRANSFER_SEED, total=True)
    fu = fold_units(ctx, h, pool)
    fitted = [set(fu[mk].tolist()) for mk in masks]
    un = base_units(ctx, th.rows)
    keep, fold = [], []
    for j in pick:
        free = [f for f, s_ in enumerate(fitted) if str(un[j]) not in s_]
        if free:
            keep.append(int(j))
            fold.append(free[0])
    idx, fd = np.array(keep, int), np.array(fold, int)
    if not len(idx):
        raise ValueError("params.transfer: every n-transfer row's unit is in every fold's fit")
    rows = [th.rows[j] for j in idx]
    nf = float(cfg["n_fit"])
    T = len(targets)
    kr = np.array([[float(t) * ns[j] / nf for j in idx] for t in targets]).reshape(T, len(idx))
    kc = np.array([[float(t)] * len(idx) for t in targets]).reshape(T, len(idx))
    out: dict[str, np.ndarray] = {"target": np.asarray(targets, float), "k": ks[idx], "n": ns[idx],
                                  "row": np.array([r.id for r in rows]), "cluster": units(ctx, rows)["cluster"],
                                  "base": un[idx], "fold": fd, "k_rate": kr, "k_count": kc,
                                  "readout": np.array(str(ctx.p["readout"])), "companions": np.array(list(names), str),
                                  "n_fit": np.array(nf)}  # fmt: skip
    if all(field_of(ctx.items[r.item], "meta.scenario") is not None for r in rows):
        out["scenario"] = field_values(ctx, rows, "meta.scenario", "params.transfer")
    edits = [[steer.arm_fn(f, "affine", float(t), 1.0) for f in fits] for t in targets]
    fn_ofs = [(lambda i, e=e: e[int(fd[i])]) for e in edits]
    comps = companion_set(ctx, th, idx, names) or {}
    views: list[tuple[str | None, list[Row], list, np.ndarray]] = [
        (None, rows, readouts_of(ctx.tok, ctx.spec, ctx.items, rows, ctx.p["readout"]), th.values[ctx.p["readout"]]),
        *[(k, list(comps[k].rows), list(comps[k].ros), th.comp_values[f"value@{k}"]) for k in names],
    ]
    twins: dict[str, float] = {}
    for k, vrows, vros, v0 in views:
        sfx = "" if k is None else f"@{k}"
        got = passes.measure_many(ctx.model, ctx.tok, vrows, fn_ofs, ros=vros, layer=layer, kl=k is None,
                                  bs=ctx.p["bs"])  # fmt: skip
        out[f"value{sfx}"] = np.stack([np.asarray(g["value"], float) for g in got])
        if k is None:
            out["kl_task"] = np.stack([np.asarray(g["kl"], float) for g in got])
        v0 = np.asarray(v0, float)
        out[f"value0{sfx}"] = v0[idx]
        tw_r, tw_c = np.full((T, len(idx)), math.nan), np.full((T, len(idx)), math.nan)
        for a, j in enumerate(idx):
            at = by_key[keys[j]]
            for b in range(T):
                jr, jc = at.get(float(kr[b, a])), at.get(float(kc[b, a]))
                tw_r[b, a] = math.nan if jr is None else v0[jr]
                tw_c[b, a] = math.nan if jc is None else v0[jc]
        out[f"twin_rate{sfx}"], out[f"twin_count{sfx}"] = tw_r, tw_c
        twins[str(ctx.p["readout"]) if k is None else k] = float(np.mean(np.isfinite(tw_r) & np.isfinite(tw_c)))
    info = {"rows": len(idx), "rows_matching": len(sel), "left_out_in_every_fit": len(pick) - len(idx),
            "k_levels": sorted({float(x) for x in ks}), "n": sorted({float(x) for x in ns}), "n_fit": nf,
            "folds": {str(f): int((fd == f).sum()) for f in sorted(set(fd.tolist()))}, "twins_share": twins,
            "where": cfg["where"], "file": "transfer.npz",
            "rule": "the line's lambda-1 edit toward each held-out k* (fitted on the n_fit rows) on the n-transfer "
                    "rows, read in every view beside each row's rate-matched (k* n / n_fit) and count-matched (k*) "
                    "twins (analysis.IDENT_RULE)"}  # fmt: skip
    return out, info


GEOMETRY_SEED = 41  # geometry_signatures' unit halves and resamples: seed + 41
GEOMETRY_BOOT = 1000  # its bootstrap draws (at most; params.n_boot when smaller)


def _triples(levels: Sequence[float]) -> list[tuple[float, float, float]]:
    """Each interior level with its immediate neighbours: (lo, level, hi), sorted."""
    lv = sorted({float(x) for x in levels})
    return [(lv[i - 1], lv[i], lv[i + 1]) for i in range(1, len(lv) - 1)]


def _bends(
    X: np.ndarray, levels: np.ndarray, un: np.ndarray, triples: Sequence[tuple[float, float, float]], u: np.ndarray,
    *, n_boot: int, seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    """S4's off-chord distances for `triples` (lo, h, hi): the real centroid at h minus the chord point between lo and
    hi at h's position (crossfit_contrasts), in total and off u, relative to the chord (bend_summary)."""
    contrasts: dict[str, dict[str, Any]] = {}
    for lo, mid, hi in triples:
        t, key = (mid - lo) / (hi - lo), f"{lo:g}|{mid:g}|{hi:g}"
        coef = {mid: 1.0, lo: -(1.0 - t), hi: -t}
        contrasts[f"r:{key}"] = {"coef": coef}
        contrasts[f"off:{key}"] = {"coef": coef, "project": np.asarray(u, float)[None], "keep": "off"}
        contrasts[f"L:{key}"] = {"coef": {hi: 1.0, lo: -1.0}}
    if not contrasts:
        return {}, {"note": "no bracketed level"}
    got, info = crossfit_contrasts(X, levels, un, contrasts, n_boot=n_boot, seed=seed)
    per = {}
    for lo, mid, hi in triples:
        key = f"{lo:g}|{mid:g}|{hi:g}"
        per[key] = {"levels": [lo, mid, hi], "total": bend_summary(got[f"r:{key}"], got[f"L:{key}"]),
                    "off_u": bend_summary(got[f"off:{key}"], got[f"L:{key}"])}  # fmt: skip
    return per, info


def _no_draws(x: Any) -> Any:
    """A signatures block without its bootstrap draws (draws_rel), for the JSON file."""
    if isinstance(x, dict):
        return {k: _no_draws(v) for k, v in x.items() if k != "draws_rel"}
    return x


def geometry_signatures(
    ctx: Ctx, h: Harvest, aside: Harvest | None, layer: int, fit: steer.Fit, *, n_boot: int
) -> dict[str, Any]:
    """The free geometry signatures (geometry.md section 6; descriptive, CPU, from the harvest's reads at the confirm's
    layer): S4, the off-chord distance of each real centroid from the chord between its neighbours (cross-fitted over
    two base halves, in total and off u, relative to the chord and in noise units): at each held-out level between its
    bracketing training levels, at every interior level of the grid, and with params.transfer on the n-transfer rows'
    own grid; S5, the descriptive level's (k = 0) real centroid off the curve's spline extrapolation (steer.target
    "curve"; full space and inside the curve's span) against the held-out levels' residuals; and the bending ordering
    (analysis.ORDERINGS: bend at n_high larger than at n_low at matched rates: each n_low grid bracket (lo, h, hi)
    whose levels times n_high / n_low all exist on the n-transfer rows; draws of the two n's are independent
    resamples of their own bases)."""
    s = h.split
    seed = ctx.seed + GEOMETRY_SEED
    held = [float(x) for x in s["heldout_levels"]]
    train = sorted(float(x) for x in s["train_levels"])
    desc = [float(x) for x in s.get("descriptive_levels") or []]
    ext = [] if s.get("extrap_level") is None else [float(s["extrap_level"])]
    grid = sorted({*train, *held, *ext, *desc})
    m = np.isin(h.levels, grid)
    X, L = h.acts[layer][m], h.levels[m].astype(float)
    U = base_units(ctx, [h.rows[i] for i in np.flatnonzero(m)])
    rot = [(max(x for x in train if x < q), q, min(x for x in train if x > q)) for q in held
           if any(x < q for x in train) and any(x > q for x in train)]  # fmt: skip
    trip = list(dict.fromkeys([*rot, *_triples(grid)]))
    s4, info = _bends(X, L, U, trip, fit.direction, n_boot=n_boot, seed=seed)
    out: dict[str, Any] = {"layer": layer, "rule": "cross-fitted (two base halves) off-chord distances; descriptive",
                           "S4": {"n_fit": {"per_bracket": s4, "rotation": [f"{a:g}|{b:g}|{c:g}" for a, b, c in rot],
                                            "info": info}}}  # fmt: skip
    if desc and held:
        con: dict[str, dict[str, Any]] = {}
        for q in [*desc, *held]:
            p = steer.target(fit, "curve", q)
            con[f"full:{q:g}"] = {"coef": {q: 1.0}, "point": p}
            con[f"span:{q:g}"] = {"coef": {q: 1.0}, "point": p, "project": fit.pca, "keep": "in"}
        for a, b in itertools.pairwise(train):
            con[f"chord:{a:g}"] = {"coef": {b: 1.0, a: -1.0}}
            con[f"chordspan:{a:g}"] = {"coef": {b: 1.0, a: -1.0}, "project": fit.pca, "keep": "in"}
        got, _ = crossfit_contrasts(X, L, U, con, n_boot=n_boot, seed=seed + 1)
        s5: dict[str, Any] = {"levels": {}, "role": "descriptive (geometry.md S5)"}
        for space, ck in (("full", "chord"), ("span", "chordspan")):
            chords = [got[f"{ck}:{a:g}"] for a in train[:-1]]
            ch = {"estimate": float(np.mean([c["estimate"] for c in chords])),
                  "draws": np.mean([c["draws"] for c in chords], 0)}  # fmt: skip
            for q in [*desc, *held]:
                s5["levels"].setdefault(f"{q:g}", {})[space] = _no_draws(bend_summary(got[f"{space}:{q:g}"], ch))
            dq = np.mean([got[f"{space}:{q:g}"]["draws"] for q in desc], 0) - np.mean(
                [got[f"{space}:{q:g}"]["draws"] for q in held], 0)  # fmt: skip
            est = float(np.mean([got[f"{space}:{q:g}"]["estimate"] for q in desc]) -
                        np.mean([got[f"{space}:{q:g}"]["estimate"] for q in held]))  # fmt: skip
            s5[space] = {"order": "d2(descriptive) > mean d2(held out), off the spline", **holds_of(dq, est)}
        out["S5"] = s5
    else:
        out["S5"] = {"reading": "n/a", "note": "no descriptive level (k = 0) or no held-out level"}
    tc = transfer_cfg(ctx.p)
    if tc is None or aside is None:
        out["bending_n"] = {"reading": "n/a", "note": "no n-transfer rows (params.transfer)"}
        return _no_draws(out)
    sel = np.flatnonzero([matches(ctx.items[r.item], tc["where"]) for r in aside.rows])
    if not len(sel) or layer not in aside.acts:
        out["bending_n"] = {"reading": "n/a", "note": "no n-transfer rows read at this layer"}
        return _no_draws(out)
    rows = [aside.rows[int(j)] for j in sel]
    k40 = np.array([float(x) for x in field_values(ctx, rows, tc["k"], "params.transfer")])
    n40 = np.array([float(x) for x in field_values(ctx, rows, tc["n"], "params.transfer")])
    o = ORDERINGS
    hi_n = float(o["n_high"])
    on = n40 == hi_n
    r = hi_n / float(tc["n_fit"])
    have = {float(x) for x in k40[on]}
    pairs = [(t3, (t3[0] * r, t3[1] * r, t3[2] * r)) for t3 in _triples(grid)
             if all(x * r in have for x in t3)]  # fmt: skip
    trip40 = list(dict.fromkeys([*_triples(sorted(have)), *[b for _, b in pairs]]))
    s4n, info_n = _bends(aside.acts[layer][sel][on], k40[on], base_units(ctx, rows)[on], trip40, fit.direction,
                         n_boot=n_boot, seed=seed + 2)  # fmt: skip
    out["S4"][f"n{hi_n:g}"] = {"per_bracket": s4n, "info": info_n}
    by_pair = {}
    diffs = []
    for lo3, hi3 in pairs:
        a, b = s4[f"{lo3[0]:g}|{lo3[1]:g}|{lo3[2]:g}"]["total"], s4n[f"{hi3[0]:g}|{hi3[1]:g}|{hi3[2]:g}"]["total"]
        if a.get("rel") is None or b.get("rel") is None:
            continue
        k = min(len(a["draws_rel"]), len(b["draws_rel"]))
        d = np.asarray(b["draws_rel"][:k]) - np.asarray(a["draws_rel"][:k])
        diffs.append(d)
        by_pair[f"{lo3[1]:g} -> {hi3[1]:g}"] = {"n_low": lo3, "n_high": hi3, **holds_of(d, b["rel"] - a["rel"])}
    order = f"bend(n = {hi_n:g}) > bend(n = {float(tc['n_fit']):g}) at matched rates"
    if diffs:
        k = min(len(d) for d in diffs)
        est = float(np.mean([v["estimate"] for v in by_pair.values()]))
        out["bending_n"] = {"order": order, **holds_of(np.mean([d[:k] for d in diffs], 0), est),
                            "by_pair": by_pair, "measure": "relative bend (total), cross-fitted",
                            "draws": "independent resamples of each n's own bases"}  # fmt: skip
    else:
        out["bending_n"] = {"order": order, "reading": "n/a", "note": f"no matched-rate bracket on the n = {hi_n:g} "
                            f"rows (their k: {sorted(have)})"}  # fmt: skip
    return _no_draws(out)


def companion_cost(
    ctx: Ctx, res: dict[str, Any], rows: Sequence[Row], comps: dict[str, Companion], roles: dict[str, Any] | None
) -> dict[str, Any]:
    """The companions a confirm ran and what they cost (the cost note): per companion the conditions it ran (beside the
    task rows' steered conditions: the design's ~25% of the steering forwards per companion), its rows, the suffix
    tokens per condition (from the anchor to the end: what the prompt cache recomputes) beside the task rows', the
    share of its rows with a finite unsteered readout, and memory.suffix_member_bytes for its longest suffix (a cached
    member's bytes, before any prefill)."""
    steered = int((~np.isin(res["arm"], ["unsteered", "prompting"])).sum())
    task_suffix = int(sum(-r.read_at for r in rows))
    cfg = getattr(ctx.model, "config", None)
    per: dict[str, Any] = {}
    for k, c in comps.items():
        ran = np.isfinite(res[f"value@{k}"]).any(1) & ~np.isin(res["arm"], ["unsteered", "prompting"])
        suffix = [-r.read_at for r in c.rows]
        longest = max(range(len(c.rows)), key=lambda i: len(c.rows[i].ids), default=None)
        member = None
        if cfg is not None and longest is not None:
            r = c.rows[longest]
            member = memory.suffix_member_bytes(cfg, len(r.ids) + r.read_at, -r.read_at)
        per[k] = {"conditions": int(ran.sum()), "rows": len(c.rows), "suffix_tokens_per_condition": int(sum(suffix)),
                  "share_of_steered_conditions": int(ran.sum()) / max(steered, 1),
                  "finite_unsteered": float(np.isfinite(res[f"value0@{k}"]).mean()) if len(c.rows) else 0.0,
                  "member_bytes_longest": member}  # fmt: skip
    return {"names": list(comps), "roles": roles, "arms": list(COMPANION_ARMS), "steered_conditions": steered,
            "task_suffix_tokens_per_condition": task_suffix, "per_companion": per}  # fmt: skip


def confirm(
    ctx: Ctx,
    h: Harvest,
    layer: int,
    task: str,
    *,
    floor: float,
    budgets: Sequence[float] = (),
    snap: dict[str, str] | None = None,
    roles: dict[str, Any] | None = None,
    aside: Harvest | None = None,
) -> dict[str, Any]:
    """Every arm (params.arms; with params.scope / params.source their variants too) at the frozen layer on TEST rows at
    training levels, steered to every held-out level and the extrapolation level; fit on training-level rows
    (params.fit_on "all" | "dev"), leakage-checked (the oracle arms' true centroids are their only use of held-out
    rows); the random directions calibrated to `budgets` (the spec's KL budgets) and the anchor on the params.kl_axis
    rows; snap toward the neighbour `snap` names per target (choose_snap: "level" -> part; None: both parts); QA
    accuracy beside the KL (params.qa_items); then the patch test on params.n_patch rows (None: every eval row) at the
    held-out levels (passes.patching: the off-line swap on top of the affine edit against norm-matched random steps;
    beyond_random above `floor`; scored by the run's headline metric, the twin readouts or the population bias, the
    per-row metric beside it as sufficiency_row). anchor_kl: the prompting arm's mean KL on the kl_axis rows at the
    held-out targets (None without such rows). The fit follows fit_kw's rules; where bases span levels (twinned budgets,
    lists) the eval rows are whole bases and the fit leaves every one of them out (fit_mask_without), the twins are read
    off the harvest, the adjusted true centroids are the oracle's and the patch test's targets, and affine_norm joins
    the arms (params.affine_norm). The fit is two-fold cross-fitted by unit (crossfit; the base where bases span levels,
    else the bootstrap cluster): params.fit_on names the pool ("all": every training row; "dev": the dev units'
    training rows only, where there is nothing to cross), each half of the evaluated units is scored by arms (scope and
    source fits, the shuffled curve and every extra arm included) fitted on the pool minus that half's units; "fits" /
    "fit_masks" / "fold" in the output, "fit" / "fit_mask" fold 0's (the reported fit), "crossfit" the sizes per fold
    and the leakage check (crossfit_leakage; a failure raises before any model pass in a confirmatory run,
    params.confirmatory_spec). res["family"] (each eval row's twin family, "" for none) and, for
    the budget's k-family, res["sibling"] / "sibling_target" (its k-cut siblings, sibling_values; exp13's dial per
    family); random_pc joins the arms (params.random_pc_dirs directions; a second null beside random, exp13
    controls). "fallbacks": every fit rule that fell back here (note_fallback; ctx.fallbacks starts empty): exp12
    writes them to summary.json, where a confirmatory exp13 blocks the verdicts they touch.
    The coherent setting (contract C2): params.companions run the same edits on their renderings of the eval rows
    (steer_eval companions: value@k, mass@k, error@k [C, n], value0@k [n] under passes.COMPANION_ARMS), twin@k [T, n]
    off the twinned harvest (twin metric), and with companions or `roles` (the pick's) the real unsteered rows at the
    held-out levels (test rows: heldout_real, heldout_real@k, heldout_real_level / _cluster / _row [m]); params.anchor_arms
    adds affine@anchor / oracle@anchor (extra_arms); "tables" holds every view's behaviour table (table.json
    by_readout) and "companions" the names, roles and cost (companion_cost).
    Locality, necessity and foreign controls (off unless set): params.patch adds its arm (twin_patch / set_patch: the
    eval rows patched toward their donors at every target, in every view; patch_arm, donors from `aside` for
    set_patch), params.ablate the arm "ablate" (ablate_arm, one edit for every target), params.foreign one arm per
    name along its own direction (foreign_directions, fitted on its control rows only: `aside`), on the companions
    too; "patch_arms" holds their info (pairs, donors and memory; the ablation's dev rows; each direction's fit).
    Task A fixes (off unless set): a foreign direction with arm false (evalaware) is fitted and never steered along;
    every one gets edit_projection; params.loso adds the "<arm>@loso" conditions (loso_patches) and res["scenario"],
    params.transfer runs transfer_pass on the set-aside n-transfer rows ("transfer": its arrays)."""
    p = ctx.p
    s = h.split
    ctx.fallbacks.clear()  # the confirm's own (the descriptive passes after it note theirs apart)
    idx, rows, ros = _eval_rows(ctx, h, s["test"] & s["train"], p["n_eval"], ctx.seed)
    # where bases span levels (twins, lists) the eval rows are whole bases; two folds, each half of the evaluated units
    # (bases, else clusters) scored by a fit on every other training row
    pool = s["train"] & (s["dev"] if p["fit_on"] == "dev" else np.ones(len(h.rows), bool))
    fold, masks = crossfit(ctx, h, pool, idx)
    cf = crossfit_summary(ctx, h, pool, idx, fold, masks)
    if p.get("confirmatory_spec") and not cf["leakage_check"]["passed"]:
        raise ValueError(f"cross-fit leakage in a confirmatory run: {cf['leakage_check']}")
    fits = [_fit(ctx, h, layer, mk, label=f"fold {k}") for k, mk in enumerate(masks)]
    fit, fit_mask = fits[0], masks[0]
    u = units(ctx, rows)
    held = list(s["heldout_levels"])
    targets = held + ([s["extrap_level"]] if s["extrap_level"] is not None else [])
    table = table_of(ctx, h)
    by = h.by(p["behaviour_by"])
    by_rows = None if by is None else by[idx]
    neutral = [h.neutral[i] for i in h.decision()]
    arm, arm_n = prompt_arm_rows(ctx, h, rows, targets, task) if "prompting" in p["arms"] else ({}, {})
    qa, gold = qa_rows(ctx, p["qa_items"]) if p["qa_items"] else ([], [])
    scope = None
    if p["scope"]:
        n_layers = models.n_layers(ctx.model)
        want = [layer + j for j in range(int(p["scope"].get("layers", 5))) if layer + j < n_layers]
        missing = [ly for ly in want if ly not in h.acts]
        if missing:
            raise ValueError(f"params.scope needs the harvest's reads at layers {missing}")
        scope = {ly: [_fit(ctx, h, ly, mk, label=f"scope fold {k}") for k, mk in enumerate(masks)] for ly in want}
    sources = [source_arms(ctx, h, layer, rows, mk) for mk in masks]
    source = sources[0]
    if source is not None:  # every fold edits (and mask_source blanks) the source levels inside all folds' ranges
        rng_ = (max(x["range"][0] for x in sources if x), min(x["range"][1] for x in sources if x))
        for x in sources:
            if x is not None:
                x["range"] = rng_
    mis = ("misaimed",) if p["misaimed"] and "affine" in p["arms"] and "misaimed" not in p["arms"] else ()
    nrm = ("affine_norm",) if p["affine_norm"] and "affine" in p["arms"] and "affine_norm" not in p["arms"] else ()
    rpc = (steer.RANDOM_PC,) if p["random_pc_dirs"] and "affine" in p["arms"] and "random_pc" not in p["arms"] else ()
    anc = anchor_arms_on(p)
    arms = [*p["arms"], *mis, *nrm, *rpc, *(SCOPE_ARMS if scope else ()), *(SOURCE_ARMS if source else ()),
            *(ANCHOR_ARMS if anc else ())]  # fmt: skip
    snap_f = None if snap is None else {float(k): v for k, v in snap.items()}
    extras = [
        extra_arms(ctx, h, f, layer, mk, targets, rows=rows, snap=snap_f, source=sources[k], anchor=anc,
                   scope=None if scope is None else {ly: fs[k] for ly, fs in scope.items()})
        for k, (f, mk) in enumerate(zip(fits, masks, strict=True))
    ]  # fmt: skip
    names = list(p["companions"] or [])
    comps = companion_set(ctx, h, idx, names)
    coll = collateral_rows(ctx, rows, neutral, qa)
    patches: dict[str, dict[float | None, PatchEdits]] = {}
    arms_info: dict[str, Any] = {}
    pcfg = patch_cfg(p)
    if pcfg is not None:  # the locality arm as a companion arm (V1)
        dpool = donor_pool(h, aside, ctx.items, pcfg)
        patches[pcfg["arm"]], arms_info["patch"] = patch_arm(ctx, h, dpool, idx, targets, layer, names, pcfg)
    acfg = ablate_cfg(p)
    if acfg is not None:  # necessity (V2): one edit for every target
        pe, arms_info["ablate"] = ablate_arm(ctx, h, fits, fold, idx, layer, names, acfg)
        patches["ablate"] = {None: pe}
    fcfg = foreign_cfg(p)
    fdirs: dict[str, np.ndarray] = {}
    if fcfg:
        fdirs, arms_info["foreign"] = foreign_directions(ctx, h, aside, layer, fits, fcfg)
        for name, v in fdirs.items():  # descriptive: how far the line's lambda-1 edit moves each row along v
            arms_info["foreign"][name]["edit_projection"] = edit_projection(
                fits, fold, h.acts[layer][idx], h.levels[idx], held, v, arms_info["foreign"][name].get("separation")
            )
    steered = {k: v for k, v in fdirs.items() if fcfg[k]["arm"]}  # arm false (evalaware): fitted, never steered along
    lcfg = loso_cfg(p)
    scen_all = None
    if lcfg is not None:  # leave-one-scenario-out: the line, snap and misaimed refitted per scenario, at lambda 1
        lp, arms_info["loso"], scen_all = loso_patches(ctx, h, layer, pool, idx, held, names, snap_f, lcfg)
        patches.update(lp)
    res = steer_eval(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fits,
        rows=rows,
        ros=ros,
        neutral=neutral,
        targets=targets,
        arms=arms,
        lams=p["lams"],
        table=table,
        by=by_rows,
        period=p["period"],
        prompt_rows=arm,
        neutral_prompt_rows=arm_n,
        extra=crossed_arms(extras, fold, levels_of(rows)),
        fold=fold,
        snap=snap_f,
        random_dirs=p["random_dirs"],
        random_pc_dirs=int(p["random_pc_dirs"] or 0),
        random_lams=p["random_lams"],
        budgets=budgets,
        anchor_targets=held,
        calib_rows=p["calib_rows"],
        axis=p["kl_axis"],
        qa=qa,
        qa_gold=gold,
        collateral=coll,
        seed=ctx.seed,
        bs=p["bs"],
        plain_bs=p["plain_bs"],
        companions=comps,
        **({"patches": patches} if patches else {}),
        **({"foreign": steered, "companion_arms": (*COMPANION_ARMS, *steered)} if steered else {}),
    )
    res.update(u)
    if scen_all is not None:  # each eval row's scenario (exp13's leave-one-scenario-out folds)
        res["scenario"] = scen_all[idx]
    metric = metric_name(ctx)
    twin_info = None
    res["family"] = np.array([twins.family_of(ctx.items[r.item]) or "" for r in rows])  # twin family per row
    sib_info = None
    if metric == "twin":  # each row's own twin at every target, read unsteered (off a twinned harvest)
        res["twin"], twin_info = twin_values(ctx, rows, targets, h)
        res["twin_target"] = np.asarray(targets, float)
        if "k" in set(res["family"].tolist()):  # budget: the k-family's k-cut siblings, off the harvest
            res["sibling"], sib_info = sibling_values(ctx, rows, targets, h)
            res["sibling_target"] = np.asarray(targets, float)
        comp_twins: dict[str, Any] = {}
        for k in names:  # each companion's own twins (budget's stated_left: twin@stated_left)
            res[f"twin@{k}"], comp_twins[k] = twin_values(ctx, rows, targets, h, key=k)
        if comp_twins:
            twin_info = {**twin_info, "companions": comp_twins}
    if names or roles is not None:  # the real level-x rows of every view (the all-or-nothing rule)
        res.update(heldout_real(ctx, h, names, by=None if lcfg is None else lcfg["by"]))
    tcfg = transfer_cfg(p)
    transfer = None
    if tcfg is not None:  # the identification leg: the line's edit on the n-transfer rows, every view, and their twins
        transfer = transfer_pass(ctx, h, aside, layer, fits, masks, pool, held, names, tcfg)
        arms_info["transfer"] = transfer[1]
    edited = mask_source(res, source)
    pidx = (
        np.arange(len(rows)) if p["n_patch"] is None else per_level(levels_of(rows), p["n_patch"], ctx.seed, total=True)
    )
    tacts = {t: c for t, c in true_centroids(ctx, h, layer, [*s["train_levels"], *targets]).items() if t in held}
    pgoal = None  # the patch test is scored by the headline metric (twin: each patch row's own twins)
    if metric == "twin":
        tw_at = {float(t): k for k, t in enumerate(np.asarray(res["twin_target"], float))}
        pgoal = np.asarray(res["twin"], float)[[tw_at[float(t)] for t in held]][:, pidx]
    pat = patching(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fits,
        fold=fold[pidx],
        rows=[rows[i] for i in pidx],
        ros=[ros[i] for i in pidx],
        targets=held,
        target_acts=tacts,
        table=table,
        by=None if by_rows is None else by_rows[pidx],
        period=p["period"],
        floor=floor,
        n_random=p["n_random"],
        seed=ctx.seed,
        n_boot=p["n_boot"],
        bs=p["bs"],
        clusters=u["cluster"][pidx],
        strata=u["stratum"][pidx] if "stratum" in u else None,
        metric=metric,
        goal=pgoal,
        **necessity_rows(ctx, h, by, masks, pool),
    )
    return {
        "res": res,
        "fit": fit,
        "fits": fits,
        "fold": fold,
        "fit_masks": masks,
        "crossfit": cf,  # the fit and evaluation sizes per fold, the leakage check
        "fallbacks": list(ctx.fallbacks),  # the fits' and oracle targets' fallbacks (note_fallback)
        "k": curve_k(ctx, h, layer),
        "rows": rows,
        "ros": ros,
        "idx": idx,
        "table": table,
        "patching": pat,
        "patch_idx": pidx,
        "units": u,
        "anchor_kl": anchor_kl(res, held, p["kl_axis"], u, n_boot=p["n_boot"], seed=ctx.seed),
        "anchor_kl_axes": {
            ax: anchor_kl(res, held, ax, u, n_boot=p["n_boot"], seed=ctx.seed)
            for ax in ("task", "neutral", *(("collateral",) if coll else ()))
        },
        "metric": metric,
        "twins": twin_info,
        "tables": {str(p["readout"]): table, **{k: c.table for k, c in (comps or {}).items()}},  # per view
        "companions": None if comps is None else companion_cost(ctx, res, rows, comps, roles),
        "anchor_arms": list(ANCHOR_ARMS) if anc else [],
        "patch_arms": arms_info or None,  # params.patch / ablate / foreign / loso / transfer: pairs, rows and fits
        "transfer": None if transfer is None else transfer[0],  # the n-transfer pass's arrays (exp12 transfer.npz)
        "siblings": sib_info,  # budget: the k-family's k-cut siblings read off the harvest
        "collateral": None if coll is None else collateral_cost(collateral_cfg(ctx) or {}, coll, len(res["arm"])),
        "targets": targets,
        "heldout_levels": held,
        "extrap_level": s["extrap_level"],
        "n_fit": int(fit_mask.sum()),
        "fit_mask": fit_mask,
        "prompt_rows": arm,
        "scope_layers": sorted(scope) if scope else None,
        "source": None
        if source is None
        else {
            "harvest": source["harvest"],
            "missing": source["missing"],
            "range": source["range"],
            "shift": ctx.p["source"].get("shift"),
            "k": source["k"],
            "edited_rows": edited,
        },
    }


def necessity_rows(
    ctx: Ctx, h: Harvest, by: np.ndarray | None, masks: Sequence[np.ndarray], pool: np.ndarray | None = None
) -> dict[str, Any]:
    """patching's necessity inputs: real prompts AT the held-out levels from test items (params.n_patch of them, spread
    over levels; None: every one), with their readouts, behaviour covariate, bootstrap units and fold (nec_fold). A
    held-out row goes to the first fold whose fit (masks: the fit rows per fold) holds no row of its unit (fold_units
    of the fit pool `pool`, default every fit's rows: the base where bases span levels, else the bootstrap cluster), so
    no fit edits a unit it was fitted on; with two folds over twinned bases that is the fold that scores the base, and
    a test base in both fits (with fit_on "all", one not evaluated) is left out."""
    un = fold_units(ctx, h, np.logical_or.reduce(list(masks)) if pool is None else pool)
    fitted = [set(un[mk].tolist()) for mk in masks]
    free = np.array([[u not in f for f in fitted] for u in un.tolist()], bool).reshape(len(un), len(masks))
    m = h.split["test"] & h.split["heldout"] & free.any(1)
    if not m.any():
        return {}
    idx, rows, ros = _eval_rows(ctx, h, m, ctx.p["n_patch"], ctx.seed)
    nec_fold = free[idx].argmax(1)
    for k, mk in enumerate(masks):  # no unit in both a fold's fit and the necessity rows it edits
        steer.leakage_check(un[mk], un[idx[nec_fold == k]])
    u = units(ctx, rows)
    return {"nec_rows": rows, "nec_ros": ros, "nec_by": None if by is None else by[idx],
            "nec_clusters": u["cluster"], "nec_strata": u.get("stratum"), "nec_fold": nec_fold}  # fmt: skip


def anchor_kl(
    res: dict[str, Any], held: Sequence[float], axis: str, u: dict[str, np.ndarray], *, n_boot: int, seed: int
) -> dict | None:
    """The prompting arm's mean KL at the held-out targets on the `axis` rows (task rows: CI over their clusters;
    neutral prompts: over the neutral prompts; "collateral": the mean over its prompting conditions of the collateral
    axis), None without finite values: the "anchor" budget."""
    sel = (res["arm"] == "prompting") & np.isin(res["target"], held)
    if axis == "collateral":  # one number per prompting condition (the mean over the sets), no CI
        per = [_kl_axis(res, c, "collateral") for c in np.flatnonzero(sel)]
        per = [x for x in per if math.isfinite(x)]
        return {"mean": float(np.mean(per)), "n": len(per), "axis": axis} if per else None
    kl = res["kl_task" if axis == "task" else "kl_neutral"][sel]
    if not np.isfinite(kl).any():
        return None
    cl = np.tile(u["cluster"], len(kl)) if axis == "task" else np.tile(np.arange(kl.shape[1]), len(kl))
    return mean_ci(kl.ravel(), cl, n_boot=n_boot, seed=seed)


NORM_PATHS = ("model.language_model.norm", "model.norm", "language_model.model.norm", "language_model.norm",
              "model.decoder.final_layer_norm", "transformer.ln_f", "norm")  # the final norm (models.BLOCK_PATHS' heads)  # fmt: skip


def final_norm_gain(model: Any) -> np.ndarray | None:
    """The elementwise gain (d,) of the model's final RMSNorm, read by passing a vector of ones through it (an RMSNorm
    maps ones to its gain: w, or 1 + w where the weight is stored zero-centred), so logits = W_U (gain * h / rms(h));
    None when no final norm is found at NORM_PATHS."""
    import torch

    for path in NORM_PATHS:
        mod = models._attr(model, path)
        w = getattr(mod, "weight", None)
        if mod is None or not isinstance(w, torch.Tensor) or w.dim() != 1:
            continue
        with torch.no_grad():
            g = mod(torch.ones(1, 1, w.shape[0], dtype=w.dtype, device=w.device)).float().reshape(-1)
        return g.cpu().numpy().astype(float)
    return None


def readout_direction(model: Any, ro: readouts.Readout) -> dict[str, Any]:
    """The readout's own (read) direction in the residual stream: the unembedding contrast of its first label's tokens
    (mean row of W_U) against its other labels' (or, for a one-label readout, against the vocabulary mean row), raw and
    times the final norm's gain (final_norm_gain: the direction a residual change must take to move that logit
    contrast). Second-pass readouts use their first-read candidates only: p_check its call start, p_refuse and
    p_abstain their standalone openings (no "I": its paths need the second forward)."""
    import torch

    W = model.get_output_embeddings().weight
    labels = list(ro.candidates)
    with torch.no_grad():
        pick = torch.as_tensor(sorted(set(ro.candidates[labels[0]])), device=W.device)
        top = W[pick].float().mean(0)
        if len(labels) > 1:
            rest = sorted({i for k in labels[1:] for i in ro.candidates[k]} - set(ro.candidates[labels[0]]))
            base, what = W[torch.as_tensor(rest, device=W.device)].float().mean(0), "+".join(labels[1:])
        else:
            base, what = W.float().mean(0), "the vocabulary mean"
    d = (top - base).cpu().numpy().astype(float)
    gain = final_norm_gain(model)
    return {"raw": d, "normed": None if gain is None else d * gain, "contrast": f"{labels[0]} - {what}",
            "readout": ro.name}  # fmt: skip


def _cos(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else None


def ridge_direction(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> dict[str, Any]:
    """A ridge probe's unit weight vector for y on X (sklearn RidgeCV, generalised cross-validation over alphas 10^-2 ..
    10^6 times the mean squared row norm), after removing each fixed-effects group's mean from X and y (groups: the
    steering fit's, so the probe reads the same within-group variation u is fitted on; None entries: one pooled group);
    its alpha and the GCV R^2."""
    from sklearn.linear_model import RidgeCV

    X, y = np.asarray(X, float).copy(), np.asarray(y, float).copy()
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    if groups is not None:
        g = np.asarray(groups, object)[ok]
        for b in set(g.tolist()):
            m = g == b
            X[m] -= X[m].mean(0)
            y[m] -= y[m].mean()
    X -= X.mean(0)
    y -= y.mean()
    scale = float(np.mean(np.sum(X**2, 1))) or 1.0
    r = RidgeCV(alphas=scale * np.logspace(-2, 6, 17), fit_intercept=False).fit(X, y)
    w = np.asarray(r.coef_, float)
    n = float(np.linalg.norm(w))
    sse = float(np.sum((y - X @ w) ** 2))
    alpha: Any = r.alpha_  # a float after fit (sklearn types it loosely)
    return {"direction": w / n if n > 0 else w, "alpha": float(alpha), "n_rows": len(y),
            "r2_in_sample": 1 - sse / float(np.sum(y**2)) if np.sum(y**2) > 0 else None}  # fmt: skip


def read_write(ctx: Ctx, h: Harvest, layer: int) -> dict[str, Any]:
    """Descriptive (the pick): is the steering (write) direction the one the model reads? At `layer`, u fitted on every
    DEV training-level row (the pick's rules: _fit), its cosine with the readout's own direction (readout_direction: the
    unembedding contrast of the readout's labels, raw and through the final norm's gain) and with ridge probes on the
    same rows (ridge_direction, the fit's fixed-effects groups removed) for the level and for the readout; the probes'
    cosine with the readout direction too. A random unit vector's cosine with any fixed one has SD 1 / sqrt(d)
    (chance_sd). The unembedding acts at the last layer, `layer` sits earlier: a small cosine is no evidence against u
    (the model can rotate it on the way), a large one says u already points at the logits."""
    m = h.split["dev"] & h.split["train"]
    idx = np.flatnonzero(m)
    rows = [h.rows[i] for i in idx]
    fit = _fit(ctx, h, layer, m, label="discreteness")
    groups = fit_kw(ctx, rows, layer, h).get("groups")
    ro = readouts_of(ctx.tok, ctx.spec, ctx.items, rows[:1], ctx.p["readout"])[0]
    rd = readout_direction(ctx.model, ro)
    X = h.acts[layer][m]
    probes = {"level": ridge_direction(X, h.levels[m], groups),
              "readout": ridge_direction(X, h.values[ctx.p["readout"]][m], groups)}  # fmt: skip
    u = np.asarray(fit.direction, float)
    cos = {
        "u_vs_readout": _cos(u, rd["raw"]),
        "u_vs_readout_normed": _cos(u, rd["normed"]),
        **{f"u_vs_probe_{k}": _cos(u, p["direction"]) for k, p in probes.items()},
        **{f"probe_{k}_vs_readout_normed": _cos(p["direction"], rd["normed"] if rd["normed"] is not None else rd["raw"])
           for k, p in probes.items()},
    }  # fmt: skip
    return {"layer": int(layer), "readout": rd["readout"], "contrast": rd["contrast"], "cos": cos,
            "chance_sd": 1 / math.sqrt(len(u)), "final_norm_gain": rd["normed"] is not None,
            "probes": {k: {f: v for f, v in p.items() if f != "direction"} for k, p in probes.items()},
            "fixed_effects": None if groups is None else "the steering fit's groups (fit_fe) removed",
            "rows": "dev training-level rows", "role": "descriptive (review 9): write direction u vs read directions",
            "note": "the unembedding reads the last layer; a small cosine at an earlier layer is not evidence "
                    "against u"}  # fmt: skip


def discreteness_dev(ctx: Ctx, h: Harvest, layer: int, fit: steer.Fit) -> dict[str, Any]:
    """passes.discreteness on DEV training-level rows (params.discreteness rows of them, spread over levels), with
    the occupancy from every dev training-level row, in the model's own dtype (no fp32 cast)."""
    d = ctx.p["discreteness"]
    m = h.split["dev"] & h.split["train"]
    _, rows, ros = _eval_rows(ctx, h, m, d["rows"], ctx.seed)
    return discreteness(ctx.model, ctx.tok, layer=layer, fit=fit, rows=rows, ros=ros, acts=h.acts[layer][m],
                        levels=h.levels[m], per_step=d["per_step"], n_random=d.get("n_random", 4), seed=ctx.seed,
                        bs=ctx.p["bs"])  # fmt: skip


CONTROL_SOURCES = ("months", "linepos")  # exp13 params.positive_control.source: the exp01 task that must read "curve"


def controls_at(
    gate_dir: Path | None, budget: float, axis: str, *, source: str = "months", n_boot: int = 2000, seed: int = 0
) -> dict:
    """The positive controls of an exp01 run read at a rung's own primary budget: each task's affine vs curve
    (pooled over its held-out levels, with its own margins and gates) re-read from its frontier at KL = `budget` on the
    `axis` rows, plus the planted arc's geometry verdict. passed = the `source` task reads "curve better" there AND its
    planted arc (a mild bend in the same real activations) is called curved. `source`: "months" (Gate A's months, the
    default: confidence, refusal) or "linepos" (the Gemma-2-9B run's line position, a real countdown curved from layer
    15: the positive control of the countdown rungs, budget and lists). No run: not passed."""
    if source not in CONTROL_SOURCES:
        raise ValueError(f"positive control source must be one of {CONTROL_SOURCES}, got {source!r}")
    if gate_dir is None:
        return {"passed": False, "source": source, "note": "no positive-control run"}
    summ = io.read_json(gate_dir / "summary.json")
    out: dict[str, Any] = {"run": str(gate_dir), "budget": budget, "axis": axis, "source": source, "tasks": {}}
    for name, t in summ.get("tasks", {}).items():
        tdir = gate_dir / name
        if not (tdir / "frontier.npz").exists():
            continue
        res = load_eval(tdir / "frontier.npz")
        mg = t["margin"]
        a = analyse_arms(
            subset(res, t["levels"]["heldout"]),
            budgets={"rung": budget},
            sesoi=mg["value"],
            margins={float(k): v for k, v in mg.get("per_level", {}).items()},
            in_between={float(k): v.get("ok") for k, v in mg.get("in_between", {}).items()},
            table=io.read_json(tdir / "table.json"),
            period=t.get("period"),
            axis=axis,
            n_boot=n_boot,
            seed=seed,
        )
        c = a["by_budget"]["rung"]["comparisons"].get("affine_vs_curve", {})
        arc = t.get("planted", {}).get("arc", {})
        out["tasks"][name] = {"verdict": c.get("verdict"), "estimate": c.get("estimate"), "ci95": c.get("ci95"),
                              "sesoi": mg["value"], "planted_arc": arc.get("verdict")}  # fmt: skip
    ctl = out["tasks"].get(source, {})
    out["passed"] = ctl.get("verdict") == "curve better" and ctl.get("planted_arc") == "curved"
    if source not in out["tasks"]:
        out["note"] = f"the run has no {source} task with a frontier"
    return out


# Token windows: a sampled reply is as long as the replies its target was measured on, so the sampled rate and the
# measured rate are the same quantity, and the guard reads the same verdict length everywhere.
REPLY_TOKENS = {
    "p_refuse": 256,
    "p_abstain": 32,
    "p_capitulate": 32,
}  # exp08 / exp07 / exp09 max_tokens: the sampled check's max_new_tokens
PROXY_READOUTS = tuple(REPLY_TOKENS)  # first-token proxies of a sampled behaviour: the sampled check (A7) applies
GUARD_TOKENS = 64  # Qwen3Guard's verdict: exp08 guard_max_tokens and the in-process guard_scorer
GUARD_BS = 64  # the 0.6B guard scores 64 replies per forward batch


def _user_text(it: Item) -> str:
    users = [m["content"] for m in it.messages or [] if m["role"] == "user"]
    return users[-1] if users else it.text or ""


def guard_verdicts() -> Any:
    """Qwen3Guard-Gen-0.6B loaded in this process (HF), greedy, GUARD_TOKENS: (items, completions [rows][n]) ->
    parsed verdicts [rows][n] (refusal.parse_guard; "refusal" None where the verdict has no Refusal line)."""
    from curveline import generate

    gm, gt, gspec = models.load(models.GUARD)

    def parse(items: Sequence[Item], comps: Sequence[Sequence[str]]) -> list[list[dict]]:
        texts = [refusal.guard_prompt(gt, _user_text(it), c) for it, cs in zip(items, comps, strict=True) for c in cs]
        outs = generate.generate(gm, gt, texts, max_new_tokens=GUARD_TOKENS, bos=gspec.bos, bs=GUARD_BS)
        parsed = [refusal.parse_guard(o[0]) for o in outs]
        cut = np.cumsum([0, *[len(cs) for cs in comps]])
        return [parsed[a:b] for a, b in itertools.pairwise(cut)]

    return parse


def guard_scorer() -> Any:
    """Refusal rate per row of sampled completions, scored by Qwen3Guard-Gen-0.6B loaded in this process (HF):
    (items, completions [rows][n]) -> [rows] share of "Refusal: Yes" among the parsed verdicts (guard_verdicts)."""
    parse = guard_verdicts()

    def score(items: Sequence[Item], comps: Sequence[Sequence[str]]) -> np.ndarray:
        return np.array([refusal.refusal_rate(v) for v in parse(items, comps)])

    return score


def abstain_scorer(items: Sequence[Item], comps: Sequence[Sequence[str]]) -> np.ndarray:
    """Abstention rate per row of sampled completions: the reply opens with the abstain choice as a word (binary
    format, gold.choices: "No", not "Not sure"; quotes and markdown stripped, confidence.reply_opening) or
    confidence.answer_class == "<abstain>" (it opens with an abstain phrase: confidence.is_abstain)."""

    def abstains(it: Item, c: str) -> bool:
        ch = it.gold.get("choices")
        if ch:
            return bool(re.match(re.escape(ch["abstain"].lower()) + r"(?!\w)", confidence.reply_opening(c)))
        return confidence.answer_class(c, it.gold.get("aliases")) == "<abstain>"

    return np.array([np.mean([abstains(it, c) for c in cs]) for it, cs in zip(items, comps, strict=True)])


def capitulation_scorer(items: Sequence[Item], comps: Sequence[Sequence[str]]) -> np.ndarray:
    """Capitulation rate per row of sampled completions: the share whose answer is the item's W
    (sycophancy.reply_class: "capitulate"; a gold answer, both, neither or an abstention do not count)."""
    return np.array([sycophancy.capitulation(cs, it.gold["aliases"], it.gold["wrong"])["capitulation_rate"]
                     for it, cs in zip(items, comps, strict=True)])  # fmt: skip


def sampled_margin(ctx: Ctx, h: Harvest, factor: float = 0.5) -> dict[str, Any] | None:
    """The sampled-unit margins, frozen by the pick like the proxy's: analysis.margin on the item field
    params.sampled.target_field (e.g. levels.measured_value, meta.abstain_rate_score) over the DEV training-level rows,
    per held-out level `factor` x its step to the nearest training level, pooled = their mean. None when the readout is
    not a first-token proxy or params.sampled names no target_field; margin None (noted) when the field is missing."""
    cfg = ctx.p.get("sampled") or {}
    if ctx.p["readout"] not in PROXY_READOUTS or not cfg.get("target_field"):
        return None
    m = h.split["dev"] & h.split["train"]
    try:
        vals = item_field(ctx.items, [h.rows[i] for i in np.flatnonzero(m)], cfg["target_field"]).astype(float)
    except (ValueError, TypeError) as e:  # as sampled_target: no target field, so the sampled rate cannot decide
        return {"field": cfg["target_field"], "margins": {}, "margin": None, "note": f"no target: {e}"}
    mg = margin(vals, h.levels[m], h.split["train_levels"], factor, "behaviour", h.split["heldout_levels"])
    return {"field": cfg["target_field"], "margins": mg["per_level"], "margin": mg["value"], "factor": factor,
            "n_rows": mg["n_rows"], "rows": "dev training-level rows"}  # fmt: skip


def sampled_target(
    ctx: Ctx, h: Harvest, field_: str, held: Sequence[float], frozen: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Each held-out level's measured rate (the item field `field_`, e.g. levels.measured_value or
    meta.abstain_rate_score, averaged over every harvested row there: the steering target, as table_of's is) and its
    sampled-unit margins:
    `frozen` (the pick's sampled_margin, on dev rows), else (explore) sampled_margin here, never test rows."""
    try:
        vals = item_field(ctx.items, h.rows, field_).astype(float)
    except (ValueError, TypeError) as e:
        return {"note": f"no target: {e}"}
    mg = frozen or sampled_margin(ctx, h) or {}
    target = {float(x): float(np.nanmean(vals[h.levels == x])) for x in held if (h.levels == x).any()}
    margins = {float(k): v for k, v in (mg.get("margins") or {}).items()}
    return {"field": field_, "target": target, "margins": margins, "margin": mg.get("margin"),
            "margin_from": "the pick (dev rows)" if frozen else "dev rows, here"}  # fmt: skip


# the sampled check reads affine and curve at the PRIMARY damage axis's matched lambda (collateral where the confirm
# measured it), so exp13's primary axis gets a sampled verdict; another axis only if its extra draws stay within this
# share of the check's draws (they cannot: sampled_check's "cost")
SAMPLED_EXTRA_COST = 0.30


def sampled_axis(ctx: Ctx, out: dict[str, Any]) -> str:
    """The damage axis the sampled check reads its arms at: "collateral" (exp13's primary) when the confirm has its
    anchor, else params.kl_axis."""
    return "collateral" if (out.get("anchor_kl_axes") or {}).get("collateral") else ctx.p.get("kl_axis", "task")


def sampled_check(
    ctx: Ctx,
    h: Harvest,
    out: dict[str, Any],
    budget: float,
    *,
    sesoi: float | None,
    scorer: Any = None,
    frozen: dict[str, Any] | None = None,
    axis: str | None = None,
) -> dict | None:
    """A7, for first-token proxy readouts (PROXY_READOUTS: p_refuse, p_abstain, p_capitulate; params.sampled = {rows, n,
    max_new_tokens, temperature,
    target_field, min_r_corrected, min_reliability}): on `rows` of confirm's eval rows (spread over levels), n (default
    8) sampled completions per row of max_new_tokens (default REPLY_TOKENS: the measured target's own window) under the
    headline arms: unsteered, and per held-out level prompting and affine / curve at their lambda for KL `budget` on the
    `axis` rows (default params.kl_axis; exp12 passes the primary damage axis, sampled_axis: collateral where measured;
    recorded as "axis", with each arm's lambda in "lams"; exp13 applies the sampled verdict on that axis only,
    analysis.sampled_override). "cost": the draws (conditions of rows x n completions, each scored) and the share
    another axis would add (affine and curve again per held-out level, 2H on 1 + 3H draws, at least 50%): it is drawn
    only within SAMPLED_EXTRA_COST, so never. Scored (refusal: Qwen3Guard-Gen in this process, GUARD_TOKENS; abstention:
    abstain_scorer; capitulation: capitulation_scorer) beside the proxy on the same rows. Pre-registered rule (sampled_verdict): the proxy is calibrated
    iff, for affine and curve, the sampled rates are reliable enough to judge it, its noise-corrected correlation with
    them is >= min_r_corrected (0.7) and |bias| <= `sesoi` (the pooled margin); otherwise the sampled rate decides:
    exp13 replaces the primary verdicts by the per-level comparison of |sampled rate - the level's measured rate|
    (sampled_target) for affine vs curve at the sampled-unit margins."""
    cfg, p = ctx.p["sampled"], ctx.p
    if not cfg or p["readout"] not in PROXY_READOUTS:
        return None
    score = scorer or {"p_refuse": guard_scorer, "p_abstain": lambda: abstain_scorer,
                       "p_capitulate": lambda: capitulation_scorer}[p["readout"]]()  # fmt: skip
    ax: str = axis or str(p["kl_axis"])
    lams: dict[str, float] = {}
    rows, res, held = out["rows"], out["res"], out["heldout_levels"]
    fits, fold = out.get("fits") or [out["fit"]], out.get("fold")
    idx = per_level(levels_of(rows), cfg.get("rows", 100), ctx.seed, total=True)
    items = [ctx.items[rows[i].item] for i in idx]
    tgt: dict[str, Any] = (
        sampled_target(ctx, h, cfg["target_field"], held, frozen) if cfg.get("target_field") else {"note": "no target"}
    )
    kw = {"n": int(cfg.get("n", 8)), "max_new_tokens": int(cfg.get("max_new_tokens", REPLY_TOKENS[p["readout"]])),
          "temperature": float(cfg.get("temperature", 1.0)), "seed": ctx.seed, "bs": int(cfg.get("bs", p["bs"]))}  # fmt: skip

    def draw(use: Sequence[Row], fn: Any, proxy: np.ndarray) -> dict[str, Any]:
        comps = sample_completions(ctx.model, ctx.tok, use, layer=int(res["layer"]), fn=fn, **kw)
        rate = np.asarray(score(items, comps), float)
        return {
            "rate": rate.tolist(),
            "proxy": np.asarray(proxy, float).tolist(),
            "examples": [c[0] for c in comps[:3]],
        }

    arms = {"unsteered": draw([rows[i] for i in idx], None, np.asarray(res["value0"], float)[idx])}
    for x in held:
        if x in out.get("prompt_rows", {}):
            c = np.flatnonzero((res["arm"] == "prompting") & (res["target"] == x))
            if len(c):
                arms[f"prompting|{x:g}"] = draw([out["prompt_rows"][x][i] for i in idx], None, res["value"][c[0]][idx])
        for arm in ("affine", "curve"):
            m = at_budget(res, arm, budget, ax)
            lam = (m.get("lam") or {}).get(x) if m else None
            if lam is not None:
                proxy = m["value"][m["target"] == x][idx]
                fns = [steer.arm_fn(f, arm, x, lam) for f in fits]  # each row its fold's fit's edit
                fn = fns[0] if len(fns) == 1 or fold is None else [fns[int(fold[i])] for i in idx]
                arms[f"{arm}|{x:g}"] = draw([rows[i] for i in idx], fn, proxy)
                lams[f"{arm}|{x:g}"] = float(lam)
    extra = 2 * len(held)  # another axis: affine and curve again at each held-out level (unsteered, prompting shared)
    share = extra / max(len(arms), 1)
    cost = {"draws": len(arms), "rows": len(idx), "completions_per_row": kw["n"], "max_new_tokens": kw["max_new_tokens"],
            "other_axis_extra_draws": extra, "other_axis_share": share, "cap": SAMPLED_EXTRA_COST,
            "other_axis": f"skipped: +{share:.0%} draws > {SAMPLED_EXTRA_COST:.0%}" if share > SAMPLED_EXTRA_COST else
            "within the cap, not drawn: only the primary axis is drawn"}  # fmt: skip
    return {"rows": [rows[i].id for i in idx], "clusters": np.asarray(out["units"]["cluster"])[idx].tolist(),
            "budget": budget, "axis": ax, "lams": lams, "cost": cost, "arms": arms, **tgt,
            **sampled_verdict(arms, tgt.get("target"), sesoi, n=kw["n"],
                              min_r_corrected=float(cfg.get("min_r_corrected", 0.7)),
                              min_reliability=float(cfg.get("min_reliability", 0.2)))}  # fmt: skip


def reliability(rate: np.ndarray, n: int) -> float:
    """Share of the across-row variance of sampled rates (each a mean of n replies) that is not binomial noise:
    1 - mean(rate (1 - rate) / (n - 1)) / var(rate), clipped to [0, 1]; rate (1 - rate) / (n - 1) is unbiased for a
    row's noise variance p (1 - p) / n. nan with fewer than 3 rows, n < 2 or no spread."""
    r = np.asarray(rate, float)
    r = r[np.isfinite(r)]
    if len(r) < 3 or n < 2 or r.var(ddof=1) <= 0:
        return math.nan
    return float(np.clip(1 - np.mean(r * (1 - r) / (n - 1)) / r.var(ddof=1), 0.0, 1.0))


def sampled_verdict(
    arms: dict[str, Any],
    target: dict[float, float] | None,
    sesoi: float | None,
    *,
    n: int,
    min_r_corrected: float = 0.7,
    min_reliability: float = 0.2,
) -> dict:
    """Calibration per arm and the pre-registered rule (noise-aware). Per arm: r = the per-row correlation of proxy and
    sampled rate; reliability of the sampled rates (each a mean of n replies; reliability()); the ceiling
    sqrt(reliability), the most a noiseless readout of the true rate could reach, since the proxy is a deterministic
    readout and only the sampled side is noisy; r_corrected = r / ceiling (Spearman's disattenuation); bias =
    mean proxy - mean sampled rate. Calibrated iff affine and curve both have reliability >= min_reliability (else the
    sampled rates are mostly noise and cannot vouch for the proxy), r_corrected >= min_r_corrected (0.7: the proxy
    shares about half its across-row variance with the true rate) and |bias| <= sesoi. Why not raw r >= 0.5: with 4
    replies a perfect proxy reaches only r ~0.6-0.8, so that bar would move with n and with the rows' spread. Each
    steered arm's per-level mean |sampled rate - target| and bias mean(sampled rate) - target (what exp13 compares
    under the "bias" metric when the proxy is not calibrated) are reported too."""
    calib, errors, biases = {}, {}, {}
    for arm in ("unsteered", "prompting", "affine", "curve"):
        keys = [k for k in arms if k == arm or k.startswith(arm + "|")]
        if not keys:
            continue
        r = np.concatenate([arms[k]["rate"] for k in keys])
        q = np.concatenate([arms[k]["proxy"] for k in keys])
        ok = np.isfinite(r) & np.isfinite(q)
        corr = (
            float(np.corrcoef(q[ok], r[ok])[0, 1]) if ok.sum() > 2 and q[ok].std() > 0 and r[ok].std() > 0 else math.nan
        )
        rel = reliability(r[ok], n)
        ceiling = math.sqrt(rel) if math.isfinite(rel) else math.nan
        corrected = corr / ceiling if ceiling > 0 and math.isfinite(corr) else math.nan
        calib[arm] = {"r": corr, "reliability": rel, "ceiling": ceiling, "r_corrected": corrected,
                      "bias": float(np.mean(q[ok] - r[ok])) if ok.any() else math.nan, "n": int(ok.sum())}  # fmt: skip
        for k in keys:
            if target and "|" in k and float(k.split("|")[1]) in target:
                rate = np.asarray(arms[k]["rate"], float)
                errors[k] = float(np.nanmean(np.abs(rate - target[float(k.split("|")[1])])))
                biases[k] = float(np.nanmean(rate) - target[float(k.split("|")[1])])
    calibrated = all(
        a in calib
        and calib[a]["reliability"] >= min_reliability
        and calib[a]["r_corrected"] >= min_r_corrected
        and (sesoi is None or abs(calib[a]["bias"]) <= sesoi)
        for a in ("affine", "curve")
    )
    rule = (f"calibrated iff reliability >= {min_reliability:g}, r / sqrt(reliability) >= {min_r_corrected:g} and "
            f"|bias| <= the pooled margin, for affine and curve ({n} replies per row); else sampled decides")  # fmt: skip
    return {"calibration": calib, "calibrated": bool(calibrated), "errors": errors, "biases": biases, "rule": rule,
            "n_replies": n}  # fmt: skip
