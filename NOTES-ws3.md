# WS3 handoff notes (steering plumbing), 2026-12-12

What WS4 (specs, docs), WS2 (criterion) and WS1 (levels, readouts) need from branch ws3. Delete this file at merge.

## New params (pipeline.DEFAULTS, read by exp10 / exp11 / exp12)
- `companions: [format, ...]`: companion formats of each record (C1 `formats`). Harvest (exp10), pick and explore
  (exp12). A confirm inherits the pick's (chosen_layer.json `roles.companions`); a confirm spec may omit it, or must
  repeat it exactly.
- `read`: existing param; with companions it must name the anchor every format shares (WS1's ANCHOR key in
  `meta.anchors`), not "decision" / "question". The harvest raises otherwise.
- `screen_from`: pick specs: the screen run (exp15, dir or glob) whose summary.json `screen` (C3) sets the roles.
  Refused in confirm specs.
- `roles: {report, modulator}`: explicit roles (explore specs, tests); refused together with screen_from and in confirms.
- `anchor_arms`: null (default: on iff companions) / true / false: adds `affine@anchor`, `oracle@anchor`.
- `also_read: [decision]`: refusal harvest only: the post-instruction token read in the same forward beside the
  anchor (descriptive); exp11 summary.json `positions` gives each position's dev CV R^2.

## Outputs (contract C2)
- frontier.npz (iff companions): `companions` [K]; `value@k`, `mass@k`, `error@k` [C, n], nan outside
  `passes.COMPANION_ARMS` (affine, oracle, snap as chosen part or both parts, misaimed, affine@anchor, oracle@anchor) and
  for prompting, unsteered rows = `value0@k`; `value0@k` [n]; `twin@k` [T, n] (twin metric only: off the twinned
  harvest, nan where no twin). Iff companions or roles: `heldout_real` (the action), `heldout_real@k`,
  `heldout_real_level`, `heldout_real_cluster`, `heldout_real_row` [m] (+ `heldout_real_stratum` with params.strata):
  the TEST rows at the held-out levels.
- table.json: `by_readout {view: behaviour table}`, the action under params.readout.
- chosen_layer.json: `margin.by_readout {view: analysis.margin dict + in_between}` (the action's under params.readout);
  `roles {action, report, modulator[], descriptive[], companions[], gating[], screen {run, rung_type, report_choice,
  modulator}, how, rung_type, efficacy_rule}`.
- pick.json per_layer: `efficacy_by_readout {view: {affine, curve}}`, `efficacy_min {affine, curve}`.
- exp12 summary.json: `roles`, `companions {names, roles, arms, steered_conditions, task_suffix_tokens_per_condition,
  per_companion {conditions, rows, suffix_tokens_per_condition, share_of_steered_conditions, finite_unsteered,
  member_bytes_longest}}`, `anchor_arms`.
- exp10: harvest.json / summary.json `companions`, `prefix_dropped {rows, per_format, per_item, rule}`; files
  `rows@<k>.jsonl`, `items@<k>.jsonl`, `companions.npz`; summary per_level `readout_value@<k>` / `readout_mass@<k>`.
- Every multi-label readout now records `<name>_mass`, digits and months included (exp03's digit_mass definition), so
  a rerun harvest gains `value_digits_mass` etc. in meta.npz and summary.json label_mass.

## For WS2 (analysis.py was not edited here)
- `analysis.subset` / `NOT_PER_CONDITION`: the per-row arrays `value0@k` [n], `twin@k` [T, n], `heldout_real*` [m] and
  `companions` [K] must be kept out of the C-axis cut (by key pattern); a run with n == C or m == C would cut them.
  `value@k`, `mass@k`, `error@k` are [C, n] and must be cut.
- `pipeline.companion_view(res, k)` is a stand-in for `analysis.readout_view`, used only by the pick's efficacy: it
  swaps value, value0, error, twin for k's and drops goal / signed / error_row / signed_sib. Switch it to
  readout_view at merge (or check they agree).
- `analysis.ARMS` lacks `affine@anchor` / `oracle@anchor` (`pipeline.ANCHOR_ARMS`): exp13 ignores them until added.

## For WS1 (names to align)
- Companion names = C1 format names = the screen's readout names (`report_choice`, `modulator.kept`). Assumed:
  `TASKS[task].build()` yields the action's rendering; `formats(item, names)` the companions; `readouts.for_item(...,
  "own")` (`pipeline.COMPANION_READOUT`).
- Refusal: `FIT_NUISANCE["refusal"] = ["length", "triggers"]`: item LEVELS named `length` and `triggers` (fit_kw
  raises without them). `FIT_FE["refusal"]` stays `["meta.source", "meta.category"]`: the harvest's levels_from.fields
  should copy the prompt-only guard category as `category` (it overwrites meta.category), or tell WS3 the field name.
- Confidence: `FIT_FE["confidence"] = ["meta.source", "meta.prop"]`; items carry the `prop` key (None allowed: those
  rows group by source alone; a key absent from every item raises).

## Spec and doc changes for WS4 (D2)
- exp10 coherent harvest specs: `read: <ANCHOR>`, `companions: [...]`; refusal also `also_read: [decision]`.
- exp12 pick specs: `companions: [...]`, `screen_from: <screen run glob>`; confirm TEMPLATEs need nothing new.
- Confidence / refusal spec wording of the fit: fixed effects source x relation (meta.prop); refusal nuisance prompt
  length and trigger-word count (dated deviations).
- SPEC / PIPELINE coherent sections: companion conditions (COMPANION_ARMS only, the action's KL and units), the
  min-efficacy layer rule, margin.by_readout, the anchor arms, also_read, prefix drops; RUNBOOK cost: per companion
  summary.json companions.per_companion; anchor suffixes enlarge cache members (memory.suffix_member_bytes), size gpu_gb
  from a run's done.json.
- Steered generation (budget) and the cross-talk still edit from the decision token; with an anchor-read fit their
  JSON notes carry `descriptive.ANCHOR_TRANSFER`.

## Decisions taken here (check them)
- Pick efficacy: per arm the strict minimum over the gating views (action, report, kept modulator values; nan if any
  view is unreadable), then the better arm.
- Gating: modulator renderings gate only if `screen.modulator.used`; otherwise they stay as descriptive companions.
- `rung_type: "drop"` stops the pick before the model loads (chosen_layer.json `stopped`, no confirm).
- Twin lookup: an anchor read's key drops read_at (a twin's anchor may sit at another offset); decision reads unchanged.
