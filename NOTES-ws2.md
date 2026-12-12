# WS2 notes: what WS3 and WS4 need from the coherent-setting criterion (2026-12-12)

Branch ws2 (off main ca839d6). Code: src/curveline/analysis.py (coherent section after combine_dial), stats.py
(tost_pvalues), scripts/exp13_analyze.py, scripts/exp14_summary.py. Tests: tests/test_coherent.py (synthetic C2
worlds, exp13 wiring), tests/test_known_truth.py (coherent worlds through the real fit and arms, calibration helpers),
tests/test_exp14.py. Two assertions in tests/test_exp_wire_b.py changed (Gate D's `result` is now the coherent rule;
the line-vs-curve result moved to `gate_D.<rung>.line_vs_curve.result`).

## For WS3: the C2 shapes WS2 consumes (aligned with NOTES-ws3 at commit 4399ae4)

- `analysis.readout_view(res, k)` is the real view: it swaps value, value0, error (`error@k`), twin, sibling,
  heldout_real and mass for k's and drops headline()'s arrays, as `pipeline.companion_view` does for value, value0,
  error and twin. The pick can switch to it (by reading the code, not tested side by side): on a res with `error@k`
  and `twin@k` the two give the same value, value0, error and twin. They differ where a companion lacks an array:
  companion_view keeps A's error / twin, readout_view leaves error nan and drops twin (A's never stand in for k's);
  readout_view also swaps mass, heldout_real and sibling, drops `metric`, and raises for a k not in `companions`.
- `affine@anchor` / `oracle@anchor` are in analysis.ARMS (ANCHOR_ARMS); exp13 reads them as a descriptive coherent
  reading (dial.coherent.anchor: a split that vanishes there is flagged ANCHOR_ARTEFACT).

- `res["companions"]`: 1-d array of the companion readout keys (every role key except the action, which stays
  `res["value"]`).
- `value@k`, `mass@k`: [C, n], aligned with `res["arm"]` / `lam` / `target`; nan for conditions the companions do not
  run (anything but unsteered, affine, oracle, snap_lo / snap_hi, misaimed). KL arrays stay the action's.
- `value0@k`: [n]. Budget: `twin@k` [T, n] at `res["twin_target"]`, required for every companion under the twin metric.
  `sibling@k` optional (without it a companion view has no k-cut sibling).
- Real level-x rows (bias metric; twins use each row's own twin): `heldout_real` (the action's) and `heldout_real@k`,
  [m] each, values of the TEST rows of the held-out bins, with shared `heldout_real_level` [m] and
  `heldout_real_cluster` [m] (bootstrap cluster; `heldout_real_row` / `_stratum` carried, unused). Without them the switch test is None and the level reads
  "undetermined: <action>" (never coherent).
- analysis.subset (per_condition) treats `<name>@k` like `<name>` (value@k, mass@k, error@k cut per condition;
  value0@k, twin@k kept whole), and never cuts `companions` or any `heldout_real*` array, whatever their length.
- table.json: the action's behaviour table at top level (as now) plus `by_readout: {k: readouts.behaviour_table}`.
- chosen_layer.json `margin`: the action's analysis.margin dict with `in_between` (as now) plus
  `by_readout: {k: margin dict with its own in_between}`; `roles: {report, action, modulator: [], descriptive: []}`.
  exp13 reads `roles` and `margin` from the steer summary first, else from `<pick>/chosen_layer.json`. If the steer
  summary records `readout` (params.readout), exp13 checks `roles.action == readout`.
- Confirmatory exp13 raises when a role names a readout without value@k, a by_readout margin or a by_readout table;
  explore runs drop it with a note.

## For WS4: spec and doc changes

1. exp13 specs (all three models, every rung with roles): decision_rule text to lead with the coherent verdict,
   analysis.COHERENT_RULE: per held-out level, one dial (a) per readout view at the same conditions, each within its
   own frozen margin and in-between test; miss intervals Bonferroni over every gating (view, level, source) cell;
   coherent iff R, A and every kept modulator value (with an in-between target there) hit and no population switch;
   the verdict table (sets L (coherent) / rate match without the policy (profile miss) / population switch / two
   quantities: sets the report, not the action / two quantities: sets the action, not the report (output knob) / no
   dial / undetermined: <view>); pooled: coherent iff every level is, a split iff every level reads the same one;
   p_coherent = the largest TOST p over the gating cells. At lambda 1 (primary) and at the primary budget per axis
   (reported, standing where the axes agree). (b) line vs prompting stays on A; (c) line vs oracle per view.
2. exp14 headline spec decision_rule (dated deviation, sign-off 3): Holm across rung x model x rotation on
   p_coherent, "coherent (Holm)" iff p_coherent_holm < 0.05, else "undetermined (Holm)"; split readings are not
   corrected (see open question 2); the line-vs-curve Holm family kept as is. Gate D's rule = exp14.GATE_D_RULE:
   "coherent replicated" iff both models read "coherent (Holm)"; "same split replicated" iff both read the same
   conclusive non-coherent reading (a split, "no dial", or a single-readout reading); "not replicated" iff both are
   conclusive and differ; "inconclusive" otherwise (also an excluded run, or a dial read on a first-token proxy the
   sampled check did not calibrate). Line vs curve replication descriptive (`line_vs_curve`).
3. PROPOSED thresholds (analysis.SWITCH_BAND, SWITCH_SHARE, SWITCH_SHARE_REAL, SWITCH_W1) and their calibration: see
   the section below; the code keeps the design's values until Zach picks.
4. Deviation to record (exp13 specs, PIPELINE/SPEC dial section): the coherent Bonferroni count applies to every arm's
   miss interval except the unsteered rows' guard, which keeps its own per-view count (it is one leg of the
   intersection-union behind a hit, so it needs no correction; with the 50-cell count it had no power in the coherent
   worlds).
5. Single-readout rungs (the screen keeps only A or only R): the verdict reads "single readout: sets the action" /
   "single readout: sets the report" on a hit (profile and switch legs as usual), "no dial" on a miss. Not in the
   design's table: needs Zach's OK and a line in SPEC.
6. Docs (SPEC / PIPELINE coherent sections): readout_view, held_views, coherent, profile, population_switch,
   coherent_p, frozen_view; dial_hits(n_cells, view) and per-level `p`; on_target per-source p / p_lower / p_upper;
   dial_split(views) -> `coherent` block; exp13 gate note's first lines (COHERENT, COHERENT at matched damage, per-view
   (a) and (c)); exp14 summary keys holm_coherent, gate_D_rule, gate_D.<rung>.line_vs_curve, runs.<key>.coherent /
   p_coherent / coherent_levels / coherent_matched.
## Calibration of the PROPOSED all-or-nothing thresholds (CPU worlds, 12 Dec 2026)

Worlds: tests/test_known_truth.py coherent worlds (line world, SNR 16, real fit and arms; readouts
expit(1.0 (z - 3.5) + item offset (sd 0.4) + shift); held out 2, 5). No switch planted: coherent, two_codes, ignorer,
output_knob (A only: its R misses anyway), coherent under twins (paired W1). Switch planted: switch (every line row at
0/1, each cell's mean kept), switch_half (half the bases so). Counts are gating views x levels x seeds (A and R; 20
seeds x 2 levels x 2 views = 80; switch worlds count A: 40). Raw numbers per (seed, level, view):
test_known_truth.switch_numbers; rates: switch_rates. COH_SMALL size (80 evaluated bases, 400 bootstrap draws):

| thresholds | coherent | two_codes | ignorer | output_knob (A) | twins | missed: switch | missed: switch_half |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PROPOSED: steered < 0.30, real >= 0.30, or W1 > 2 X | 11/80 | 4/80 | 11/80 | 3/40 | 10/80 | 0/40 | 0/40 |
| steered < 0.20, real >= 0.30, or W1 > 2 X (recommended) | 0/80 | 1/80 | 0/80 | 0/40 | 0/80 | 0/40 | 1/40 |
| steered < 0.15, real >= 0.30, or W1 > 2 X | 0/80 | 1/80 | 0/80 | 0/40 | 0/80 | 0/40 | 5/40 |
| steered < 0.5 x real, real >= 0.30, or W1 > 2 X | 0/80 | 1/80 | 0/80 | 0/40 | 0/80 | 0/40 | 1/40 |
| W1 > 2 X alone | 0/80 | 1/80 | 0/80 | 0/40 | 0/80 | 0/40 | 5/40 |
| W1 > 1.5 X alone | 0/80 | 8/80 | 0/80 | 0/40 | 0/80 | 0/40 | 40/40 |
| W1 > 2.5 X alone | 0/80 | 0/80 | 0/80 | 0/40 | 0/80 | 0/40 | 40/40 |

W1 upper bound / X: no-switch worlds median 0.76 (coherent), 0.93 (two_codes), 1.00 (twins), max 2.19 (two_codes R);
switch 3.45 to 4.37; switch_half 1.89 to 2.43. Steered / real band share: no-switch minimum 0.52; switch_half 0.23 to
~0.6. At the PROPOSED values the coherent world's level verdict read "population switch" at 10 of 40 levels, all from
the band test: the projection edit gives every steered row the centroid's code value, so the steered distribution is
narrower than the real one (whose rows carry the base's code noise, ~0.7 level here), and a level whose mean sits near
a band edge (here 0.82 at level 5) loses band share without any switch.

Recommendation (not adopted; analysis.SWITCH_* keep the design's values): steered share < 0.20 with real share >= 0.30,
W1 at 2 X unchanged (tests RECOMMENDED_SWITCH). Its one known miss: a half switch at 1 of 40 levels (seed 12, level
5: W1 upper bound 1.99998 X, steered band share 0.24 against 0.42 real) read "sets L (coherent)"; pooled it never did.

Full size (COH_FULL: d 512, 120 evaluated bases, 2000 draws; 5 seeds, 3 worlds; the run was cut short for CPU):
coherent false switches 2/20 at the PROPOSED values, 0/20 recommended; twins 1/20 and 0/20; switch_half missed 0/10
at both (W1 upper bound 1.84 to 2.15 X; steered / real share down to 0.31); at steered < 0.15 it missed 3/10.

Verdicts over 20 seeds at COH_SMALL with the recommended thresholds (slow test_coherent_worlds_over_20_seeds):
coherent, ignorer and output_knob read right pooled on at least 18 of 20 seeds, pinning 17 of 20 (three seeds left
level 5 undetermined); no world gave a wrong conclusive reading pooled; at a level only switch_half's one miss above.

## LESSONS candidates (from the CPU worlds, for Zach to accept or not)

- A second linear code of the same level is moved by the line too: both codes lie along the centroids' line, so the
  fitted slope direction carries each in proportion; an "output knob" needs R to read the level through a route the
  anchor edit cannot reach (the two_codes world read coherent, R within 0.03 of its target against X ~ 0.07; the
  output_knob world reads R mostly from the text, as the nocode world does).
- The projection edit gives every steered row the same code value, so it narrows the steered distribution; a band test
  on point shares reads that narrowing as a switch when a level's mean sits near a band edge (11 of 80 at the PROPOSED
  values). Under twins the same narrowing becomes a mean bias near the floor (Jensen: each twin keeps its base's code
  noise), which left a low modulator leg undetermined.
- A Bonferroni count over every gating cell (50 here) took the power out of the "unsteered rows must miss" guard; the
  guard is one leg of the intersection-union behind a hit and keeps its own count.

## Open questions for Zach

1. Single-readout rungs: the verdict labels "single readout: sets the action / report" are mine (the design's table
   needs both R and A).
2. Splits are not corrected across rungs x models (only "coherent" enters Holm, on p_coherent). A split mixes a TOST
   hit with a Bonferroni miss; whether exp14 should correct the miss side too is open.
3. Gate D treats "no dial" and the single-readout readings as "same split replicated" when both models read the same.
4. Gate D reads "inconclusive" when either dial is read on a first-token proxy the sampled check did not calibrate
   (as the descriptive dial line did); for a formal gate this may be stricter than wanted.
5. W1 "upper 90% bound" is implemented as the upper end of the two-sided 90% interval (95th percentile of the
   cluster-bootstrap draws), as TOST's 90% intervals are.
