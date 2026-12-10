# The pipeline on one page

Status: tested on CPU only; nothing has run on a real model yet. Which doc is for what: the table in
[README](../README.md).

## The idea, bottom-up
A language model keeps a running internal state for every token it reads. At each **layer** (one of its many stacked
processing steps) that state is a long list of numbers, the **activation**. We take one graded quantity, for example
**calls left** r (how many tool calls an agent may still make), and build prompts at several **levels** of it
(r = 0..8). Can we edit the activation so the model behaves as if r were a level the fitting step never saw, one
**in between** two levels it did see?
- **Line** (the **affine** arm): average the activations at each level (a **centroid**), take the best straight
  direction through those averages, and move the state along it to the target level.
- **Curve**: let the path bend through a few extra directions, following the averages.
- First question (the **dial**): does the line alone set each held-out level? Only when it misses does line vs curve
  explain why.
- **Line enough**, in numbers: at a held-out level, the 90% CI of (line error - curve error) lies within +-X, where X
  is half the behaviour step from that level to its nearest training level (the YAML key `sesoi: {half_gap: 0.5}`
  means half a step). **Curve better**: the lower 95% bound of that difference is above X. Else no verdict.

Words used below (each checked against the code it names):
- **Level**: one value of the graded quantity (`Item.levels[level_key]`). **Train / held-out / extrapolation /
  descriptive levels**: fits use train levels only; held-out levels are the in-between targets (every third interior
  level, `tasks/base.split_levels`); the extrapolation level lies past the train range and is reported apart; a
  descriptive level is harvested and reported, never fitted or tested. Budgets (r): train 1, 3, 4, 6, 7; held out 2,
  5; extrapolation 8; r = 0 ("no calls left") descriptive (a stop switch, not a point on a dial). Lists (items left
  0..6): held out 1, 4; extrapolation 6. Confidence and refusal: bins of measured behaviour, every third inner bin held
  out (bins 1 and 4 of six).
- **Rung**: one graded quantity studied: rung 0 the known curves (months, line position), the countdown rungs
  (budgets, lists), rung 2 (confidence, refusal); length and ABC are parked. A **ladder rung** is one prompt of
  exp07 / exp08's prompt ladder, which gives the prompting arm its targets (`params.prompt_rungs`).
- **Readout**: the behaviour number read off the next-token probabilities, e.g. **p_call** = P(next token starts a
  tool call) (`readouts.Readout`). A **cue** is how the budget is shown (stated once, a live counter, ...).
- **Arm**: one way of editing the activation, or not (table below; `steer.ARMS` plus `pipeline.extra_arms`).
  **Lambda**: how far an arm moves it (0 none, 1 all the way to its target).
- **Centroid**: the mean activation of one level's rows at the read position and layer, after base fixed effects
  (budgets, lists) or stratum fixed effects (confidence, refusal) (`steer.fit`).
- **u**: the line's direction, the least-squares slope of the train centroids on the level value, rows per level as
  weights (`steer.fit`, direction "slope", review 7).
- **Affine** (the line): moves only the u-coordinate, a fraction lambda of the way from a shared reference to the
  target's point on the line: h' = h + lambda (ref.u + step(level) - h.u) u (`steer.arm_fn`).
- **Curve**: moves the coordinates in span [u, k - 1 off-line PCs of the centroids] onto a natural spline through the
  train centroids; its u-coordinate is affine's, so the two differ only off u. k is frozen by the pick
  (`geometry.offline_rank`: off-line PCs above split-half noise).
- **Chord**: the straight segment between the two train centroids next to the target, in the curve's form.
- **Snap**: jumps to one neighbouring train centroid (the neighbour chosen on dev rows by the pick), in the curve's
  form: a deliberately wrong arm. **Oracle**: moves to the real held-out centroid in the curve's form: the ceiling.
- **Twin**: the same prompt rewritten so its level is the target, read without an edit; budgets and lists score a
  steered row against its twin (`tasks/twins.py`). Confidence and refusal have no twins: they score the population
  bias |mean(steered) - b*| against the target behaviour b*.
- **N-family / k-family (k-cut)**: the budget harvest's two twin families (review 8; 100 bases each). An N-family
  base keeps its calls made k and rewrites the budget to N' = k + r; a k-family base keeps its budget N and is cut
  after k = N - r calls (`tasks/budget.cut_transcript`). Pooled with base fixed effects, r is told apart from the
  number in the prompt; exp11's family agreement compares the two families' directions.
- **SESOI = margin X**: the smallest effect that counts. Steering: X per held-out level as above (`analysis.margin`),
  frozen by the pick. Behaviour gates (exp03-08) use `sesoi: {points: 10}` instead.
- **TOST**: two one-sided tests: "equivalent" iff the 90% CI lies inside +-X (`stats.tost`). It gives "line enough"
  and the dial's "hits".
- **KL**: how much an edit changes the model's predictions: our damage measure. **Collateral KL**: the damage on text
  the edit should leave alone: the mean per-token KL over a teacher-forced 16-token continuation of the model's own
  unsteered reply, on 32 task rows after the readout, 32 neutral and 32 QA prompts (`pipeline.DEFAULTS` collateral).
  The readout-position KL is co-primary: a verdict stands only where both axes agree.
- **Matched damage**: arms are compared at the same KL **budget** on a damage axis: each arm is read at the lambda
  whose mean KL equals the budget, interpolated (`analysis.at_budget`); below its smallest lambda a target is
  "unreached". Budgets are "anchor" and "kl_<b>" (nats).
- **Anchor**: the primary budget: the prompting arm's KL on that axis. The pick uses the dev anchor (the prompting
  arm's KL on dev rows; 0.2 nats without one).
- **Gates**: stop-and-read points where a written rule decides whether the next step runs. **A**: exp01 known curves
  (descriptive since review 6). **B**: exp03 budget behaviour picks the readout and the lead model. **C**: the
  confirm spec committed (design frozen). **D**: exp14, does Gemma replicate Qwen per rung.
- **Harvest** (exp10): activations at the read positions for a layer list, unsteered readouts, levels, and the
  train / held-out and dev / test splits. **Pick** (exp12, dev rows): freezes layer, margins X, k, confirm size and
  snap neighbours in `chosen_layer.json`. **Confirm** (exp12, test rows, `confirmatory: true`): every arm at the
  frozen choices; exp13 analyses it.
- **Dev / test rows**: dev rows choose the settings; test rows only score the frozen choice. Split by base transcript
  for budgets, so no base is in both a fit and the rows it scores.
- **Job spec**: one YAML per run under `jobs/`, committed before the run (the **pre-registration**). A **plan**
  (`configs/plans/`) lists one GPU session's jobs; the **lanes** runner runs them side by side on one GPU in three
  **lanes**: big (the 27-31B models, one at a time), small (the small models, beside it), cpu (geometry, analysis).
- **Explore spec / explore kernel**: an `explore: true` spec runs from any tree into `runs/explore/` and never gates;
  an explore kernel is an IPython kernel on the box with a model loaded, driven from the VPS (`box.sh kernel`,
  `curveline.explore`). Both inform the design and never back a claim.
- **Dial block**: what exp13's summary and gate note lead with (below, "What exp13 answers").
- **Metric blind**: the in-rung sensitivity gate (`analysis.sensitivity`): at each budget snap must score worse than
  the oracle (lower 95% bound of the difference above 0); else no line / curve verdict there. Misaimed vs affine is
  reported beside it as "line aim", never gating.
- **Review N**: a numbered design review (3 to 8, 5-10 Dec 2026). [DECISIONS.md](DECISIONS.md) names the review of
  each decision in brackets; the details are in [history/INTERFACE_NOTES.md](history/INTERFACE_NOTES.md).

## The flow
```
1 sanity          exp00  GPU  each model loads, edits and renders right           (fail: skip that model)
     v
2 behaviour gate  exp03  GPU  Gate B: which readout and which lead model           ("none": no budget steering)
     v                        (other rungs: lists exp04, confidence exp07, refusal exp08)
3 harvest         exp10  GPU  activations and unsteered readouts at every level
     v
4 geometry        exp11  CPU  line or curve through the level averages? candidate layers
     v
5 pick            exp12  GPU  dev rows: layer, margins, curve size, confirm size -> chosen_layer.json
     v                        Gate C: Zach writes and commits the confirm spec (the design is frozen)
6 confirm steer   exp12  GPU  test rows: every arm x lambda x held-out level, with damage
     v
7 analyse         exp13  CPU  the dial block, then line vs curve per held-out level (one per rung x model)
     v
8 summary         exp14  CPU  Holm across rungs x models; Gate D                    (phase 2)
```
Stages 3-7 run once per rung and model. Scripts are `scripts/expNN_*.py`, specs `jobs/expNN_*/<id>.yaml`. GPU times
are the RUNBOOK's estimates for budgets on Qwen3.6-27B. You can skip the Gemma-4-31B-it specs: each mirrors its
Qwen3.6-27B twin except for a listed set of keys, and `tests/test_spec_twins.py` guarantees it.

**1. Sanity: does each model load, edit and render correctly?**
- Run: `exp00_sanity`, `jobs/exp00_sanity/<model>.yaml`; then `make check-cache MODEL=<key>` (the prompt cache reads
  a long prompt once and reuses it for every edit; the check compares it with whole-prompt passes).
- In -> out: the weights -> `sanity.json`, `rendered.txt` (a zero edit changes nothing, an injected vector reads back,
  known facts right, thinking off); `cache/check_cache_<model>.json` (PASS / FAIL).
- Feeds: a failed sanity run skips that model's jobs; a failed cache check makes its steering slower (no cache).
  GPU: 0.15-0.25 h for all five models; 0.18-0.23 h for both cache checks.

**2. Behaviour gate (Gate B): does unsteered behaviour already move with calls left?**
- Run: `exp03_budget_gate`, `jobs/exp03_budget_gate/qwen36.yaml` on day 1; its Gemma twin on day 1 only if Qwen's
  misses branch 1, else in phase 2 (budgets only).
- In -> out: agent transcripts on Gate B's own grid, N 9..12 at r 1..8 (k = N - r), under six cues ->
  `summary.json` `recommended_primary` (cue and readout), each readout's slope and gaps, `dial_power`;
  `gate_note.md`, `per_item.jsonl`, `episodes.jsonl`. This is not the harvest's grid: since review 7 the harvest's
  N-family spans N' 1..12 at k 1..4. The in-between test the pick runs on every harvested row (`analysis.in_between`)
  checks gradedness on the harvest's own distribution.
- Feeds: the readout every later budget stage uses (`params.readout_from`) and the lead model. "none" stops budget
  steering (its pick, confirm and analysis become `not_needed`). GPU: 2.0-3.0 h per model.
- Other rungs fill this slot with their own step: lists exp04 (which lists the model writes out exactly:
  `kept_sets.json`); confidence exp07 and refusal exp08 (a measure run that bins items by sampled behaviour,
  `per_item.jsonl`; a prompt ladder for the prompting arm, `ladder.json` / `kept_rungs.json`; exp08 also writes the
  hand-label sheet `handlabel.csv`, and its labels-only job `guard_accuracy.json`).

**3. Harvest: what is the model's state at each level?**
- Run: `exp10_harvest`, `jobs/exp10_harvest/<task>_<model>_pilot.yaml` (budgets add digit-free and no-budget guards).
- In -> out: Gate B's choice and the task's prompts (budgets: each base transcript rendered at every r in its twin
  family) -> `acts_L*.npz` (activations per layer), `items.jsonl`, `readouts.npz`, the train / held-out / dev /
  test split.
- Feeds: geometry and the pick. GPU: 0.3-0.6 h (budget, four harvests).

**4. Geometry: do the level averages lie on a line or a curve, and where is the quantity readable?**
- Run: `exp11_geometry` (CPU), `jobs/exp11_geometry/<task>_<model>_pilot.yaml`.
- In -> out: the harvests -> `summary.json` and figures: curvature (kappa) against what noise alone gives, whether
  calls left or the budget and calls made organise the averages, how well each layer predicts the level
  (cross-validated R²), six candidate layers; for budgets, whether the two twin families give the same direction,
  i.e. calls left rather than the number in the prompt (carried to exp13).
- Feeds: the pick's candidate layers; the descriptive "is it curved?" (the guards check number tokens and turn
  counting). Time: CPU, beside the GPU; not measured yet, and on the critical path before the pick.

**5. Pick: on dev rows, which layer, and what does the confirm freeze?**
- Run: `exp12_steer` with `stage: pick`, `jobs/exp12_steer/<task>_<model>_pick.yaml`.
- In -> out: harvest, geometry, Gate B -> `chosen_layer.json`: layer, margin X per held-out level, the in-between test,
  curve size k, confirm size, snap neighbours, power flags (confidence and refusal: the prompt rungs).
- Feeds **Gate C**: Zach writes the confirm spec from its TEMPLATE and commits it; after that, dated deviations only.
  GPU: 0.15-0.25 h, plus about 5 min for review 6.

**6. Confirm steer: on test rows, how close does each arm get, at what damage?**
- Run: `exp12_steer` with `stage: confirm`, `jobs/exp12_steer/<task>_<model>_confirm.yaml` (from `.TEMPLATE.yaml`;
  `confirmatory: true`).
- In -> out: the pick -> `frontier.npz` (every arm x lambda x held-out level: readout, twin, KL on three damage axes),
  `per_item.jsonl`, `patching.json`, `discreteness.json`, `sampled.json`, `loo_curve.json`, `summary.json`.
- Feeds: the analysis. GPU: 0.3-0.5 h, plus 10-20 min for review 6.

**7. Analyse: does the line set each held-out level, and if not, why?**
- Run: `exp13_analyze` (CPU), `jobs/exp13_analyze/<task>_<model>_pilot.yaml` (`confirmatory: true`).
- In -> out: the confirm, Gate B, the known-curve run (descriptive) -> `summary.json` (the dial block, then a
  line-vs-curve verdict per held-out level and damage budget), `gate_note.md`, `explorer.html`.
- Feeds: Zach's reading, VERIFIED.md (after he recomputes), the summary. Time: CPU, about 0.1-0.2 h.

**8. Summary across rungs: which verdicts survive, and does Gemma replicate Qwen?**
- Run: `exp14_summary` (CPU), `jobs/exp14_summary/headline.yaml` (`confirmatory: true`).
- In -> out: all eight analyses (4 rungs x 2 models) and both Gate B runs -> `summary.json`, `note.md`: **Holm** (a
  stricter bar because many verdicts are tested at once; exp13 has none of its own), then **Gate D** per rung:
  "replicated" / "not replicated" / "inconclusive".
- Feeds: the write-up (a rung is claimed for both models only if replicated). Time: CPU, minutes (not measured).

Beside the flow: exp01 known curves (months, line position, a planted line and arc: does the pipeline find published
curves? Gate A, descriptive since review 6, never gating; `summary.json` `gate_A`, `table.json`, `margin.json`,
`frontier.npz`, `patching.json`, `planted.json`, Gemma-2-9B's `simplex.json`, `explorer.html`); exp02 raw-example pages
(`examples.html`, `examples.jsonl`; refusal's stay on the box); explore specs and kernels and the day-1 checks (they
inform the design, never gate). Every gate and analysis script also writes `gate_note.md`: the numbers with n and CI,
the null or control beside each, one figure, the pre-registered rule applied mechanically, and the three dumbest ways
the result could be wrong (`report.py`).

## What exp13 answers: the dial block first
exp13's `summary.json` and `gate_note.md` lead with the dial at the primary budget (the anchor: matched damage), on
each damage axis, standing only where the axes agree (`analysis.dial`, `combine_dial`):
- **(a) Does the line hit each held-out level?** TOST of the line's signed deviation from the target (value - twin
  for budgets and lists; mean - b* for confidence and refusal): 90% CI inside +-X per level; pooled = every level.
  The unsteered rows must miss the same test, else a hit is vacuous.
- **(b) Line vs prompting:** does steering beat telling the model the level? (`stats.decide` on score(prompting) -
  score(affine) at X.)
- **(c) Line vs oracle:** score(affine) - score(oracle), 90% CI: the headroom the line leaves.

Line vs curve is the **explanation**, read when (a) misses (`analysis.explanation`): curvature ("curve better" with
the patch test passed), a switch (no in-between target, or discreteness reads discrete-like) or a weak edit (edit too
local, not steerable, unreached). Its verdicts per held-out level ("line enough", "curve better", "line better",
"undetermined") pass gates in order: unreached, no in-between target, edit too local, metric blind, not steerable,
the line hits the target, the shuffled curve, the sampled check, patch sufficiency, axes agree. The full flow:
[SPEC.md](SPEC.md), "Decision".

## The arms
| Arm | What it does | Role |
| --- | --- | --- |
| affine (the line) | moves the state along one straight direction u (the slope of the train averages) to the target's point on it | headline: the dial and line vs curve |
| curve | moves the state inside u plus k - 1 bent directions, onto a smooth curve through the train averages | headline: the explanation |
| unsteered | no edit | baseline; must miss the dial test, else a hit is vacuous |
| prompting | no edit; the prompt itself states the target level. Its KL sets the "anchor" damage budget | control: the dial's (b) |
| random | the line's edit along random directions (10, median reported), at the same damage budgets | control: is u special? |
| curve_shuffled | the curve fitted on shuffled level labels | control: must do worse than the curve, else that budget is "invalid" |
| oracle | moves to the real held-out average, in the curve's form | control: the ceiling; gates "edit too local" and "line hits the target"; the dial's (c) |
| snap | jumps to a neighbouring train level's average (neighbour picked on dev rows) | control: must score worse than the oracle, else "metric blind" (the only metric-blind gate) |
| misaimed | the line aimed at that neighbouring train level | descriptive: reported as "line aim" (does the line's aim resolve a level step?), never gating |
| chord | the straight segment between the two neighbouring train averages | explanation: is the curve's win only local interpolation? |
| oracle_shift | the full shift between real averages, in every direction | explanation: what any edit at this layer could do |
| @scope (affine, curve, oracle) | the same edits over layers L..L+4 x the last 3 tokens | explanation: is one layer and token too narrow? |
| affine_norm | the line, then each row's size scaled to the target level's | descriptive: is the curve's gain only magnitude? |
| @source (affine, curve) | edits the token that states the budget | optional, exploratory; off in every confirm |

Not arms, but in every confirm: the patch test (does the bent part beat random steps? it gates "curve better"),
discreteness (a label), curve noise (descriptive) and the sampled check (do first-token readouts match real replies?).

## Phases
- **Phase 1: budgets and confidence on Qwen3.6-27B** (the RUNBOOK's path): `dryrun.yaml`; `day1.yaml` (Qwen's Gate B,
  Gemma's sanity and cache check; `day1_gemma.yaml` too if Qwen's Gate B misses branch 1); the day-1 checks; the
  explore week; `week1.yaml` + `budget_pilot_qwen36.yaml`; `budget_confirm_qwen36.yaml`; the confidence jobs of
  `rung2*.yaml`.
- **Phase 2: the rest.** Lists (`lists*.yaml`); refusal (the refusal jobs of `rung2*.yaml`, hand labels); the Gemma
  replication (`day1_gemma.yaml` if not run on day 1, `replication*.yaml`, `budget_*_gemma4_31b_it.yaml`); exp14 and
  Gate D. Length and ABC stay parked.
- If Gate B makes Gemma the budget lead, the two budget chains swap phases. Each plan's first line names its phase.
  GPU time and money: the RUNBOOK's "Time and cost" table, with a phase-1 subtotal.
