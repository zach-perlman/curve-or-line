# The pipeline on one page

What we measure, how, and in what order. Nothing has run on a real model yet. The exact rules are in
[SPEC](SPEC.md), "Design rules"; commands and costs in [RUNBOOK](RUNBOOK.md); which doc is for what: [README](../README.md).

## The idea, bottom-up
A language model keeps a running internal state for every token it reads. At each **layer** (one of its many stacked
processing steps) that state is a long list of numbers, the **activation**. We take one graded quantity, for example
**calls left** r (how many tool calls an agent may still make), and build prompts at several **levels** of it
(r = 0..8). Can we edit the activation so the model behaves as if r were a level the fitting step never saw, one
**in between** two levels it did see?
- **Line** (the **affine** arm): average the activations at each level (a **centroid**), take the best straight
  direction through those averages, and move the state along it to the target level.
- **Curve**: let the path bend through a few extra directions, following the averages.
- First question (the **dial**): does the line alone set each held-out level? If it misses, line vs curve explains
  why: the quantity is curved (the curve fixes it), it is a switch (nothing does), or the edit is too weak.
- **Line enough**, in numbers: at a held-out level, the 90% CI of (line error - curve error) lies within +-X, where X
  is half the behaviour step between the held-out level and its nearest training level; with training levels two
  apart that is a quarter of the gap between the two bracketing training levels. **Curve better**: the lower 95% bound
  of that difference is above X. Otherwise no verdict.

## Words used below
Each is checked against the code it names.
- **Level**: one value of the graded quantity (`Item.levels[level_key]`). Fits use **train** levels only; **held-out**
  levels are the in-between targets (every third interior level, `tasks/base.split_levels`); the **extrapolation**
  level lies past the train range and is reported apart; a **descriptive** level is harvested and reported, never
  fitted or tested. Budgets (r): train 1, 3, 4, 6, 7; held out 2, 5; extrapolation 8; r = 0 ("no calls left")
  descriptive, because it is a stop switch, not a point on a dial. Lists (items left 0..6): held out 1, 4;
  extrapolation 6. Confidence and refusal: bins of measured behaviour, bins 1 and 4 of six held out.
- **Rung**: one graded quantity studied. Rung 0 is the known curves (months, line position); the countdown rungs are
  budgets and lists; rung 2 is confidence and refusal. Length and ABC tunes are parked (code kept, never run). A
  **ladder rung** is one prompt of exp07 / exp08's prompt ladder, which gives the prompting arm its targets.
- **Readout**: the behaviour number read off the next-token probabilities, e.g. **p_call** = P(next token starts a
  tool call) (`readouts.Readout`). A **cue** is how the budget is shown (stated once, a live counter, ...).
- **Arm**: one way of editing the activation, or not (table below). **Lambda**: how far an arm moves it (0 none,
  1 all the way to its target).
- **Centroid**: the mean activation of one level's rows at the read position and layer, after removing each base
  transcript's own offset (budgets, lists), each source's (confidence) or each source and category's (refusal)
  (`steer.fit`).
- **u**: the line's direction, the least-squares slope of the train centroids on the level value, weighted by rows
  per level (`steer.fit`).
- **Affine** (the line): moves only the u-coordinate, a fraction lambda of the way from a shared reference to the
  target's point on the line: h' = h + lambda (ref.u + step(level) - h.u) u (`steer.arm_fn`).
- **Curve**: moves the coordinates in span [u, k - 1 off-line PCs of the centroids] onto a natural spline through the
  train centroids. Its u-coordinate is affine's, so the two differ only off u. k - 1 is the number of off-line PCs
  above split-half noise (`geometry.offline_rank`), frozen by the pick.
- **Twin**: the same prompt rewritten so its level is the target, read without an edit (`tasks/twins.py`). Budgets and
  lists score a steered row against its own twin. Confidence and refusal have no twins: they score the population
  bias |mean(steered) - b*| against the target behaviour b*.
- **N-family and k-family**: the budget harvest's two kinds of twins (100 base transcripts each). An N-family base
  keeps its calls made k and rewrites the budget to N' = k + r; a k-family base keeps its budget N and is cut after
  k = N - r calls. Pooling both separates calls left from the number written in the prompt. **Family agreement**
  (exp11) compares the directions fitted on each family alone.
- **k-cut sibling**: the k-family's own scoring reference, so it exists only for k-family rows: the same base, N kept,
  cut after N - r calls for the target r, read off the harvest. A k-family row is scored against its twin (the budget
  rewritten) and its k-cut sibling; only the sibling moves calls left at a fixed stated number. In the code the
  k-family's cuts are "k-cut twins" (`tasks/twins.py`, `tasks/budget.py` `kcut_levels`) and the reference is a
  "sibling" (`pipeline.sibling_values`; `signed_sib` and `dial.by_family.k_sibling` in `analysis.py` and exp13).
- **Cross-fit**: the pick and the confirm split the evaluated base transcripts into two folds; each fold is scored by
  arms fitted on everything else, so no base is in both a fit and the rows it scores.
- **SESOI, margin X**: the smallest effect that counts. Steering: X per held-out level as above (`analysis.margin`),
  frozen by the pick. Behaviour gates (exp03-08) use 10 points instead.
- **TOST**: two one-sided tests: "equivalent" iff the 90% CI lies inside +-X (`stats.tost`).
- **KL**: how much an edit changes the model's predictions; our damage measure. **Collateral KL**, the primary axis:
  the damage on text the edit should leave alone, the mean per-token KL over a 16-token continuation of the model's
  own unsteered reply, on task rows after the readout, neutral prompts and QA prompts. **Readout KL** (at the readout
  position of the task rows) is co-primary: a verdict stands only where both axes agree.
- **Matched damage**: arms are compared at the same KL **budget** on a damage axis: each arm is read at the lambda
  whose mean KL equals the budget, interpolated (`analysis.at_budget`). An arm whose smallest lambda already exceeds
  the budget is "unreached" there. The **anchor** budget is the prompting arm's own KL on that axis.
- **Gates**: stop-and-read points where a written rule decides whether the next step runs. **A**: exp01 known curves
  (descriptive, never gating). **B**: exp03 budget behaviour picks the readout and the lead model. **C**: the confirm
  spec committed (design frozen). **D**: exp14, does Gemma replicate Qwen per rung.
- **Harvest** (exp10): activations at the read positions for a list of layers, unsteered readouts, levels and the
  splits. **Pick** (exp12, dev rows): freezes layer, margins X, k, confirm size, snap neighbours and the prompting
  arm's wording in `chosen_layer.json`. **Confirm** (exp12, test rows, `confirmatory: true`): every arm at the frozen
  choices. **Dev / test rows**: dev rows choose settings; test rows only score the frozen choice. Budgets split by
  base transcript.
- **Sampled check**: first-token readouts compared with real sampled replies of the steered model; where they
  disagree, the sampled rate decides. **Patch test**: does the curve's off-line part beat random steps of the same
  size?
- **Job spec**: one YAML per run under `jobs/`, committed before the run (the **pre-registration**). A value marked
  PROPOSED awaits Zach's sign-off. A **plan** (`configs/plans/`) lists jobs for one GPU session (a session runs one
  plan, several merged, or a pilot plan and then its confirm plan); the **lanes** runner runs them side by side on one
  GPU in three lanes: big (the 27-31B models, one at a time), small, cpu. A **session** is numbered 1-7 in run order
  ([RUNBOOK](RUNBOOK.md) "Sessions at a glance").
- **Explore spec / explore kernel**: an `explore: true` spec runs from any tree into `runs/explore/`; an explore
  kernel is a live Python session on the box with a model loaded (`box.sh kernel`). Both inform the design and never
  back a claim.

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
7 analyse         exp13  CPU  the dial, then line vs curve per held-out level (one per rung x model)
     v
8 summary         exp14  CPU  Holm across rungs x models; Gate D
```
Stages 3-7 run once per rung and model. Scripts are `scripts/expNN_*.py`, specs `jobs/expNN_*/<id>.yaml`; GPU times
are in the RUNBOOK's cost table. Each Gemma-4-31B-it spec mirrors its Qwen3.6-27B twin except for a listed set of keys
(`tests/test_spec_twins.py`), so you can skip them.

1. **Sanity** (`exp00_sanity`, then `make check-cache`): a zero edit changes nothing, an injected vector reads back,
   known facts are right, thinking is off (`sanity.json`, `rendered.txt`). The cache check compares the prompt cache
   (one read of a long prompt, reused for every edit) with whole-prompt passes. A failed sanity run skips that model; a
   failed cache check makes its steering slower.
2. **Behaviour gate** (Gate B, `exp03_budget_gate`): does unsteered behaviour move with calls left? Agent transcripts
   at N 9..12, r 1..8 under six cues -> `summary.json` `recommended_primary` (cue and readout), each readout's slope
   and gaps, and `dial_power` (is the dial test likely to have power at that readout?). The choice feeds every later
   budget stage (`params.readout_from`); "none" stops budget steering. Other rungs fill this slot: lists exp04 (which
   lists the model writes out exactly), confidence exp07 and refusal exp08 (a measure run that bins items by sampled
   behaviour, and a prompt ladder for the prompting arm; exp08 also writes the hand-label sheet).
3. **Harvest** (`exp10_harvest`): every base rendered at every level of its twin family -> `acts_L*.npz`,
   `items.jsonl`, `readouts.npz`, the splits. Budgets add two guard harvests: digit-free (the budget in words) and
   no-budget (no budget stated).
4. **Geometry** (`exp11_geometry`, CPU): curvature against what noise alone gives, how well each layer predicts the
   level, six candidate layers; for budgets, family agreement and the guards (number tokens, turn counting). It sits
   on the critical path before the pick.
5. **Pick** (`exp12_steer`, `stage: pick`, dev rows) -> `chosen_layer.json`: layer, margins X, in-between test, k,
   confirm size, snap neighbours, power flags, read-vs-write cosines, the budget prompting note or the confidence /
   refusal prompt rungs. Then **Gate C**: Zach writes the confirm spec from its TEMPLATE and commits it.
6. **Confirm** (`exp12_steer`, `stage: confirm`, test rows) -> `frontier.npz` (every arm x lambda x held-out level:
   readout, twin, KL on each damage axis), `per_item.jsonl`, `patching.json`, `discreteness.json`, `sampled.json`,
   `loo_curve.json`, the descriptive passes (steered generation for budgets, cross-talk for confidence).
7. **Analyse** (`exp13_analyze`, CPU) -> `summary.json` (the dial, the explanation, the controls block),
   `gate_note.md`, `explorer.html`. Zach recomputes before anything goes into VERIFIED.md.
8. **Summary** (`exp14_summary`, CPU): Holm across rungs x models (a stricter bar because many verdicts are tested at
   once), then Gate D per rung: "replicated" / "not replicated" / "inconclusive". A rung is claimed for both models
   only if replicated.

Beside the flow: exp01 known curves (months, line position, a planted line and arc: does the pipeline find published
curves? descriptive), exp02 raw-example pages, explore specs and kernels, and the day-1 checks. Every gate and analysis
script writes `gate_note.md`: the numbers with n and CI, the control beside each, one figure, the pre-registered rule
applied mechanically, and the three dumbest ways the result could be wrong.

## What exp13 answers
The **dial** comes first, split by strength (exact rules: [SPEC](SPEC.md), "Verdicts"):
- **(a) Does one direction set each held-out level?** At full strength (lambda 1). The line hits a level only if its
  rows land within +-X of their own goals from every source level they started at (a source level is where the
  steered rows came from), the unsteered rows miss, and no known-bad arm (snap, the misaimed line) hits too. Each
  answer is hit, miss or undetermined. Budgets also check the k-cut siblings: hitting the rewrite twins but missing the
  siblings reads "sets the stated number, not calls left".
- **(b) Line vs prompting** at the damage matched to prompting: does steering beat telling the model the level?
- **(c) Line vs oracle** at full strength and at matched damage: the headroom the line leaves.

The **explanation** is read when (a) misses: curvature ("curve better", with the patch test passed), a switch (no
in-between target, or discreteness reads discrete-like), or a weak edit (edit too local, not steerable, unreached, or
at matched damage the oracle misses too). Its line-vs-curve verdicts ("line enough", "curve better", "line better",
"undetermined") pass a fixed series of gates. A verdict stands where the two damage axes agree; the sampled check is
drawn on the collateral axis only, so where the readout axis has none the verdict is collateral's, noted "task axis
not sampled".

The **controls block** never changes a verdict: line vs prompting on the same damage rows and the KL the line needs to
match prompting; random_pc vs affine; the per-item switch test (are items graded, or each stuck at 0 or 1?); steered
generation (budgets: do steered agents make about the target's number of well-formed calls?); confidence-to-refusal
cross-talk; read-vs-write cosines (is u the direction the model reads?).

## The arms
| Arm | What it does | Role |
| --- | --- | --- |
| affine (the line) | moves the state along one straight direction u to the target's point on it | headline: the dial and line vs curve |
| curve | moves the state inside u plus k - 1 bent directions, onto a smooth curve through the train averages | headline: the explanation |
| unsteered | no edit | baseline; must miss the dial test, else a hit is vacuous |
| prompting | no edit; the prompt states the target level (budgets: the best of four phrasings on dev rows). Its KL sets the anchor | control: the dial's (b) |
| random | the line's edit along 10 random directions (median reported), at the same damage | control: is u special? |
| random_pc | the same, with random directions in the top 8 activation PCs, orthogonal to u | control: a harder, in-distribution null (descriptive) |
| curve_shuffled | the curve fitted on shuffled level labels | control: must do worse than the curve, else that budget is "invalid" |
| oracle | moves to the real held-out average, in the curve's form | control: the ceiling; gates "edit too local"; the dial's (c) |
| snap | jumps to a neighbouring train level's average (neighbour picked on dev rows) | known-bad: must score worse than the oracle, else "metric blind"; must not hit, else "dial blind" |
| misaimed | the line aimed at that neighbouring train level | known-bad: must not hit, else "dial blind"; "line aim" reported |
| chord | the straight segment between the two neighbouring train averages | explanation: is the curve's win only local interpolation? |
| oracle_shift | the full shift between real averages, in every direction | explanation: what any edit at this layer could do |
| @scope (affine, curve, oracle) | the same edits over layers L..L+4 x the last 3 tokens | explanation: is one layer and token too narrow? |
| affine_norm | the line, then each row's size scaled to the target level's | descriptive: is the curve's gain only magnitude? |
| @source (affine, curve) | edits the token that states the budget | optional, exploratory; off in every confirm |

Not arms, but in every confirm: the patch test (gates "curve better"), discreteness (a label), curve noise
(leave-one-level-out, descriptive) and the sampled check.

## Phases
- **Phase 1: budgets and confidence on Qwen3.6-27B.** The dry run (`dryrun.yaml`, a cheap GPU); session 1, day 1
  (`day1.yaml`: sanity, cache checks, Qwen's Gate B, the quick jobs; `gate_b_gemma.yaml` too if Qwen's Gate B misses
  branch 1; then the day-1 checks); explore sessions; session 2, budget pilot (`known_curves.yaml` +
  `budget_pilot_qwen36.yaml`); session 3, budget confirm (`budget_confirm_qwen36.yaml`); session 4, confidence
  (`confidence.yaml`, `confidence_confirm.yaml`).
- **Phase 2: the rest.** Session 5, refusal (`refusal.yaml`, hand labels, `refusal_confirm.yaml`); session 6, lists
  (`lists.yaml`, `lists_confirm.yaml`); session 7, Gemma replication (`gate_b_gemma.yaml` if session 1 did not run it,
  `replication*.yaml`, `budget_*_gemma4_31b_it.yaml`), ending with exp14 and Gate D. Length and ABC stay parked.
- Sessions are numbered in run order ([RUNBOOK](RUNBOOK.md) "Sessions at a glance"). If Gate B makes Gemma the budget
  lead, the two budget chains swap phases. Each plan's first line names its phase, its second its session.

## Risks
| Risk | Response |
| --- | --- |
| Stated budgets are ignored (prior work says likely) | Gate B tries the live counter, then a forced choice in three framings. If all fail: "none"; the harvest and geometry still run ("represented but ignored") and confidence leads |
| The direction codes the stated number, not calls left | Two twin families, family agreement (exp11) and the k-cut sibling dial |
| Abstention or refusal is a switch, not a dial | "No in-between target" and "switch-like" are reportable results; discreteness and the per-item switch test show it |
| The metric cannot see a miss | Known-bad arms (snap, misaimed) must fail; worlds whose answer is known run in the tests |
| The first-token readout is not what the model does | The sampled check decides where they disagree; steered generation for budgets |
| The dial test lacks power | Gate B's `dial_power` and the pick's power flags warn before the confirm |
| The cache check fails | It is calibrated against a rounding floor; on a real FAIL, whole-prompt passes (slower: RUNBOOK cost note) |
| Gemma's template opens a thought block where ours does not expect it | exp00 sanity checks the template's own thinking-off marker |
| The box dies mid-session | On-demand rental; pull after every session; run dirs are never overwritten |
| Hours run short | A rung past 1.5x its estimated hours stops and is written up; budgets alone are enough for a first write-up |
