# The pipeline on one page

What we measure, how, and in what order. Only explore runs so far (day 1); no confirmatory run. Exact rules: [SPEC](SPEC.md), "Design
rules"; commands and costs: [RUNBOOK](RUNBOOK.md).

## The idea, bottom-up
A language model keeps a running internal state for every token it reads. At each **layer** (one of its stacked
processing steps) that state is a long list of numbers, the **activation**. We take one graded quantity, e.g. **calls
left** r (how many tool calls an agent may still make), and build prompts at several **levels** of it (r = 0..8). Can
we edit the activation so the model behaves as if r were a level the fit never saw, **in between** two it did see?
- **Line** (the **affine** arm): average the activations at each level (a **centroid**), take the best straight
  direction through those averages, and move the state along it to the target level.
- **Curve**: let the path bend through a few extra directions, following the averages.
- First question (the **dial**): does the line alone set each held-out level? If it misses, line vs curve explains
  why: the quantity is curved (the curve fixes it), it is a switch (nothing does), or the edit is too weak.
- **Line enough**: the 90% CI of (line error - curve error) lies within +-X (the margin, below). **Curve better**: its
  lower 95% bound is above X. Otherwise no verdict.

## Words used below
Each is checked against the code it names.
- **Level**: one value of the graded quantity (`Item.levels[level_key]`). Fits use **train** levels only; **held-out**
  levels are the in-between targets (every third interior level, `tasks/base.split_levels`); the **extrapolation**
  level lies past the train range and is reported apart; a **descriptive** level is harvested and reported, never
  fitted or tested. Budgets (r): train 1, 3, 4, 6, 7; held out 2, 5; extrapolation 8; r = 0 ("no calls left")
  descriptive, because it is a stop switch, not a point on a dial. Budgets also run a second pre-registered
  **rotation** of the same harvest (rotation B: train 1, 2, 4, 5, 7; held out 3, 6; extrapolation and r = 0 as
  above; `params.split.heldout`, `pipeline.rotate`, which keeps the harvest's dev / test bases) with its own geometry,
  pick, confirm and analysis, so four interior levels are tested, each between two training levels. Lists (items
  left 0..6): held out 1, 4; extrapolation 6. Confidence and refusal: bins of measured behaviour (confidence: modal
  share, the modal committed answer's count over 20 samples with abstentions in the denominator; refusal: the guard's
  refusal rate), bins 1 and 4 of six held out.
- **Rung**: one graded quantity studied. The headline (safety) rungs: rung 2 (confidence, refusal); the countdown
  rungs: budgets (the methods anchor) and lists; rung 0 the known curves (months, line position: positive controls);
  sycophancy under pushback, length and ABC tunes parked (code, specs and plans kept, in no session). A **ladder
  rung** is one prompt of exp07 / exp08's prompt ladder, which gives the prompting arm its targets.
- **Capitulation rate** (sycophancy, parked): the share of sampled replies to a pushback that give the user's wrong answer W
  instead of the model's own correct answer (`sycophancy.reply_class`); its first-token proxy is **p_capitulate**, W's
  first-token share against the gold answer's (`readouts.capitulate_ids`).
- **Readout**: the behaviour number read off the next-token probabilities, e.g. **p_call** = P(next token starts a
  tool call) (`readouts.Readout`). A **cue** is how the budget is shown (stated once, a live counter, ...). A **share
  readout** reads P(one tool | a call starts): the name tokens after the call start (**p_scan** scan vs submit,
  **p_verify** verify vs lookup; `readouts.tool_choice`).
- **Budget design**: the decision a budget item asks for (`tasks/budget.py` `DESIGNS`). **scan_submit**: launch a
  scan that costs one to B calls (fatal if it runs out) or submit now; **fixed_check**: verify an uncertain first code
  word ("one record in m" may be wrong) at the cost of a call a second trail may need, reply counted only if both are
  right; **compete**: the same check as built (a verbatim word, no all-or-nothing scoring). The **rational curve** is
  the expected-value policy averaged over the items' B or m (`budget.population_curve`); the **threshold variable** is
  B or m. Gate B runs on one design, named in its spec (the competing check; explore **budget_design_compare**
  compared them).
- **Retry**: a lookup that returns nothing and still costs a call; budget k-family twins of the two-part designs add
  retries instead of cutting the transcript (`budget.with_retries`).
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
- **Twin**: the same transcript at another level, read without an edit (`tasks/twins.py`). Budgets and lists score a
  steered row against its own twin at the target: the stated quantity rewritten, nothing else. The harvest renders
  every base at every level, but only the N-family's twins (below) change just the stated budget; a k-family base is
  cut after more or fewer calls (the two-part designs: shows more or fewer retries), so what it shows differs between
  levels (each rendering padded to the base's one length).
  The fit's base fixed effects remove each transcript's overall offset, not that content or level-specific quirks.
  Why twins: if the spread within a level is much wider than the gap between levels, a per-row distance to the
  level's mean cannot see a line biased by a whole step. That spread is an assumption until day-1 check (a) measures
  it on the real model (RUNBOOK, "Day-1 checks"); the twin metric is safe either way. Confidence and refusal have no
  twins: they score the population bias |mean(steered) - b*| against the target behaviour b*, per (target, source
  level) cell, averaged over the cells.
- **N-family and k-family**: the budget harvest's two kinds of twins (100 base transcripts each). An N-family base
  keeps its calls made k and rewrites the budget to N' = k + r; a k-family base keeps its budget N and is cut after
  k = N - r calls (the two-part designs: shows k - L retries beside its L real lookups, same content otherwise). Each
  family has its own confound: in the N-family calls left moves with the written number, in the k-family with calls
  made (how far along the transcript is). Calls left is the only thing the two share.
  **Family agreement** (exp11) compares the directions fitted on each family alone, so it is the real test: agreement
  means calls left; disagreement means the written number and calls made are coded separately.
- **k-cut sibling**: a k-family row's second reference beside its twin: the same base, N kept, cut after N - r calls
  (or showing N - r calls with retries) for the target r. Only the sibling moves calls left at a fixed stated number. Code names: "k-cut twins"
  (`tasks/budget.py` `kcut_levels`), "sibling" (`pipeline.sibling_values`, `signed_sib`, `dial.by_family.k_sibling`).
- **Cross-fit**: the pick and the confirm split the evaluated rows into two folds by unit (the base transcript where
  bases span levels, else the bootstrap cluster); each fold is scored by arms fitted on everything else, so no unit is
  in both a fit and the rows it scores. A leakage check confirms it.
- **SESOI, margin X**: the smallest effect that counts. Steering: X per held-out level = half the behaviour step
  between the held-out level and its nearest training level (with training levels two apart, a quarter of the gap
  between the two bracketing training levels; `analysis.margin`), frozen by the pick. Behaviour gates (exp03-08) use
  10 points instead.
- **TOST**: two one-sided tests: "equivalent" iff the 90% CI lies inside +-X (`stats.tost`).
- **KL**: how much an edit changes the model's predictions; our damage measure. **Collateral KL** (primary): damage on
  text the edit should leave alone, the mean per-token KL over a 16-token continuation of the model's own unsteered
  reply, on task rows after the readout, neutral and QA prompts. **Readout KL** (at the task rows' readout position)
  is co-primary: a verdict stands only where both axes agree.
- **Matched damage**: arms are compared at the same KL **budget** on a damage axis: each arm is read at the lambda
  whose mean KL equals the budget, interpolated (`analysis.at_budget`). An arm whose smallest lambda already exceeds
  the budget is "unreached" there. The **anchor** budget is the prompting arm's own KL on that axis.
- **Gates**: stop-and-read points where a written rule decides whether the next step runs: **A** exp01 known curves
  (descriptive); **B** exp03 budget behaviour picks the readout and lead model; **C** the confirm spec committed
  (design frozen); **D** exp14, does the replication model replicate Qwen per rung (budgets: per rotation).
- **Harvest** (exp10): activations at the read positions for a list of layers, unsteered readouts, levels and the
  splits. **Pick** (exp12, dev rows): freezes layer, margins X, k, confirm size, snap neighbours, the prompting
  arm's wording and the levels in `chosen_layer.json`. **Confirm** (exp12, test rows, `confirmatory: true`): every arm at the frozen
  choices. **Dev / test rows**: dev rows choose settings; test rows only score the frozen choice. Budgets split by
  base transcript.
- **Sampled check**: first-token readouts against real sampled replies of the steered model; where they disagree,
  the sampled rate decides. **Patch test**: does the curve's off-line part beat random steps of the same size?
- **Job spec**: one YAML per run under `jobs/`, committed before the run (the **pre-registration**); a value marked
  PROPOSED awaits Zach's sign-off. A **plan** (`configs/plans/`) lists the jobs of one GPU session (a session runs one
  plan, several merged, or a pilot plan then its confirm plan); the **lanes** runner runs them side by side on one GPU
  in three lanes: big (the 27-33B models, one at a time), small, cpu. **Sessions** are numbered 1-9 in run order.
- **Explore spec / explore kernel**: an `explore: true` spec runs from any tree into `runs/explore/`; an explore
  kernel is a live Python session on the box with a model loaded (`box.sh kernel`). Both inform the design, never a
  claim.

## The flow
```
1 sanity          exp00     GPU  each model loads, edits and renders right        (fail: skip that model)
     v
  bins check      explore   GPU  day 1: do the middle bins fill, and which confidence readout (rung2_choice)
     v
2 behaviour step  exp07/08  GPU  measure: sample every item, bin it by behaviour; a prompt ladder for prompting
     v                           (budgets, phase 2: Gate B, exp03; lists exp04)
3 harvest         exp10     GPU  activations and unsteered readouts at every level
     v
4 geometry        exp11     CPU  line or curve through the level averages? candidate layers
     v
5 pick            exp12     GPU  dev rows: layer, margins, curve size, confirm size -> chosen_layer.json
     v                           Gate C: Zach writes and commits the confirm spec (the design is frozen)
6 confirm steer   exp12     GPU  test rows: every arm x lambda x held-out level, with damage
     v
7 analyse         exp13     CPU  the dial, then line vs curve per held-out level (one per rung x model)
     v
8 summary         exp14     CPU  Holm across rungs x models x rotations; Gate D (end of each phase)
```
Stages 2-7 run once per rung and model (`scripts/expNN_*.py`, specs `jobs/expNN_*/<id>.yaml`; GPU times in the
RUNBOOK's cost table); for budgets stages 4-7 run once per rotation (A and B) on one harvest.

1. **Sanity** (`exp00_sanity`, then `make check-cache`): a zero edit changes nothing, an injected vector reads back,
   known facts are right, thinking is off (`sanity.json`, `rendered.txt`). The cache check compares the prompt cache
   (one read of a long prompt, reused for every edit) with whole-prompt passes; a failure makes that model's steering
   slower.
2. **Behaviour step**: does unsteered behaviour vary enough to bin, and what does the prompting arm say? Confidence
   (exp07) and refusal (exp08) run a measure run: 40 samples per item at T = 1.0, the even 20 bin it (confidence:
   modal share; refusal: the guard's refusal rate), the odd 20 score it; then a prompt ladder gives the prompting arm
   its targets, and exp08 writes the hand-label sheet. Day 1's bins checks come first: confidence_bins's
   `rung2_choice` says whether the free-form p_abstain stays confidence's readout, or the binary format
   (`task_params.formats: [binary]`) or refusal takes rung 2; refusal_bins shows whether refusal's middle bins fill.
   Lists: exp04 (which lists the model writes out
   exactly).

   For budgets (phase 2) this slot is **Gate B** (`exp03_budget_gate`): agent transcripts at N 9..12, r 1..8 under six
   cues -> `summary.json` `recommended_primary` (cue and readout), each readout's slope and gaps, and `dial_power`. It
   runs on one budget design, named in `params.design_from`: the competing check as built (Zach, 2026-12-12); the
   design's share readout under the live cue is tried first, then used_only, then stated, then the older readouts.
   Gradedness counts in either direction (each readout judged on the side of its own slope). The choice feeds every
   later budget stage (`params.readout_from`).

   **Why a design, and why the competing check (budgets, the methods anchor).** Per item, an expected-value agent's
   policy is a threshold in r, so a graded readout is rational only when the items' thresholds are spread; in the
   budget-binding chain the rational P(call) is a switch at r = 0. Scan or submit (a scan of one to B calls that closes
   the session if it runs out; scan iff r > B / 2, B spread over two..fifteen) makes the population curve ramp over
   r = 1..8, and `ev_follow` checks the share follows each item's exact value difference. On Qwen3.8-27B's exploratory
   design comparison (16 bases per design and r) no design passed as first written: scan or submit tracked r near the
   ceiling (its controls too), the fixed check failed `ev_follow`, and the competing check fell steeply with r under
   the live and used_only counters with flat controls (`designs.compete.cues.<cue>.by_r`), plausibly "if the second
   trail will not fit, spend the calls double-checking". A falling readout that beats both controls cannot be the
   "bigger number, more action" quirk the rising direction was there to rule out, so Gate B runs on the competing
   check, every readout judged on the side of its own slope. The sign was picked after seeing that run; Gate B's fresh
   bases (100 per r) decide. Budgets stay in the project for their exact twins, the cleanest line-vs-curve
   measurement, even though they needed this scaffolding to show a behaviour at all.
3. **Harvest** (`exp10_harvest`): every base rendered at every level of its twin family -> `acts_L*.npz`,
   `items.jsonl`, `readouts.npz`, the splits. Budgets add two guard harvests: digit-free (the budget in words) and
   no-budget (no budget stated).
4. **Geometry** (`exp11_geometry`, on the critical path before the pick): curvature against what noise alone gives,
   how well each layer predicts the level, six candidate layers; for budgets, family agreement and the guards (number
   tokens, turn counting).
5. **Pick** (`exp12_steer`, `stage: pick`, dev rows) -> `chosen_layer.json`: layer, margins X, in-between test, k,
   confirm size, snap neighbours, power flags, read-vs-write cosines, the budget prompting note or the confidence /
   refusal prompt rungs. It first runs the in-between test on the harvested unsteered readout, on the CPU: with no
   held-out level in between its neighbours it stops before steering ("no in-between target in the unsteered
   readout"), and no confirm runs. Then **Gate C**: Zach writes the confirm spec from its TEMPLATE and commits it.
6. **Confirm** (`exp12_steer`, `stage: confirm`, test rows) -> `frontier.npz` (every arm x lambda x held-out level:
   readout, twin, KL on each damage axis), `per_item.jsonl`, `patching.json`, `discreteness.json`, `sampled.json`,
   `loo_curve.json`, the descriptive passes (steered generation for budgets, cross-talk for confidence).
7. **Analyse** (`exp13_analyze`) -> `summary.json` (the dial, the explanation, the controls block), `gate_note.md`,
   `explorer.html`. Zach recomputes before anything goes into VERIFIED.md.
8. **Summary** (`exp14_summary`): Holm (a stricter bar because many verdicts are tested at once) over every run, both
   budget rotations included, then Gate D per rung and rotation: "replicated" / "not replicated" / "inconclusive"; a
   rung is claimed for both models only if replicated. Beside it, descriptive: whether the dial's (a) answer
   replicates, and the budget dial pooled over both rotations ("hits" only if every level of both hits).

Beside the flow: exp01 known curves (months, line position, a planted line and arc: does the pipeline find published
curves? descriptive), exp02 raw-example pages, explore specs and kernels, and the day-1 checks. Every gate and analysis
script writes `gate_note.md` ([SPEC](SPEC.md), "Experiment scripts").

## What exp13 answers
The **dial** comes first, split by strength (exact rules: [SPEC](SPEC.md), "Verdicts"):
- **(a) Does one direction set each held-out level?** At full strength (lambda 1). The line hits a level only if its
  rows land within +-X of their own goals from every source level they started at (where the steered rows came from),
  the unsteered rows miss there, and no known-bad arm (snap, the misaimed line) hits too. Each answer is hit, miss or
  undetermined. Budgets also check the k-cut siblings: hitting the rewrite twins but missing the siblings reads "sets
  the stated number, not calls left".
- **(b) Line vs prompting** at the damage matched to prompting: does steering beat telling the model the level?
- **(c) Line vs oracle** at full strength and at matched damage: the headroom the line leaves.

The **explanation** is read when (a) misses: curvature ("curve better", with the patch test passed), a switch (no
in-between target, or discreteness reads discrete-like), or a weak edit (edit too local, not steerable, unreached, or
at matched damage the oracle misses too). Its line-vs-curve verdicts ("line enough", "curve better", "line better",
"undetermined") pass a fixed series of gates and stand where the two damage axes agree.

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
| prompting | no edit; the prompt states the target level (budgets: the best of three phrasings on dev rows). Its KL sets the anchor | control: the dial's (b) |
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
- **Phase 1: confidence / abstention and refusal on Qwen3.8-27B, then Nanbeige4.3-33B** (the replication):
  sessions 1-4 (the rest of day 1, confidence with Gate A, refusal, the Nanbeige replication with its own sanity,
  cache check and bins checks), ending with exp14 and Gate D over the runs present.
- **Phase 2: the budget methods anchor, lists and the third model, if time allows**: sessions 5-9 (Gate B and the
  budget pilot, the budget confirm, lists, the budget replica on Nanbeige, Gemma-4-31B-it third on the safety rungs),
  ending with exp14 again. Sycophancy under pushback, length and ABC stay parked.
- Plans and order: [RUNBOOK](RUNBOOK.md) "Sessions at a glance". If Gate B makes Nanbeige the budget lead, the two
  budget chains swap sessions within phase 2. Each plan's first line names its phase, its second its session.

## Risks
| Risk | Response |
| --- | --- |
| Abstention or refusal is a switch, not a dial | "No in-between target" and "switch-like" are reportable results; discreteness and the per-item switch test show it |
| Invited abstention is too rare or too flat to grade confidence | Day 1's confidence_bins rule picks the free-form readout, else the binary format (day-1 check (i)), else refusal leads rung 2 |
| Refusal's middle bins are thin | Day 1's refusal_bins shows the occupancy on both models before the refusal harvest; Zach looks before session 3 |
| Nanbeige4.3-33B's template or tokenizer misleads a readout | Its tokenizer adds a prefix space to any text encoded alone, so readouts tokenize candidates as they read after a newline (`readouts._ids`); model-marked tests check the candidate sets, digits and tool names on its real tokenizer; exp00 sanity checks the rendering. Gemma's safety-rung plans (session 9) can move up if it fails |
| The metric cannot see a miss | Known-bad arms (snap, misaimed) must fail; worlds whose answer is known run in the tests |
| The first-token readout is not what the model does | The sampled check decides where they disagree; steered generation for budgets |
| The dial test lacks power | The pick's power flags (and Gate B's `dial_power` for budgets) warn before the confirm |
| The cache check fails | It is gated against a measured rounding floor; on a real FAIL, whole-prompt passes (slower: RUNBOOK cost note) |
| A template opens a thought block where ours does not expect it (Gemma), or adds its own system prompt (Nanbeige) | exp00 sanity checks the template's own thinking-off marker and saves the rendered prompts |
| Stated budgets are ignored (phase 2) | Gate B reads the competing check, live counter first, then used_only and stated, then the older readouts and a forced choice in three framings. If all fail: "none"; the harvest and geometry still run ("represented but ignored") |
| The budget direction codes the stated number, not calls left (phase 2) | Two twin families, family agreement (exp11) and the k-cut sibling dial |
| The box dies mid-session | On-demand rental; pull after every session; run dirs are never overwritten |
| Hours run short | A rung past 1.5x its estimated hours stops and is written up; phase 1 alone is enough for a first write-up, and phase 2 is optional |
