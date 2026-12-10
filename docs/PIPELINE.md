# The pipeline on one page

Status: tested on CPU only; nothing has run on a real model yet. This page is the map; the rules live in
[SPEC.md](SPEC.md), the commands and the one cost table in [RUNBOOK.md](RUNBOOK.md).

## The idea, bottom-up
A language model keeps a running internal state for every token it reads. At each **layer** (one of its many stacked
processing steps) that state is a long list of numbers, the **activation**. We take one graded quantity, for example
**calls left** r (how many tool calls an agent may still make), and build prompts at several **levels** of it
(r = 0..8). Can we edit the activation so the model behaves as if r were a level the fitting step never saw, one
**in between** two levels it did see?
- **Line** (the **affine** arm): average the activations at each level (a **centroid**), take the best straight
  direction through those averages, and move the state along it to the target level.
- **Curve**: let the path bend through a few extra directions, following the averages.
- The line as close as the curve: "line enough". The curve clearly closer: "curve better". Else no verdict.

Words used below:
- **Train / held-out / extrapolation levels.** Fits use train levels only; held-out levels are the in-between
  targets; the extrapolation level lies past the train range and is reported apart. Budgets (r): train 1, 3, 4, 6, 7;
  held out 2, 5; extrapolation 8; r = 0 ("no calls left") is **descriptive**: reported, never fitted or tested (a stop
  switch, not a point on a dial). Lists (items left 0..6): held out 1, 4; extrapolation 6. Confidence and refusal:
  bins of measured behaviour, every third inner bin held out (bins 1 and 4 of six).
- **Readout**: the behaviour number read off the next-token probabilities, e.g. **p_call** = P(next token starts a
  tool call). A **cue** is how the budget is shown (stated once, a live counter, ...).
- **Arm**: one way of editing the activation (table below). **Lambda**: how far an arm moves it (0 none, 1 all the
  way to its target).
- **KL**: how much an edit changes the model's predictions: our damage measure. **Collateral KL** is the damage on
  text the edit should leave alone (the reply after the readout, neutral prompts, quiz questions).
- **Margin X**: how close counts as "as close": half the behaviour step to the nearest train level, frozen before
  the confirm. **Twin**: the same prompt rewritten so its level is the target, read without an edit; a steered row is
  scored against its twin.
- **Dev / test rows**: dev rows choose the settings (layer, sizes); test rows only score the frozen choice.
- **Job spec**: one YAML per run under `jobs/`, committed before the run (the **pre-registration**). A **plan**
  (`configs/plans/`) lists one GPU session's jobs; the **lanes** runner runs them side by side on one GPU.
- **Gate**: a stop-and-read point where a written rule decides whether the next step runs.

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
7 analyse         exp13  CPU  a verdict per held-out level                         (one per rung x model)
     v
8 summary         exp14  CPU  Holm across rungs x models; Gate D                    (phase 2)
```
Stages 3-7 run once per rung and model. Scripts are `scripts/expNN_*.py`, specs `jobs/expNN_*/<id>.yaml`. GPU times
are the RUNBOOK's estimates for budgets on Qwen3.6-27B.

**1. Sanity: does each model load, edit and render correctly?**
- Run: `exp00_sanity`, `jobs/exp00_sanity/<model>.yaml`; then `make check-cache MODEL=<key>` (the prompt cache reads
  a long prompt once and reuses it for every edit; the check compares it with whole-prompt passes).
- In -> out: the weights -> `sanity.json`, `rendered.txt` (a zero edit changes nothing, an injected vector reads back,
  known facts right, thinking off); `cache/check_cache_<model>.json` (PASS / FAIL).
- Feeds: a failed sanity run skips that model's jobs; a failed cache check makes its steering slower (no cache).
  GPU: 0.15-0.25 h for all five models; 0.18-0.23 h for both cache checks.

**2. Behaviour gate (Gate B): does unsteered behaviour already move with calls left?**
- Run: `exp03_budget_gate`, `jobs/exp03_budget_gate/{qwen36,gemma4_31b_it}.yaml` (budgets only).
- In -> out: agent transcripts at N 9..12, r 1..8 under six cues -> `summary.json` `recommended_primary` (cue and
  readout), each readout's slope and gaps.
- Feeds: the readout every later budget stage uses (`params.readout_from`) and the lead model. "none" stops budget
  steering (its pick, confirm and analysis become `not_needed`). GPU: 2.0-3.0 h per model.
- Other rungs fill this slot with their own step: lists exp04 (which lists the model writes out exactly); confidence
  exp07 and refusal exp08 (a measure run that bins items by sampled behaviour; a prompt ladder for the prompting arm).

**3. Harvest: what is the model's state at each level?**
- Run: `exp10_harvest`, `jobs/exp10_harvest/<task>_<model>_pilot.yaml` (budgets add digit-free and no-budget guards).
- In -> out: Gate B's choice and the task's prompts (budgets: each transcript rendered at every r, only the budget
  rewritten) -> `acts_L*.npz` (activations per layer), `items.jsonl`, `readouts.npz`, the train / held-out / dev /
  test split.
- Feeds: geometry and the pick. GPU: 0.3-0.6 h (budget, four harvests).

**4. Geometry: do the level averages lie on a line or a curve, and where is the quantity readable?**
- Run: `exp11_geometry` (CPU), `jobs/exp11_geometry/<task>_<model>_pilot.yaml`.
- In -> out: the harvests -> `summary.json` and figures: curvature (kappa) against what noise alone gives, whether
  calls left or the budget and calls made organise the averages, how well each layer predicts the level
  (cross-validated R²), six candidate layers; for budgets, whether the two twin families (budget rewritten vs
  transcript cut) give the same direction, i.e. calls left rather than the number in the prompt (carried to exp13).
- Feeds: the pick's candidate layers; the descriptive "is it curved?" (the guards check number tokens and turn
  counting). Time: CPU, beside the GPU; not measured yet, and on the critical path before the pick.

**5. Pick: on dev rows, which layer, and what does the confirm freeze?**
- Run: `exp12_steer` with `stage: pick`, `jobs/exp12_steer/<task>_<model>_pick.yaml`.
- In -> out: harvest, geometry, Gate B -> `chosen_layer.json`: layer, margin X per held-out level, curve size k,
  confirm size, snap neighbours, power flags (confidence and refusal: the prompt rungs).
- Feeds **Gate C**: Zach writes the confirm spec from its TEMPLATE and commits it; after that, dated deviations only.
  GPU: 0.15-0.25 h, plus about 5 min for review 6.

**6. Confirm steer: on test rows, how close does each arm get, at what damage?**
- Run: `exp12_steer` with `stage: confirm`, `jobs/exp12_steer/<task>_<model>_confirm.yaml` (from `.TEMPLATE.yaml`;
  `confirmatory: true`).
- In -> out: the pick -> `frontier.npz` (every arm x lambda x held-out level: readout, twin, KL on three damage axes),
  `per_item.jsonl`, `patching.json`, `discreteness.json`, `sampled.json`, `loo_curve.json`, `summary.json`.
- Feeds: the analysis. GPU: 0.3-0.5 h, plus 10-20 min for review 6.

**7. Analyse: per held-out level, line enough, curve better, or neither?**
- Run: `exp13_analyze` (CPU), `jobs/exp13_analyze/<task>_<model>_pilot.yaml` (`confirmatory: true`).
- In -> out: the confirm, Gate B, the known-curve run (descriptive) -> `summary.json` (a verdict per held-out level
  and damage budget), `gate_note.md`, `explorer.html`.
- Feeds: Zach's reading, VERIFIED.md (after he recomputes), the summary. The order of checks: [SPEC.md](SPEC.md),
  "Decision". Time: CPU, about 0.1-0.2 h.

**8. Summary across rungs: which verdicts survive, and does Gemma replicate Qwen?**
- Run: `exp14_summary` (CPU), `jobs/exp14_summary/headline.yaml` (`confirmatory: true`).
- In -> out: all eight analyses (4 rungs x 2 models) and both Gate B runs -> `summary.json`, `note.md`: **Holm** (a
  stricter bar because many verdicts are tested at once), then **Gate D** per rung: "replicated" / "not replicated"
  / "inconclusive".
- Feeds: the write-up (a rung is claimed for both models only if replicated). Time: CPU, minutes (not measured).

Beside the flow: exp01 known curves (months, line position, a planted line and arc: does the pipeline find published
curves? Gate A, descriptive since review 6, never gating); exp02 raw-example pages; explore specs and kernels and the
day-1 checks (they inform the design, never gate).

## The arms
| Arm | What it does | Role |
| --- | --- | --- |
| affine (the line) | moves the state along one straight direction u (the slope of the train averages) to the target's point on it | headline |
| curve | moves the state inside u plus k - 1 bent directions, onto a smooth curve through the train averages | headline |
| unsteered | no edit | baseline |
| prompting | no edit; the prompt itself states the target level. Its KL sets the "anchor" damage budget | control |
| random | the line's edit along random directions (10, median reported), at the same damage budgets | control: is u special? |
| curve_shuffled | the curve fitted on shuffled level labels | control: must do worse than the curve, else that budget is "invalid" |
| oracle | moves to the real held-out average, in the curve's form | control: the ceiling; gates "edit too local" and "line hits the target" |
| snap | jumps to the nearest train level's average (neighbour picked on dev rows) | control: must score worse than oracle, else "metric blind" |
| misaimed | the line aimed at that neighbouring train level | control: must score worse than affine, else "metric blind" |
| chord | the straight segment between the two neighbouring train averages | explanation: is the curve's win only local interpolation? |
| oracle_shift | the full shift between real averages, in every direction | explanation: what any edit at this layer could do |
| @scope (affine, curve, oracle) | the same edits over layers L..L+4 x the last 3 tokens | explanation: is one layer and token too narrow? |
| affine_norm | the line, then each row's size scaled to the target level's | descriptive: is the curve's gain only magnitude? |
| @source (affine, curve) | edits the token that states the budget | optional, exploratory; off in every confirm |

Not arms, but in every confirm: the patch test (does the bent part beat random steps? it gates "curve better"),
discreteness (a label), curve noise (descriptive) and the sampled check (do first-token readouts match real replies?).

## Phases
- **Phase 1: budgets and confidence on Qwen3.6-27B** (the RUNBOOK's first list): `dryrun.yaml`; `day1.yaml` (it also
  runs Gemma's sanity, cache check and Gate B: Gate B on both models picks the lead); the day-1 checks; the explore
  week; `week1.yaml` + `budget_pilot_qwen36.yaml`; `budget_confirm_qwen36.yaml`; the confidence jobs of `rung2*.yaml`.
- **Phase 2: the rest.** Lists (`lists*.yaml`); refusal (the refusal jobs of `rung2*.yaml`, hand labels); the Gemma
  replication (`replication*.yaml`, `budget_*_gemma4_31b_it.yaml`); exp14 and Gate D. Length and ABC stay parked.
- If Gate B makes Gemma the budget lead, the two budget chains swap phases. Each plan's first line names its phase.
  GPU time and money: the RUNBOOK's "Time and cost" table, with a phase-1 subtotal.
