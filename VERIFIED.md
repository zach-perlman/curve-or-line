# VERIFIED

Results Zach recomputed from the raw run files. Agents never edit this file.

## How to read

- *Level*: the value of the graded quantity (tool calls left, list items left, ...). *Held-out level*: a level no fit
  saw (every third interior level; budgets r = 2 and 5).
- *Arms*: affine (the line), curve, and the controls (unsteered, prompting, random direction, oracle, snap, ...:
  docs/PIPELINE.md, "The arms"). Dial (a) reads the line at full strength (lambda 1), not at matched damage; line vs
  prompting and the random controls are compared at matched damage (the same collateral KL and readout KL); line vs
  oracle and line vs curve at both.
- *Score*: budgets and lists score each steered row against its twin (the same prompt rewritten to the target level,
  read unsteered): error |value - twin|, signed bias beside it. Confidence and refusal score the population bias
  |mean(steered) - b*| against the target behaviour b*. The margin X: half the behaviour step between the held-out
  level and its nearest training level; with training levels two apart that is a quarter of the gap between the two
  bracketing training levels.
- *Headline*: the dial first: (a) at full strength, does the line hit each held-out level from every source level
  (90% CI of its signed deviation inside +-X, while the unsteered rows miss and snap and the misaimed line do not
  hit), (b) line vs prompting at matched damage, (c) line vs oracle. Then line vs curve as the explanation: "line
  enough" = the 90% CI of line minus curve error inside +-X; "curve better" = its lower 95% bound above X.
- *Numbers*: 19/63 = 19 of 63 items; [20-42%] = 95% CI (cluster bootstrap: whole clusters resampled within strata,
  e.g. base transcripts within templates for budgets) unless a card says otherwise.
- *Limits*: what stops the claim from generalising.

## How to add a card

1. Run the card's recompute script (`verification/<card>_<exp>.py`, stdlib only, raw files only) and compare its
   printout with the agent's report. Record the sha256 of every raw file it read.
2. Read the fixed-seed examples page of the run (`examples.html` in the run dir).
3. Write the card below, in this format, and commit it yourself.

## EXAMPLE (format only, not a result)

## C0. exp13: <one-line claim>

- **Claim**: <what the run shows, in one sentence; nothing the numbers below do not support>.
- **Setup**:
  - *Job*: `jobs/exp13_analyze/<id>.yaml` @ `<commit>`; run `results/exp13_analyze/<stamp>_<id>/`.
  - *Model*: `<key>@<revision>`, layer `<l>` (by the pre-registered rule).
  - *Items*: `<n>` items from `<k>` templates; levels `<train>` for fitting, `<held-out>` held out.
  - *Score*: <readout, e.g. P(call)>; <twin error |value - twin| (budgets, lists) or population bias (confidence,
    refusal)>, in readout units; margin X `<x>` per held-out level.
  - *Control*: <random direction at matched KL; prompting arm; oracle; snap>.
- **Result**:
  - Dial (a) at lambda 1, per held-out level and source level: the line's signed deviation `<d>`, 90% CI [`<lo>`,
    `<hi>`] vs +-X -> `<hit / miss / undetermined>`; unsteered `<d>` [CI] -> `<miss>`; snap, misaimed -> `<no hit>`.
    (b) line vs prompting at matched damage: `<verdict>`. (c) line minus oracle: `<diff>` [CI].
  - Explanation, line minus curve error: `<diff>`, 90% CI [`<lo>`, `<hi>`] -> `<line enough / curve better / neither>`.
  - Baseline (unsteered): `<value>` [CI]. Control (random): `<value>` [CI]. Collateral KL: `<value>`.
- **Limits**:
  - *Model*: one model, one run.
  - *Data*: synthetic pointer chains and templated multi-hop tasks only.
  - *Levels*: interpolation only; the extrapolation level is reported separately.
  - *Measure*: likelihood readout; sampled generations checked at `<k>` lambda values only.
- **Checked** (Zach, YYYY-MM-DD):
  - [ ] `verification/c0_exp13.py` run, numbers match
  - [ ] raw files' sha256 recorded: `<file>`: `<sha256>`
  - [ ] all `<k>` printed examples read
