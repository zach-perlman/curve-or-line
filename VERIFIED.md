# VERIFIED

Results Zach recomputed from the raw run files. Agents never edit this file.

## How to read

- *Level*: the value of the graded quantity (tool calls left, list items left, ...). *Held-out level*: a level no fit
  saw (every third interior level).
- *Arms*: unsteered, prompting, random direction, calibrated line, affine line, curve; all at matched KL.
- *Numbers*: 19/63 = 19 of 63 items; [20-42%] = 95% CI (cluster bootstrap over templates, then items) unless a card
  says otherwise.
- *Limits*: what stops the claim from generalising.

## How to add a card

1. Run the card's recompute script (`verification/<card>_<exp>.py`, stdlib only, raw files only) and compare its
   printout with the agent's report. Record the sha256 of every raw file it read.
2. Read the fixed-seed examples page of the run (`examples.html` in the run dir).
3. Write the card below, in this format, and commit it yourself.

## EXAMPLE (format only, not a result)

## C0. exp03: <one-line claim>

- **Claim**: <what the run shows, in one sentence; nothing the numbers below do not support>.
- **Setup**:
  - *Job*: `jobs/exp03_budget_gate/<id>.yaml` @ `<commit>`; run `results/exp03_budget_gate/<stamp>_<id>/`.
  - *Model*: `<key>@<revision>`, layer `<l>` (by the pre-registered rule).
  - *Items*: `<n>` items from `<k>` templates; levels `<train>` for fitting, `<held-out>` held out.
  - *Score*: <readout, e.g. stated calls left from the digit distribution>; error = |achieved - target| in levels.
  - *Control*: <random direction at matched KL; prompting arm>.
- **Result**:
  - Held-out error, line minus curve: `<diff>` levels, 90% CI [`<lo>`, `<hi>`]; SESOI `<x>` -> `<equivalent / not>`.
  - Baseline (unsteered): `<value>` [CI]. Control (random): `<value>` [CI]. Collateral KL on neutral prompts: `<value>`.
- **Limits**:
  - *Model*: one model, one run.
  - *Data*: synthetic pointer chains only; tau2-bench replay not tested.
  - *Levels*: interpolation only; the extrapolation level is reported separately.
  - *Measure*: likelihood readout; sampled generations checked at `<k>` lambda values only.
- **Checked** (Zach, YYYY-MM-DD):
  - [ ] `verification/c0_exp03.py` run, numbers match
  - [ ] raw files' sha256 recorded: `<file>`: `<sha256>`
  - [ ] all `<k>` printed examples read
