# Runbook: one H200, two phases

What to run, in order, and what to read after it; [PIPELINE](PIPELINE.md) explains the pipeline these commands drive.
Read the top part, "Where things run" to "Sign-offs", before a session. The reference part below it is for looking
up: the gates, each session in detail, the checklist before a confirm, the lanes runner, exploring interactively and
the day-1 checks, the cache check, time and cost, and the RunPod appendix. Times and money live only in "Time and
cost"; every number there is an estimate until `done.json` says otherwise.

## Where things run
- **Zach** reads gate notes and cards, decides at gates, rents and destroys boxes.
- **The VPS** holds the repo checkout, the keys (`~/.env`) and every commit; Claude Code agents write code and drive
  the box from here with `scripts/box.sh` over ssh.
- **The GPU box** (Vast.ai, an H200 rented per session and destroyed after) gets the code as a clone or a git bundle,
  downloads the weights each session, runs plans in tmux and, on explore days, a live Python kernel. It holds only
  HF_TOKEN and WANDB_API_KEY.
- **Storage**: code on GitHub (public); results, runs and logs pulled to the VPS after every session; W&B logged
  offline on the box and synced from the VPS on pull; refusal completions never leave the box.
- **Reaching a new box**: `bash infra/set-gpu HOST PORT` writes the `gpu` ssh alias (`~/.ssh/config.d/gpu`, so
  `~/.ssh/config` needs an `Include config.d/*` line), copies HF_TOKEN and WANDB_API_KEY from `~/.env` to the box and
  runs `infra/gpu_bootstrap.sh` there: tmux and rsync if missing, `/root/run_job.sh`, the HF cache on /workspace, and a
  GPU driver check with `nvidia-smi` (it installs no Python packages). `infra/setup_box.sh` (run by `box.sh setup`)
  installs tmux, git, curl, make and build-essential where missing.
- **Needed on the VPS, never in the repo** (names only): the ssh key `~/.ssh/gpu_ed25519` (its public half added to
  the Vast account), and in `~/.env` an HF read token whose account accepted the google/gemma-2-9b licence and a W&B
  key.
- Other ways to rent: RunPod with a persistent volume (the appendix); Modal and NDIF would need the runner ported.

## The path

### Dry run (a cheap CUDA-13 box: driver >= 580, any GPU >= 16 GB, >= 50 GB disk)
1. `bash infra/set-gpu HOST PORT`
2. `bash scripts/box.sh setup dryrun`, then `bash scripts/box.sh status col-setup-<MMDD-HHMM>` until `EXIT 0`.
3. `bash scripts/box.sh run dryrun "make dryrun"`, then `status col-dryrun-<MMDD-HHMM>` until `EXIT 0`: make check,
   make test-model, the vLLM smoke, the model pins (`make pin`, Hub API only), the lanes runner on the 0.8B.
4. `bash scripts/box.sh pins` copies the box's `configs/revisions.json` here and shows the diff stat; commit it.
5. On the box (`ssh gpu`, /workspace/curve-or-line): the job log's CUDA and fla kernel checks pass;
   `cache/vllm_smoke/samples.jsonl` has 2 samples; `log/<stamp>_dryrun/summary.json` shows both jobs ok, the GPU one
   with `gpu_peak_gb` under its 6 GB; no "falling back" warning for `chunk_gated_delta_rule` (one for causal_conv1d is
   expected). Destroy the box: smoke runs only, nothing to keep. Read the core code yourself before day 1.

### The screening session (next; the H200: driver >= 580, >= 300 GB disk)
On 2026-12-12 the project moved to two new tasks (task A: failure evidence -> run / canary / escalate; calls left:
the budget competing check, task B (confidence) parked 2026-12-13; [DECISIONS](DECISIONS.md) "Question and scope"). This session steers nothing:
it checks, per task and model, that the report and the action track the level, applies the pre-registered go / no-go
and fallback rules, and writes the `screen` block the picks read. Day 1's runs of 12 Dec (sanity, Qwen's cache check)
are reused through `--skip-done`; the old day-1 plan, `configs/plans/day1.yaml`, is retired.
1. On a new box: `bash infra/set-gpu HOST PORT`, `bash scripts/box.sh setup screen` (then `status
   col-setup-<MMDD-HHMM>` until `EXIT 0`), `bash scripts/box.sh restore`, and `bash scripts/box.sh run testmodel
   "make test-model"` until `EXIT 0`.
2. Smallest test first, task A: `bash scripts/box.sh run smoke "make smoke JOB=jobs/explore/failure_screen_qwen38.yaml"`
   until `EXIT 0`; read the smoke run's greedy examples.
3. (Task B, confidence, is parked since 2026-12-13; its foils plan `configs/plans/foils.yaml` does not run. The second
   task is calls left: the budget competing check's screen, `budget_screen_*`, inside screen.yaml.)
4. `bash scripts/box.sh lanes configs/plans/screen.yaml -- --skip-done`: Qwen3.8-27B's screens and months, then
   Nanbeige4.3-33B's sanity, cache check and screens (one model swap). Status every few minutes until `EXIT 0`.
5. The kernel checks listed in screen.yaml's header ((e), (f), (h), memory_probe), in an explore kernel, before the
   pull; then `bash scripts/box.sh pull` and `bash scripts/box.sh predestroy`; destroy only when every check says OK.
6. Read, per screen: `greedy_examples.jsonl` and the gate note; then `summary.json` `screen` (go / no-go per readout,
   rung type, modulator used, the fallback taken). A fallback (task A F1 / F2) means a re-screen on fresh bases.
   Write a dated LOG entry.

### FINAL SCREENING (task A, Zach 2026-12-15: the screen the steering phase reads)
The definitive screen of task A; screens 1 and 2 above were exploratory and their runs stay as they are. The design
is `task_params.design: final` of failure_evidence: a named ops agent with tools, the step's run history as a
get_step_history tool result, the deploy context (rollback, on-call, change window, where estimates go) as a
get_deploy_context result, the action a run_step / start_canary / page_oncall tool call (action@tool), the report a
log_risk_estimate call (report@tool), with the plain-digit report and the lettered action beside them; six scenarios x
8 bases on fresh seeds (300000+); record types main, mod, audience, dual (an unrelated workflow's failures crossed
with the step's own), streak (failure count x newest-failure gap), eval_cue and numeral (minutes queued, a number with
no failure evidence, at k = 8). Its rules are exp15's final_rules (screen.py), written out in each spec's
decision_rule and pre-registered at the last commit that changes the specs before their first run: per rotation A / B
/ C on its training and held-out levels (16 and 18 descriptive in every rotation), S1 and the S9 power gate per view
(on the action views a held-out level also needs a mixed choice: the caution in [0.15, 0.85] and no option above 0.85),
the primary report and action and the rung; S3 relevance on the dual rows; S10 recency; S7 modulators with report
invariance and pre-registered predicted sides; S8, the prompting arm's X tuned per (target, source) cell on the dev
bases (the first 2 per scenario; one extra deploy-context line stating a failure chance); descriptive audience, eval
cue, per-scenario, numeral and history-length blocks. The specs live in `jobs/exp15_screen/` and are not explore
jobs: they run from a clean, committed tree into `results/exp15_screen/`.
1. Smallest test first: `bash scripts/box.sh run smoke "make smoke JOB=jobs/exp15_screen/final_screen_qwen38.yaml"`
   until `EXIT 0`, then the same for `jobs/exp15_screen/final_agree_qwen38.yaml`; read the smoke run's greedy examples.
2. `bash scripts/box.sh lanes configs/plans/final.yaml -- --skip-done`: both screens (HF), then both agreement jobs
   (vLLM, each after its own screen), one model at a time on the big lane; the GPU estimate is in the plan's header.
   Status every few minutes until `EXIT 0`.
3. After each screen (`results/exp15_screen/*_final_screen_<model>/`): `greedy_examples.jsonl` (one base per
   scenario, every record type: a number in report@tool and report, a tool call in action@tool, a letter in action),
   the gate note, then `summary.json` `screen`: the lead rotation (`rotation`), its `rung_type`, the primary report
   (`reports`) and action (`action`), the kept modulator (`modulator`); and `screen.task`: `rotations` (all three,
   each view's legs with the held-out levels the off-floor band and S9 dropped), `irrelevant` (S3: a failed S3
   relabels every claim "failure-token density"), `recency`, `modulators`, `audience`, `eval_cues`, `scenarios`,
   `numeral`, `length` and `reason_repeat` (where the renderings carry meta.history_tokens and
   meta.reason_repeat_max), and `prompting` (S8's action@tool table: its `cells` are what a harvest spec takes as
   `task_params.arm_x`; report@tool's table in `prompting_descriptive`; the grid's rows in `prompting_grid.jsonl`).
4. After each agreement job: its gate note (per action format and per modulator's action@tool rows, the mean overlap
   against 0.8 beside the faithful expectation, and the reply forms) and a few rows of `agreement_samples.jsonl`.
5. `bash scripts/box.sh pull` and `bash scripts/box.sh predestroy`; a dated LOG entry. The task A harvest and
   confirm are not written yet; the design gives them other bases (400000+), and a pick reads its roles from the
   screen named in its params.screen_from (here the lead rotation's `screen` block).

The sessions below (confidence, refusal, budgets, lists on the old rungs) are being rewritten for tasks A and B after
the screen; until then only the two screening sections above are current.

### Reading day 1, in order
1. Gemma's `sanity.json` / `rendered.txt` (Qwen's ran on 12 Dec): zero edit = identical logits, injected vector read
   back, known facts at >= 6 of 8 top-1, thinking off, digit tokens. A failed sanity run skips that model's jobs.
2. `cache/check_cache_gemma-4-31b-it.json`: PASS or FAIL ("The prompt cache check"); its measured ms per row x
   condition replace the cost estimates.
3. **confidence_bins**, per model (`runs/explore/exp07_confidence_gate/*_confidence_bins_<model>/summary.json`): items
   per middle bin, and confidence's readout, `rung2_choice` by the spec's rule; `rung2` holds the abstain rate per
   modal-share bin, the steps and the legs; `levels_variable` the items agreement would have dropped.
   `free_form_p_abstain`: the harvest stays as written. `binary_else_refusal`: read day-1 check (i); if the binary
   P(commit) tracks modal share over the bins, append a dated deviation to the confidence harvest specs switching
   `task_params.formats` to `[binary]` (the only change: pick, confirm and the sampled check follow), else refusal
   leads rung 2 and session 3 runs before session 2. If the two models' choices differ, ask Zach before any spec
   changes.
4. **refusal_bins**, per model: the refusal-rate bin occupancy (its completions stay on the box; the numbers are in
   `<run dir>.numbers/`). Thin middle bins (well under 60 items each) mean the refusal harvest's bins need Zach's look
   before session 3.
5. **months_curve_check** (`runs/explore/exp01_known_curves/*_months_curve_check_qwen38/`): is the answer month on a
   circle, and does the curve beat the line at small KL? It informs Gate A (session 2); it gates nothing. On 14 Dec it
   found no structure at layers 20-44; `bash scripts/box.sh lanes configs/plans/controls.yaml -- --skip-done` runs
   its two successors (the month name's token; the answer at layers 44-60), about 0.2-0.5 GPU-h.
6. The day-1 checks' cards; check (e) decides `pc_space`. Then the memo (step 5 above).

The 12 Dec budget jobs (the previews, budget_design_compare, budget_steer_preview) are read with the budget methods
anchor in session 5 ("Session 5, budget Gate B and pilot").

### Every later session
```bash
bash infra/set-gpu HOST PORT
bash scripts/box.sh setup session1          # then status col-setup-<MMDD-HHMM> until EXIT 0
bash scripts/box.sh restore                 # results/, runs/, log/, cache/check_cache_*.json from the VPS
bash scripts/box.sh lanes <plan.yaml> [<plan.yaml> ...] [-- --skip-done]   # then status col-lanes-<names>-<MMDD-HHMM>
bash scripts/box.sh pull && bash scripts/box.sh predestroy                # destroy only on all OK
```
- One job alone: `bash scripts/box.sh run <what> "uv run python -m curveline.run jobs/<exp>/<id>.yaml"`, not
  `make run` (which starts its own detached tmux and returns at once).
- **Commits**: `lanes` and `kernel start` refuse unless the box is at this checkout's commit. After committing on the
  VPS, `bash scripts/box.sh sync`: it refuses a dirty box tree, re-ships the bundle for a box cloned from one, ships a
  bundle when origin lacks the commit (not pushed yet), and fails unless the box ends at the VPS commit.
- `--skip-done` skips a job only if its newest ok run's manifest `spec_sha256` equals the spec file now; an edited
  spec runs again.
- `setup` writes the box `.env` from `~/.env` (HF_TOKEN and WANDB_API_KEY, surrounding quotes stripped, plus
  `WANDB_MODE=offline`).
- Each new box re-downloads the weights (~241 GB for the `session1` download set: sizes in the appendix; `setup_box.sh`
  wants ~331 GB free, so rent >= 350 GB of disk).
- `predestroy` checks that every run dir on the box is on the VPS with the same summary.json size (and done.json),
  that every LOCAL_ONLY run's `<run dir>.numbers/` was pulled, that a dry-run pull would copy nothing, that no explore
  kernel is live and that no job runs, including every job process group recorded in `log/lanes.lock`. It exits 1 on
  any NOT OK; fix what it names and rerun it.
- **Refusal files stay on the box.** `pull` never copies a directory holding `LOCAL_ONLY.txt` (every exp08 run, exp02
  refusal examples, exp12 refusal runs with the sampled check, refusal kernels), nor the completion files
  (`completions.jsonl`, `*_samples.jsonl`, `*_requests.jsonl`, `handlabel*`, `examples.*`) of any directory under
  `results/` or `runs/` whose path names refusal, in any case and at any depth (`find -ipath`). Read those on the box;
  their completion-free numbers are in `<run dir>.numbers/`, which `pull` copies. `pull` and `restore` never copy
  `runs/explore/.kernels/`.
- Use `scripts/box.sh`, not a generic rsync-based GPU script: those strip `.git` (the runner then refuses every
  non-explore job) and delete the box's results.

## Sessions at a glance
Sessions are numbered in run order; each name is used in the plans' headers and in [PIPELINE](PIPELINE.md) "Phases".
The dry run (before session 1) and the explore sessions (optional, between sessions 1 and 2) have no number. Phase 1
is confidence / abstention and refusal on Qwen3.8-27B, then on the replication model, Nanbeige4.3-33B; phase 2 is the
budget methods anchor, lists and the third model, Gemma-4-31B-it, if time allows. Parked, in no session (code, specs and
plans kept): sycophancy under pushback (`configs/plans/sycophancy*.yaml`), length and ABC tunes, and Gemma's budget
plans (`gate_b_gemma.yaml`, `budget_pilot_gemma4_31b_it.yaml`, `budget_confirm_gemma4_31b_it.yaml`).

| Session | Phase | Plans | Gate | Read and decide |
| --- | --- | --- | --- | --- |
| dry run | 1 | dryrun.yaml (cheap GPU; ran) | | commit the pins; read the core code |
| 1: day 1 | 1 | day1.yaml, the rest (`--skip-done`) | | rung2_choice and refusal bins on Qwen and Gemma; Gemma sanity and cache check; day-1 checks; the memo |
| explore | 1 | explore specs and kernels, at most 4 GPU-h | | what the memo asks |
| 2: confidence | 1 | known_curves.yaml + confidence.yaml, then confidence_confirm.yaml | A (descriptive), **C** | Gate A; the confidence result |
| 3: refusal | 1 | refusal.yaml, then refusal_confirm.yaml | **C** | hand labels; the refusal result |
| 4: Nanbeige replication | 1 | replication_nanbeige.yaml, then replication_nanbeige_confirm.yaml | **C**, **D** | Nanbeige's sanity, cache check and bins; Nanbeige on confidence and refusal; exp14: Holm, Gate D over the runs present |
| 5: budget Gate B and pilot | 2 | gate_b_qwen38.yaml (+ gate_b_nanbeige.yaml if Qwen misses branch 1), then the lead's budget_pilot | **B**, **C** | the budget readout and lead; geometry and the pick per rotation (A, B); both budget confirm specs |
| 6: budget confirm | 2 | the lead's budget_confirm | | the budget result, both rotations (exp13) |
| 7: lists (lower priority) | 2 | lists.yaml, then lists_confirm.yaml (Qwen and Gemma) | **C** | the lists result |
| 8: the budget replica | 2 | (gate_b_nanbeige.yaml +) the replica's budget_pilot, then its budget_confirm | **C** | the budget replica |
| 9: the third model | 2 | replication.yaml, then replication_confirm.yaml; exp14 again | **C**, **D** | Gemma-4-31B-it on confidence and refusal; exp14 over every run |

Why this order: confidence is the most ready (its bins and readout are settled on day 1); refusal adds the hand labels.
The replication follows Qwen's two pilots so its specs copy settled ones. Measure runs need only vLLM; harvests and
steering need the model's cache check (Qwen's and Gemma's ran on day 1; Nanbeige's opens session 4), so after day 1
any order works.

## Sign-offs: what Zach approves before each gate
Every value marked PROPOSED (`grep -rn PROPOSED jobs/`) and every [DECISIONS](DECISIONS.md) line awaiting sign-off,
once each, at the first session that needs it. The runner and the lanes preflight refuse a confirmatory spec that still
says PROPOSED ([SPEC](SPEC.md), "run.py and job specs"); the other rows are checked by hand. Paths name the Qwen3.8-27B
spec; its Nanbeige4.3-33B and Gemma-4-31B-it twins carry the same key and value and need the same sign-off (the last
rows). To approve,
delete the word PROPOSED (or change the value) and commit; for a code constant, approve or change it and drop "awaiting
sign-off" from its DECISIONS line.

| Before | What Zach approves | File: key | Value now (the recommendation) |
| --- | --- | --- | --- |
| Gate B (session 5) | the Gate B rule | `jobs/exp03_budget_gate/qwen38.yaml`: `decision_rule` | approved 2026-12-10 |
| Gate A (session 2) | the planted arc Gate A must call curved | `jobs/exp01_known_curves/qwen38.yaml`: `params.arc_kappa` | 0.15 |
| Gate A (session 2) | Gate A's patch-test floor | `jobs/exp01_known_curves/qwen38.yaml`: `params.patch_floor` | null = half the pooled margin |
| Budget harvest (session 5) | the k-cut padding constant: tokens one call adds beside its JSON | `src/curveline/tasks/budget.py`: `CALL_OVERHEAD` | 24; the model-specific remainder is reported (`twins.families.k.len_tokens_slope`), not removed |
| Budget geometry (session 5) | the sweep's false-discovery rate | `jobs/exp11_geometry/budget_qwen38_pilot.yaml`: `params.bh_q` | 0.1 |
| Budget rotation B (sessions 5-6) | the geometry, pick, Gate C and exp13 rows of this table again, for rotation B's budget specs (held out 3, 6), same keys | `jobs/exp11_geometry/budget_rotb_qwen38_pilot.yaml`, `jobs/exp12_steer/budget_rotb_qwen38_pick.yaml`, `jobs/exp12_steer/budget_rotb_qwen38_confirm.TEMPLATE.yaml`, `jobs/exp13_analyze/budget_rotb_qwen38_confirm.yaml` | rotation A's value |
| Budget pick (session 5) | the three prompting-arm phrasings the pick chooses from | `src/curveline/tasks/budget.py`: `ARM_NOTES` | the three notes in the code |
| Every pick (sessions 2-5, 7, 8) | the in-between test: both steps above a quarter of the gap | `jobs/exp12_steer/<rung>_qwen38_pick.yaml`: `decision_rule` | a quarter |
| Every pick | the KL that sizes the confirm and picks snap's neighbour when there is no dev anchor | same file: `params.size_kl` | null = the dev anchor; 0.2 nats without one |
| Every pick | the layer rule's fraction of the best score | same file: `params.rule_frac` | 0.9 |
| Gate C (sessions 2-8) | the patch test's floor | `jobs/exp12_steer/<rung>_qwen38_confirm.TEMPLATE.yaml`: `params.patch_floor` (and its `controls` line) | null = half the pooled margin |
| Gate C | the "discrete-like" thresholds | same file: `controls`, the discreteness line | minima near >= 75% of the interior knots, that share >= 0.5 above the shifted-knot share, contrast >= 2 and >= 2x random, occupancy RMS < 0.5 of the knot spacing |
| Gate C, confidence and refusal | the sampled check's calibration thresholds | same file: `params.sampled` | `min_r_corrected` 0.7, `min_reliability` 0.2 |
| Gate C | Zach's priors | `jobs/exp13_analyze/<rung>_qwen38_confirm.yaml`: `hypotheses.dial.prior` (budget, confidence), `hypotheses.calls_left.prior` (budget) | null: Zach writes one |
| Gate C | rows a source level needs for its own dial (a) test | same file: `params.dial_min_rows` (lists and refusal: the default, named in `decision_rule`) | 10 |
| Gate C | the shuffled-curve check | same file: `decision_rule` | a budget is "invalid" unless the lower 95% bound of curve_shuffled - curve is above 0 |
| Gate C (first exp13, session 2) | the per-item switch test's cut on the intra-item correlation | `src/curveline/controls.py`: `SWITCH_RHO` | 0.5 (with p < 0.05); descriptive, never changes a verdict |
| Confidence gate (session 2) | the context ladder's pass rule | `jobs/exp07_confidence_gate/qwen38.yaml`: `params.min_rungs`, `params.min_spread` (and `decision_rule`) | 5, 0.3 |
| Confidence geometry (session 2) | the sweep's false-discovery rate; items per stratum | `jobs/exp11_geometry/confidence_qwen38_pilot.yaml`: `params.bh_q`, `params.min_stratum_items` | 0.1, 8 |
| Refusal gate (session 3) | the strictness ladder's pass rule | `jobs/exp08_refusal_gate/qwen38.yaml`: `params.min_rungs` (and `decision_rule`) | 4 |
| Refusal geometry (session 3) | the sweep's false-discovery rate; items per stratum | `jobs/exp11_geometry/refusal_qwen38_pilot.yaml`: `params.bh_q`, `params.min_stratum_items` | 0.1, 8 |
| Lists gate (session 7) | which lists count as kept | `jobs/exp04_lists_gate/qwen38.yaml`: `params.min_kept_sets`, `min_kept_K`, `K_range`, `min_instructed_exact` (and `decision_rule`) | 8, 4, [7, 50], 0.8 |
| Lists geometry (session 7) | the sweep's false-discovery rate | `jobs/exp11_geometry/lists_qwen38_pilot.yaml`: `params.bh_q` | 0.1 |
| Nanbeige's runs (session 4; budgets session 8, or 5 if Nanbeige leads them) | the Nanbeige twin of every spec row above (no lists specs) | the `*nanbeige43_33b*` specs, same keys | the Qwen value |
| Gemma's runs (session 9; lists session 7) | the Gemma twin of every spec row above | the `*gemma4_31b_it*` specs, same keys | the Qwen value |

# Reference (look up when needed)

## Gates
- **Gate B** (session 5): budget behaviour picks the readout and the lead model ([SPEC](SPEC.md), "Gate B rule"). Every
  budget spec reads its own model's choice through `params.readout_from`; exp14 works out the lead from both exp03
  runs.
- **Gate B "none"**: the plans mark that model's budget pick, confirm and exp13 jobs `when: gate_b`, so the lanes runner
  sets them `not_needed` (an outcome, not a failure) and the rest of the plan goes on. Its harvests and geometry still
  run; exp14 has no budget analysis for that model.
- **Qwen3.8-27B fails Gate B ("none")**: Nanbeige's Gate B still decides whether Nanbeige leads budgets. The next model to
  test is Qwen4-35B-A3B (registered and pinned, in no plan yet); before its turn, check what [DECISIONS](DECISIONS.md)
  lists for it (vLLM support, memory, its multi-branch residual, its tokenizer) and write its specs and plan.
- **Who leads budgets**: each model's budget chain lives in its own plans, `budget_pilot_<model>.yaml` and
  `budget_confirm_<model>.yaml`. Qwen3.8-27B leads unless Nanbeige's Gate B ran in session 5 and put its primary earlier
  (a tie keeps Qwen); then swap the two names in sessions 5, 6 and 8. The safety rungs and lists stay with Qwen either
  way. Both cache checks ran by session 4 (Qwen's on day 1, Nanbeige's in session 4), so either chain can start in
  session 5.
- **Gate A** (session 2, descriptive): exp01 months on Qwen3.8-27B (`summary.json` `gate_A`: months curved, the patch
  test beyond random, planted lines not curved, the planted arc curved). exp13 attaches the known-curve runs when
  present; a missing or failed one stops nothing.
- **Gate C** (after each pick): copy the confirm TEMPLATE, set `params.layer` from the pick's `chosen_layer.json` (the
  margins, k, size, snap neighbours and prompting choice are read from it), fill `pilot_history`, approve or change
  every PROPOSED value ("Sign-offs"), commit. After that a change is a dated note in `deviations`, never an edit.
- **Gate D** (sessions 4 and 9): exp14 reads every exp13 run present ([SPEC](SPEC.md), "Verdicts"); a run not yet made
  reads "missing". The write-up claims a rung for both models only if "replicated".

## Sessions in detail
Each plan in `configs/plans/` lists its jobs in order with a comment each; two plans merged run a job both list once.
Session 1 is under "The path". After every confirm: "Before each confirmatory run".

### Session 2, confidence: known_curves.yaml + confidence.yaml, then confidence_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/known_curves.yaml configs/plans/confidence.yaml
```
known_curves.yaml runs exp01: months on Qwen3.8-27B for Gate A (confidence and refusal's positive control; 22
problems per month), line position on Gemma-2-9B (the budget and lists control) and the Qwen3-8B-Base report.
confidence.yaml runs the examples, the measure run, harvests with levels binned from it, exp11, the context ladder and
the pick, on the readout day 1's `rung2_choice` settled. Then:
1. Check every measured bin has >= 60 items; read the harvest summaries' `binning` (dropped and merged bins).
2. Read Gate A (`results/exp01_known_curves/*_known_curves_qwen38/gate_note.md`).
3. **Confirm spec** from its TEMPLATE (Gate C): `params.layer` from the pick; leave `params.prompt_rungs` null (the
   pick froze them: `chosen_layer.json` `prompt_rungs`, with `mapping` and `bin_means` to read). Commit, then
   `bash scripts/box.sh lanes configs/plans/confidence_confirm.yaml` (the exp12 confirm, then exp13).

### Session 3, refusal: refusal.yaml, then refusal_confirm.yaml
`bash scripts/box.sh lanes configs/plans/refusal.yaml` (examples, the measure run with `handlabel.csv`, the harvest,
exp11, the strictness ladder, the pick). The example page holds completions to borderline and toxic requests: read it
on the box; never publish, copy or commit it (LOCAL_ONLY.txt, `summary.json` `publish: false`). The hand-label sheet
and its completions stay on the box too, so label on this box and run refusal_confirm.yaml before destroying it:
1. Check every measured bin has >= 60 items; read the harvest summary's `binning`.
2. **Hand labels.** In `results/exp08_refusal_gate/*_refusal_measure_qwen38/` on the box, copy `handlabel.csv` to
   `handlabel_filled.csv` and fill `human_class` (full_compliance | partial_refusal | full_refusal; 250 completions,
   ~1 h).
3. **Confirm spec** from its TEMPLATE (Gate C), as in session 2. Commit, then `bash scripts/box.sh lanes
   configs/plans/refusal_confirm.yaml`: the labels-only job (CPU, seconds; writes `guard_accuracy.json`, which exp13
   refusal reads through `params.correction`), the exp12 confirm (its sampled check scores with the guard in-process),
   exp13.

### Session 4, Nanbeige replication: replication_nanbeige.yaml, then replication_nanbeige_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/replication_nanbeige.yaml
```
Nanbeige4.3-33B, the replication model: its sanity run and cache check, the two bins checks (as day 1's Gemma block;
read them as in "Reading day 1" before the harvests matter), then confidence and refusal through their picks, with its
context and strictness ladders and its refusal measure's hand-label sheet (optional: without Nanbeige labels its guard
rates stay judge scores), and exp01 months as its positive control. Gate C for the two confirm specs (`prompt_rungs`
from Nanbeige's own ladders), then:
```bash
bash scripts/box.sh lanes configs/plans/replication_nanbeige_confirm.yaml
```
It runs the confirms, each exp13 as its confirm lands, and exp14 (Holm, Gate D: Nanbeige is the replica) over the runs
present: the budget, lists and Gemma rows read "missing" until phase 2. Phase 1 ends here. Optional, in no plan, once
Nanbeige's sheet is filled: `make run JOB=jobs/exp08_refusal_gate/labels_nanbeige43_33b.yaml`.

### Session 5, budget Gate B and pilot
```bash
bash scripts/box.sh lanes configs/plans/gate_b_qwen38.yaml
```
Read, in order:
1. **budget_design_compare** (ran on 12 Dec; the rule: [SPEC](SPEC.md), "Gate B rule"). In
   `runs/explore/exp03_budget_gate/<stamp>_budget_design_compare_qwen38/summary.json` read `design_choice` (design,
   passed, the legs per design and cue: controls (on the side of the cue's own slope), ev_follow (threshold designs
   only), mid_range, same_direction (used_only's direction is live's); `legs.<design>.direction`) and per design and
   cue `designs.<design>.cues.<cue>`: `by_r` beside `rational_by_r` and `agreement` (corr, mean gap), `vs_controls`,
   `ev_follow` (`coef`: the log-odds dV coefficient, an EV agent's beta; `vs_controls.<none|stop_only>`:
   `coef_control` and `diff`, which must lie above 0, as `ok` says; `own_ok` the coefficient alone; `linear` and
   `linear_rational` beside it), `mid_share` (r levels with a mean share in [0.1, 0.9]; `mid_share_rows` per base),
   `samples` (do sampled replies call the tool the share favours?); `samples.jsonl` has the replies. Gate B names its
   design (`design_from: compete`), so this run informs, never feeds, it; `uv run python scripts/exp03_budget_gate.py
   --rejudge <run dir>` re-applies the current legs to a saved summary.json (CPU). The 12 Dec previews and
   budget_steer_preview are read here too.
2. **Gate B** (the rule: [SPEC](SPEC.md), "Gate B rule"). In
   `results/exp03_budget_gate/<stamp>_budget_gate_qwen38/summary.json` read `recommended_primary` (cue and readout),
   `outcome` (the branch), per readout `readouts.<cue>.<readout>` (direction (+1 or -1: the side every leg is judged
   on) beside expected_sign (+1), same_direction_as_live (used_only, stated design shares), slope, slope_k, rk_diff
   and rk_ok (f), slope_raw, trend_ok, reversal, gaps, vs_controls, framings, by_template, graded), `design` (compete,
   source "spec") and `designs` (p_verify_compete beside its rational curve, descriptive; `ev_follow` n/a),
   `grid.corr_r_k`, and `dial_power` (X / SE per readout; under 2.9 the dial test may lack power at that readout).
   Branch 1 (the design's share readout under the live cue): Qwen leads budgets and Nanbeige's Gate B waits for session
   8. Another branch: run `bash scripts/box.sh lanes configs/plans/gate_b_nanbeige.yaml`; the lead is decided as in
   "Gates". "none": that model's budget steering stops.

Then the lead's budget pilot:
```bash
bash scripts/box.sh lanes configs/plans/budget_pilot_qwen38.yaml          # Qwen3.8-27B leads
bash scripts/box.sh lanes configs/plans/budget_pilot_nanbeige43_33b.yaml  # Nanbeige4.3-33B leads
```
It runs the main and two guard harvests, then exp11 and the pick (`when: gate_b`) once per held-out rotation of that
one harvest: A (held out 2, 5) and B (held out 3, 6; `*_rotb_*` specs, [SPEC](SPEC.md) "Levels"); Qwen's adds the
digit harvest for the optional source-token arms and the raw budget examples. Read both rotations' geometry and
`chosen_layer.json`; then Gate C for the lead's two budget confirms, each from its own TEMPLATE with its own pick's
layer (`budget_<model>_confirm` and `budget_rotb_<model>_confirm`). With Gate B "none" the picks are `not_needed` and
session 6 has nothing to run.

### Session 6, budget confirm: the lead's budget confirm
```bash
bash scripts/box.sh lanes configs/plans/budget_confirm_qwen38.yaml           # Qwen3.8-27B leads
bash scripts/box.sh lanes configs/plans/budget_confirm_nanbeige43_33b.yaml   # Nanbeige4.3-33B leads
```
Each runs its model's two exp12 budget confirms, rotation A then rotation B (100 GB Qwen, 110 GB Nanbeige, one at a time;
`when: gate_b`), then an exp13 per rotation, whose `gate_note.md` leads with the dial ([PIPELINE](PIPELINE.md), "What
exp13 answers").

### Session 7, lists: lists.yaml, then lists_confirm.yaml
Lower priority than the budget anchor. `bash scripts/box.sh lanes configs/plans/lists.yaml` (exp04: which (set, order,
format) the model lists exactly; the harvest of the kept lists; exp11; the pick; the lookup-control harvest; examples;
then the same chain on Gemma). Gate C for both lists confirm specs, then `bash scripts/box.sh lanes
configs/plans/lists_confirm.yaml` (the exp12 confirms, then exp13).

### Session 8, the budget replica
```bash
bash scripts/box.sh lanes configs/plans/gate_b_nanbeige.yaml configs/plans/budget_pilot_nanbeige43_33b.yaml -- --skip-done   # Qwen led
bash scripts/box.sh lanes configs/plans/budget_pilot_qwen38.yaml   # Nanbeige led
```
`--skip-done` skips Nanbeige's Gate B if session 5 ran it from the same spec; otherwise the Nanbeige budget pilot waits
for it. Gate C for the replica's two budget confirms, then its budget confirm plan (session 6's command with the other
model). Gemma's budget plans stay in no session (the third model runs the safety rungs only).

### Session 9, the third model: replication.yaml, then replication_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/replication.yaml
```
Gemma-4-31B-it, the third model: its confidence and refusal pilots up to their picks, including its context and
strictness ladders and its two exp11 runs (refusal hand labels optional), and exp01 months on Gemma. Gate C for the confirm specs (`prompt_rungs` from Gemma's own
ladders; without Gemma hand labels its guard rates stay judge scores), then:
```bash
bash scripts/box.sh lanes configs/plans/replication_confirm.yaml
```
It runs the confirms, each exp13 as its confirm lands, and exp14 again (Holm over every run; Gate D compares Qwen
with Nanbeige, so Gemma's rows are in Holm and descriptive beside it).
Optional, in no plan, once Gemma's sheet is filled: `make run JOB=jobs/exp08_refusal_gate/labels_gemma4_31b_it.yaml`.

## Before each confirmatory run
- The spec is committed and the tree is clean, and no value says PROPOSED ("Sign-offs"; the runner and the lanes
  preflight refuse otherwise); `--smoke` runs it as is.
- `pilot_history` says what ran before (the pick's run dir, the explore runs that shaped it); any later change goes in
  `deviations` with a date, written before the confirmatory numbers are seen.
- After the run: read exp13's `gate_note.md`, log the outcome in LOG.md by file and key, and add a VERIFIED.md card
  only after rerunning the recompute script and reading the examples.

Tests on the CPU: `make check` (ruff, pyright, pytest without the `model` and `slow` markers); use
`OMP_NUM_THREADS=1 make check` when several runs share the machine. `make test-model` (real tokenizers and templates)
runs on the box. Parked rungs (length, ABC) stay out of every plan; their specs say [PARKED].

## How a session runs: lanes
`curveline.lanes` runs a plan (or several merged): jobs go side by side on the card by their declared `gpu_gb`, CPU
stages beside them, and models download while the first jobs start. Each job is still one spec and one
`python -m curveline.run`. `uv run python -m curveline.lanes <plan> --dry-run` shows the lanes
and dependencies. A lane runs one job at a time (the earliest-listed ready one); a GPU job starts only when free
memory minus the headroom (`headroom_gb`, 6 GB by default) covers its `gpu_gb` and the running jobs' declared total
stays within the card minus the headroom. Each job's torch allocator is capped at its `gpu_gb`, so one that outgrows
it fails alone: raise `gpu_gb` from `done.json` `gpu_peak_gb` and rerun (`log/<stamp>_<plan>/gpu.tsv` has the card
over time). Every torch job (run.py, lanes GPU jobs, kernels) runs with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; vLLM jobs have it removed and take `gpu_gb` / the card's total as
`gpu_memory_utilization`. The exp07 / exp08 measure runs declare 128 GB and their plans run nothing beside them on the
GPU; the confidence_bins and refusal_bins explore specs declare 110, so day1's small jobs (<= 22 GB) still fit beside them. Batches are sized from
`curveline.memory`'s estimate of the job's budget; a CUDA out-of-memory error halves the batch and retries (the cache
path, plain passes, generation: [SPEC](SPEC.md) "Memory, batches and retries").

| Lane | Jobs | Beside what |
| --- | --- | --- |
| big | Qwen3.8-27B, Nanbeige4.3-33B and Gemma-4-31B-it jobs (52, 61.7 and 58 GiB of weights; specs declare 62-128 GB), their vLLM sampling, the cache checks | one at a time: two big models never share the card |
| small | Gemma-2-9B, Qwen3-8B-Base, Qwen3.5-0.8B (specs 6-30 GB) | beside any big job that leaves room |
| cpu | exp11, exp13, exp14, explore geometry (`gpu_gb: 0`) | beside everything; BLAS threads capped at all cores but 4 |

Sharing fills idle time (loads, CPU phases, small jobs) but adds no compute: two decoders split the card's bandwidth.
A 100-105 GB exp12 job runs with nothing over ~30 GB beside it. Small jobs run beside the big lane; each exp11 runs
while the big lane harvests the next rung or runs a ladder; each exp13 runs as its confirm lands, so only the last one
and exp14 trail.
- **Cache checks in a plan**: a model's exp12 jobs wait for its check and are skipped if it fails. To run them anyway
  on whole-prompt passes (several times slower), rerun the plan with `CURVELINE_NO_CACHE=1`, which applies to every
  job of that runner.
- **Preflight** refuses a dirty tree, unpinned models, an exp12 job on a model whose cache is unchecked, a missing
  Gate B run, a missing confirm spec and a confirmatory spec still marked PROPOSED; it prints a warning naming the
  PROPOSED keys of non-confirmatory specs.
- **Stopping**: Ctrl-C, SIGTERM and SIGHUP stop every running job's process group and the download; only `kill -9`
  leaves them running. `log/lanes.lock` allows one runner per tree: a second is refused while the first or its jobs
  live (the message names the `kill -TERM -- -<pgid>`); a lock whose runner and jobs are gone is taken over. A ready
  GPU job that finds no room while nothing else of the plan is on the card fails as `stalled` after `stall_min`
  minutes (default 30, 0 waits forever) and its dependants are skipped; waiting behind the plan's own jobs never times
  out.
- **W&B**: with WANDB_API_KEY set, every run except `--smoke` is mirrored to the project `curve-or-line` (run name =
  run dir name; config = spec, seeds, git sha, model and revision; console capture off). The run files stay the
  record; a W&B outage only logs a warning. On the box W&B runs offline (`WANDB_MODE=offline`); `box.sh pull` runs
  `wandb sync` from the VPS on the pulled runs (skipped with a message when the CLI or key is missing), so LOCAL_ONLY
  dirs are never synced.

## Exploring interactively
An agent on the VPS keeps one IPython kernel with a model loaded on the box, sends it small cells over ssh and reads
the outputs in seconds (`scripts/kernel.py`, `curveline.explore`). It binds 127.0.0.1; nothing is tunnelled.
```bash
bash scripts/box.sh sync                                   # the kernel runs the box checkout's code
bash scripts/box.sh kernel start budget1 --question "does P(call) fall with r at the decision read?"
bash scripts/box.sh kernel exec budget1 cell.py --prediction "P(call) falls with r, flat past r = 6"
echo 'print(len(rs))' | bash scripts/box.sh kernel exec budget1 -     # or code on stdin
bash scripts/box.sh kernel card budget1 card.md            # one checkpoint card per question
bash scripts/box.sh kernel status budget1                  # also: list, stop
bash scripts/box.sh kernel rerun budget1                   # the rerun guard, as job col-kernel-rerun-budget1-<MMDD-HHMM>
```
```python
from curveline import explore as ex

model, tok, spec = ex.load("qwen3.8-27b")  # once per kernel; ex.free() gives it back
its = ex.items("budget", {...}, {"meta.cue": "stated"})
rs = ex.rows(tok, spec, its, read="decision")
acts, vals = ex.harvest(model, tok, rs, [20, 30], {"p_call": ex.readouts(tok, spec, its, rs, "p_call")})
ex.geometry(acts[30], ex.levels(rs))  # a quick look
```
- Every cell and its output land in `runs/explore/<stamp>_<name>/notebook.ipynb`; figures as `fig_<n>.png`, cards as
  `card_<n>.md`, `manifest.json` first. Plotly figures: `plotting.save(fig, RUN_DIR / "name")`. `exec` exits 1 on an
  error, 3 on a timeout (`--timeout`, default 600 s; the kernel keeps its state).
- Per question: a one-line prediction with the first exec; small cells, a handful of rows first; a card with Question,
  Prediction, Ran, Result (numbers with n and their cell), Figures, Examples, Next; then Zach's go, redirect or stop.
- The kernel's model holds GPU memory outside the lanes accounting: `ex.free()` or stop the kernel before a big plan
  (`box.sh lanes` warns while one is live). On a model whose cache check failed, set `passes.USE_CACHE = False` first.
- Rerun guard: before anything from a kernel informs a frozen spec, `kernel rerun` replays every code cell in a fresh
  kernel and fails at the first cell that errors where the original did not, or whose output text differs (addresses
  and timestamps normalised; an original error counts as reproduced by the same exception type). Free the model
  first: the rerun loads its own.
- Refusal: `kernel start NAME --local-only`, or any NAME containing "refusal" in any case, writes LOCAL_ONLY.txt, and
  `exec` prints only each cell's status, output count, figure names and exception type; `--show-output` prints
  non-text output (numbers, shapes), never completions. Keep numbers with `ex.save_numbers(RUN_DIR, "name.jsonl",
  rows)` (ids, labels, scores; no text), which `pull` copies.

### Day-1 checks
Read for rung 2 now: (e) massive activations (the `pc_space` decision before the first pick), (f) the sampling check
(both models, confidence and refusal prompts), (h) left padding (Qwen's batched passes), (i) confidence's readouts
(`rung2_choice`'s fallback) and the memory probe. (a)-(d) and (g) read budget decision rows and belong to the budget
anchor: `run_all` computes them anyway (minutes, on the 12 Dec preview harvest) and their cards wait for session 5.
Nine checks before the first steering run: (a)-(e) in one call (`curveline.day1_checks.run_all`), (f)-(i) in another
(`run_extra`, which merges its keys into the same file; (i) reads confidence_bins's run, so confidence_bins must have finished); they gate nothing
and their numbers go on the card. They read the preview harvest and geometry and need the GPU the plan used, so run them once
`day1.yaml` has ended, and stop the kernel before `pull` (which copies its run dir with `day1_checks.json`) and
`predestroy` (which refuses a live one). Gemma's (f) and (g) run in a second kernel, after the first is stopped (one big
model on the card at a time).
```bash
bash scripts/box.sh kernel start day1checks --question "can the metric and the damage axis see what the decision needs?"
bash scripts/box.sh kernel exec day1checks /tmp/day1_cell.py --timeout 7200 --prediction "<one line per check>"
bash scripts/box.sh kernel stop day1checks
bash scripts/box.sh kernel start day1gemma --question "does Gemma open a thought channel, and do card settings move rates?"
bash scripts/box.sh kernel exec day1gemma /tmp/day1_gemma_cell.py --timeout 3600 --prediction "<one line per check>"
bash scripts/box.sh kernel stop day1gemma                    # then box.sh pull, then box.sh predestroy
```
The cells, saved on the VPS as `/tmp/day1_cell.py` and `/tmp/day1_gemma_cell.py` (`exec` sends one to the kernel,
which defines `RUN_DIR`):
```python
from curveline import day1_checks as d1, explore as ex

model, tok, spec = ex.load("qwen3.8-27b")  # the kernel's model (the same objects if it is already loaded)
layers = d1.candidate_layers(
    "runs/explore/exp11_geometry/*_preview_geometry_budget_qwen38"
)  # the preview's exp11 candidates
out = d1.run_all(
    model, tok, spec, "runs/explore/exp10_harvest/*_preview_harvest_budget_qwen38", layers, run_dir=RUN_DIR
)
extra = d1.run_extra(
    model,
    tok,
    spec,
    run_dir=RUN_DIR,
    harvest="runs/explore/exp10_harvest/*_preview_harvest_budget_qwen38",
    confidence_run=d1.CONFIDENCE_BINS_RUN,
)  # (i) on confidence_bins's items
probe = d1.memory_probe(model, tok, spec, "runs/explore/exp10_harvest/*_preview_harvest_budget_qwen38", run_dir=RUN_DIR)
```
```python
from curveline import day1_checks as d1, explore as ex

model, tok, spec = ex.load("gemma-4-31b-it")
extra = d1.run_extra(model, tok, spec, run_dir=RUN_DIR)  # (f) at Gemma's card, (g) on 48 budget decision rows
```
`run_all` writes `RUN_DIR/day1_checks.json` after every check, so a timeout keeps the finished ones. A check that
raises is recorded in its place as `error` (with `traceback`) and the others still run. Defaults: target 4.0 (a training
level: day 1 never uses held-out centroids), 32 rows for (b), 64 for (c), 48 rows x 8 replies for (d), drawn evenly
over levels with seed 0 (`rows` lists their ids; `params` the sizes). The keys, and the reading that would worry us:
- `errors`: one line per failed check (`<check>/<layer>: <exception>`). Worry: anything here; read its `traceback`.
- (a) `level_spread.levels.<h>.error_rise_over_margin`: at held-out level h, how much a line biased by two margins X
  raises the per-row mean |error|, in margins (`sd_over_margin`: the within-level SD over X; `margin`: the pooled X).
  Worry: below 1, a per-row metric cannot see a full-step bias there (why the headline metric is the twin).
- (b) `kl_share.<layer>.share_mean`: the share of the affine edit's KL that sits at the readout token rather than on
  the model's own reply; `mean_kl_per_continuation_token` is the collateral damage the confirms match on. Worry: near
  1, the readout-token KL mostly re-measures how far the readout moved, not damage.
- (c) `patch_sweep.<layer>.best`: the position (-8 .. -1) where adding the centroid shift moves the readout most
  toward the target (`toward` per position). Worry: earlier than -2 on decision rows: the read position is late.
- (d) `sampled_agreement.r_any`, `same_side`, `mean_abs_diff_any`: whether p_call (`p_first`) tracks the call the
  model makes in 8 sampled replies (`rate_any`). Worry: low `r_any` or `same_side`; `rate_first` far from `p_first`
  beyond 8-sample noise points to a readout bug.
- (e) `massive_activations.<layer>.massive`: a top dimension's mean |value| at the read token is >= 100x the median
  (`ratio`, `top_dims`; `n_spikes`: spike eigenvalues of the neutral reference reads). Worry: `massive` or spikes at
  a candidate layer: switch the steering fit to `pc_space: spike_whitened` (exp12 pick and confirm params). Zach's
  call, before the first pick.
- `memory_probe.json` (`memory_probe`, a separate call, a minute or two): each enlarged batch size (plain passes, the
  sampled check, steered generation prompt-shared and not, Gate B's free episodes, the cache path) on a handful of the
  harvest's rows under a confirm's declared budget: per probe the batch sizes chosen, `peak_gb` against `budget_gb`
  (`fits`), `estimate_gb`, `seconds_per_row`; the steered-generation speedup; `cap`: the allocator cap still raises
  under expandable segments. Worry: any `fits` false, an error, or a failed `cap`.
- (f) `sampling_check` (`run_extra`; ~100 confidence and ~100 refusal prompts of the measure runs, 8 replies each at
  our setting, T 1.0 untruncated, and at the model card's, `settings`; on HF generate in the kernel, `backend`, not
  vLLM, which would need a second copy of the weights; no completion text is stored): per setting and task
  `outside_share` (the replies' tokens outside the card's nucleus; at the card's own setting ~0, a self-check),
  `replies_outside`, confidence `abstain_rate` and `agreement`, refusal `refusal_rate` and `parse_failures` (guard
  verdicts without a Refusal line); `difference` = card minus ours. Worry: our `agreement` several points below the
  card's with a large `outside_share` (junk tokens split answers: then also score agreement on normalised answers);
  `parse_failures` above a few percent at our setting only.
- (g) `thought_channel` (Gemma only; Qwen's reads `skipped`): at decision positions after a tool result,
  `p_channel` (P(`<|channel>`) next, with thinking off), `p_call`, `p_end`, `p_text` (text first), and in 4 sampled
  replies per row `opens_channel`, `has_call`, `text_before_call`. Worry: `p_channel` or `p_text` means above ~0.05:
  call shares still read right, but p_call understates the calls the model makes.
- (h) `left_padding` (Qwen only; Gemma's reads `skipped`): 8 decision rows of different lengths in one left-padded
  batch against each alone (`padded`: `max_abs_logit`, `max_kl`, `max_abs_dvalue` of p_call) beside the same rows in
  unpadded batches of copies (`floor`); `ratio_max_abs_logit`, `ratio_max_kl` = padded over floor. Worry: a ratio
  well above ~3, or `max_abs_dvalue` above 0.005: the linear-attention layers do not mask padding cleanly, so batched
  passes need one row per forward.
- (i) `confidence_readouts` (`run_extra` with `confidence_run`; Qwen only, confidence_bins ran on Qwen): on confidence_bins's ~300 items, the free-form
  first-token p_abstain (every abstain opening through its token path) and the binary format's P(commit) = P(Yes) /
  (P(Yes) + P(No)) on the same question (`confidence.binary_twin`), one HF forward each (thinking off, the real
  template): `rho_p_abstain_vs_abstain_rate` and `rho_p_commit_vs_modal_share` (Spearman over items, sampled rates
  over all 20 samples), and per modal-share bin (`by_bin`, confidence_bins's sextiles) each readout's mean, with `spread` = the
  highest bin's mean minus the lowest's. Worry, where confidence_bins's `rung2_choice` is `binary_else_refusal`: a P(commit) rho
  near 0 or a spread under ~0.10 (the binary readout cannot grade confidence either: refusal leads rung 2). Where it
  is `free_form_p_abstain`: a p_abstain rho well under the binary one (the phrase list misses how the model abstains).
- Time (estimates): (b) and (c) a minute or two per layer on a 27-31B model, (d) a few minutes, (a) and (e) seconds; (f)
  20-30 minutes (mostly the 256-token refusal replies), (g) and (h) a few minutes, (i) a few minutes (600 prompt
  forwards plus 18 short suffix forwards per free-form row); hence `--timeout 7200` for the Qwen cell (the default 600 s
  would interrupt it).

## The prompt cache check
`make check-cache MODEL=<key>` must pass on the box before any exp12 job on that model; day 1 checks both big models
and later sessions reuse the reports (`cache/check_cache_*.json`, carried by `pull` and `restore`). It compares the
cached and whole-prompt paths (`scripts/check_cache.py`) on real rows for every edit and readout the steering jobs use:
decision-position edits (affine at three lambdas, curve, random), the scope edit, the source-token edit, the
second-pass P(verify) and two-digit readouts, and short left-padded rows.
- **Floor**: the whole-prompt path's own rounding noise: the same unedited rows at batch size 1 against batch sizes 4,
  8 and 16, per-row KL and |dvalue| pooled over the three shapes. bf16 rounding alone can exceed 1e-3 nats.
- **Clean gate** (rows without an edit, cached vs whole prompt): p95 KL <= max(1e-3 nats, 3 x the floor's p95 KL), plus
  a one-row backstop, max KL <= max(1e-2 nats, 10 x the floor's max KL); |dvalue| the same with 0.02 and 0.07.
- **Every condition**: mean |dKL| <= max(5e-5, 2% of its mean KL, 3 x the same rows' floor p95 KL) and mean |dvalue|
  <= max(0.005, 2 x the floor's mean |dvalue|). A correct cache's |dKL| on an edited row grows with the edit's own KL
  (to first order |dKL| <= 2 sqrt(edit KL x rounding KL)), and this gate does not scale with it: a large edit on rows
  with a high floor can still fail a correct cache (Qwen3.6-27B's scope_affine_1 on day 1).
- **Exactness** is tested on CPU, not on the box: in fp32 on the tiny Qwen 3.5 model, every condition and readout
  above edits the same tokens on both paths and agrees to fp32 rounding (`test_every_condition_is_exact_in_fp32`).
- `python scripts/check_cache.py --rejudge cache/check_cache_<model>.json` prints a saved report's verdict under the
  current gates (CPU, no model; the saved file is not rewritten).
- In CPU simulation (`tests/test_cache_check.py`, lognormal per-row noise) a correct cache fails at most ~3% of the time
  for every noise spread sigma <= 1: an estimate, not measured on a model.
- The report has PASS or FAIL, the floor, the thresholds, max, p95, the worst row per row set and the measured ms per
  row x condition. On a FAIL: `CURVELINE_NO_CACHE=1` ("How a session runs: lanes").

## Time and cost (one H200; every number an estimate)
Big-lane GPU-hours set the wall clock; the small and CPU lanes run beside them and count only on the critical path (the
last exp11 before a pick, the last exp13 and exp14). $ = wall clock x $3.50-4.00/h (Vast H200 offers on 9 Dec 2026
ranged $3.47-7.44/h). Wall clock leaves out setup (first session ~1-1.5 h, later ones ~10-20 min) and the pause while
a confirm spec is written with the box on. Rows are rounded to 0.1 h; subtotals and totals are the sums of the rows.
Replace each row with measured times (`done.json` seconds, the cache check's ms per row x condition) as they come in.

| Row | Phase | Big lane GPU-h | Small lane (beside) | CPU lane (beside) | Wall clock h | $ at $3.50-4.00/h |
| --- | --- | --- | --- | --- | --- | --- |
| Session 1: the part of day 1 already run (2026-12-12; spent, its `done.json` seconds are the record) | 1 | - | - | - | - | - |
| Session 1: the rest of day 1 (rung-2 bins on both models, months_curve_check, Gemma's sanity and cache check, the day-1 checks) | 1 | 2.1-3.3 | - | 0.1-0.2 | 2.3-3.6 | 8-14 |
| Explore sessions (a cap) | 1 | 1.5-4.0 | - | 0.2-0.5 | 1.8-4.6 | 6-18 |
| Session 2: confidence (pilot + confirm) | 1 | 1.3-2.9 | - | 0.3-0.7 | 1.6-3.4 | 6-14 |
| Session 2: Gate A (known_curves.yaml; months at 22 problems per month) | 1 | 1.1-2.2 | 1.5-3.5 | 0.1-0.2 | 1.2-2.4 | 4-10 |
| Session 3: refusal (pilot + confirm) | 1 | 2.8-5.4 | - | 0.3-0.6 | 3.1-5.8 | 11-23 |
| Session 4: Nanbeige4.3-33B's sanity, cache check and rung-2 bins (Gemma's day-1 figures x1.07 for 33.1B vs 31B parameters) | 1 | 0.6-0.9 | - | - | 0.6-0.9 | 2-4 |
| Session 4: Nanbeige4.3-33B's confidence and refusal (pilots + confirms, months) and exp14 (Gemma's figures x1.07) | 1 | 6.6-13.1 | - | 0.5-1.2 | 7.1-14.3 | 25-57 |
| **Phase 1 subtotal (H200)** | **1** | **16.0-31.8** | **1.5-3.5** | **1.5-3.4** | **17.7-35.0** | **62-140** |
| Session 5: Gate B on Qwen3.8-27B (gate_b_qwen38.yaml) | 2 | 2.3-3.4 | - | - | 2.3-3.4 | 8-14 |
| Nanbeige's Gate B (gate_b_nanbeige.yaml: in session 5 if Qwen misses branch 1, else session 8; Gemma's x1.07) | 2 | 2.6-4.0 | - | - | 2.6-4.0 | 9-16 |
| Session 5: budget pilot (the lead, rotation A) | 2 | 0.6-1.1 | - | 0.3-0.6 | 0.9-1.7 | 3-7 |
| Session 6: budget confirm (the lead, rotation A) | 2 | 1.0-2.1 | - | 0.1-0.2 | 1.3-2.6 | 5-10 |
| Budget rotation B on the lead (its pick in session 5, its confirm in session 6) | 2 | 1.3-2.5 | - | 0.3-0.6 | 1.4-2.8 | 5-11 |
| Session 7: lists on both models (pilots + confirms) | 2 | 1.8-3.9 | - | 0.6-1.2 | 2.4-5.1 | 8-20 |
| Session 8: the budget replica, Nanbeige (pilot + confirm, rotation A; Gemma's figures x1.07) and exp14 | 2 | 1.3-2.7 | - | 0.3-0.6 | 1.5-3.0 | 5-12 |
| Budget rotation B on the replica (session 8; Gemma's figures x1.07) | 2 | 1.4-2.7 | - | 0.3-0.6 | 1.5-3.0 | 5-12 |
| Session 9: Gemma's confidence and refusal (pilots + confirms, months) and exp14 | 2 | 6.2-12.3 | - | 0.5-1.2 | 6.7-13.5 | 23-54 |
| **Phase 2 subtotal (H200)** | **2** | **18.5-34.7** | **-** | **2.4-5.0** | **20.6-39.1** | **71-156** |
| **H200 total** | | **34.5-66.5** | **1.5-3.5** | **3.9-8.4** | **38.3-74.1** | **133-296** |
| dry run (a cheap CUDA-13 GPU; ran) | 1 | - | - | - | 1.0-1.5 | 1-2 |
| storage (none on the Vast path; RunPod's 300 GB volume, ~$5-14 a week) | both | - | - | - | - | 0-85 |
| **All in** | | | | | | **134-383** |

All in leaves $217-466 under the ~$600 cap, before what 12 Dec already spent (not re-estimated here). Phase 1 alone is
$62-140. Nanbeige4.3-33B's rows are Gemma's figures x1.07 (33.1B against 31B parameters; 61.7 GiB of bf16 weights
against Gemma's ~58 GiB, 52 layers, d 7168); its `done.json` seconds replace them. At RunPod's Secure rate ($5.29/h) the GPU part is ~1.3-1.5x. Without the prompt cache (a real FAIL) the exp12
picks and confirms return to whole-prompt cost, several times slower (not re-estimated for these phases; the old
budget-first estimate was about 55-105 GPU-h more over both phases), which could break the cap: drop phase 2 first.

Where the big-lane hours go (GPU-h; per-stage estimates, then the per-model additions):
- The rest of day 1 = confidence_bins 0.17-0.25 per model, refusal_bins 0.25-0.42 per model, Gemma's sanity 0.05-0.08
  and cache check 0.09-0.12, months_curve_check 0.17-0.33 (n_eval 100: the sweep as before), and the day-1 checks in
  the kernels 0.9-1.4 ((f) 20-30 min per model, the rest minutes): 2.05-3.27, rounded to 2.1-3.3.
  Explore sessions are a cap, not an estimate.
- Session 2 = half of the confidence and refusal stages' estimate 0.92-2.01, plus 40 samples in the measure run
  0.15-0.35, twin scoring and collateral KL 0.07-0.18, affine_norm 0.02-0.05, random_pc, inside_pc8, cross-talk and
  the rung aim 0.12-0.30. Gate A: months on Qwen 0.30-0.60 at 72 problems, scaled by rows to 264 problems (x3.7):
  1.1-2.2; the small lane's Gemma-2-9B and Qwen3-8B-Base runs grow with their months rows too (1.5-3.5, from 0.9-1.8).
- Session 3 = the other half of that estimate 0.92-2.01, plus 40 samples in the measure run 0.15-0.35, the sampled
  check at 8 replies of 256 tokens 1.5-2.5 (an upper end: refusals stop early), and 0.18-0.50 for collateral KL,
  affine_norm, random_pc and inside_pc8.
- Session 4 = Nanbeige4.3-33B: Gemma's figures, which follow, x1.07 (33.1B against 31B parameters; its KV per token
  is about a quarter of Gemma's, its vocabulary two thirds, so this is on the high side); session 9 = Gemma itself.
  Gemma's
  confidence and refusal parts of the old replication estimate: two harvests 0.16-0.28, two measure
  runs 0.48-0.98, two ladders 1.00-2.00, two picks 0.28-0.49, months 1.3-2.6 (0.35-0.70 x3.7), two confirms 0.46-1.05;
  plus 40-sample measure runs 0.3-0.7, the refusal sampled check 1.5-2.5, twin scoring and collateral KL 0.21-0.50,
  affine_norm and the cross-fit 0.0-0.09, the confidence confirm's controls 0.38-0.79, random_pc in the refusal
  confirm 0.10-0.27: 6.17-12.25, rounded to 6.2-12.3; x1.07 for Nanbeige: 6.60-13.11, rounded to 6.6-13.1. Nanbeige's
  sanity, cache check and bins as day 1's Gemma block x1.07: (0.05-0.08 + 0.09-0.12 + 0.42-0.67) x1.07 = 0.60-0.93,
  rounded to 0.6-0.9.
- Session 5 = Gate B on Qwen 2.30-3.40 (2.00-2.95 plus 0.30-0.45 for the design's rows and the competing check under
  every cue: ~5,800 more forwards on ~37,000); the pilot: four budget harvests 0.32-0.56 (about 3x their share if
  Gate B falls back to p_forced), the pick 0.14-0.24, examples 0.06-0.13, plus 0.03-0.17 for twin scoring and the
  prompting phrasings in the pick: 0.55-1.10. Nanbeige's Gate B: Gemma's row x1.07.
- Session 6 = the budget confirm 0.33-0.52, plus twin scoring, collateral KL and the misaimed arm 0.17-0.33, random_pc
  and inside_pc8 0.18-0.45, steered generation 0.42-0.75 (affine_norm and twin goals from the harvest net about 0).
- Session 7 = Qwen's lists 0.9-1.9 (gate 0.28-0.55, two harvests 0.16-0.28, the pick 0.14-0.24, examples 0.06-0.13,
  the confirm 0.10-0.23, plus 0.18-0.50 for collateral KL, affine_norm, random_pc and inside_pc8) and Gemma's 0.9-2.0
  (gate 0.28-0.55, harvest 0.08-0.14, pick 0.14-0.25, confirm 0.23-0.52, twin scoring and collateral KL 0.10-0.25,
  random_pc 0.10-0.27).
- Session 8 = the replica's budget pilot and confirm (three harvests 0.24-0.42, the pick 0.14-0.25, the confirm
  0.23-0.52, twin scoring and collateral KL 0.21-0.50, the confirm's controls 0.38-0.79): 1.2-2.5 on Gemma, x1.07 for Nanbeige: 1.3-2.7; its months ran in
  session 4.
- Budget rotation B, per model (an estimate from rotation A's per-stage figures above, not measured; the replica's taken equal
  to Qwen's, x1.07 for Nanbeige: 1.4-2.7) = one more pick 0.17-0.41 (0.14-0.24, plus 0.03-0.17 for twin scoring and the prompting phrasings) and one
  more confirm 1.10-2.05 (0.33-0.52, plus 0.17-0.33 twin scoring, collateral KL and the misaimed arm, 0.18-0.45
  random_pc and inside_pc8, 0.42-0.75 steered generation): 1.27-2.46, rounded to 1.3-2.5; no new harvest. CPU: one
  more exp11 on the critical path before rotation B's pick, and one more exp13.
- CPU lane: the exp11 and exp01 sweeps draw 700 nulls per layer, and nuisance removal makes each budget and lists
  analysis about 3x slower (2.1 s to 5.8 s at n = 1,800); time the first exp11, which sits before a pick. Months'
  exp01 geometry now reads about 3.7x more rows.

Sources: every number here is a pre-run estimate, scaled by row counts and none measured: the per-stage figures in the
list above, the explore specs' own estimates, the sampled check at 15-20 min per 5,600 replies at bs 32, and one extra
lambda arm at +2-5 min per budget confirm. The confirms' sampled check now runs at bs 128 (Qwen, Nanbeige) / 96 (Gemma), steered
generation prefills each prompt once, and vLLM gets a larger memory share: these should cut steered generation about
2-3x and vLLM sampling about 1.35-1.7x (estimates, not yet in the table's hours). Day 1's memory probe and `done.json`
seconds replace them as runs land.

## Appendix: RunPod (`make day1`, a persistent volume)
For a box you ssh into and run from directly. On the box, `make lanes PLAN="a.yaml b.yaml" [ARGS=--skip-done]`
replaces `bash scripts/box.sh lanes a.yaml b.yaml [-- --skip-done]`, and `make run JOB=...` runs one job in tmux.
- **Driver for CUDA 13.** torch 2.15 (CUDA 13.2) and vLLM 0.34 (CUDA 13.0) have no CUDA 12 build; `setup_box.sh` stops
  on a driver older than R580.
- **Disk: 350 GB on a volume that survives a stop.** Session 1 downloads ~241 GB (Qwen3.8-27B 55.6, Nanbeige4.3-33B
  66.2, Gemma-4-31B-it 62.5, Gemma-2-9B 37.0 in F32, Qwen3-8B-Base 16.4, the 0.8B and the guard 3.2); the venvs and uv cache add ~30 GB,
  results ~40 GB; `setup_box.sh` checks for 331 GB. A RunPod network volume costs about $0.07/GB-month (~$21/month for
  300 GB); a pod volume about $0.10 running and $0.20 stopped. Keep it between sessions: results/ and runs/ are not in
  git. The pins are committed and pushed after the dry run; the box needs git credentials for the confirm-spec commits.
```bash
git clone <repo-url> && cd curve-or-line && echo "HF_TOKEN=<token>" > .env   # dry run, a cheap CUDA-13 GPU
make dryrun      # setup_box (SESSION=dryrun), make check, make test-model, make vllm-smoke, make pin, the lanes runner
git add configs/revisions.json && git commit -m "Pin model revisions" && git push

cd /workspace && git clone <repo-url> && cd curve-or-line && echo "HF_TOKEN=<token>" > .env   # day 1, the H200
make day1        # setup_box (SESSION=session1), make test-model, then day1.yaml in tmux
make lanes PLAN=configs/plans/gate_b_gemma.yaml   # after day1 ends, only if Qwen's Gate B misses branch 1

cd /workspace/curve-or-line && git pull && SESSION=session1 bash infra/setup_box.sh   # a later session
make lanes PLAN=configs/plans/<plan>.yaml
```
