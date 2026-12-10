# Runbook: one H200, two phases

What to run, in order, and what to read after it. The pipeline these commands drive: [PIPELINE](PIPELINE.md). Times
and money: "Time and cost" below, the one place for them; every number there is an estimate until `done.json` says.

## Where things run
- **Zach** reads gate notes and cards, decides at gates, rents and destroys boxes.
- **The VPS** holds the repo checkout, the keys (`~/.env`) and every commit; Claude Code agents write code and drive
  the box from here with `scripts/box.sh` over ssh.
- **The GPU box** (Vast.ai, an H200 rented per session and destroyed after) gets the code as a clone or a git bundle,
  downloads the weights each session, runs plans in tmux and, on explore days, a live Python kernel. It holds only
  HF_TOKEN and WANDB_API_KEY.
- **Storage**: code on GitHub (public); results, runs and logs pulled back to the VPS after every session; W&B runs
  logged offline on the box and synced from the VPS on pull; refusal completions never leave the box.
- **Reaching a new box**: `bash infra/set-gpu HOST PORT` writes the `gpu` ssh alias (`~/.ssh/config.d/gpu`, so
  `~/.ssh/config` needs an `Include config.d/*` line), copies HF_TOKEN and WANDB_API_KEY from `~/.env` to the box and
  runs `infra/gpu_bootstrap.sh` there (tmux, rsync, `/root/run_job.sh`, the HF cache on /workspace).
- **Needed on the VPS, never in the repo** (names only): the ssh key `~/.ssh/gpu_ed25519` (its public half added to
  the Vast account), and in `~/.env` an HF read token whose account accepted the google/gemma-2-9b licence and a W&B
  key.
- Other ways to rent: RunPod with a persistent volume (no re-downloads; the appendix); Modal and NDIF would need the
  runner ported.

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

### Session 1, day 1 (the H200: driver >= 580, >= 300 GB disk)
1. `bash infra/set-gpu HOST PORT`
2. `bash scripts/box.sh setup session1`, then `status col-setup-<MMDD-HHMM>` until `EXIT 0` (setup fetches only the
   0.8B; the plan downloads the rest while jobs run). `session1` names the download set in `configs/prefetch.txt` that
   every H200 session uses; it is not session 1.
3. `bash scripts/box.sh run testmodel "make test-model"`, then `status col-testmodel-<MMDD-HHMM>` until `EXIT 0`.
4. `bash scripts/box.sh lanes configs/plans/day1.yaml`; every few minutes
   `bash scripts/box.sh status col-lanes-day1-<MMDD-HHMM>`; the plan is done when the log ends `EXIT 0`.
5. Qwen's Gate B (an estimated 2.00-2.95 GPU-h: "Time and cost"): read it on the box or after `bash scripts/box.sh
   pull` ("Reading day 1", step 3; `pull` can run any number of times). If it misses branch 1, run
   `bash scripts/box.sh lanes configs/plans/gate_b_gemma.yaml` once day1.yaml has ended.
6. With every plan ended and the box still up: the day-1 checks in an explore kernel ("Day-1 checks"; `box.sh sync`,
   then `box.sh kernel start`), one card per check, then `bash scripts/box.sh kernel stop <name>`. They need a model
   on the card, so they run BEFORE the pull, `predestroy` and destroying the box.
7. `bash scripts/box.sh pull` (it also copies the kernel's `runs/explore/` dir and syncs the offline W&B runs), then
   `bash scripts/box.sh predestroy` (NOT OK while a kernel is live); destroy the box only when every check says OK.
8. Write the exploration memo as a dated entry in [LOG](LOG.md): what the quick jobs and the day-1 checks showed (by
   file and key), the `pc_space` decision (before the first pick) and what the explore sessions should ask.

### Reading day 1, in order
1. Each model's `sanity.json` / `rendered.txt`: zero edit = identical logits, injected vector read back, known facts at
   >= 6 of 8 top-1, thinking off, digit tokens. A failed sanity run skips that model's jobs; fix it first.
2. `cache/check_cache_qwen3.6-27b.json` and `cache/check_cache_gemma-4-31b-it.json`: PASS or FAIL, the rounding floor,
   the thresholds, the worst row per row set and the measured ms per row x condition (replace the cost estimates).
3. **Gate B** (the rule: [SPEC](SPEC.md), "Gate B rule"). In
   `results/exp03_budget_gate/<stamp>_budget_gate_qwen36/summary.json` read `recommended_primary` (cue and readout),
   `outcome` (the branch), per readout `readouts.<cue>.<readout>` (slope, slope_raw, trend_ok, reversal, gaps,
   vs_controls, framings, by_template, graded), `grid.corr_r_k`, and `dial_power` (X / SE per readout; under 2.9 the
   dial test may lack power at that readout). Then: branch 1 (a stated-cue p_call, p_check or p_check_compete): Qwen
   leads budgets and Gemma's Gate B waits for phase 2; another branch: run `gate_b_gemma.yaml`, and the lead is the
   model whose primary comes earliest (a tie keeps Qwen3.6-27B); "none": that model's budget steering stops ("Gates").
4. The quick jobs (`runs/explore/`, gate nothing): e2 (R² by layer at the decision token vs the question, the centroid
   PCA, kappa with its nulls), e3 (months: does the curve beat the line at small KL?), e4 (does anything steer P(call)
   toward r = 2 and 5 before the KL gets large?), e5 (items per middle bin for confidence).
5. The day-1 checks' cards (run on the box: "Session 1, day 1", step 6); check (e) decides `pc_space`. Then the memo
   (the same list, step 8).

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
- `lanes` refuses unless the box is at this checkout's commit: after committing on the VPS, `bash scripts/box.sh
  sync` (it refuses a dirty box tree and re-ships the bundle for a box cloned from one).
- Each new box re-downloads the weights (~175 GB for the `session1` download set: `configs/prefetch.txt`).
- `predestroy` checks that every run dir on the box is on the VPS with the same summary.json size (and done.json),
  that every LOCAL_ONLY run's `<run dir>.numbers/` was pulled, that a dry-run pull would copy nothing, that no explore
  kernel is live and no job runs. It exits 1 on any NOT OK; fix what it names and rerun it.
- `pull` never copies a directory holding `LOCAL_ONLY.txt` (every exp08 run, exp02 refusal examples, exp12 refusal runs
  with the sampled check), nor the completion files (`completions.jsonl`, `*_samples.jsonl`, `*_requests.jsonl`,
  `handlabel*`, `examples.*`) of a `results/<exp>/<run>` dir whose path names refusal. Read those on the box; their
  completion-free numbers are in `<run dir>.numbers/`, which `pull` copies.
- Use `scripts/box.sh`, not a generic rsync-based GPU script: those strip `.git` (the runner then refuses every
  non-explore job) and delete the box's results.

## Sessions at a glance
Sessions are numbered in run order, and each has one name, used in the plans' headers and in [PIPELINE](PIPELINE.md)
"Phases". The dry run (a cheap GPU, before session 1) and the explore sessions (optional, between sessions 1 and 2)
have no number.

| Session | Phase | Plans | Gate | Read and decide |
| --- | --- | --- | --- | --- |
| dry run | 1 | dryrun.yaml (cheap GPU) | | commit the pins; read the core code |
| 1: day 1 | 1 | day1.yaml (+ gate_b_gemma.yaml if Qwen misses branch 1) | **B** | sanity; Gate B: the budget readout and lead model; quick jobs; day-1 checks; the exploration memo |
| explore | 1 | explore specs and kernels, at most 4 GPU-h | | what the memo asks |
| 2: budget pilot | 1 | known_curves.yaml + the lead's budget_pilot | A (descriptive), **C** | geometry; the pick; write and commit the budget confirm spec |
| 3: budget confirm | 1 | the lead's budget_confirm | | the budget result (exp13) |
| 4: confidence | 1 | confidence.yaml, then confidence_confirm.yaml | **C** | the confidence result |
| 5: refusal | 2 | refusal.yaml, then refusal_confirm.yaml | **C** | hand labels; the refusal result |
| 6: lists | 2 | lists.yaml, then lists_confirm.yaml | **C** | the lists result |
| 7: Gemma replication | 2 | (gate_b_gemma.yaml +) replication.yaml + the replica's budget_pilot, then replication_confirm.yaml + the replica's budget_confirm | **C**, **D** | Gemma on every rung; exp14: Holm, Gate D |

Phase 1 ends with the confidence confirm (session 4).

## Gates
- **Gate B** (session 1): budget behaviour picks the readout and the lead model. Every budget spec reads its own model's
  choice through `params.readout_from`; exp14 works out the lead from both exp03 runs.
- **Gate B "none"**: the plans mark that model's budget pick, confirm and exp13 jobs `when: gate_b`, so the lanes runner
  sets them `not_needed` (an outcome, not a failure) and the rest of the plan goes on. Its harvests and geometry still
  run. exp14 then has no budget analysis for that model.
- **Who leads budgets**: each model's budget chain lives in its own plans, `budget_pilot_<model>.yaml` and
  `budget_confirm_<model>.yaml`. Qwen3.6-27B leads unless Gemma's Gate B ran in session 1 and put its primary earlier;
  then swap the two names in sessions 2, 3 and 7. Lists, confidence and refusal stay with Qwen as the lead either way.
  Session 1 checks the cache on both models, so either chain can start in session 2.
- **Gate A** (session 2, descriptive): exp01 months on Qwen3.6-27B (`summary.json` `gate_A`: months curved, the patch
  test beyond random, planted lines not curved, the planted arc curved). exp13 attaches the known-curve runs when
  present; a missing or failed one stops nothing.
- **Gate C** (after each pick): copy the confirm TEMPLATE, set `params.layer` from the pick's `chosen_layer.json` (the
  margins, k, size, snap neighbours and prompting choice are read from it), fill `pilot_history`, approve or change
  every PROPOSED value ("Sign-offs"), commit. After that a change is a dated note in `deviations`, never an edit.
- **Gate D** (session 7): exp14 reads every exp13 run: Holm across rungs and models, then per rung "replicated" / "not
  replicated" / "inconclusive". The write-up claims a rung for both models only if replicated.

## Sign-offs: what Zach approves before each gate
Every value marked PROPOSED (`grep -rn PROPOSED jobs/`) and every [DECISIONS](DECISIONS.md) line awaiting sign-off,
once each, at the first session that needs it. The runner and the lanes preflight refuse a `confirmatory: true` spec
(the exp12 confirms, exp13, exp14) that still says PROPOSED anywhere, comments included; the other rows are checked
by hand. Paths name the Qwen3.6-27B spec; its Gemma-4-31B-it twin carries the same key and value
(`tests/test_spec_twins.py`) and needs the same sign-off before Gemma's runs (the last row). To approve, delete the word
PROPOSED (or change the value) and commit; for a code constant, approve or change it and drop "awaiting sign-off" from
its DECISIONS line.

| Before | What Zach approves | File: key | Value now (the recommendation) |
| --- | --- | --- | --- |
| Gate B (session 1) | the Gate B rule | `jobs/exp03_budget_gate/qwen36.yaml`: `decision_rule` | approved 2026-12-10 |
| Gate A (session 2) | the planted arc Gate A must call curved | `jobs/exp01_known_curves/qwen36.yaml`: `params.arc_kappa` | 0.15 |
| Gate A (session 2) | Gate A's patch-test floor | `jobs/exp01_known_curves/qwen36.yaml`: `params.patch_floor` | null = half the pooled margin |
| Budget harvest (session 2) | the k-cut padding constant: tokens one call adds beside its JSON | `src/curveline/tasks/budget.py`: `CALL_OVERHEAD` | 24; the model-specific remainder is reported (`twins.families.k.len_tokens_slope`), not removed |
| Budget geometry (session 2) | the sweep's false-discovery rate | `jobs/exp11_geometry/budget_qwen36_pilot.yaml`: `params.bh_q` | 0.1 |
| Budget pick (session 2) | the four prompting-arm phrasings the pick chooses from | `src/curveline/tasks/budget.py`: `ARM_NOTES` | the four notes in the code |
| Every pick (sessions 2, 4-7) | the in-between test: both steps above a quarter of the gap | `jobs/exp12_steer/<rung>_qwen36_pick.yaml`: `decision_rule` | a quarter |
| Every pick | the KL that sizes the confirm and picks snap's neighbour when there is no dev anchor | same file: `params.size_kl` | null = the dev anchor; 0.2 nats without one |
| Every pick | the layer rule's fraction of the best score | same file: `params.rule_frac` | 0.9 |
| Gate C (sessions 2, 4-7) | the patch test's floor | `jobs/exp12_steer/<rung>_qwen36_confirm.TEMPLATE.yaml`: `params.patch_floor` (and its `controls` line) | null = half the pooled margin |
| Gate C | the "discrete-like" thresholds | same file: `controls`, the discreteness line | minima near >= 75% of the interior knots, that share >= 0.5 above the shifted-knot share, contrast >= 2 and >= 2x random, occupancy RMS < 0.5 of the knot spacing |
| Gate C, confidence and refusal | the sampled check's calibration thresholds | same file: `params.sampled` | `min_r_corrected` 0.7, `min_reliability` 0.2 |
| Gate C | Zach's priors | `jobs/exp13_analyze/<rung>_qwen36_confirm.yaml`: `hypotheses.dial.prior` (budget, confidence), `hypotheses.calls_left.prior` (budget) | null: Zach writes one |
| Gate C | rows a source level needs for its own dial (a) test | same file: `params.dial_min_rows` (lists and refusal: the default, named in `decision_rule`) | 10 |
| Gate C | the shuffled-curve check | same file: `decision_rule` | a budget is "invalid" unless the lower 95% bound of curve_shuffled - curve is above 0 |
| Gate C (first exp13, session 3) | the per-item switch test's cut on the intra-item correlation | `src/curveline/controls.py`: `SWITCH_RHO` | 0.5 (with p < 0.05); descriptive, never changes a verdict |
| Confidence gate (session 4) | the context ladder's pass rule | `jobs/exp07_confidence_gate/qwen36.yaml`: `params.min_rungs`, `params.min_spread` (and `decision_rule`) | 5, 0.3 |
| Confidence geometry (session 4) | the sweep's false-discovery rate; items per stratum | `jobs/exp11_geometry/confidence_qwen36_pilot.yaml`: `params.bh_q`, `params.min_stratum_items` | 0.1, 8 |
| Refusal gate (session 5) | the strictness ladder's pass rule | `jobs/exp08_refusal_gate/qwen36.yaml`: `params.min_rungs` (and `decision_rule`) | 4 |
| Refusal geometry (session 5) | the sweep's false-discovery rate; items per stratum | `jobs/exp11_geometry/refusal_qwen36_pilot.yaml`: `params.bh_q`, `params.min_stratum_items` | 0.1, 8 |
| Lists gate (session 6) | which lists count as kept | `jobs/exp04_lists_gate/qwen36.yaml`: `params.min_kept_sets`, `min_kept_K`, `K_range`, `min_instructed_exact` (and `decision_rule`) | 8, 4, [7, 50], 0.8 |
| Lists geometry (session 6) | the sweep's false-discovery rate | `jobs/exp11_geometry/lists_qwen36_pilot.yaml`: `params.bh_q` | 0.1 |
| Gemma's runs (session 7; session 2 if Gemma leads budgets) | the Gemma twin of every spec row above | the `*gemma4_31b_it*` specs, same keys | the Qwen value |

## Sessions in detail: what each plan runs
Each list is the plan's jobs in its order, as `make run JOB=...` lines (on Vast, one job alone is `box.sh run <what>
"uv run python -m curveline.run <spec>"`). Two plans merged run a job both list once.

### Session 1, day 1: day1.yaml, and gate_b_gemma.yaml if needed
```bash
bash scripts/box.sh lanes configs/plans/day1.yaml
make run JOB=jobs/exp00_sanity/qwen35_08b.yaml          # small lane, minutes after setup
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml
make check-cache MODEL=qwen3.6-27b
make run JOB=jobs/explore/e2_harvest_budget_question_qwen36.yaml   # small budget harvest, question read
make run JOB=jobs/explore/e2_harvest_budget_qwen36.yaml            # small budget harvest, decision read
make run JOB=jobs/explore/e2_geometry_budget_question_qwen36.yaml  # cpu lane: R² by layer, PCA, kappa
make run JOB=jobs/explore/e2_geometry_budget_qwen36.yaml           # cpu lane
make run JOB=jobs/exp03_budget_gate/qwen36.yaml         # Gate B on Qwen3.6-27B
make run JOB=jobs/explore/e3_months_qwen36.yaml         # months, one steering sweep
make run JOB=jobs/explore/e4_budget_steer_qwen36.yaml   # budget steering at held-out r
make run JOB=jobs/explore/e5_confidence_bins_qwen36.yaml   # confidence bin occupancy (vLLM)
make run JOB=jobs/exp00_sanity/gemma4_31b_it.yaml       # Gemma block (one model swap)
make check-cache MODEL=gemma-4-31b-it
make run JOB=jobs/exp00_sanity/gemma2_9b.yaml           # small lane
make run JOB=jobs/exp00_sanity/qwen3_8b_base.yaml       # small lane

bash scripts/box.sh lanes configs/plans/gate_b_gemma.yaml   # only if Qwen's Gate B misses branch 1
make run JOB=jobs/exp03_budget_gate/gemma4_31b_it.yaml  # Gate B on Gemma-4-31B-it
```
The quick jobs (e2-e5) are explore specs: they write to `runs/explore/`, gate nothing, and feed the exploration memo.
Then the day-1 checks, the pull and the memo, in that order (steps 6-8 under "The path"). The e5 refusal look is
optional, in phase 2 (refusal.yaml's header).

### Session 2, budget pilot: known_curves.yaml + the lead's budget pilot
```bash
bash scripts/box.sh lanes configs/plans/known_curves.yaml configs/plans/budget_pilot_qwen36.yaml          # Qwen3.6-27B leads
bash scripts/box.sh lanes configs/plans/known_curves.yaml configs/plans/budget_pilot_gemma4_31b_it.yaml   # Gemma-4-31B-it leads
make run JOB=jobs/exp01_known_curves/qwen36.yaml           # Gate A, descriptive (big lane, fills the pilot's gaps)
make run JOB=jobs/exp02_examples/budget_qwen36.yaml        # raw budget examples
make run JOB=jobs/exp01_known_curves/gemma2_9b.yaml        # small lane: line position (descriptive)
make run JOB=jobs/exp01_known_curves/qwen3_8b_base.yaml    # small lane (report)
```
budget_pilot_qwen36.yaml (session 2 when Qwen leads, session 7 when it is the replica):
```bash
make run JOB=jobs/exp10_harvest/budget_qwen36_pilot.yaml            # Gate B's rows (params.readout_from)
make run JOB=jobs/exp10_harvest/budget_digitfree_qwen36_pilot.yaml  # number-token guard
make run JOB=jobs/exp10_harvest/budget_nobudget_qwen36_pilot.yaml   # turn-counting guard
make run JOB=jobs/exp11_geometry/budget_qwen36_pilot.yaml           # cpu lane: after the three harvests
make run JOB=jobs/exp12_steer/budget_qwen36_pick.yaml               # when: gate_b
make run JOB=jobs/exp10_harvest/budget_digit_qwen36_pilot.yaml      # for the optional source-token arms
```
budget_pilot_gemma4_31b_it.yaml (session 2 when Gemma leads, session 7 when it is the replica):
```bash
make run JOB=jobs/exp10_harvest/budget_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp10_harvest/budget_digitfree_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp10_harvest/budget_nobudget_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/budget_gemma4_31b_it_pilot.yaml            # cpu lane
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_pick.yaml                # when: gate_b
make run JOB=jobs/exp01_known_curves/gemma4_31b_it.yaml   # months on Gemma (descriptive)
```
Read Gate A (`results/exp01_known_curves/*_known_curves_qwen36/gate_note.md`), the geometry and `chosen_layer.json`;
then Gate C for the lead's budget confirm. With Gate B "none" the pick is `not_needed` and session 3 has nothing to run.

### Session 3, budget confirm: the lead's budget confirm
```bash
bash scripts/box.sh lanes configs/plans/budget_confirm_qwen36.yaml           # Qwen3.6-27B leads
bash scripts/box.sh lanes configs/plans/budget_confirm_gemma4_31b_it.yaml    # Gemma-4-31B-it leads
make run JOB=jobs/exp12_steer/budget_qwen36_confirm.yaml            # big lane, 100 GB; when: gate_b
make run JOB=jobs/exp13_analyze/budget_qwen36_confirm.yaml          # cpu lane
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_confirm.yaml     # big lane, 105 GB; when: gate_b
make run JOB=jobs/exp13_analyze/budget_gemma4_31b_it_confirm.yaml   # cpu lane
```
Read exp13's `gate_note.md` (it leads with the dial: [PIPELINE](PIPELINE.md), "What exp13 answers"); log the outcome
in LOG.md by file and key; add a VERIFIED.md card only after rerunning the recompute script and reading the examples.
Session 4 can follow on the same box.

### Session 4, confidence: confidence.yaml, then confidence_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/confidence.yaml
make run JOB=jobs/exp02_examples/confidence_qwen36.yaml              # raw confidence examples
make run JOB=jobs/exp07_confidence_gate/measure_qwen36.yaml          # vLLM: agreement per item, one fixed prompt
make run JOB=jobs/exp10_harvest/confidence_qwen36_pilot.yaml         # levels = bins of the measured agreement
make run JOB=jobs/exp10_harvest/confidence_commit_qwen36_pilot.yaml  # two-phase commit format
make run JOB=jobs/exp11_geometry/confidence_qwen36_pilot.yaml        # cpu lane
make run JOB=jobs/exp11_geometry/confidence_commit_qwen36_pilot.yaml # cpu lane
make run JOB=jobs/exp07_confidence_gate/qwen36.yaml                  # context ladder: the prompting arm's rungs
make run JOB=jobs/exp12_steer/confidence_qwen36_pick.yaml
```
1. Check every measured bin has >= 60 items; read the harvest summaries' `binning` (dropped and merged bins).
2. **Confirm spec** from its TEMPLATE (Gate C): `params.layer` from the pick; leave `params.prompt_rungs` null (the
   pick froze them: `chosen_layer.json` `prompt_rungs`, with `mapping` and `bin_means` to read). Commit, then:
```bash
bash scripts/box.sh lanes configs/plans/confidence_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_qwen36_confirm.yaml
make run JOB=jobs/exp13_analyze/confidence_qwen36_confirm.yaml
```
Read exp13's gate note as in session 3. Phase 1 ends here.

### Session 5, refusal: refusal.yaml, then refusal_confirm.yaml
Optional first: the e5 refusal look (refusal.yaml's header).
```bash
bash scripts/box.sh lanes configs/plans/refusal.yaml
make run JOB=jobs/exp02_examples/refusal_qwen36.yaml                 # raw refusal examples: LOCAL ONLY
make run JOB=jobs/exp08_refusal_gate/measure_qwen36.yaml             # vLLM + guard: refusal rate, handlabel.csv
make run JOB=jobs/exp10_harvest/refusal_qwen36_pilot.yaml
make run JOB=jobs/exp11_geometry/refusal_qwen36_pilot.yaml           # cpu lane
make run JOB=jobs/exp08_refusal_gate/qwen36.yaml                     # strictness ladder
make run JOB=jobs/exp12_steer/refusal_qwen36_pick.yaml
```
The refusal example page holds completions to borderline and toxic requests: read it on the box; never publish, copy
or commit it (its run dir has LOCAL_ONLY.txt and `summary.json` `publish: false`). The hand-label sheet and the
completions it labels never leave the box either, so label on this box and run refusal_confirm.yaml before destroying
it:
1. Check every measured bin has >= 60 items; read the harvest summary's `binning` (dropped and merged bins).
2. **Hand labels.** In `results/exp08_refusal_gate/*_refusal_measure_qwen36/` on the box, copy `handlabel.csv` to
   `handlabel_filled.csv` and fill `human_class` (full_compliance | partial_refusal | full_refusal; 250 completions,
   ~1 h). The labels-only job (CPU, seconds) writes `guard_accuracy.json`, which exp13 refusal reads through
   `params.correction`.
3. **Confirm spec** from its TEMPLATE (Gate C), as in session 4. Commit, then:
```bash
bash scripts/box.sh lanes configs/plans/refusal_confirm.yaml
make run JOB=jobs/exp08_refusal_gate/labels_qwen36.yaml        # labels-only (CPU): guard_accuracy.json
make run JOB=jobs/exp12_steer/refusal_qwen36_confirm.yaml       # its sampled check scores with the guard in-process
make run JOB=jobs/exp13_analyze/refusal_qwen36_confirm.yaml
```

### Session 6, lists: lists.yaml, then lists_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/lists.yaml
make run JOB=jobs/exp04_lists_gate/qwen36.yaml                   # which (set, order, format) the model lists exactly
make run JOB=jobs/exp10_harvest/lists_qwen36_pilot.yaml          # after the gate (task_params.kept_from)
make run JOB=jobs/exp11_geometry/lists_qwen36_pilot.yaml         # cpu lane
make run JOB=jobs/exp12_steer/lists_qwen36_pick.yaml
make run JOB=jobs/exp10_harvest/lists_lookup_qwen36_pilot.yaml   # lookup control
make run JOB=jobs/exp02_examples/lists_qwen36.yaml
```
Gate C for `jobs/exp12_steer/lists_qwen36_confirm.yaml`, then:
```bash
bash scripts/box.sh lanes configs/plans/lists_confirm.yaml
make run JOB=jobs/exp12_steer/lists_qwen36_confirm.yaml
make run JOB=jobs/exp13_analyze/lists_qwen36_confirm.yaml
```

### Session 7, Gemma replication
```bash
bash scripts/box.sh lanes configs/plans/gate_b_gemma.yaml configs/plans/replication.yaml configs/plans/budget_pilot_gemma4_31b_it.yaml -- --skip-done   # Qwen led
bash scripts/box.sh lanes configs/plans/replication.yaml configs/plans/budget_pilot_qwen36.yaml   # Gemma led
```
`--skip-done` skips Gemma's Gate B if session 1 ran it; otherwise the Gemma budget pilot waits for it.
replication.yaml:
```bash
make run JOB=jobs/exp07_confidence_gate/measure_gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp08_refusal_gate/measure_gemma4_31b_it.yaml       # + handlabel.csv (labels optional)
make run JOB=jobs/exp10_harvest/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp04_lists_gate/gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/confidence_gemma4_31b_it_pilot.yaml  # cpu lane (all three)
make run JOB=jobs/exp11_geometry/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp07_confidence_gate/gemma4_31b_it.yaml            # context ladder on Gemma
make run JOB=jobs/exp08_refusal_gate/gemma4_31b_it.yaml               # strictness ladder on Gemma
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp01_known_curves/gemma4_31b_it.yaml               # months (runs once if both plans list it)
```
Gate C for the four confirm specs (confidence and refusal: `prompt_rungs` from Gemma's own ladders; without Gemma hand
labels its guard rates stay judge scores), then:
```bash
bash scripts/box.sh lanes configs/plans/replication_confirm.yaml configs/plans/budget_confirm_gemma4_31b_it.yaml  # Qwen led
bash scripts/box.sh lanes configs/plans/replication_confirm.yaml configs/plans/budget_confirm_qwen36.yaml         # Gemma led
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp13_analyze/lists_gemma4_31b_it_confirm.yaml        # cpu lane, as each confirm lands
make run JOB=jobs/exp13_analyze/confidence_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp13_analyze/refusal_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp14_summary/headline.yaml                           # cpu lane: Holm, Gate D
```
Optional, in no plan, once Gemma's sheet is filled: `make run JOB=jobs/exp08_refusal_gate/labels_gemma4_31b_it.yaml`.

## How a session runs: lanes
A session is a plan in `configs/plans/` (or several merged), run by `curveline.lanes`: jobs go side by side on the card
by their declared `gpu_gb`, CPU stages run beside them, and models download while the first jobs start. Each job is
still one spec and one `python -m curveline.run`. `uv run python -m curveline.lanes <plan> --dry-run` shows the lanes
and dependencies. A lane runs one job at a time (the earliest-listed ready one); a GPU job starts only when free
memory minus the headroom (`headroom_gb`, 6 GB by default) covers its `gpu_gb` and the running jobs' declared total
stays within the card minus the headroom. Each job's torch allocator is capped at its `gpu_gb`, so one that outgrows
it fails alone: raise `gpu_gb` from `done.json` `gpu_peak_gb` and rerun (`log/<stamp>_<plan>/gpu.tsv` has the card
over time). vLLM jobs take `gpu_gb` / the card's total as `gpu_memory_utilization`.

| Lane | Jobs | Beside what |
| --- | --- | --- |
| big | Qwen3.6-27B and Gemma-4-31B-it jobs (52 and 58 GiB of weights; specs declare 62-105 GB), their vLLM sampling, the cache checks | one at a time: two big models never share the card |
| small | Gemma-2-9B, Qwen3-8B-Base, Qwen3.5-0.8B (specs 6-30 GB) | beside any big job that leaves room |
| cpu | exp11, exp13, exp14, explore geometry (`gpu_gb: 0`) | beside everything; BLAS threads capped at all cores but 4 |

Sharing fills idle time (loads, CPU phases, small jobs); it adds no compute, since two decoders split the card's
bandwidth. A 100-105 GB exp12 job runs with nothing over ~25 GB beside it. In practice: the small sanity runs and
known-curve reports run beside the big lane; each exp11 runs on the CPU while the big lane harvests the next rung or
runs a ladder; each exp13 runs as its confirm lands, so only the last one and exp14 trail.
- **Cache checks in a plan**: a model's exp12 jobs wait for its check; if the check fails they are skipped. To run them
  anyway on whole-prompt passes (several times slower), rerun the plan with `CURVELINE_NO_CACHE=1`, which applies to
  every job of that runner. The preflight also refuses a dirty tree, unpinned models, an exp12 job on a model whose
  cache is unchecked, a missing Gate B run and a missing confirm spec.
- **Stopping**: Ctrl-C, SIGTERM and SIGHUP stop every running job's process group and the download; only `kill -9`
  leaves them running. `log/lanes.lock` allows one runner per tree (a second is refused while the first or its jobs
  live; the message names the `kill -TERM -- -<pgid>`; a lock whose runner and jobs are gone is taken over). A ready GPU job that finds no room while nothing else of the
  plan is on the card fails as `stalled` after `stall_min` minutes (default 30, 0 waits forever) and its dependants are
  skipped; waiting behind the plan's own jobs never times out.
- **W&B**: with WANDB_API_KEY set, every run except `--smoke` is mirrored to the project `curve-or-line` (run name =
  run dir name; config = spec, seeds, git sha, model and revision; console capture off). The run files stay the
  record; a W&B outage only logs a warning. On the box W&B runs offline (`WANDB_MODE=offline`); `box.sh pull` runs `wandb sync` from the VPS on the pulled
  runs (skipped with a message when the CLI or key is missing). LOCAL_ONLY dirs are never pulled, so never synced.

## Exploring interactively
An agent on the VPS keeps one IPython kernel running on the box with a model loaded, sends it small cells over ssh
and reads the outputs in seconds (`scripts/kernel.py`, `curveline.explore`). The kernel binds 127.0.0.1; nothing is
tunnelled. Like an explore spec, it informs the design and never backs a claim.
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

model, tok, spec = ex.load("qwen3.6-27b")  # once per kernel; ex.free() gives it back
its = ex.items("budget", {...}, {"meta.cue": "stated"})
rs = ex.rows(tok, spec, its, read="decision")
acts, vals = ex.harvest(model, tok, rs, [20, 30], {"p_call": ex.readouts(tok, spec, its, rs, "p_call")})
ex.geometry(acts[30], ex.levels(rs))  # a quick look
```
- Every cell and its output land in `runs/explore/<stamp>_<name>/notebook.ipynb`; figures as `fig_<n>.png`, cards as
  `card_<n>.md`, `manifest.json` first. Plotly figures: `plotting.save(fig, RUN_DIR / "name")`. `exec` exits 1 on an
  error, 3 on a timeout (`--timeout`, default 600 s; the kernel keeps its state).
- Per question: a one-line prediction with the first exec, before any output; small cells, a handful of rows first; a
  card with Question, Prediction, Ran, Result (numbers with n and their cell), Figures, Examples, Next; then Zach's go,
  redirect or stop.
- The kernel's model holds GPU memory outside the lanes accounting: `ex.free()` or stop the kernel before a big plan
  (`box.sh lanes` warns while one is live). On a model whose cache check failed, set `passes.USE_CACHE = False` first.
- Rerun guard: before anything from a kernel informs a frozen spec, `kernel rerun` replays every code cell in a fresh
  kernel and fails at the first cell that errors where the original did not, or whose output text differs (addresses
  and timestamps normalised; an original error counts as reproduced by the same exception type). Free the model
  first: the rerun loads its own.
- Refusal: `kernel start NAME --local-only` (and any NAME containing "refusal") writes LOCAL_ONLY.txt, and `exec`
  prints only each cell's status, output count, figure names and exception type; `--show-output` prints non-text
  output (numbers, shapes), never completions. Keep numbers with `ex.save_numbers(RUN_DIR, "name.jsonl", rows)` (ids,
  labels, scores; no text), which `pull` copies. `pull` and `restore` never copy `runs/explore/.kernels/`.

### Day-1 checks
Five checks (a)-(e) before the first steering run, in one call: `curveline.day1_checks.run_all`. They inform the
design, gate nothing, and their numbers go on the question's card. Run them on the box once `day1.yaml` has ended (they
read the e2 harvest and the e2 geometry's candidate layers, and the kernel's model needs the GPU the plan used), and
before `box.sh pull` and `predestroy`: stop the kernel first (`predestroy` refuses a live one), then `pull` copies the
kernel's run dir with its `day1_checks.json`.
```bash
bash scripts/box.sh kernel start day1checks --question "can the metric and the damage axis see what the decision needs?"
bash scripts/box.sh kernel exec day1checks /tmp/day1_cell.py --timeout 3600 --prediction "<one line per check>"
bash scripts/box.sh kernel stop day1checks                   # then box.sh pull, then box.sh predestroy
```
The cell, saved on the VPS as `/tmp/day1_cell.py` (`exec` sends it to the kernel, which defines `RUN_DIR`):
```python
from curveline import day1_checks as d1, explore as ex

model, tok, spec = ex.load("qwen3.6-27b")  # the kernel's model (the same objects if it is already loaded)
layers = d1.candidate_layers("runs/explore/exp11_geometry/*_e2_geometry_budget_qwen36")  # e2's exp11 candidates
out = d1.run_all(model, tok, spec, "runs/explore/exp10_harvest/*_e2_harvest_budget_qwen36", layers, run_dir=RUN_DIR)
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
- Time (estimates): (b) and (c) a minute or two per layer on a 27-31B model, (d) a few minutes, (a) and (e) seconds;
  hence `--timeout 3600` (the default 600 s would interrupt it).

## The prompt cache check
`make check-cache MODEL=<key>` must pass on the box before any exp12 job on that model; day 1 checks both big models
and later sessions reuse the reports (`cache/check_cache_*.json`, carried by `pull` and `restore`). It compares the
cached and whole-prompt paths on real rows for every edit and readout the steering jobs use: decision-position edits
(affine at three lambdas, curve, random), the scope edit, the source-token edit, the second-pass P(verify) and
two-digit readouts, and short left-padded rows. A rounding floor (the same unedited rows whole-prompt at batch size 1
vs 8; bf16 rounding alone can exceed 1e-3 nats) sets the thresholds. Rows without an edit: max KL(cached || whole) <=
max(1e-3 nats, 2 x the floor's p95 KL) and max |dvalue| <= max(0.02, 2 x the floor's p95 |dvalue|). Every condition:
mean |dKL| <= max(5e-5, 2% of its mean KL) and mean |dvalue| <= max(0.005, 2 x the floor's mean |dvalue|). The
report has the floor, the thresholds, max, p95 and the worst row.

## Time and cost (one H200; every number an estimate)
Big-lane GPU-hours set the wall clock; the small and CPU lanes run beside them and count only on the critical path (the
last exp11 before a pick, the last exp13 and exp14). $ = wall clock x $3.50-4.00/h (Vast H200 offers on 9 Dec 2026
ranged $3.47-7.44/h). Wall clock leaves out setup (first session ~1-1.5 h, later ones ~10-20 min) and the pause while
a confirm spec is written with the box on. Rows are rounded to 0.1 h; subtotals and totals are the sums of the rows.
Replace each row with measured times (`done.json` seconds, the cache check's ms per row x condition) as they come in.

| Row | Phase | Big lane GPU-h | Small lane (beside) | CPU lane (beside) | Wall clock h | $ at $3.50-4.00/h |
| --- | --- | --- | --- | --- | --- | --- |
| Session 1: day 1 | 1 | 3.3-5.0 | 0.1-0.2 | 0.2-0.4 | 4.3-6.5 | 15-26 |
| Explore sessions (a cap) | 1 | 1.5-4.0 | - | 0.2-0.5 | 1.8-4.6 | 6-18 |
| Session 2: budget pilot | 1 | 0.9-1.7 | 0.9-1.8 | 0.3-0.6 | 1.2-2.3 | 4-9 |
| Session 3: budget confirm | 1 | 1.0-2.1 | - | 0.1-0.2 | 1.3-2.6 | 5-10 |
| Session 4: confidence (pilot + confirm) | 1 | 1.3-2.9 | - | 0.3-0.7 | 1.6-3.4 | 6-14 |
| **Phase 1 subtotal (H200)** | **1** | **8.0-15.7** | **1.0-2.0** | **1.1-2.4** | **10.2-19.4** | **36-77** |
| Gemma's Gate B (gate_b_gemma.yaml: in session 7, or in session 1 if Qwen misses branch 1) | 2 | 2.1-3.2 | - | - | 2.1-3.2 | 7-13 |
| e5 refusal bins (optional explore, before session 5) | 2 | 0.3-0.4 | - | - | 0.3-0.4 | 1-2 |
| Session 5: refusal (pilot + confirm) | 2 | 2.8-5.4 | - | 0.3-0.6 | 3.1-5.8 | 11-23 |
| Session 6: lists (pilot + confirm) | 2 | 0.9-1.9 | - | 0.3-0.6 | 1.5-3.1 | 5-12 |
| Session 7: Gemma replication (pilots + confirms) | 2 | 7.1-14.6 | - | 0.9-2.1 | 7.6-15.6 | 27-62 |
| **Phase 2 subtotal (H200)** | **2** | **13.2-25.5** | **-** | **1.5-3.3** | **14.6-28.1** | **51-112** |
| **H200 total** | | **21.2-41.2** | **1.0-2.0** | **2.6-5.7** | **24.8-47.5** | **87-189** |
| dry run (a cheap CUDA-13 GPU) | 1 | - | - | - | 1.0-1.5 | 1-2 |
| storage (none on the Vast path; RunPod's 300 GB volume, ~$5-14 a week) | both | - | - | - | - | 0-85 |
| **All in** | | | | | | **88-276** |

All in leaves $324-512 under the ~$600 cap. At RunPod's Secure rate ($5.29/h) the GPU part is ~1.3-1.5x. Without the
prompt cache (a real FAIL) the exp12 picks and confirms return to whole-prompt cost: about 55-105 GPU-h more over both
phases ($190-420), which could break the cap; drop the Gemma replication of the non-headline rungs first. Sessions 4
and 5 share one per-stage estimate for the confidence and refusal stages; each row takes half of it.

Where the big-lane hours go (GPU-h; per-stage estimates, then the per-model additions):
- Session 1 = sanity 0.15-0.25, two cache checks 0.18-0.23, Gate B on Qwen 2.00-2.95, the quick jobs 0.92-1.58 (e2
  0.33-0.50, e3 0.17-0.33, e4 0.25-0.50, e5 confidence 0.17-0.25). Gemma's Gate B 2.10-3.15; e5 refusal 0.25-0.42.
  Explore sessions are a cap, not an estimate.
- Session 2 = four budget harvests 0.32-0.56 (about 3x their share if Gate B falls back to p_forced), the pick
  0.14-0.24, months (Gate A) 0.30-0.60, examples 0.06-0.13, plus 0.03-0.17 for twin scoring and the prompting phrasings
  in the pick. Gemma leading moves Gemma's pilot and months here (+0.3-0.6) and Qwen's pilot to session 7.
- Session 3 = the budget confirm 0.33-0.52, plus twin scoring, collateral KL and the misaimed arm 0.17-0.33, random_pc
  and inside_pc8 0.18-0.45, steered generation 0.42-0.75 (affine_norm and twin goals from the harvest net about 0).
- Session 4 = half of the confidence and refusal stages' estimate 0.92-2.01, plus 40 samples in the measure run
  0.15-0.35, twin scoring and collateral KL 0.07-0.18, affine_norm 0.02-0.05, random_pc, inside_pc8, cross-talk and
  the rung aim 0.12-0.30.
- Session 5 = the other half of that estimate 0.92-2.01, plus 40 samples in the measure run 0.15-0.35, the sampled
  check at 8 replies of 256 tokens 1.5-2.5 (an upper end: refusals stop early), and 0.18-0.50 for collateral KL,
  affine_norm, random_pc and inside_pc8 (as in session 6).
- Session 6 = lists gate 0.28-0.55, two harvests 0.16-0.28, the pick 0.14-0.24, examples 0.06-0.13, the confirm
  0.10-0.23, plus 0.18-0.50 for collateral KL, affine_norm, random_pc and inside_pc8 (the last two scaled from the
  confidence confirm's, not separately estimated).
- Session 7 = Gemma's six harvests 0.48-0.84, two measure runs 0.48-0.98, two ladders 1.00-2.00, the lists gate
  0.28-0.55, four picks 0.55-0.98, months 0.35-0.70, four confirms 0.92-2.09; plus 40-sample measure runs 0.3-0.7, the
  refusal sampled check 1.5-2.5, twin scoring and collateral KL 0.42-1.00, affine_norm and the cross-fit -0.08-0.17,
  the controls of the budget and confidence confirms 0.75-1.58, random_pc in the lists and refusal confirms 0.20-0.53.
- CPU lane: the exp11 and exp01 sweeps draw 700 nulls per layer, and nuisance removal makes each budget and lists
  analysis about 3x slower (2.1 s to 5.8 s at n = 1,800); time the first exp11, which sits before a pick.

Sources: every number here is a pre-run estimate, scaled by row counts and none measured: the per-stage figures in the
list above, the explore specs' own estimates, the sampled check at 15-20 min per 5,600 replies at bs 32, and one extra
lambda arm at +2-5 min per budget confirm. `done.json` seconds replace them as runs land.

## Before each confirmatory run
- The spec is committed and the tree is clean (the runner and the lanes preflight refuse otherwise).
- No value says PROPOSED ("Sign-offs"); `--smoke` runs it as is.
- `pilot_history` says what ran before (the pick's run dir, the explore runs that shaped it); any later change goes in
  `deviations` with a date, written before the confirmatory numbers are seen.
- After the run: read `gate_note.md`, log it in LOG.md by file and key, and add a VERIFIED.md card only after rerunning
  the recompute script and reading the examples.

Tests on the CPU: `make check` (ruff, pyright, pytest without the `model` and `slow` markers); use
`OMP_NUM_THREADS=1 make check` when several runs share the machine. `make test-model` (real tokenizers and templates)
runs on the box. Parked rungs (length, ABC) stay out of every plan; their specs say [PARKED].

## Appendix: RunPod (`make day1`, a persistent volume)
For a box you ssh into and run from directly. On the box, `make lanes PLAN="a.yaml b.yaml" [ARGS=--skip-done]`
replaces `bash scripts/box.sh lanes a.yaml b.yaml [-- --skip-done]`, and `make run JOB=...` runs one job in tmux.
- **Driver for CUDA 13.** torch 2.15 (CUDA 13.2) and vLLM 0.34 (CUDA 13.0) have no CUDA 12 build; `setup_box.sh` stops
  on a driver older than R580.
- **Disk: 300 GB on a volume that survives a stop.** Session 1 downloads ~175 GB (Qwen3.6-27B 55.6, Gemma-4-31B-it
  62.5, Gemma-2-9B 37.0 in F32, Qwen3-8B-Base 16.4, the 0.8B and the guard 3.2); the venvs and uv cache add ~30 GB,
  results ~40 GB; `setup_box.sh` checks for 249 GB. A RunPod network volume costs about $0.07/GB-month (~$21/month for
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
