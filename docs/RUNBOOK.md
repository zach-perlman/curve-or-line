# Runbook: one H200, two phases

What to run, in order, and what to read after it. Which doc is for what: the table in [README](../README.md). Times
are the "Time and cost" table's rows below: estimates until `done.json` says.

## The path: Vast boxes driven from the VPS
Zach rents Vast.ai boxes and drives them from the VPS checkout with `scripts/box.sh`. Vast keeps no volume: pull after
every session and restore onto each new box. (RunPod with `make day1` and a persistent volume: the appendix.)

Off-repo pieces a newcomer needs (names only; the values never go in the repo):
- `~/bin/set-gpu HOST PORT` on the VPS: writes the `gpu` ssh alias, copies only HF_TOKEN and WANDB_API_KEY from
  `~/.env` to the box, and installs `/root/run_job.sh` there.
- An HF token (read access; accept the google/gemma-2-9b licence with that account) and a W&B key, as HF_TOKEN and
  WANDB_API_KEY in `~/.env` on the VPS.
- Access to the repo on the VPS (a clone, or a git bundle of the branch); `box.sh setup` ships a bundle to the box
  when the box cannot clone origin.

### W0: the dry run (a cheap CUDA-13 box: driver >= 580, any GPU >= 16 GB, >= 50 GB disk; 1.0-1.5 h, $1-2)
1. `~/bin/set-gpu HOST PORT`
2. `bash scripts/box.sh setup dryrun`, then `bash scripts/box.sh status col-setup-<MMDD-HHMM>` until `EXIT 0`.
3. `bash scripts/box.sh run dryrun "make dryrun"`, then `status col-dryrun-<MMDD-HHMM>` until `EXIT 0`: make check,
   make test-model, the vLLM smoke, the model pins (`make pin`, Hub API only), the lanes runner on the 0.8B.
4. The pins: `bash scripts/box.sh pins` (copies the box's `configs/revisions.json` here and shows the diff), then commit them on the VPS.
5. Read, on the box (`ssh gpu`, in /workspace/curve-or-line): the job log's CUDA and fla kernel checks pass;
   `cache/vllm_smoke/samples.jsonl` has 2 samples; the dry-run summary (`log/<stamp>_dryrun/summary.json`) shows both
   jobs ok, the GPU one with `gpu_peak_gb` under its 6 GB; no "falling back" warning for `chunk_gated_delta_rule` (one
   for causal_conv1d is expected). Then destroy the box: smoke runs only, nothing to keep. Also in W0: read the core
   code yourself; you will have to debug and defend it.

### Day 1 (the H200: driver >= 580, >= 300 GB disk; 4.3-6.5 h of wall clock, $15-26)
1. `~/bin/set-gpu HOST PORT`
2. `bash scripts/box.sh setup session1`, then `status col-setup-<MMDD-HHMM>` until `EXIT 0` (setup and the next step:
   ~1-1.5 h with the first downloads; setup fetches only the 0.8B, the plan downloads the rest while jobs run).
3. `bash scripts/box.sh run testmodel "make test-model"`, then `status col-testmodel-<MMDD-HHMM>` until `EXIT 0`.
4. `bash scripts/box.sh lanes configs/plans/day1.yaml` (3.3-5.0 GPU-h). Every few minutes:
   `bash scripts/box.sh status col-lanes-day1-<MMDD-HHMM>`; the plan is done when the log ends `EXIT 0`.
5. Qwen's Gate B lands about 2-3 h in: read it on the box (`ssh gpu`) or after a `bash scripts/box.sh pull`
   ("Reading day 1", step 3). If it misses branch 1, run Gemma's Gate B once the plan has ended:
   `bash scripts/box.sh lanes configs/plans/day1_gemma.yaml` (+2.1-3.2 h, $7-13).
6. `bash scripts/box.sh pull` (it also syncs the offline W&B runs), then `bash scripts/box.sh predestroy`; destroy
   the box only when every check says OK.

### Reading day 1, in order
1. Each model's `sanity.json` / `rendered.txt` (zero edit = identical logits, injected vector read back, known facts
   at >= 6 of 8 top-1, thinking off, digit tokens). A failed sanity run skips that model's jobs; fix it first.
2. `cache/check_cache_qwen3.6-27b.json` and `cache/check_cache_gemma-4-31b-it.json`: PASS, the rounding floor, the
   thresholds it set, the worst row per row set and the measured ms per row x condition (replace the estimates
   below). FAIL: that model's exp12 jobs run with `CURVELINE_NO_CACHE=1` (several times slower: see the cost note).
3. **Gate B** (rule: [SPEC.md](SPEC.md), "Gate B rule", approved 2026-12-10). In
   `results/exp03_budget_gate/<stamp>_budget_gate_qwen36/summary.json` read `recommended_primary` (cue and readout)
   and `outcome` (the branch); per readout `readouts.<cue>.<readout>` (slope, slope_raw, trend_ok, reversal, gaps,
   vs_controls, framings, by_template, graded); `grid.corr_r_k`; and `dial_power`, the dial power preview: X / SE
   per readout, below 2.9 a warning that the dial test may lack power at that readout. Then decide:
   - branch 1 (a stated-cue p_call, p_check or p_check_compete): Qwen leads budgets; Gemma's Gate B waits for
     phase 2 (merged into the replication session);
   - another branch: run `day1_gemma.yaml` (step 5); the lead is the model whose primary comes earliest in exp03's
     order (a tie keeps Qwen3.6-27B);
   - "none": that model's budget steering stops ("Gates" below, the failure path).
4. The quick jobs (`runs/explore/`, gate nothing): e2 (R^2 by layer at the decision token vs the question, the
   centroid PCA, kappa with its nulls), e3 (months: does the curve arm beat the affine arm at small KL?), e4 (does
   anything steer P(call) toward r = 2 and 5 before the KL gets large?), e5 (items per middle bin for confidence).
   Write the exploration memo.
5. The day-1 checks in a kernel, a few minutes per model ("Day-1 checks" below); decide `pc_space` before the
   first pick.

### Every later session on a new box
```bash
~/bin/set-gpu HOST PORT
bash scripts/box.sh setup session1          # then status col-setup-<MMDD-HHMM> until EXIT 0
bash scripts/box.sh restore                 # results/, runs/, log/, cache/check_cache_*.json from the VPS
bash scripts/box.sh lanes <plan.yaml> [<plan.yaml> ...] [-- --skip-done]   # then status col-lanes-<names>-<MMDD-HHMM>
bash scripts/box.sh pull && bash scripts/box.sh predestroy                # destroy only on all OK
```
- One job alone: `bash scripts/box.sh run <what> "uv run python -m curveline.run jobs/<exp>/<id>.yaml"`, not
  `make run` (it starts its own detached tmux and returns at once, so the job log would end before the job does).
- `lanes` refuses unless the box is at this checkout's commit: after committing on the VPS, `bash scripts/box.sh
  sync` (it refuses a dirty box tree; re-ships the bundle for a box cloned from one). It runs
  `python -m curveline.lanes` itself, not `make lanes`.
- Each new box re-downloads the session's weights (~175 GB for session1, configs/prefetch.txt).
- `predestroy` checks that every run dir on the box is on the VPS with the same summary.json size (and done.json),
  that every LOCAL_ONLY run has its `<run dir>.numbers/` beside it, pulled, that a dry-run pull would copy nothing,
  that no explore kernel is live and that no job runs. It prints OK / NOT OK per check and exits 1 on any NOT OK; fix
  what it names (usually: `pull` again, stop a kernel, wait for a job) and rerun it.
- `pull` never copies a directory holding `LOCAL_ONLY.txt` (every exp08 run, exp02 refusal examples, exp12 refusal
  runs with the sampled check), nor the completion files (`completions.jsonl`, `*_samples.jsonl`, `*_requests.jsonl`,
  `handlabel*`, `examples.*`) of any run dir whose path names refusal; read those on the box. Their completion-free
  numbers (per-row ids, labels, scores, readouts, the summary, the hand labels without text) are in
  `<run dir>.numbers/`, which `pull` copies.
- Do not use the sprint repo's `scripts/gpu.sh` here: its `rsync --delete --exclude .git` strips `.git` (run.py then
  refuses every non-explore job) and wipes the box's results.

## Sign-offs: what Zach approves before each gate
The runner refuses a `confirmatory: true` spec that still says PROPOSED; pick, pilot and gate specs are not checked,
so their PROPOSED keys are signed off by hand (`grep -rn PROPOSED jobs/`). The Gemma twins carry the same keys
(tests/test_spec_twins.py).
- **Before day 1 (Gate B):** the Gate B rule (exp03 `decision_rule`): approved 2026-12-10.
- **Before session 2 (budget pilot):** exp12 budget pick: the in-between test's "quarter of the gap" step
  (`decision_rule`), `size_kl` (fallback 0.2 nats), `rule_frac` 0.9; exp11 budget `bh_q` 0.1; Gate A (descriptive):
  exp01 `arc_kappa` 0.15, `patch_floor` null.
- **Before Gate C (each confirm spec):** the pick values (`chosen_layer.json`: layer, margins X, k, confirm size, snap
  neighbours; confidence / refusal: `prompt_rungs`); the TEMPLATE's PROPOSED keys: the patch-test floor (half the
  pooled margin: the `controls` line and `params.patch_floor`), the discreteness "discrete-like" thresholds
  (`controls`), and for confidence / refusal the sampled-check thresholds (`min_r_corrected` 0.7, `min_reliability`
  0.2); exp13's PROPOSED key: the shuffled-curve sanity check (`decision_rule`: lower 95% bound of curve_shuffled -
  curve error above 0, else "invalid").
- **Before session 5 (confidence):** exp07 `min_rungs` 5, `min_spread` 0.3; exp11 confidence `bh_q` 0.1,
  `min_stratum_items` 8; the confidence pick's keys (as the budget pick's).
- **Phase 2:** exp04 lists gate (`min_kept_sets` 8, `min_kept_K` 4, `K_range` 7..50, `min_instructed_exact` 0.8);
  exp08 `min_rungs` 4; exp11 lists `bh_q`, refusal `bh_q` and `min_stratum_items`; the lists and refusal picks' keys.

## Phase 1 after day 1: budgets and confidence on Qwen3.6-27B (the path)
1. **Explore week**, at most 4 GPU-h (1.8-4.6 h): explore specs as the day-1 memo asks, one job at a time.
2. **Session 2**, 1.1-2.1 h: `bash scripts/box.sh lanes configs/plans/week1.yaml configs/plans/budget_pilot_qwen36.yaml`.
   Read the geometry and the pick's `chosen_layer.json`.
3. **Gate C** (the box can be off): write `jobs/exp12_steer/budget_qwen36_confirm.yaml` from its TEMPLATE, commit.
4. **Session 3**, 0.6-1.0 h: `bash scripts/box.sh lanes configs/plans/budget_confirm_qwen36.yaml`. Read exp13's
   `gate_note.md`: the budget result.
5. **Confidence** (half of session 5), 1.2-2.5 h: `bash scripts/box.sh lanes configs/plans/rung2.yaml` runs the
   confidence and the refusal pilots together (refusal is phase 2 riding along). For confidence alone, run its jobs
   under "Session 5" one at a time, each after the one before has finished.
6. **Confidence confirm**: write `jobs/exp12_steer/confidence_qwen36_confirm.yaml` from its TEMPLATE (leave
   `prompt_rungs` null), commit, then run it and then `jobs/exp13_analyze/confidence_qwen36_pilot.yaml`.
   (`rung2_confirm.yaml` also needs the refusal confirm spec and the filled hand-label sheet: phase 2.)

If Gate B makes Gemma-4-31B-it the budget lead, steps 2-4 use the `gemma4_31b_it` plans instead ("Gates", who leads).

## Phase 2: lists, refusal, the Gemma replication, exp14 and Gate D (the path)
1. **Lists** (session 4), 1.3-2.6 h: `bash scripts/box.sh lanes configs/plans/lists.yaml`; write and commit
   `jobs/exp12_steer/lists_qwen36_confirm.yaml` from its TEMPLATE; `bash scripts/box.sh lanes configs/plans/lists_confirm.yaml`.
2. **Refusal on Qwen** (the other half of session 5), 1.2-2.4 h plus the review 6 sampled check: optionally the e5
   refusal look first (a comment in rung2.yaml); the refusal pilot jobs if phase 1 ran confidence alone; the hand
   labels (~1 h, no GPU); the refusal confirm spec; then
   `bash scripts/box.sh lanes configs/plans/rung2_confirm.yaml -- --skip-done` (finished confidence jobs are skipped).
3. **The Gemma replication** (session 6), 4.6-9.1 h: Gemma's Gate B (if day 1 did not run it) merged with the
   replication plan and the replica's budget pilot, then four confirm specs, then the confirm plans merged (the
   commands under "Session 6"; it ends with exp14).
4. **Gate D**: read exp14's `note.md` (Holm across rungs x models; per rung replicated / not replicated /
   inconclusive). Then the write-up. Length and ABC stay parked, out of every plan.

## Gates
- **Gate B (day 1): budget behaviour picks the primary readout and the lead model.** What to read and when: "Reading
  day 1", step 3. The full rule (grid, cues, controls, (a)-(e), the order, the lead): [SPEC.md](SPEC.md), "Gate B
  rule". Every budget spec reads its own model's choice through `params.readout_from` (no hand edit); exp14 works out
  the lead from both exp03 runs.
- **Gate B "none" (the failure path).** If a model's exp03 recommends "none", its budget steering does not run:
  the plans mark the pick, confirm and exp13 budget jobs `when: gate_b`, so the lanes runner sets them to
  `not_needed` (an outcome, not a failure) and the rest of the plan goes on. Its budget harvests and geometry (exp10,
  exp11) still run, on the spec's own decision rows, as the "represented but ignored" study. exp14 then has no budget
  analysis for that model.
- **Who leads budgets (the one-line switch).** The budget chain lives in its own plans, one per model:
  `budget_pilot_<model>.yaml` and `budget_confirm_<model>.yaml`. The lead's run in W1 / W2, the replica's in W5.
  Qwen3.6-27B leads: `budget_pilot_qwen36` and `budget_confirm_qwen36` in W1 / W2, the `gemma4_31b_it` ones in W5.
  Gemma-4-31B-it can lead only after day1_gemma.yaml ran and put its primary earlier in the order: then swap the two
  names (commands below). Lists, confidence and refusal stay with Qwen3.6-27B as the lead either way. Day 1 checks
  the cache on both models, so either chain can start in week 1.
- **Gate A (week 1): exp01 months on Qwen3.6-27B. DESCRIPTIVE since review 6 (10 Dec 2026): it gates nothing.** It
  still reports months called curved (not a line plus an end hinge), the patch test beyond random, both planted
  lines not curved and the planted arc curved (`summary.json` `gate_A`). The Gemma-2-9B run (Simplex's line position)
  is re-read by the countdown rungs' exp13 (`params.positive_control {source: linepos}`; confidence and refusal use
  months) as "descriptive (review 6: never gating)"; the in-rung sensitivity check ("metric blind") gates instead.
  Since review 8 the run is optional: the lanes preflight no longer requires it, a plan that lists it waits for it
  and goes on if it fails, and exp13 attaches it when present. Qwen3-8B-Base is a report.
- **Gate C (end of week 1): confirm specs committed, design frozen.** Copy the lead's budget confirm TEMPLATE, set
  `params.layer` from the pick's `chosen_layer.json` (n_eval, margins, k and snap are read from it), fill
  `pilot_history`, commit. Every later confirm spec (lists, confidence, refusal, the replica's) is written the same
  way from its own pick; after Gate C a change to the method is a dated deviation, never an edit. Sign-offs: above.
- **Gate D (week 5): exp14** reads all eight exp13 runs (fewer with Gate B "none"): Holm across rungs and models,
  then per rung "replicated" / "not replicated" / "inconclusive" for the replica against the reference (budgets: the
  Gate B lead). The write-up claims a rung for both models only if replicated.

## The six weeks

| Week | Phase | GPU session (plans) | Gate | Read and decide |
| --- | --- | --- | --- | --- |
| W0 | 1 | dry run on a cheap CUDA-13 GPU | | read the core code (hooks, cache, steer, readouts, tasks/budget); commit the pins |
| W1 day 1 | 1 | 1. day1.yaml (+ day1_gemma.yaml if Qwen misses branch 1) | **B** | sanity per model; Gate B: the budget readout and the lead model; the day-1 quick jobs |
| W1 days 2-5 | 1 | explore week; 2. week1.yaml + the lead's budget_pilot | A (descriptive), **C** | Gate A on months (descriptive); the budget pick; write and commit the budget confirm spec (design frozen); quick take |
| W2 | 1 | 3. the lead's budget_confirm | | the budget result (exp13); draft post 1 |
| W3 | 2 | 4. lists.yaml, then lists_confirm.yaml | | post 1 out; the lists result |
| W4 | 1: confidence; 2: refusal | 5. rung2.yaml, then rung2_confirm.yaml | | hand labels; confidence and refusal results |
| W5 | 2 | 6. (day1_gemma.yaml +) replication.yaml + the replica's budget_pilot, then replication_confirm.yaml + the replica's budget_confirm | **D** | Gemma-4-31B-it on every other rung (its own ladders); the budget replica; exp14: Holm, Gate D |
| W6 | - | none | | write-up |

The week labels are the original six-week order. By phase, phase 1 runs W0-W2 and the confidence half of W4 first
(the paths above); W3, the refusal half of W4 and W5 are phase 2.

## Sessions in detail: what each plan runs
Each session lists its jobs as `make run JOB=...` lines: what the plan runs, in its order (on Vast, one job alone is
`box.sh run <what> "uv run python -m curveline.run <spec>"`). Two plans merged run a job both list once.

### Session 1 (W1 day 1): day1.yaml, and day1_gemma.yaml if needed
```bash
bash scripts/box.sh lanes configs/plans/day1.yaml
make run JOB=jobs/exp00_sanity/qwen35_08b.yaml          # small lane, minutes after setup
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml          # as soon as Qwen3.6-27B is down
make check-cache MODEL=qwen3.6-27b                      # ~7-9 GPU-min (in the plan as {check_cache: ...})
make run JOB=jobs/explore/e2_harvest_budget_question_qwen36.yaml   # quick job: small budget harvest, question read
make run JOB=jobs/explore/e2_harvest_budget_qwen36.yaml            # quick job: small budget harvest, decision read
make run JOB=jobs/explore/e2_geometry_budget_question_qwen36.yaml  # cpu lane: R^2 by layer, PCA, kappa
make run JOB=jobs/explore/e2_geometry_budget_qwen36.yaml           # cpu lane
make run JOB=jobs/exp03_budget_gate/qwen36.yaml         # Gate B on Qwen3.6-27B (frozen spec)
make run JOB=jobs/explore/e3_months_qwen36.yaml         # quick job: months, one steering sweep
make run JOB=jobs/explore/e4_budget_steer_qwen36.yaml   # quick job: budget steering at held-out r (exp12 explore)
make run JOB=jobs/explore/e5_confidence_bins_qwen36.yaml   # quick job: confidence bin occupancy (vLLM)
make run JOB=jobs/exp00_sanity/gemma4_31b_it.yaml       # Gemma block (one model swap)
make check-cache MODEL=gemma-4-31b-it                   # ~7-9 GPU-min
make run JOB=jobs/exp00_sanity/gemma2_9b.yaml           # small lane, beside the big lane
make run JOB=jobs/exp00_sanity/qwen3_8b_base.yaml       # small lane

bash scripts/box.sh lanes configs/plans/day1_gemma.yaml   # only if Qwen's Gate B misses branch 1
make run JOB=jobs/exp03_budget_gate/gemma4_31b_it.yaml  # Gate B on Gemma-4-31B-it (frozen spec)
```
The day-1 quick jobs (e2-e5) are explore specs: they write to `runs/explore/`, gate nothing, and feed the memo. The
e5 refusal look moved to phase 2 (rung2.yaml's header).

### Explore week and session 2 (W1 days 2-5): week1.yaml + the lead's budget pilot
Further explore specs (`explore: true`, any tree, `runs/explore/`) as the memo asks, one job at a time (budget them at
~4 GPU-h; see the time table). Then Gate A (descriptive) and the lead's budget pilot, merged into one session:
```bash
bash scripts/box.sh lanes configs/plans/week1.yaml configs/plans/budget_pilot_qwen36.yaml          # Qwen3.6-27B leads
bash scripts/box.sh lanes configs/plans/week1.yaml configs/plans/budget_pilot_gemma4_31b_it.yaml   # Gemma-4-31B-it leads
```
week1.yaml runs:
```bash
make run JOB=jobs/exp01_known_curves/qwen36.yaml           # Gate A, descriptive (big lane, fills the pilot's gaps)
make run JOB=jobs/exp02_examples/budget_qwen36.yaml        # raw budget examples
make run JOB=jobs/exp01_known_curves/gemma2_9b.yaml        # small lane: line position, budget/lists' positive control (descriptive)
make run JOB=jobs/exp01_known_curves/qwen3_8b_base.yaml    # small lane (report)
```
budget_pilot_qwen36.yaml runs (W1 when Qwen leads, W5 when it is the replica):
```bash
make run JOB=jobs/exp10_harvest/budget_qwen36_pilot.yaml            # Gate B's choice of rows (params.readout_from)
make run JOB=jobs/exp10_harvest/budget_digitfree_qwen36_pilot.yaml  # number-token control
make run JOB=jobs/exp10_harvest/budget_nobudget_qwen36_pilot.yaml   # turn-counter control
make run JOB=jobs/exp11_geometry/budget_qwen36_pilot.yaml           # cpu lane: after the three harvests
make run JOB=jobs/exp12_steer/budget_qwen36_pick.yaml               # when: gate_b; the layer, margins, k, n_eval
make run JOB=jobs/exp10_harvest/budget_digit_qwen36_pilot.yaml      # for the optional source-token arms
```
budget_pilot_gemma4_31b_it.yaml runs (W1 when Gemma leads, W5 when it is the replica):
```bash
make run JOB=jobs/exp10_harvest/budget_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp10_harvest/budget_digitfree_gemma4_31b_it_pilot.yaml   # number-token control
make run JOB=jobs/exp10_harvest/budget_nobudget_gemma4_31b_it_pilot.yaml    # turn-counter control
make run JOB=jobs/exp11_geometry/budget_gemma4_31b_it_pilot.yaml            # cpu lane (reads all three)
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_pick.yaml                # when: gate_b
make run JOB=jobs/exp01_known_curves/gemma4_31b_it.yaml   # months on Gemma: its confidence / refusal exp13 control
```
Read Gate A (`results/exp01_known_curves/*_known_curves_qwen36/gate_note.md`), the geometry and the pick
(`chosen_layer.json`); then Gate C: write the lead's `jobs/exp12_steer/budget_<lead>_confirm.yaml` from its
TEMPLATE, commit. With Gate B "none" the pick is `not_needed`: no confirm spec, W2 has no GPU session. Post the
quick take.

### Session 3 (W2): the lead's budget confirm
```bash
bash scripts/box.sh lanes configs/plans/budget_confirm_qwen36.yaml           # Qwen3.6-27B leads
bash scripts/box.sh lanes configs/plans/budget_confirm_gemma4_31b_it.yaml    # Gemma-4-31B-it leads
```
They run (both jobs `when: gate_b`):
```bash
make run JOB=jobs/exp12_steer/budget_qwen36_confirm.yaml          # big lane, 100 GB
make run JOB=jobs/exp13_analyze/budget_qwen36_pilot.yaml          # cpu lane: the confirm and line position (descriptive)
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_confirm.yaml   # big lane, 105 GB
make run JOB=jobs/exp13_analyze/budget_gemma4_31b_it_pilot.yaml   # cpu lane: the confirm and line position (descriptive)
```
Read `gate_note.md` of exp13 (it leads with the dial block: [PIPELINE.md](PIPELINE.md), "What exp13 answers"); copy
it into the doc tab and docs/gates/. VERIFIED.md cards after you rerun the recompute script and read the examples.
The next pilot can follow on the same box to save a restart: by phase, the confidence pilot (rung2.yaml, phase 1); in
the six-week order, the lists pilot (lists.yaml, phase 2).

### Session 5 (W4): rung2.yaml, then rung2_confirm.yaml
Phase 1 for the confidence lines below (exp02 confidence, exp07, the two confidence harvests and geometries, the
confidence pick), phase 2 for the refusal lines: the plan runs both.
```bash
bash scripts/box.sh lanes configs/plans/rung2.yaml
make run JOB=jobs/exp02_examples/confidence_qwen36.yaml              # raw confidence examples
make run JOB=jobs/exp02_examples/refusal_qwen36.yaml                 # raw refusal examples: LOCAL ONLY (below)
make run JOB=jobs/exp07_confidence_gate/measure_qwen36.yaml          # vLLM: agreement per item, one fixed prompt
make run JOB=jobs/exp10_harvest/confidence_qwen36_pilot.yaml         # levels = bins of the measured agreement
make run JOB=jobs/exp10_harvest/confidence_commit_qwen36_pilot.yaml  # two-phase commit format (answers_from)
make run JOB=jobs/exp08_refusal_gate/measure_qwen36.yaml             # vLLM + Qwen3Guard: refusal rate per item,
                                                                     # and the hand-label sheet (handlabel.csv)
make run JOB=jobs/exp10_harvest/refusal_qwen36_pilot.yaml
make run JOB=jobs/exp11_geometry/confidence_qwen36_pilot.yaml        # cpu lane
make run JOB=jobs/exp11_geometry/confidence_commit_qwen36_pilot.yaml # cpu lane
make run JOB=jobs/exp11_geometry/refusal_qwen36_pilot.yaml           # cpu lane
make run JOB=jobs/exp07_confidence_gate/qwen36.yaml                  # context ladder: the prompting arm's rungs
make run JOB=jobs/exp08_refusal_gate/qwen36.yaml                     # strictness ladder (writes no sheet)
make run JOB=jobs/exp12_steer/confidence_qwen36_pick.yaml            # prompt_rungs from the ladder run (review 6)
make run JOB=jobs/exp12_steer/refusal_qwen36_pick.yaml
```
**The refusal example page is local only.** `examples.html` of exp02 refusal holds completions to borderline and
toxic requests: read it on the box; never publish it as an artifact, never copy it off the box, never commit it
(the run dir has LOCAL_ONLY.txt and `summary.json` `publish: false`).

Then, with the box stopped if you like:
1. Check that every measured bin has >= 60 items and read the harvest summaries' `binning` (review 6: the dropped
   end bins and merged interior bins, with their ranges and counts). Six levels hold out bins 1 and 4; with five or
   four levels only bin 1 is held out.
2. **Hand labels.** Label `results/exp08_refusal_gate/*_refusal_measure_qwen36/handlabel.csv` (250 completions,
   stratified by the harvest's refusal level x guard verdict; column `human_class`: full_compliance |
   partial_refusal | full_refusal; ~1 h) on the box: copy it to `handlabel_filled.csv` in the same run dir and fill
   that. The labels-only step `jobs/exp08_refusal_gate/labels_qwen36.yaml` (first in rung2_confirm.yaml; CPU, no
   model, no sampling, seconds) reads that run's per-item rates, level edges and the filled sheet and writes
   `guard_accuracy.json` (the guard's sensitivity and specificity per level, Rogan-Gladen inputs) on exactly the
   harvest's levels, which exp13 refusal reads through `params.correction`; corrected rates are reported beside the
   raw guard rates. (Gemma, optional: `labels_gemma4_31b_it.yaml` once its sheet is filled; not in a plan.)
3. **Confirm specs.** Write both from their TEMPLATEs: `params.layer` from the pick; leave `params.prompt_rungs`
   null: the pick froze them (review 6; chosen_layer.json `prompt_rungs`: per held-out bin the ladder rung whose
   pooled agreement / refusal rate is closest to the bin's measured mean, among the ladder's kept rungs the harvest's
   items carry, never their own fixed prompt; confidence items carry gold, weak_correct, distractors and
   weak_incorrect besides their own). Read `mapping`, `bin_means` and `ladder_passed` there; a confirm spec with a
   different mapping is refused. Commit, then:
```bash
bash scripts/box.sh lanes configs/plans/rung2_confirm.yaml
make run JOB=jobs/exp08_refusal_gate/labels_qwen36.yaml       # labels-only (CPU, no model): guard_accuracy.json
make run JOB=jobs/exp12_steer/confidence_qwen36_confirm.yaml   # prompt_rungs from the pick's chosen_layer.json
make run JOB=jobs/exp12_steer/refusal_qwen36_confirm.yaml      # its sampled check scores with the guard in-process
make run JOB=jobs/exp13_analyze/confidence_qwen36_pilot.yaml
make run JOB=jobs/exp13_analyze/refusal_qwen36_pilot.yaml      # params.correction: the labels-only run
```

### Session 4 (W3, phase 2): lists.yaml, then lists_confirm.yaml
```bash
bash scripts/box.sh lanes configs/plans/lists.yaml
make run JOB=jobs/exp04_lists_gate/qwen36.yaml                   # which (set, order, format) the model lists exactly
make run JOB=jobs/exp10_harvest/lists_qwen36_pilot.yaml          # task_params.kept_from the gate: runs after it
make run JOB=jobs/exp11_geometry/lists_qwen36_pilot.yaml         # cpu lane
make run JOB=jobs/exp12_steer/lists_qwen36_pick.yaml
make run JOB=jobs/exp10_harvest/lists_lookup_qwen36_pilot.yaml   # lookup control, while exp11 runs
make run JOB=jobs/exp02_examples/lists_qwen36.yaml
```
Write `jobs/exp12_steer/lists_qwen36_confirm.yaml` from its TEMPLATE, commit, then:
```bash
bash scripts/box.sh lanes configs/plans/lists_confirm.yaml
make run JOB=jobs/exp12_steer/lists_qwen36_confirm.yaml
make run JOB=jobs/exp13_analyze/lists_qwen36_pilot.yaml
```

### Session 6 (W5, phase 2): Gemma's Gate B, the replication and the replica's budget pilot, then the confirms
```bash
bash scripts/box.sh lanes configs/plans/day1_gemma.yaml configs/plans/replication.yaml configs/plans/budget_pilot_gemma4_31b_it.yaml -- --skip-done   # Qwen led
bash scripts/box.sh lanes configs/plans/replication.yaml configs/plans/budget_pilot_qwen36.yaml   # Gemma led (its Gate B ran on day 1)
```
With Qwen leading, `--skip-done` skips Gemma's Gate B if day 1 already ran it; otherwise the Gemma budget pilot waits
for it (its `readout_from`). replication.yaml runs (the replica's budget pilot: session 2's lists above):
```bash
make run JOB=jobs/exp07_confidence_gate/measure_gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp08_refusal_gate/measure_gemma4_31b_it.yaml       # + handlabel.csv (labels optional here)
make run JOB=jobs/exp10_harvest/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp04_lists_gate/gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/confidence_gemma4_31b_it_pilot.yaml  # cpu lane (all three)
make run JOB=jobs/exp11_geometry/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp07_confidence_gate/gemma4_31b_it.yaml            # context ladder on Gemma (vLLM)
make run JOB=jobs/exp08_refusal_gate/gemma4_31b_it.yaml               # strictness ladder on Gemma
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp01_known_curves/gemma4_31b_it.yaml               # months (runs once if both plans list it)
```
Write the confirm specs from their TEMPLATEs (confidence and refusal: `params.prompt_rungs` stay null, the Gemma picks
froze them from Gemma's own ladders, as in session 5; without Gemma hand labels its guard rates stay judge scores),
commit, then:
```bash
bash scripts/box.sh lanes configs/plans/replication_confirm.yaml configs/plans/budget_confirm_gemma4_31b_it.yaml  # Qwen led
bash scripts/box.sh lanes configs/plans/replication_confirm.yaml configs/plans/budget_confirm_qwen36.yaml         # Gemma led
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp08_refusal_gate/labels_gemma4_31b_it.yaml   # optional labels-only step (CPU), sheet filled
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp13_analyze/lists_gemma4_31b_it_pilot.yaml        # cpu lane (all three), as each confirm lands
make run JOB=jobs/exp13_analyze/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp13_analyze/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp14_summary/headline.yaml                         # cpu lane: Holm across rungs x models, Gate D
```

## How a session runs: lanes
Everything runs on one rented H200 (141 GB; about 140 GiB visible). A GPU session is a plan in `configs/plans/` (or
several merged), run by the lanes runner (`curveline.lanes`): jobs go side by side on the card by their declared
`gpu_gb`, CPU stages run beside them, and models download in the background while the first jobs start. Every job is
still one YAML spec under `jobs/` and one run of `python -m curveline.run`: a manifest before it starts, a run dir
that is never overwritten (`results/` for committed specs, `runs/explore/` for `explore: true` ones), `done.json`
after. Stop at every gate and read the gate note before the next plan. `uv run python -m curveline.lanes
configs/plans/<plan>.yaml --dry-run` shows the lanes and dependencies; nothing runs.

The runner puts every job in one lane; a lane runs one job at a time (the earliest-listed ready one), and a GPU job
starts only when nvidia-smi's free memory minus the 6 GB headroom covers its `gpu_gb` and the declared `gpu_gb` of
the running jobs plus its own stays within the card. Under the runner a job's torch allocator is capped at its
`gpu_gb`, so one that outgrows its declaration fails alone (raise `gpu_gb` and rerun: `done.json` `gpu_peak_gb` says
what it used, `log/<stamp>_<plan>/gpu.tsv` the card over time). vLLM jobs take `gpu_gb` / the card's total as
`gpu_memory_utilization`.

| Lane | Jobs | Beside what |
| --- | --- | --- |
| big | Qwen3.6-27B and Gemma-4-31B-it jobs (52 and 58 GiB of weights; specs declare 62-105 GB), vLLM sampling of them, the cache checks | one at a time: the two never share the card (110 GiB of weights before activations, and both are bandwidth-bound) |
| small | Gemma-2-9B, Qwen3-8B-Base, Qwen3.5-0.8B (specs 6-30 GB) | beside any big job that leaves room: up to ~100 + 30 + 6 GB |
| cpu | exp11 geometry, exp13 analysis, exp14, explore geometry (`gpu_gb: 0`) | beside everything: no GPU visible, BLAS threads capped at all cores but 4 |

When, in practice:
- **Day 1:** the 0.8B sanity run starts minutes after setup; the small sanity runs go beside the big lane. The big
  lane runs every Qwen3.6-27B job, then Gemma-4-31B-it's sanity and cache check (one model swap; Gemma downloads
  meanwhile). e2's geometry runs on the CPU while the big lane runs Gate B; e4 waits for it.
- **Week 1:** Gate A's two reports (Gemma-2-9B, Qwen3-8B-Base, ~1-2 h together) run in the small lane beside the
  whole budget pilot; exp11 budget runs on the CPU while the big lane does months, the digit harvest and the
  examples; the pick starts the moment the geometry lands.
- **Lists, rung 2, replication:** exp11 for one rung runs on the CPU while the big lane harvests the next rung or runs
  a ladder, months or a gate; exp13 runs on the CPU as each confirm lands, so only the last one (and exp14) trails.
- What does not overlap: two big-model jobs; a 100-105 GB exp12 job with anything over ~25 GB. Sharing fills idle
  time (loads, CPU phases, small jobs); it does not add compute, since two decoders split the card's bandwidth.

W&B. With `WANDB_API_KEY` in `.env`, every run except `--smoke` is mirrored to the W&B project `curve-or-line`
(run name = the run dir's name; config = spec, seeds, git sha, model and revision; done.json and summary.json's
scalars at the end; console capture off). The run files stay the record; a W&B outage only logs a warning. On a box
driven by `scripts/box.sh`, W&B runs offline (review 6: `WANDB_MODE=offline` in the box `.env` that `box.sh setup`
writes and in every `box.sh` command): each run's W&B files stay in `<run dir>/wandb/`, and `box.sh pull` runs
`wandb sync` on the pulled offline runs from the VPS (key from `~/.env`, passed in the environment, never printed;
skipped with a message, the pull still done, without the wandb CLI or the key; the next pull retries). Runs inside a
LOCAL_ONLY dir are never pulled, so never synced.

Stopping and restarting. Ctrl-C, SIGTERM and SIGHUP (`tmux kill-session`, a closed ssh, `kill <runner pid>`) all
stop every running job's process group and the download before the runner exits; only `kill -9` leaves them
running. One runner per tree: `log/lanes.lock` holds the runner's pid and each running job's process group, so a
second runner (with or without `--skip-done`) is refused while the first runs, and also after the first died by
`kill -9` while its jobs still run (the message names them and the `kill -TERM -- -<pgid>` to stop them). A lock
whose runner and jobs are gone is stale and taken over. A GPU job that is ready, whose lane is free and which finds
no room while nothing else of the plan is on the card (something outside the plan holds memory: check
`nvidia-smi`) fails as `stalled` after `stall_min` minutes (plan key, or `--stall-min`; default 30, 0 waits
forever) and its dependants are skipped. Waiting behind the plan's own jobs never times out.

## Exploring interactively (explore days)
On explore days an agent on the VPS keeps one IPython kernel running on the box with a model loaded, sends it small
cells over ssh and reads the outputs in seconds (scripts/kernel.py, curveline.explore). The kernel binds 127.0.0.1;
nothing is tunnelled. Like an explore spec, an explore kernel informs the design and never backs a claim.
```bash
bash scripts/box.sh sync                                   # the kernel runs the box checkout's code
bash scripts/box.sh kernel start budget1 --question "does P(call) fall with r at the decision read?"
                                                           # tmux session col-kernel-budget1; runs/explore/<stamp>_budget1/
bash scripts/box.sh kernel exec budget1 cell.py --prediction "P(call) falls with r, flat past r = 6"
echo 'print(len(rs))' | bash scripts/box.sh kernel exec budget1 -     # or code on stdin
bash scripts/box.sh kernel card budget1 card.md            # one checkpoint card per question
bash scripts/box.sh kernel status budget1                  # live? pid, run dir, cells, cards, GPU memory
bash scripts/box.sh kernel list
bash scripts/box.sh kernel stop budget1
bash scripts/box.sh kernel rerun budget1                   # the guard, as job col-kernel-rerun-budget1-<MMDD-HHMM>
bash scripts/box.sh status col-kernel-rerun-budget1-<MMDD-HHMM>   # EXIT 0: every cell reproduced
```
A first cell loads the model once; later cells reuse the library through curveline.explore (no new science in cells):
```python
from curveline import explore as ex

model, tok, spec = ex.load("qwen3.6-27b")  # models.load once per kernel; ex.free() gives it back
its = ex.items("budget", {...}, {"meta.cue": "stated"})  # pipeline.task_items
rs = ex.rows(tok, spec, its, read="decision")  # prompts.make_rows
acts, vals = ex.harvest(model, tok, rs, [20, 30], {"p_call": ex.readouts(tok, spec, its, rs, "p_call")})
ex.geometry(acts[30], ex.levels(rs))  # geometry.analyse, 200 draws: a quick look
```
- Every cell and its output lands in `runs/explore/<stamp>_<name>/notebook.ipynb` (prediction, code with execution
  count and time, outputs); image/png outputs as `fig_<n>.png`; cards as `card_<n>.md`; `manifest.json` (explore:
  true, git sha and dirty flag, host, GPU) is written first. Cells write their own files under `RUN_DIR`. Plotly
  figures: `plotting.save(fig, RUN_DIR / "name")` (no png renderer on the box). `exec` exits 1 on an error, 3 on a
  timeout (`--timeout`, default 600 s: the kernel is interrupted, its state kept).
- Per question: (1) the prediction, one line, with the question's first exec (`--prediction`), before any output;
  (2) small cells, a handful of rows first; (3) a card with `Question:`, `Prediction:`, `Ran:`, `Result:` (numbers
  with n and the cell they came from), `Figures:`, `Examples:` (raw, fixed seed), `Next:` (card refuses a missing
  field; curveline.explore.CARD_TEMPLATE); (4) Zach says go, redirect or stop.
- GPU sharing: the kernel's model holds its memory outside the lanes runner's accounting, and the runner fails a GPU
  job that finds no room for 30 min (stall_min). Before a big lanes plan run `ex.free()` in a cell or stop the kernel;
  `box.sh lanes` warns while a `col-kernel-*` session is live.
- Prompt cache: passes reads CURVELINE_NO_CACHE once, at import, so cells use the cache; on a model whose
  `make check-cache` failed, run `from curveline import passes; passes.USE_CACHE = False` first.
- Rerun guard: before anything from a kernel informs a frozen spec, `kernel rerun NAME` replays every code cell in a
  fresh kernel (`notebook.rerun.ipynb`, `rerun.json`); it fails at the first cell that errors where the original did
  not or whose stdout / result text differs (addresses and timestamps normalised; stderr ignored; images by
  presence). An original error counts as reproduced when the replay raises the same exception type; its message and
  traceback are not compared (the code's behaviour since 9 Dec, approved as the rule in review 6). Stop the kernel
  first or free its model: the rerun loads its own.
- Refusal: `kernel start NAME --local-only` (and any NAME containing "refusal") writes LOCAL_ONLY.txt, so `pull`
  never copies the run dir. In such a kernel `exec` prints no output (review 6): only the cell's status, its number of
  outputs, figure file names and an error's exception type; the outputs stay in the notebook on the box. `exec ...
  --show-output` prints them, for a cell whose output is non-text (numbers, shapes, aggregates), never completions.
  Numbers to keep after the box is gone: `ex.save_numbers(RUN_DIR, "name.jsonl", rows)` (ids, labels, scores; no
  text) writes them to `<run dir>.numbers/`, which `pull` copies. `pull` and `restore` never copy
  `runs/explore/.kernels/` (connection files).

### Day-1 checks (curveline.day1_checks; review 6: metric)
Four looks before the first steering run, each a function over the repo's passes (prompt cache, hooks, readouts), run
in a kernel with the model loaded (cells above: `model, tok, spec`; rows `rs` at one cue, their readouts `ros`,
harvested `acts` at a candidate layer `L`, unsteered values `vals`). They inform the design and gate nothing; quote
their numbers on the question's card.
```python
import numpy as np

from curveline import analysis, passes, readouts, steer
from curveline import day1_checks as d1

lv = ex.levels(rs)
held = [2.0, 5.0]  # the spec's held-out levels (budget, review 6)
train = sorted(set(lv.tolist()) - set(held))
mg = analysis.margin(vals, lv, train, 0.5, "behaviour", held)  # the margins X per held-out level
d1.level_spread(vals, lv, mg["per_level"])  # (a) sd / X per held-out level
end = readouts.end_ids(tok, spec)
conts = passes.replies(model, tok, rs[:32], tokens=16, end=end)  # unsteered greedy replies (ids)
fit = analysis.fit_arms(acts[np.isin(lv, train)], lv[np.isin(lv, train)], None, k_pca=3)
fn = steer.arm_fn(fit, "affine", 4.0, 0.5)  # 4 is a training level on purpose: day 1 never uses held-out centroids
d1.kl_share(model, tok, rs[:32], conts, lambda i: fn, layer=L)  # (b) share of KL at the readout token
shifts = d1.centroid_shifts(acts, lv, 4.0)  # mu(4) - mu(q) per row level q
goal = float(np.mean(vals[lv == 4.0]))
d1.patch_sweep(model, tok, rs[:64], ros[:64], shifts, layer=L, positions=8, goal=goal)  # (c) where it is read
d1.sampled_agreement(model, tok, rs[:48], ros[:48], end=end, n=8, max_new_tokens=32)  # (d) p_call vs 8 samples
# (e) review 7: massive activations at the read token (the harvest's reads, the neutral reads as the reference)
d1.massive_activations({L: acts}, {L: ref})  # per candidate layer; ref = the harvest's acts_L*.npz "ref"
```
- (a) `error_rise_over_margin`: how much a line biased by two margins raises the old per-row mean |error|, in
  margins (with sd = 8X it is ~0.2X). Below 1 at a level: the old metric cannot see a full-step bias there.
- (b) `share_mean` near 1: the readout-position KL is mostly the readout moving; `mean_kl_per_continuation_token`
  is the collateral damage the confirms now match on (exp12 params.collateral).
- (c) `best` should be -1 (decision rows) or next to it; a larger change earlier says the read position is late.
- (d) `rate_first` vs `p_first` is the same quantity (sampling noise only); `rate_any` vs `p_first` (`r_any`,
  `mean_abs_diff_any`, `same_side`) says whether the first-token proxy tracks the call the model actually makes.
- (e) `massive` (a top dimension's mean |value| >= 100x the median) or spikes the whitener finds at the candidate
  layers: switch the steering fit to `pc_space: spike_whitened` (exp12 pick and confirm params; the off-line PCs are
  then chosen after the neutral reads' spike whitener, the edits stay raw). Zach's call, before the first pick; quote
  the per-layer ratios and spike counts on the card.
- Cost (estimates, not measured): (a) none; (b) one 16-token greedy reply per row and one cached suffix pass; (c) 8
  one-token conditions; (d) 8 sampled replies per row: each a minute or two on 32-64 rows of a 27-31B model; (e)
  CPU only, seconds per layer.

## The prompt cache check
`make check-cache MODEL=<key>` must have passed on the box before any exp12 job on that model: day 1 checks both big
models, and later plans reuse the passed reports (`cache/check_cache_*.json`, which `pull` and `restore` carry). The
check (scripts/check_cache.py, ~7-9 GPU-min, most of it the model load) compares the cached and whole-prompt paths on
real rows for every kind of edit and readout the steering jobs use: decision-position edits (affine at three lambdas,
curve, random), the scope edit (layers L..L+4 x the last 3 tokens), the source-token edit (the budget digit only: a
~0.8-1.7k-token suffix), the second-pass P(verify) and two-digit readouts, and short left-padded rows (months, lists,
QA). Per row set it also gates the rows without an edit, against a rounding floor measured first (day-1 fixes: the
same unedited rows through the whole-prompt path at batch size 1 vs 8; bf16 rounding alone can exceed 1e-3 nats):
max over rows of KL(cached || whole) <= max(1e-3 nats, 2 x the floor's p95 KL) and of |dvalue| <= max(0.02, 2 x the
floor's p95 |dvalue|) (review 6: p95 over rows, an observed row, so one outlier row cannot loosen them); every
condition's mean |dvalue| <= max(0.005, 2 x the floor's mean |dvalue|). The report has the floor, the thresholds,
max, p95 and the worst row. A FAIL means `CURVELINE_NO_CACHE=1` for that model's exp12 jobs (whole-prompt passes;
the confirms then take hours each, not minutes: see the cost note below). The lanes preflight refuses a dirty tree,
unpinned models, an unchecked cache for exp12 jobs, a missing Gate B run or a missing confirm spec.

## Time and cost (one H200, estimates)
**This table is the single source for GPU time and money**; every other doc points here. Every number is an
ESTIMATE until `done.json` seconds replace it. Rows marked R6 / R7 are the review 6 / review 7 additions (10 Dec),
also estimates, split by phase. $ = wall clock x $3.50-4.00/h; the dry run and storage are off the H200 and come last.

| Row (week) | Phase | Big lane GPU-h | Small lane (beside) | CPU lane (beside) | Wall clock h | $ at $3.50-4.00/h |
| --- | --- | --- | --- | --- | --- | --- |
| 1. day1 (W1 d1) | 1 | 3.3-5.0 | 0.1-0.2 | 0.2-0.4 | 4.3-6.5 | 15-26 |
| explore week (W1 d2-5) | 1 | 1.5-4.0 | - | 0.2-0.5 | 1.8-4.6 | 6-18 |
| 2. week1 + budget pilot (W1) | 1 | 0.8-1.5 | 0.9-1.8 | 0.3-0.6 | 1.1-2.1 | 4-8 |
| 3. budget confirm (W2) | 1 | 0.3-0.5 | - | 0.1-0.2 | 0.6-1.0 | 2-4 |
| 5a. rung2 + confirm: confidence (W4; half of session 5) | 1 | 0.9-2.0 | - | 0.3-0.7 | 1.2-2.5 | 4-10 |
| R6 stats, phase 1: Qwen's confidence measure at 40 samples | 1 | 0.2-0.4 | - | - | 0.2-0.4 | 1-2 |
| R6 metric, phase 1: twins, collateral KL, misaimed (Qwen budget + confidence) | 1 | 0.3-0.7 | - | - | 0.3-0.7 | 1-3 |
| R7 method, phase 1: twin goals from the harvest, affine_norm, refits | 1 | -0.1 to 0.1 | - | - | -0.1 to 0.1 | 0 |
| **Phase 1 subtotal (H200)** | **1** | **7.2-14.2** | **1.0-2.0** | **1.1-2.4** | **9.4-17.9** | **33-71** |
| 1b. day1_gemma: Gemma's Gate B (day 1 instead, phase 1, if Qwen's misses branch 1) | 2 | 2.1-3.2 | - | - | 2.1-3.2 | 7-13 |
| 1c. e5 refusal bins (optional explore, before session 5) | 2 | 0.3-0.4 | - | - | 0.3-0.4 | 1-2 |
| 4. lists + confirm (W3) | 2 | 0.7-1.4 | - | 0.3-0.6 | 1.3-2.6 | 5-10 |
| 5b. rung2 + confirm: refusal (W4; the other half) | 2 | 0.9-2.0 | - | 0.3-0.6 | 1.2-2.4 | 4-10 |
| 6. replication + confirm (W5) | 2 | 4.1-8.1 | - | 0.9-2.1 | 4.6-9.1 | 16-36 |
| R6 stats, phase 2: the other measure runs, both refusal sampled checks | 2 | 3.4-6.0 | - | - | 3.4-6.0 | 12-24 |
| R6 metric, phase 2: the other picks and confirms | 2 | 0.6-1.3 | - | - | 0.6-1.3 | 2-5 |
| R7 method, phase 2 | 2 | -0.1 to 0.2 | - | - | -0.1 to 0.2 | 0-1 |
| **Phase 2 subtotal (H200)** | **2** | **12.0-22.6** | **-** | **1.5-3.3** | **13.4-25.2** | **47-101** |
| **H200 total** | | **19.2-36.8** | **1.0-2.0** | **2.6-5.7** | **22.8-43.1** | **80-172** |
| dry run (W0, a cheap CUDA-13 GPU) | 1 | - | - | - | 1.0-1.5 | 1-2 |
| storage, 300 GB for six weeks (~$5 / week network volume, ~$14 / week stopped pod volume) | both | - | - | - | - | 30-85 |
| **All in** | | | | | | **111-259** |

Phase 1 all in: $33-71 of H200, $1-2 for the dry run and storage while a box lives. All in, $111-259 leaves
$341-489 of headroom under the ~$600 cap. On Vast (the path) no volume is kept between sessions, so the storage row
(RunPod's volume) is an upper bound; each new box re-downloads instead, which costs setup time. Session 5 runs
confidence and refusal in one plan; the per-stage estimates do not separate them, so rows 5a and 5b are half each (an
estimate on an estimate). The slim day 1 (10 Dec) moved Gemma's Gate B and the e5 refusal look into rows 1b and 1c:
the H200 total is unchanged but for rounding. Before the docs reorganisation (10 Dec) the docs quoted four totals
that disagreed ($60-128 in the README, $64-136 in this table's session rows alone, $95-223 in the text below without
the review 6 / 7 additions, and the research report's ~90 GPU-h under $500); this table replaces them.

Sources: the explore specs' own estimates for e2 (2 x 10-15 min) and e5 (confidence 10-15, refusal 15-25 min), with
e3 and e4 at 10-20 and 15-30 min (one sweep each, cached); the perf owner's per-stage estimates (5 Dec) for
everything else, with the exp12 confirms cut 25-35% for gpu_gb 100 / 105 and the confidence / refusal confirms 15-20
min each for the sampled check at bs 32; ~5.5-7 min per cache check (the floor's batch-size-1 pass adds under a
minute); Gate B ~35-45 min more per model for the day-1 fixes' grid (~16.9k more forwards, mostly the forced choice at
3 framings x 3 cues) and ~40-60 min more for review 6 (22.5k -> 38.4k rows: multi-hop trails, the stop-sentence and
word-counter cues, the free block; free episodes 80 -> 160 as specified), scaled at the day-1 rate, not measured.
Review 6 (10 Dec, ESTIMATE; the "R6 metric" rows): twins, collateral KL (96 rows x 17 suffix tokens per
condition), the misaimed arm and the twin-scored pick add ~10-20 GPU-min per budget confirm, ~4-8 per budget pick,
~3-8 per lists / confidence / refusal confirm and ~1-3 per pick: ~25-60 GPU-min per model, 1-2 GPU-h in all
(history/INTERFACE_NOTES "[review 6: metric]"); the day-1 checks add a few kernel minutes per model.
Review 7 (10 Dec, ESTIMATE; the "R7 method" rows; history/INTERFACE_NOTES "[review 7: method]"): twins are about
cost-neutral: the harvests keep their rows (budget 1,800, p_forced 5,400; lists about the same), the budget prompts
get shorter (bases at k <= 4, so the padding targets follow a shorter longest transcript), and the twin goals are
read off the twinned harvest instead of ~900 (confirm) and ~800 (pick) whole-prompt forwards (about -2 to -5
GPU-min per budget confirm, -2 to -4 per budget pick). The affine_norm arm is one more lambda arm (about +10% of a
confirm's lambda-arm conditions): +2-5 GPU-min per budget confirm, +1-3 per lists, confidence and refusal confirm.
Cross-fit, fixed effects and the slope are CPU inside the jobs (~0.2-0.7 s per fit at d = 5120; ~1-2 min of
loo_curve refits per confirm). Net about -5 to +10 GPU-min per model before the shorter prompts' saving, at most
~$1.5 at $3.50-4.00/h over both models.
Big-lane GPU-hours set the wall clock; the small and CPU lanes run beside
them and count only where they are on the critical path (the last exp11 before a pick, the last exp13 and exp14).
Wall clock adds setup (first session ~1-1.5 h, later restarts ~10-20 min each), the pause while a confirm spec is
written with the box on (lists: 15-30 min) and those CPU tails. Rows are rounded to 0.1 h and the totals are the sums
of the rows. Replace every row with measured times as they come in (`done.json` seconds, the cache check's ms per
row x condition). The CPU-lane column predates nuisance removal in the budget and lists exp11 specs, which makes
each analysis about 3x slower (2.1 s to 5.8 s at n = 1800); measure it on the first exp11 run, since the exp11 before a
pick is on the critical path.

Before the docs reorganisation (10 Dec) the session rows alone (no R6 / R7 rows) summed to 14.8-28.1 big-lane GPU-h,
18.4-34.4 h of wall clock and $64-136; that table's row 5 (rung2 + confirm, W4: 1.8-4.0 / - / 0.6-1.3 / 2.4-4.9 /
$8-20) is now 5a + 5b.

Where the big-lane hours go (GPU-h; each row is the sum of its parts):
- day 1 = sanity 0.15-0.25, two cache checks 0.18-0.23, Gate B (exp03) on Qwen 2.00-2.95 (+0.58-0.75 for the day-1
  fixes' grid and +0.67-1.00 for review 6), the quick jobs 0.92-1.58 (e2 0.33-0.50, e3 0.17-0.33, e4 0.25-0.50, e5
  confidence 0.17-0.25) = 3.25-5.01; moved off day 1 (10 Dec): Gemma's Gate B 2.10-3.15 (the same additions; row
  1b) and e5 refusal 0.25-0.42 (row 1c);
- explore week = a budget, not an estimate: extra explore specs as the memo asks (other cues or layers, Gemma
  variants of e2 / e4), capped at 4 GPU-h, in one or two short sittings;
- week 1 (Qwen leads) = four budget harvests 0.32-0.56 (if Gate B falls back to p_forced, the main harvest and
  its two guards read three framings per base, ~3x their share), the pick 0.14-0.24, months (Gate A) 0.30-0.60,
  examples 0.06-0.13 = 0.82-1.53. Gemma leading moves Gemma's pilot and months here (+0.3-0.6) and Qwen's pilot to
  W5 (about the same net);
- W2 = the lead's budget confirm 0.33-0.52;
- W3 = lists gate 0.28-0.55, two harvests 0.16-0.28, the pick 0.14-0.24, examples 0.06-0.13, the confirm 0.10-0.23
  = 0.74-1.43;
- W4 = four vLLM runs (two measurements, two ladders) 0.97-1.97, three harvests 0.24-0.42, two picks 0.28-0.49, two
  example pages 0.12-0.25, two confirms 0.23-0.88 = 1.84-4.01 (the hand-label step is labels-only, on the CPU);
- W5 = six Gemma harvests (budget, its two guards, confidence, refusal, lists) 0.48-0.84, two vLLM measurements
  0.48-0.98, two Gemma ladders 1.00-2.00, the lists gate 0.28-0.55, four picks 0.55-0.98, months 0.35-0.70, four
  confirms 0.92-2.09 (budget 0.59-0.98, lists 0.10-0.23, confidence and refusal 0.23-0.88) = 4.06-8.14 (before the docs
  reorganisation this line said 2.08 and 8.13: an addition slip; the table row, rounded, is unchanged);
- R6 / R7 by phase: phase 1 takes Qwen's confidence measure run (half of Qwen's +0.3-0.7, rounded up) and the review
  6 metric's Qwen budget confirm, budget pick, confidence confirm and pick (18-39 GPU-min); phase 2 the rest of each
  total below. Review 7 nets about -5 to +10 GPU-min per model, split about evenly.

Review 6 (stats, 10 Dec 2026; history/INTERFACE_NOTES "[review 6: stats]"), in the table as the "R6 stats" rows, all
estimates: the two measure runs per model draw 40 samples (was 20), +0.3-0.7 GPU-h per model (W4 Qwen, W5 Gemma);
the refusal confirm's sampled check draws 8 replies of 256 tokens (was 4 of 64), up to ~8x its decode tokens,
+1.5-2.5 GPU-h per refusal confirm (an upper end: refusals stop early), with the guard at bs 64 adding minutes; the
confidence sampled check (8 x 32 tokens, was 4 x 64) is about unchanged; discreteness at 4 random directions adds
minutes per confirm. Together about +3.6-6.4 GPU-h over both models (~$13-26). CPU lane: the exp11 / exp01 sweeps
draw 700 nulls per layer (was 200), so their null part takes ~3.5x; measure it on the first exp11 (it sits on the
critical path before a pick).

The dry run (~$1-2 on a cheap GPU) and storage (300 GB: ~$30 on a network volume over six weeks, ~$85 on a
stopped pod volume) are the table's last rows; all in, see its "All in" row (before the docs reorganisation this line
said $95-223, which left out the R6 / R7 rows). At RunPod's Secure rate ($5.29/h) the GPU part is ~1.3-1.5x. Without
the prompt cache (a failed check) the exp12 picks and confirms return to whole-prompt cost (the old estimate for one
budget confirm was 14.5-26 h): about 55-105 GPU-hours more over the six weeks ($190-420), which could break the cap.
Drop the Gemma replication of the non-headline rungs first.

## Tests on the CPU
`make check` (ruff, pyright, pytest without the `model` and `slow` markers). When several test runs or a CPU stage
share the machine, run `OMP_NUM_THREADS=1 make check`: pipeline.Pool sizes its workers from OMP_NUM_THREADS, and
BLAS threads otherwise oversubscribe the cores. `make test-model` (real tokenizers and templates) runs on the box.

## Before each confirmatory run
- The spec is committed and the tree is clean (the runner and the lanes preflight refuse otherwise).
- No value in it says PROPOSED: approve or change each one and drop the marker (comments count). The runner and the
  lanes preflight refuse a `confirmatory: true` spec that still has one and list the keys (review 6); `--smoke` runs
  it as is. Which keys, per gate: "Sign-offs" above.
- `pilot_history` says what ran before (the pick's run dir, the explore runs that shaped it); any later change goes in
  `deviations` with a date, written before the confirmatory numbers are seen.
- After the run: copy `gate_note.md` into the doc tab and `docs/gates/`; add VERIFIED.md cards only after you rerun
  the recompute script and read the examples.

Parked rungs (length on Qwen3.5-9B / Qwen3.6-27B, synthetic ABC on Qwen3.5-9B-Base) stay out of every plan; their
specs say [PARKED] and their models are in no download session.

## Appendix: RunPod (`make day1`, a persistent volume)
The original path, kept for a RunPod box (or any box you ssh into and run from directly). On the box, `make lanes
PLAN="a.yaml b.yaml" [ARGS=--skip-done]` replaces `bash scripts/box.sh lanes a.yaml b.yaml [-- --skip-done]`, and
`make run JOB=...` runs one job in its own tmux session.

Dry run (W0) on a cheap CUDA-13 GPU (RunPod: a CUDA 13 template; Vast: CUDA filter >= 13.0), any GPU >= 16 GB,
>= 50 GB of disk; about 1-1.5 h, ~$1-2:
```bash
git clone <repo-url> && cd curve-or-line
echo "HF_TOKEN=<token>" > .env   # read token; accept the google/gemma-2-9b licence with this account first
make dryrun                      # setup_box (SESSION=dryrun), make check, make test-model, make vllm-smoke (an 8 GB
                                 # share), make pin (every session-1 model, Hub API only), then the lanes runner on
                                 # the 0.8B: one GPU sanity run beside one CPU sanity run (--smoke)
git add configs/revisions.json && git commit -m "Pin model revisions" && git push
```
Before renting the H200:
- **Driver for CUDA 13.** torch 2.15 (CUDA 13.2) and vLLM 0.34 (torch 2.14, CUDA 13.0) have no CUDA 12 build;
  `setup_box.sh` stops on a driver older than R580.
- **Pins.** The vLLM venv installs exactly `configs/vllm.lock.txt` (review 6: vllm 0.34.0 and its ~200 dependencies,
  resolved 10 Dec 2026 for Python 3.12 on x86_64 Linux; `make lock-vllm` re-resolves, and a new lock is said in the
  next job spec like a model repin). The main env is uv.lock; model revisions are configs/revisions.json.
- **Disk: 300 GB on a volume that survives a stop.** Session 1 downloads 175 GB (configs/prefetch.txt: Qwen3.6-27B
  55.6, Gemma-4-31B-it 62.5, Gemma-2-9B 37.0 in F32, Qwen3-8B-Base 16.4, the 0.8B and the guard 3.2); the venvs and
  uv cache add ~30 GB, results ~40 GB; `setup_box.sh` checks for 249 GB. Every later session uses the same models.
  RunPod: a network volume (about $0.07/GB-month, ~$21/month for 300 GB; check the console) mounted at /workspace,
  repo cloned there; a pod volume costs about $0.10/GB-month running and $0.20 stopped (~$60/month stopped). Keep
  the volume between sessions: results/ and runs/ are not in git.
- **Pins committed** (W0) and the repo pushed; git credentials on the box for the confirm-spec commits.

Day 1:
```bash
cd /workspace && git clone <repo-url> && cd curve-or-line && echo "HF_TOKEN=<token>" > .env
make day1        # setup_box (SESSION=session1; downloads only the 0.8B now), make test-model, then day1.yaml in tmux
make lanes PLAN=configs/plans/day1_gemma.yaml   # after day1 ends, only if Qwen's Gate B misses branch 1
```
Starting a later session (the volume keeps the venvs, models, pins, results and `cache/check_cache_*.json`):
```bash
cd /workspace/curve-or-line && git pull
SESSION=session1 bash infra/setup_box.sh     # idempotent: a few minutes; the disk check counts cached models
make lanes PLAN=configs/plans/<plan>.yaml    # checks in the foreground, then the plan in tmux
```
