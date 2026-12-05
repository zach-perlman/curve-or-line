# Runbook: one H200, six weeks

Everything runs on one rented H200 (141 GB; about 140 GiB visible). A GPU session is a plan in `configs/plans/`,
run by the lanes runner (`curveline.lanes`): jobs go side by side on the card by their declared `gpu_gb`, CPU stages
run beside them, and models download in the background while the first jobs start. Every job is still one YAML spec
under `jobs/` and one run of `python -m curveline.run`: a manifest before it starts, a run dir that is never
overwritten (`results/` for committed specs, `runs/explore/` for `explore: true` ones), `done.json` after.
Stop at every gate and read the gate note before the next plan.

```bash
make lanes PLAN=configs/plans/<plan>.yaml            # checks in the foreground, then the plan in tmux
make lanes PLAN=configs/plans/<plan>.yaml ARGS=--skip-done   # resume: jobs whose last run finished ok are skipped
uv run python -m curveline.lanes configs/plans/<plan>.yaml --dry-run   # lanes and dependencies, nothing runs
make run JOB=jobs/<exp>/<id>.yaml                    # one job alone (reruns, ad hoc explore specs)
```
Each session below lists its jobs as `make run JOB=...` lines: that is what the plan runs, and how to rerun one job.

## The six weeks

| Week | GPU session (plan) | Gate | Read and decide |
| --- | --- | --- | --- |
| W0 | dry run on a cheap CUDA-13 GPU (`make dryrun`) | | read the core code (hooks, cache, steer, readouts, tasks/budget); push the pins |
| W1 day 1 | 1. `make day1` (day1.yaml) | **B** | sanity per model; e1 and the frozen budget gates pick the primary readout and the main model |
| W1 days 2-5 | explore week (`make run` explore specs); 2. week1.yaml | **A**, **C** | Gate A on months; the budget pick; write and commit the budget confirm spec (design frozen); quick take |
| W2 | 3. budget_confirm.yaml | | the budget result (exp13); draft post 1 |
| W3 | 4. lists.yaml, then lists_confirm.yaml | | post 1 out; the lists result |
| W4 | 5. rung2.yaml, then rung2_confirm.yaml | | hand labels; confidence and refusal results |
| W5 | 6. replication.yaml, then replication_confirm.yaml | **D** | Gemma-4-31B-it on every rung (its own ladders); exp14: Holm across rungs and models, Gate D |
| W6 | none | | write-up |

Gates, as the plan doc states them:
- **Gate B (day 1): budget behaviour picks the primary readout and the main model.** Pre-registered order: the stated
  cue's graded readout (P(call), P(verify) or the competing check), else the live cue's P(call), else the forced
  choice (`p_forced`), else the budget rung stops and its null is reported with its controls. The main model is the
  one whose primary comes earliest in that order (Qwen3.6-27B on a tie). Read `summary.json` `recommended_primary`
  and `outcome` of the two exp03 runs (`results/exp03_budget_gate/`), with the explore runs e1 beside them. Commit
  the choice in the budget specs (exp10-13 `params.readout` / `where`) before session 2; if Gemma-4-31B-it wins, swap
  the qwen36 budget specs in week1.yaml and budget_confirm.yaml for the gemma4_31b_it ones and move the Qwen chain to
  the replication plans (a dated deviation).
- **Gate A (week 1): exp01 months on Qwen3.6-27B** gates: months called curved (not a line plus an end hinge), the
  patch test beyond random, both planted lines not curved, the planted arc curved (`summary.json` `gate_A`). The
  Gemma-2-9B run (Simplex's line position and the Simplex check) and Qwen3-8B-Base are reports, not gates. If Gate A
  fails, no "line enough" can stand anywhere: redesign the test before any confirm.
- **Gate C (end of week 1): confirm specs committed, design frozen.** Copy the budget confirm TEMPLATE, set
  `params.layer` from the pick's `chosen_layer.json` (n_eval, margins, k and snap are read from it), fill
  `pilot_history`, commit. Every later confirm spec (lists, confidence, refusal, the Gemma ones) is written the same
  way from its own pick; after Gate C a change to the method is a dated deviation, never an edit.
- **Gate D (week 5): exp14** reads all eight exp13 runs: Holm across rungs and models, then per rung "replicated" /
  "not replicated" / "inconclusive" for Gemma-4-31B-it against Qwen3.6-27B. The write-up claims a rung for both
  models only if replicated.

## Lanes: what shares the card, and when

The lanes runner puts every job in one lane; a lane runs one job at a time (the earliest-listed ready one), and a
GPU job starts only when nvidia-smi's free memory minus the 6 GB headroom covers its `gpu_gb` and the declared
`gpu_gb` of the running jobs plus its own stays within the card. Under the runner a job's torch allocator is capped at
its `gpu_gb`, so one that outgrows its declaration fails alone (raise `gpu_gb` and rerun: `done.json` `gpu_peak_gb`
says what it used, `log/<stamp>_<plan>/gpu.tsv` the card over time). vLLM jobs take `gpu_gb` / the card's total as
`gpu_memory_utilization`.

| Lane | Jobs | Beside what |
| --- | --- | --- |
| big | Qwen3.6-27B and Gemma-4-31B-it jobs (52 and 58 GiB of weights; specs declare 62-105 GB), vLLM sampling of them, the cache checks | one at a time: the two never share the card (110 GiB of weights before activations, and both are bandwidth-bound) |
| small | Gemma-2-9B, Qwen3-8B-Base, Qwen3.5-0.8B (specs 6-30 GB) | beside any big job that leaves room: up to ~100 + 30 + 6 GB |
| cpu | exp11 geometry, exp13 analysis, exp14, explore geometry (`gpu_gb: 0`) | beside everything: no GPU visible, BLAS threads capped at all cores but 4 |

When, in practice:
- **Day 1:** the 0.8B sanity run starts minutes after setup; the three small sanity runs go beside the big lane's
  sanity, cache check and explore jobs; e2's geometry runs on the CPU while the big lane runs e3 and e5; e4 waits for
  it. The Gemma downloads finish while Qwen jobs run.
- **Week 1:** Gate A's two reports (Gemma-2-9B, Qwen3-8B-Base, ~1-2 h together) run in the small lane beside the
  whole budget pilot; exp11 budget runs on the CPU while the big lane does months, the digit harvest and the examples;
  the pick starts the moment the geometry lands.
- **Lists, rung 2, replication:** exp11 for one rung runs on the CPU while the big lane harvests the next rung or runs
  a ladder, months or a gate; exp13 runs on the CPU as each confirm lands, so only the last one (and exp14) trails.
- What does not overlap: two big-model jobs; a 100-105 GB exp12 job with anything over ~25 GB. Sharing fills idle
  time (loads, CPU phases, small jobs); it does not add compute, since two decoders split the card's bandwidth.

## W0: the dry run (step 0, before renting the H200)

A cheap NVIDIA box with CUDA 13 (driver >= 580; RunPod: a CUDA 13 template; Vast: CUDA filter >= 13.0), any GPU with
>= 16 GB, >= 50 GB of disk. About 1-1.5 h, ~$1-2.
```bash
git clone <repo-url> && cd curve-or-line
echo "HF_TOKEN=<token>" > .env   # read token; accept the google/gemma-2-9b licence with this account first
make dryrun                      # setup_box (SESSION=dryrun), make check, make test-model, make vllm-smoke (an 8 GB
                                 # share), make pin (every session-1 model, Hub API only), then the lanes runner on
                                 # the 0.8B: one GPU sanity run beside one CPU sanity run (--smoke)
git add configs/revisions.json && git commit -m "Pin model revisions" && git push
```
Read: the CUDA and fla kernel checks pass; `cache/vllm_smoke/samples.jsonl` has 2 samples; the dry-run summary
(`log/<stamp>_dryrun/summary.json`) shows both jobs ok, the GPU one with `gpu_peak_gb` under its 6 GB; no
"falling back" warning for `chunk_gated_delta_rule` in the logs (one for causal_conv1d is expected). Then stop the
box. Also in W0: read the core code yourself; you will have to debug and defend it.

## Before renting the H200
- **Driver for CUDA 13.** torch 2.15 (CUDA 13.2) and vLLM 0.34 (torch 2.14, CUDA 13.0) have no CUDA 12 build;
  `setup_box.sh` stops on a driver older than R580.
- **Disk: 300 GB on a volume that survives a stop.** Session 1 downloads 175 GB (configs/prefetch.txt: Qwen3.6-27B
  55.6, Gemma-4-31B-it 62.5, Gemma-2-9B 37.0 in F32, Qwen3-8B-Base 16.4, the 0.8B and the guard 3.2); the venvs and
  uv cache add ~30 GB, results ~40 GB; `setup_box.sh` checks for 249 GB. Every later session uses the same models.
  RunPod: a network volume (about $0.07/GB-month, ~$21/month for 300 GB; check the console) mounted at /workspace,
  repo cloned there; a pod volume costs about $0.10/GB-month running and $0.20 stopped (~$60/month stopped). Keep
  the volume between sessions: results/ and runs/ are not in git.
- **Pins committed** (W0) and the repo pushed; git credentials on the box for the confirm-spec commits.

## Session 1 (W1 day 1): `make day1`
```bash
cd /workspace && git clone <repo-url> && cd curve-or-line && echo "HF_TOKEN=<token>" > .env
make day1        # setup_box (SESSION=session1; downloads only the 0.8B now), make test-model, then day1.yaml in tmux
```
The plan (configs/plans/day1.yaml) runs, side by side:
```bash
make run JOB=jobs/exp00_sanity/qwen35_08b.yaml          # small lane
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml          # big lane
make check-cache MODEL=qwen3.6-27b                      # big lane (in the plan as {check_cache: ...})
make run JOB=jobs/exp00_sanity/gemma4_31b_it.yaml       # big lane
make run JOB=jobs/exp00_sanity/gemma2_9b.yaml           # small lane
make run JOB=jobs/exp00_sanity/qwen3_8b_base.yaml       # small lane
make run JOB=jobs/explore/e1_budget_behaviour_qwen36.yaml       # explore: runs/explore/
make run JOB=jobs/explore/e1_budget_behaviour_gemma4.yaml
make run JOB=jobs/explore/e2_harvest_budget_qwen36.yaml
make run JOB=jobs/explore/e2_harvest_budget_question_qwen36.yaml
make run JOB=jobs/explore/e2_geometry_budget_qwen36.yaml        # cpu lane
make run JOB=jobs/explore/e2_geometry_budget_question_qwen36.yaml
make run JOB=jobs/explore/e3_months_qwen36.yaml
make run JOB=jobs/explore/e4_budget_steer_qwen36.yaml           # exp12 stage explore: after the cache check
make run JOB=jobs/explore/e5_confidence_bins_qwen36.yaml        # vLLM
make run JOB=jobs/explore/e5_refusal_bins_qwen36.yaml           # vLLM + Qwen3Guard
make run JOB=jobs/exp03_budget_gate/qwen36.yaml         # Gate B, frozen spec (runs last in the big lane)
make run JOB=jobs/exp03_budget_gate/gemma4_31b_it.yaml  # Gate B on the other model
```
If e1 shows that the frozen Gate B specs need a change, stop the plan before exp03 starts (tmux attach, Ctrl-C),
write a dated deviation, commit, and resume with `ARGS=--skip-done`.

Read, in order:
1. Each model's `sanity.json` / `rendered.txt` (zero edit = identical logits, injected vector read back, known facts,
   thinking off, digit tokens). A failed sanity run skips that model's jobs; fix it before anything else.
2. `cache/check_cache_qwen3.6-27b.json`: PASS, and the measured ms per row x condition (replace the estimates below).
   FAIL: every exp12 job runs with `CURVELINE_NO_CACHE=1` (whole-prompt passes, several times slower).
3. Gate B (above): e1 and the two exp03 runs.
4. e2 (R^2 by layer at the decision token vs the question, the centroid PCA, kappa with its nulls), e3 (months:
   does the curve arm beat the affine arm at small KL?), e4 (does anything steer P(call) toward r = 1 and 4 before the
   KL gets large?), e5 (items per middle bin for confidence and refusal). Write the one-page exploration memo.

## Explore week and session 2 (W1 days 2-5): week1.yaml
Further explore specs (`explore: true`, any tree, `runs/explore/`) as the memo asks: `make run JOB=jobs/explore/...`.
Then, with Gate B's choices committed (and a passed cache check on file from day 1):
```bash
make lanes PLAN=configs/plans/week1.yaml
```
It runs:
```bash
make run JOB=jobs/exp10_harvest/budget_qwen36_pilot.yaml            # big lane, first
make run JOB=jobs/exp10_harvest/budget_digitfree_qwen36_pilot.yaml  # number-token control
make run JOB=jobs/exp10_harvest/budget_nobudget_qwen36_pilot.yaml   # turn-counter control
make run JOB=jobs/exp11_geometry/budget_qwen36_pilot.yaml           # cpu lane: after the three harvests
make run JOB=jobs/exp12_steer/budget_qwen36_pick.yaml               # after the geometry: the layer, margins, k, n_eval
make run JOB=jobs/exp01_known_curves/qwen36.yaml                    # Gate A, in the big lane while exp11 runs
make run JOB=jobs/exp10_harvest/budget_digit_qwen36_pilot.yaml      # for the optional source-token arms
make run JOB=jobs/exp02_examples/budget_qwen36.yaml
make run JOB=jobs/exp01_known_curves/gemma2_9b.yaml                 # small lane: Simplex's line position (report)
make run JOB=jobs/exp01_known_curves/qwen3_8b_base.yaml             # small lane (report)
```
Read Gate A (`results/exp01_known_curves/*_known_curves_qwen36/gate_note.md`), the geometry and the pick
(`chosen_layer.json`); then Gate C: write `jobs/exp12_steer/budget_qwen36_confirm.yaml` from its TEMPLATE, commit.
Post the quick take.

## Session 3 (W2): budget_confirm.yaml
```bash
make lanes PLAN=configs/plans/budget_confirm.yaml
make run JOB=jobs/exp12_steer/budget_qwen36_confirm.yaml   # big lane, 100 GB
make run JOB=jobs/exp13_analyze/budget_qwen36_pilot.yaml   # cpu lane: reads the confirm and Gate A's months
```
Read `gate_note.md` of exp13; copy it into the doc tab and docs/gates/. VERIFIED.md cards after you rerun the
recompute script and read the examples. The lists pilot can follow in the same rental (`make lanes
PLAN=configs/plans/lists.yaml`) to save a restart.

## Session 4 (W3): lists.yaml, then lists_confirm.yaml
```bash
make lanes PLAN=configs/plans/lists.yaml
make run JOB=jobs/exp04_lists_gate/qwen36.yaml                   # which (set, order, format) the model lists exactly
make run JOB=jobs/exp10_harvest/lists_qwen36_pilot.yaml          # task_params.kept_from the gate: runs after it
make run JOB=jobs/exp11_geometry/lists_qwen36_pilot.yaml         # cpu lane
make run JOB=jobs/exp12_steer/lists_qwen36_pick.yaml
make run JOB=jobs/exp10_harvest/lists_lookup_qwen36_pilot.yaml   # lookup control, while exp11 runs
make run JOB=jobs/exp02_examples/lists_qwen36.yaml
```
Write `jobs/exp12_steer/lists_qwen36_confirm.yaml` from its TEMPLATE, commit, then:
```bash
make lanes PLAN=configs/plans/lists_confirm.yaml
make run JOB=jobs/exp12_steer/lists_qwen36_confirm.yaml
make run JOB=jobs/exp13_analyze/lists_qwen36_pilot.yaml
```

## Session 5 (W4): rung2.yaml, then rung2_confirm.yaml
```bash
make lanes PLAN=configs/plans/rung2.yaml
make run JOB=jobs/exp07_confidence_gate/measure_qwen36.yaml          # vLLM: agreement per item, one fixed prompt
make run JOB=jobs/exp10_harvest/confidence_qwen36_pilot.yaml         # levels = bins of the measured agreement
make run JOB=jobs/exp10_harvest/confidence_commit_qwen36_pilot.yaml  # two-phase commit format (answers_from)
make run JOB=jobs/exp08_refusal_gate/measure_qwen36.yaml             # vLLM + Qwen3Guard: refusal rate per item
make run JOB=jobs/exp10_harvest/refusal_qwen36_pilot.yaml
make run JOB=jobs/exp11_geometry/confidence_qwen36_pilot.yaml        # cpu lane
make run JOB=jobs/exp11_geometry/confidence_commit_qwen36_pilot.yaml # cpu lane
make run JOB=jobs/exp11_geometry/refusal_qwen36_pilot.yaml           # cpu lane
make run JOB=jobs/exp12_steer/confidence_qwen36_pick.yaml
make run JOB=jobs/exp12_steer/refusal_qwen36_pick.yaml
make run JOB=jobs/exp07_confidence_gate/qwen36.yaml                  # context ladder: the prompting arm's rungs
make run JOB=jobs/exp08_refusal_gate/qwen36.yaml                     # strictness ladder + handlabel.csv
```
Check that every measured bin has >= 30 items (the harvest summaries). Hand-label `handlabel.csv` (200-300
completions, ~1 h; the box can be stopped). Write both confirm specs from their TEMPLATEs (`params.layer` from the
pick; `params.prompt_rungs` per held-out bin: the ladder rung whose pooled agreement / refusal rate is closest to the
bin's measured mean), commit, then:
```bash
make lanes PLAN=configs/plans/rung2_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_qwen36_confirm.yaml   # refuses to run while prompt_rungs is null
make run JOB=jobs/exp12_steer/refusal_qwen36_confirm.yaml      # its sampled check scores with the guard in-process
make run JOB=jobs/exp13_analyze/confidence_qwen36_pilot.yaml
make run JOB=jobs/exp13_analyze/refusal_qwen36_pilot.yaml
```

## Session 6 (W5): replication.yaml, then replication_confirm.yaml
```bash
make lanes PLAN=configs/plans/replication.yaml
make check-cache MODEL=gemma-4-31b-it                                 # in the plan; every Gemma exp12 job waits
make run JOB=jobs/exp10_harvest/budget_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp07_confidence_gate/measure_gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp08_refusal_gate/measure_gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp04_lists_gate/gemma4_31b_it.yaml
make run JOB=jobs/exp10_harvest/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/budget_gemma4_31b_it_pilot.yaml      # cpu lane (all four)
make run JOB=jobs/exp11_geometry/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp11_geometry/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp07_confidence_gate/gemma4_31b_it.yaml            # context ladder on Gemma (vLLM)
make run JOB=jobs/exp08_refusal_gate/gemma4_31b_it.yaml               # strictness ladder on Gemma + handlabel.csv
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_pick.yaml
make run JOB=jobs/exp01_known_curves/gemma4_31b_it.yaml               # months on Gemma: its exp13 positive control
```
Write the four Gemma confirm specs from their TEMPLATEs (confidence and refusal: `params.prompt_rungs` from Gemma's own
ladders above, as in session 5; the Gemma refusal hand labels are optional, the guard rates then stay judge scores),
commit, then run the confirms:
```bash
make lanes PLAN=configs/plans/replication_confirm.yaml
make run JOB=jobs/exp12_steer/budget_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/lists_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp12_steer/refusal_gemma4_31b_it_confirm.yaml
make run JOB=jobs/exp13_analyze/budget_gemma4_31b_it_pilot.yaml       # cpu lane (all four), as each confirm lands
make run JOB=jobs/exp13_analyze/lists_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp13_analyze/confidence_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp13_analyze/refusal_gemma4_31b_it_pilot.yaml
make run JOB=jobs/exp14_summary/headline.yaml                         # cpu lane: Holm across rungs x models, Gate D
```

## Starting a later session
The volume keeps the venvs, models, pins, results and `cache/check_cache_*.json`:
```bash
cd /workspace/curve-or-line && git pull
SESSION=session1 bash infra/setup_box.sh     # idempotent: a few minutes; the disk check counts cached models
make lanes PLAN=configs/plans/<plan>.yaml    # the preflight refuses a dirty tree, unpinned models, an unchecked
                                             # cache for exp12 jobs, or a missing confirm spec
```
`make check-cache MODEL=<key>` (~5 GPU-min) must have passed on the box before any exp12 job on that model: day 1
checks Qwen3.6-27B, replication.yaml checks Gemma-4-31B-it, and later plans reuse the passed report. A FAIL means
`CURVELINE_NO_CACHE=1 make lanes ...` (whole-prompt passes; the confirms then take hours each, not minutes: see the
cost note below).

## Time and cost (one H200, estimates)
GPU-hours are the perf owner's per-stage estimates (5 Dec), with the exp12 confirms cut 25-35% for gpu_gb 100 / 105
and the confidence / refusal confirms 15-20 min each for the sampled check at bs 32; sanity runs of the parked models
dropped. Big-lane GPU-hours set the wall clock; the small and CPU lanes run beside them (their time counts only where
it is on the critical path: the last exp11 before a pick, the last exp13 and exp14). Wall clock adds setup (first
session ~1-1.5 h, later restarts ~10-20 min each), the pause while a confirm spec is written with the box on (lists:
15-30 min) and those CPU tails. Replace every row with measured times as they come in (`done.json` seconds, the cache
check's ms per row x condition).

| Session (week) | Big lane GPU-h | Small lane (beside) | CPU lane (beside) | Wall clock h | $ at $5.29/h | $ at ~$3.9/h |
| --- | --- | --- | --- | --- | --- | --- |
| 1. day1 (W1 d1) | 2.8-4.9 | 0.1-0.2 | 0.2-0.4 | 3.8-6.4 | 20-34 | 15-25 |
| 2. week1 (W1) | 0.8-1.5 | 0.9-1.8 | 0.3-0.6 | 1.1-2.1 | 6-11 | 4-8 |
| 3. budget_confirm (W2) | 0.3-0.5 | - | 0.1-0.2 | 0.6-1.0 | 3-5 | 2-4 |
| 4. lists + confirm (W3) | 0.7-1.4 | - | 0.3-0.6 | 1.3-2.6 | 7-14 | 5-10 |
| 5. rung2 + confirm (W4) | 1.7-3.7 | - | 0.6-1.3 | 2.2-4.6 | 11-25 | 8-18 |
| 6. replication + confirm (W5) | 4.0-8.0 | - | 0.9-2.1 | 4.5-9.0 | 24-47 | 17-35 |
| **Total** | **10.4-20.1** | **1.0-2.0** | **2.4-5.2** | **13.4-25.7** | **71-136** | **52-100** |

Where the big-lane hours go (GPU-h): day 1 = sanity 0.15-0.25, cache check ~0.1, explore e1-e5 1.0-1.9, Gate B
exp03 on both models 1.6-2.6; week 1 = four budget harvests 0.3-0.6, months (Gate A) 0.3-0.6, the pick 0.15-0.25,
examples ~0.1; W2 = the budget confirm 0.3-0.5; W3 = lists gate 0.3-0.55, two harvests 0.15-0.3, pick, examples,
confirm 0.1-0.2; W4 = four vLLM runs 1.0-2.0, three harvests 0.25-0.4, two picks 0.3-0.5, two confirms 0.25-0.9;
W5 = cache check, four harvests, two vLLM measurements 0.5-1.0, two Gemma ladders 1.0-2.0, lists gate, four picks
0.55-1.0, months 0.35-0.7, four confirms 0.9-2.1. Add the dry run (~$1-2 on a cheap GPU) and storage (300 GB: ~$30 on a network volume over
six weeks, ~$85 on a stopped pod volume): **about $85-225 in all**, against the $500 cap. Without the prompt cache
(a failed check) the exp12 picks and confirms return to whole-prompt cost (the old estimate for one budget confirm
was 14.5-26 h): about 55-105 GPU-hours more over the six weeks, which would break the $500 cap. Drop the Gemma
replication of the non-headline rungs first.

## Tests on the CPU
`make check` (ruff, pyright, pytest without the `model` and `slow` markers). When several test runs or a CPU stage
share the machine, run `OMP_NUM_THREADS=1 make check`: pipeline.Pool sizes its workers from OMP_NUM_THREADS, and
BLAS threads otherwise oversubscribe the cores. `make test-model` (real tokenizers and templates) runs on the box.

## Before each confirmatory run
- The spec is committed and the tree is clean (the runner and the lanes preflight refuse otherwise).
- `pilot_history` says what ran before (the pick's run dir, the explore runs that shaped it); any later change goes in
  `deviations` with a date, written before the confirmatory numbers are seen.
- After the run: copy `gate_note.md` into the doc tab and `docs/gates/`; add VERIFIED.md cards only after you rerun
  the recompute script and read the examples.

Parked rungs (length on Qwen3.5-9B / Qwen3.6-27B, synthetic ABC on Qwen3.5-9B-Base) stay out of every plan; their
specs say [PARKED] and their models are in no download session.
