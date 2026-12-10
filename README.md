# Curve or line?

Can one direction in a model's residual stream set a graded, safety-relevant quantity — tool calls left, list items
left, words left, beats left in a bar, confidence, refusal firmness — to a chosen **held-out, in-between** level?
Where it can't, is the quantity curved, and does steering along the curve fix it?

Solo project by Zach Perlman. Status: code written and tested on CPU (tiny random models); no GPU results yet.

**Start here: [docs/PIPELINE.md](docs/PIPELINE.md)**, the whole pipeline on one page (stages, arms, phases). The
current design: [docs/SPEC.md](docs/SPEC.md). Commands, gates and the one cost table: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Quick start
```bash
uv sync && make check          # ruff, pyright, unit tests (CPU, no network)
make dryrun                    # step 0 on a cheap CUDA-13 GPU (~$2): setup, tests, vLLM, pins, the lanes runner
                               # then commit + push configs/revisions.json (the pins)
make day1                      # on the H200 (driver >= 580, 300 GB disk): setup, then sanity, the cache checks,
                               # Gate B and the day-1 quick jobs side by side through the lanes runner in tmux
make lanes PLAN=configs/plans/<plan>.yaml   # each later session (week1 + the lead's budget_pilot, its budget_confirm,
                                            # lists, rung2, replication + the replica's budget chain); several plans
                                            # merge: PLAN="a.yaml b.yaml"; ARGS=--skip-done resumes
make check-cache MODEL=<key>                # the prompt-cache box check, before any exp12 job on that model
make run JOB=jobs/<exp>/<id>.yaml           # one job alone
```
Jobs share the one GPU by their declared `gpu_gb`: a big-model lane (Qwen3.6-27B, Gemma-4-31B-it, one at a time), a
small-model lane beside it, and a CPU lane for geometry and analysis; models download in the background
(configs/prefetch.txt) while the first jobs run. Phase 1 is budgets and confidence on Qwen3.6-27B; phase 2 is lists,
refusal, the Gemma replication and the cross-rung summary (docs/PIPELINE.md, "Phases"). GPU hours and money, phase-1
subtotal included: the "Time and cost" table in [docs/RUNBOOK.md](docs/RUNBOOK.md), the single source for cost.

## Layout
```
src/curveline/      library: models, chat (thinking off), hooks (block-output edits in fp32), generate, cache
                    (prompt cache: one prefill, every condition as a suffix forward), readouts, agent (tool loop),
                    sample (vLLM, unsteered only), geometry, steer (arms: random, affine, curve, chord, snap), stats,
                    pipeline (stages) with prompts / passes / analysis / report,
                    run (job specs, manifests), lanes + gpu (jobs side by side on one GPU), pages (raw-example
                    pages, explorers), plotting (Plotly)
src/curveline/tasks budget, lists, confidence, refusal, linepos, months, neutral, qa (held-out QA for capability
                    damage); length and abc are parked
scripts/expNN_*.py  one experiment each: main(spec, run_dir) (exp00-exp14); check_cache.py (box check of the cache)
jobs/<exp>/*.yaml   job specs: pre-registered ones are committed before the run; `explore: true` ones run from any
                    tree into runs/explore/ and are never confirmatory
configs/            prefetch.txt (download lists per session), plans/ (lanes plans), revisions.json (model pins)
configs/plans/      phase 1: dryrun, day1, week1, budget_pilot_qwen36, budget_confirm_qwen36, rung2 and rung2_confirm
                    (their confidence jobs); phase 2: lists, lists_confirm, rung2 and rung2_confirm (their refusal
                    jobs), replication, replication_confirm, budget_*_gemma4_31b_it (each file's first line says so)
tests/              CPU tests on tiny models built from configs; `model` tests run on the box
docs/               PIPELINE (the one-page map: start here), SPEC (the current design), RUNBOOK (commands, the cost
                    table), EXPERIMENTS, DECISIONS, LOG, LESSONS; history/ (INTERFACE_NOTES and the research report,
                    frozen 11 Dec: how the design got here)
VERIFIED.md         claims a human has recomputed (empty until the first gate)
```

## Rules
Agents and humans follow [AGENTS.md](AGENTS.md): manifest before every run, results never overwritten, approved
specs never edited (dated deviations instead), and nothing counts as a result until it is in VERIFIED.md. Explore runs
(runs/explore/) inform the design; only committed, pre-registered runs (results/) back a claim.

## Licence
MIT. Datasets and models keep their own licences (see [RELEASE.md](RELEASE.md)); TheSession, IrishMAN, ABC-Eval and
Essen ABC data are not used. Raw refusal completions are never committed or released.
