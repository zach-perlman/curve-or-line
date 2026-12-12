# Curve or line?

Can one direction in a model's residual stream set a graded, safety-relevant quantity (tool calls left, list items
left, confidence, refusal firmness) to a chosen **held-out, in-between** level? Where it can't, is the quantity
curved (and does steering along the curve fix it), or is it a switch rather than a dial?

Solo project by Zach Perlman on Qwen3.8-27B, replicated on Gemma-4-31B-it. Status: code written and tested on CPU
(tiny random models); nothing has run on a real model yet.

## What each answer would mean
| Result | What it means | For safety work |
| --- | --- | --- |
| One direction hits every held-out level within +-X | Intensity is a scale along one direction, even for messy quantities | Single-direction probes and steering hold, now with a number |
| The line misses; the curve fixes it, and its off-line part is why | Curvature matters | Use a few directions or curve steering there; a monitor needs more than one probe |
| Curved averages, but no steering gap | Real geometry, read linearly | No need for curve tools |
| No in-between target, or step-like behaviour | A switch, not a dial | Graded control isn't available; report the behaviour |

## Which doc for what
- **Core read (~40 min):** this page, [PIPELINE](docs/PIPELINE.md) (the design in plain words, 25 min) and
  [DECISIONS](docs/DECISIONS.md) (each choice and why, 15 min). The overview diagram,
  [docs/figures/pipeline.html](docs/figures/pipeline.html), shows the whole design on one page (open it in a browser).
- **Before running:** [RUNBOOK](docs/RUNBOOK.md)'s top part, "Where things run" to "Sign-offs" (~20 min).
- **Look-up only**, opened when the question comes up (read-through time last):
  - [SPEC](docs/SPEC.md): the exact rule behind a level, arm, gate or verdict; its reference part when changing code.
    45 min.
  - RUNBOOK's reference part: a session's plans in detail, the gates, the lanes runner, the explore kernel and day-1
    checks, the cache check, time and cost, RunPod. 20 min.
  - [RELATED_WORK](docs/RELATED_WORK.md): what prior work found, before calling anything new or choosing a method.
    15 min.
  - [AGENTS](AGENTS.md): working rules and the report format, before an agent changes code or reports a run. 10 min.
  - [VERIFIED](VERIFIED.md): what counts as established, before quoting a result. 10 min with verification/.
  - [verification/README.md](verification/README.md): the recompute-script rules and template, when checking or
    adding a card.
  - [LESSONS](docs/LESSONS.md): past mistakes as rules, at the start of a work session. 5 min with LOG.
  - [LOG](docs/LOG.md): what ran and what it showed, by date, when you need a past session's outcome.
  - [RELEASE](RELEASE.md): what may leave the repo and under which licence, before publishing data or vectors. 5 min.

By task, read in order (times rough):

| Purpose | Read, in order | Time |
| --- | --- | --- |
| (a) The question in 30 minutes | 1. this page; 2. [PIPELINE](docs/PIPELINE.md) "The idea, bottom-up" and "Words used below"; 3. PIPELINE "What exp13 answers" and "The arms"; 4. [RELATED_WORK](docs/RELATED_WORK.md) "The gap" and "Closest work"; 5. [DECISIONS](docs/DECISIONS.md) "Question and scope" and "Metric" | 30 min |
| (b) The pipeline end to end | 1. PIPELINE "The flow" and "Phases"; 2. [RUNBOOK](docs/RUNBOOK.md) "The path", "Sessions at a glance" and "Sessions in detail"; 3. the first lines of `configs/plans/*.yaml`; 4. [SPEC](docs/SPEC.md) "Layout" and "Experiment scripts" | 45 min |
| (c) Run day 1 | 1. RUNBOOK "Where things run" and "The path"; 2. RUNBOOK "Sign-offs"; 3. the headers of `infra/set-gpu` and `scripts/box.sh`; 4. `configs/plans/day1.yaml` and `gate_b_gemma.yaml`; 5. RUNBOOK "Day-1 checks" | 40 min, then the box time in RUNBOOK's cost table |
| (d) How a verdict is reached, down to the code | 1. PIPELINE "What exp13 answers"; 2. SPEC "Verdicts"; 3. `src/curveline/analysis.py`: `dial_split`, `dial_hits`, `gate_verdict`, `combine_axes`, `explanation`, `sensitivity`, `precheck`, `oracle_closes`, `in_between`, `margin`; 4. `src/curveline/stats.py`: `decide`, `tost`, `cluster_bootstrap`; 5. `scripts/exp13_analyze.py`; 6. `tests/test_known_truth.py` (worlds whose answer is known) | 2 h |
| (e) Verify a result yourself | 1. [VERIFIED](VERIFIED.md) "How to read" and "How to add a card"; 2. [verification/README.md](verification/README.md); 3. the run's job spec: `decision_rule`, `deviations`; 4. the run dir: `manifest.json`, `summary.json`, `gate_note.md`, `examples.html`; 5. [AGENTS](AGENTS.md) "Report format" and "Evidence norms" | 1 h per card |
| (f) Change or add an arm or a rung | 1. PIPELINE "The arms"; 2. SPEC "Arms" and "tasks/base.py"; 3. `src/curveline/steer.py` (`ARMS`, `arm_fn`) and `pipeline.extra_arms`; 4. one spec chain, e.g. `jobs/exp12_steer/budget_qwen38_pick.yaml`, and `tests/test_spec_twins.py`; 5. AGENTS "Experiments"; 6. `tests/test_known_truth.py` (add a world), then one line in DECISIONS | 1.5 h |

You can skip the Gemma-4-31B-it job specs: `tests/test_spec_twins.py` checks each mirrors its Qwen3.8-27B twin apart
from a listed set of keys (GPU memory, the sampled check's batch `sampled.bs`, the model's wording, Gemma's layer
count, ...).

## Rules
[AGENTS.md](AGENTS.md): a manifest before every run, results never overwritten, approved specs never edited (dated
deviations instead), nothing counts until it is in VERIFIED.md. Explore runs (`runs/explore/`) inform the design; only
committed, pre-registered runs (`results/`) back a claim. History lives in git, not in the docs.

## Licence
MIT. Datasets and models keep their own licences; raw refusal completions are never committed or released
([RELEASE.md](RELEASE.md)).
