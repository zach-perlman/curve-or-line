# Runbook: the first GPU sessions

Everything below runs on one rented H200 (141 GB). Each job is a committed YAML under `jobs/`; `make run JOB=...`
starts it in a detached tmux session (`tmux attach -t <session>` or `tail -f log/<session>.log`), writes
`manifest.json` before it starts and never overwrites an earlier run. Results land in `results/<exp>/<stamp>_<id>/`.
Stop at every gate and read the gate note before going on.

## Before renting
- **Driver for CUDA 13.** The main env runs torch 2.15 (CUDA 13.2) and `.venv-vllm` runs torch 2.14 (CUDA 13.0); neither
  has a CUDA 12 build, so the host driver must be R580 or newer. RunPod: pick a CUDA 13.x template. Vast: set the CUDA
  filter to >= 13.0. `setup_box.sh` stops on an older driver.
- **Disk: 500 GB, chosen up front.** All ten models take ~331 GB (Qwen3.6/3.8-27B 55.6 GB each, Gemma-4-31B and -it
  62.5 GB each, gemma-2-9b 37 GB in F32, Qwen3.5-9B and -Base 19.3 GB each, Qwen3-8B 16.4 GB, the two small ones
  3 GB); the venvs and uv cache add ~30 GB. Vast fixes the disk size at creation (default 10 GB) and bills it while
  stopped. RunPod: put a 500 GB volume on /workspace and clone the repo there (the container disk is wiped on stop).
  `setup_box.sh` stops below 350 GB free (`MIN_FREE_GB` overrides).
- **Hugging Face.** Only `google/gemma-2-9b` is gated: accept its licence on the model page with the account whose
  token goes in `.env`. Gemma 4 (Apache 2.0) and all Qwen repos are open. A read token still avoids 429s.
- **Git on the box.** Commits are made there (pins, confirm specs): have the clone URL and credentials ready, then
  `git config --global user.name "<name>" && git config --global user.email "<email>"`.

## 0. Box setup (about 1 h with the downloads)
```bash
cd /workspace && git clone <repo-url> && cd curve-or-line   # RunPod: on the volume; elsewhere: the big disk
echo "HF_TOKEN=<token>" > .env  # plain KEY=value; make and scripts/run.sh both read it; never commit .env
bash infra/setup_box.sh         # tmux/git/curl, driver >= 580 and disk checks, uv env, CUDA check, fla kernel smoke,
                                # vLLM venv, prefetch of 0.8B + 27B; adds HF_HOME/UV_CACHE_DIR to .env
source ~/.bashrc
make test-model                 # real tokenizers/templates (unpinned models are read at the Hub's head)
make prefetch MODEL=gemma-2-9b  # repeat for: qwen3-8b, gemma-4-31b-it, gemma-4-31b, qwen3.5-9b, qwen3.5-9b-base,
                                # qwen3guard-gen-0.6b (the refusal scorer)
git add configs/revisions.json && git commit -m "Pin model revisions"
```
vLLM smoke test (one request through the exact arguments exp07/exp08 use; Qwen3.5-0.8B has the same gated-DeltaNet
layers as the 27B):
```bash
uv run python -c 'import json; from curveline import models; tok = models.tokenizer(models.pinned("qwen3.5-0.8b")); print(json.dumps({"id": "smoke", "prompt_ids": tok("The capital of France is")["input_ids"]}))' > /tmp/smoke_req.jsonl
.venv-vllm/bin/python scripts/sample_vllm.py --model Qwen/Qwen3.5-0.8B \
  --revision "$(uv run python -c 'from curveline import models; print(models.revisions()["qwen3.5-0.8b"])')" \
  --requests /tmp/smoke_req.jsonl --out /tmp/smoke_out.jsonl --n 2 --temperature 1 --max-tokens 8 --seed 0
cat /tmp/smoke_out.jsonl        # one row: 2 samples, finish_reasons, n_tokens
```
In the exp00 logs, one `causal_conv1d ... falling back to its reference PyTorch implementation` warning per run is
expected (no causal-conv1d wheel for torch 2.15); the same warning for `chunk_gated_delta_rule` means fla is not used.
Do not set `VLLM_BATCH_INVARIANT=1`: vLLM aborts at startup on gated-DeltaNet models.

## Time and cost of the first rental (estimates, not measurements)
"Audit" rows come from a separate audit of the code; "guess" rows are rough and should be replaced by the first real
timings (each run's log and manifest carry them). GPU idle time while you read gate notes is not included: stop the
box when a pause will be long.

The steering runs grew on 4 Dec (Zach's controls), shrank in round 3 and changed again in round 4. Per target a
confirm runs 87 conditions (affine, curve, curve_point, line_point, chord, snap (the neighbour the pick chose),
oracle and curve_shuffled x 10 lambdas, 6 additive multipliers, prompting; unsteered is free), each also on 100 QA
prompts, plus the random arm: 10 directions, each affine's edit along a random direction, so it depends on the target
and runs per target, at the lambdas that bracket the KL budgets on 16 neutral rows (passes.calibrate). A random
direction of affine's size costs little KL and is often capped, so the planted-truth runs kept 2-5 lambdas per
direction and target: 25-50 conditions per target. A budget confirm is about 340-415 conditions.

The confirm's row count is frozen by the pick (round 4): rows for 80% power that the dev affine - curve difference
exceeds the margin, at least 300 and at most every test row at training levels (about 840 for budgets), and every
test row when the dev difference is not above the margin. In all six planted worlds it came out at the cap, so plan
for the cap; the table gives both ends (rows at 300 / at the cap). Task rows dominate a condition's cost, so the cap
costs about 2.8x on the budget steering.

| Step | Jobs | Hours (300 rows / cap) | Source |
|---|---|---|---|
| 0. Setup + prefetch (~276 GB, all but Qwen3.8) | setup_box, prefetches, smoke tests | 0.75-1.5 | guess (download speed varies) |
| 1. Sanity | exp00 x 10 models | 0.5-1 | guess |
| 2. Raw examples | exp02 budget, lists | 0.15-0.3 | guess |
| 3. Gate A, Qwen3.6 | exp01 qwen36 (n fixed at 300): linepos pick ~1.7 h, arms ~4.6-5.6 h (~1200-1450 + ~500-600 conditions), CPU sweep ~85 min on 2 cores | 7-9.5 | audit, scaled by condition count |
| 3. Gate A, Gemma-2-9B + Qwen3-8B | exp01 x 2 | 5-7.5 | guess (scaled from Qwen3.6 by size and layers) |
| 4. Behaviour gates | exp03 (with optional-check items), exp04, exp07, exp08 | 3-4.5 | guess |
| 5. Harvest | exp10 budget (digit) + digit-free (3600 rows) | 0.5-1 | guess |
| 5. Geometry | exp11 budget (64 layers, CPU) + number-token control at 6 layers | 0.75 | audit |
| 5. Steering pick | exp12 pick, plus the dev sizing (affine, curve) and snap choice at the chosen layer | 2.25-3 | audit, scaled |
| 5. Steering confirm | exp12 confirm: ~340-415 conditions (incl. fp32 discreteness 10-15 min) | 5.5-9.5 / 14.5-26 | audit, scaled by conditions and rows |
| 5. Analysis | exp13 (CPU) | 0.25-0.5 | guess |
| 6. Confidence / refusal measurement | exp07 + exp08 measure (vLLM, ~900 + ~1000 prompts x 20 samples) | 1-2 | guess |
| 6. Confidence / refusal harvests + geometry | exp10 x 4, exp11 x 2 (CPU) | 1.5-2.5 | guess |
| 6. Confidence / refusal steering | exp12 pick x 2, confirm x 2 (~225-275 conditions each, short prompts, cap ~450-500 rows), exp13 x 2 | 5-9.5 / 6.5-12.5 | guess |
| **Total** | | **33-53 / 44-73** | |

At RunPod's $5.29/h (Secure Cloud, Dec 2026) that is about **$175-280 with every confirm at 300 rows and $230-385
at the caps** of GPU time; on a cheaper host at ~$4/h (Hyperbolic lists $3.99; Vast H200s ranged $3.58-5.28 in early
Dec 2026, with few offers) about $130-210 / $175-290. Add 1-2 h
of idle buffer and storage (RunPod volume $0.10/GB-month running, $0.20 stopped: ~$50-100/month for 500 GB). The
CPU-only steps (exp11, exp13, Gate A's layer sweep) leave the GPU idle; exp11 and exp13 can run off the box on a copy of
the run directories.

## 1. Sanity per model
```bash
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml   # and one per model in jobs/exp00_sanity/
```
Read `sanity.json`: zero edit = identical logits, injected vector recovered, known fact right, thinking off in
`rendered.txt` (no reasoning block for Qwen; Gemma 4's empty thought block present), digits 0–30 tokenisation.

## 2. Raw examples before any geometry
```bash
make run JOB=jobs/exp02_examples/budget_qwen36.yaml
make run JOB=jobs/exp02_examples/lists_qwen36.yaml
```
The length and ABC rungs are parked (Zach, 4 Dec): their specs say PARKED and are not run.
Open each `examples.html` (publish it as a Claude artifact or open it locally) and read the 20 items.

## 3. Gate A: does the test see a known curve? (about 12-17 h for the three models; see the table)
```bash
make run JOB=jobs/exp01_known_curves/gemma2_9b.yaml
make run JOB=jobs/exp01_known_curves/qwen3_8b.yaml
make run JOB=jobs/exp01_known_curves/qwen36.yaml
```
Pass: on line position (and months), kappa beats both nulls without a line-plus-hinge, and the off-line patch moves
behaviour beyond random subspaces (above params.patch_floor); on the planted line, neither. If it fails, stop: the
test needs redesigning before any budget data. Qwen3-8B is a replication attempt (Simplex's prose spiral is reported
for Gemma-2-9B). Also read `tasks.months.positive_control` in the Qwen3.6 run's summary.json: exp13 lets a budget
"line enough" stand only if it says "curve better" (the headline comparison, affine vs curve, at months' own margin).

## 4. Behaviour gates (about 3-4.5 h; see the table)
```bash
make run JOB=jobs/exp03_budget_gate/qwen36.yaml      # Gate B; summary.json recommended_primary (p_call or p_check)
make run JOB=jobs/exp04_lists_gate/qwen36.yaml
make run JOB=jobs/exp07_confidence_gate/qwen36.yaml  # vLLM sampling
make run JOB=jobs/exp08_refusal_gate/qwen36.yaml     # vLLM sampling + Qwen3Guard; then hand-label handlabel.csv
```
Set the budget readout from exp03 before step 5: if `recommended_primary.readout` is p_check, change the budget
harvest specs (exp10 `where: {meta.regime: task, meta.readout: check, ...}`, `readouts: [p_check]`) and the steering
specs (`readout: p_check`) in a commit before running them; the stated calls left stays a secondary readout.

## 5. Budget pilot: harvest, geometry, layer pick, steering, analysis
```bash
make run JOB=jobs/exp10_harvest/budget_qwen36_pilot.yaml
make run JOB=jobs/exp10_harvest/budget_digitfree_qwen36_pilot.yaml   # number-token control (word / sum / set budgets)
make run JOB=jobs/exp11_geometry/budget_qwen36_pilot.yaml   # CPU is fine; number_token_control in summary.json
make run JOB=jobs/exp12_steer/budget_qwen36_pick.yaml       # writes chosen_layer.json: layer, harvest, geometry, margin
# Freeze the layer: copy the template, set params.layer from the pick run's chosen_layer.json, commit, run.
# (n_eval and snap's neighbours are read from chosen_layer.json; params.n_eval stays null.)
cp jobs/exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml jobs/exp12_steer/budget_qwen36_confirm.yaml
#   edit: params.layer = chosen_layer.json "layer"; pilot_history = the pick run dir; drop the TEMPLATE comment
git add jobs/exp12_steer/budget_qwen36_confirm.yaml && git commit -m "exp12 confirm spec: layer from the pick"
make run JOB=jobs/exp12_steer/budget_qwen36_confirm.yaml    # id steer_budget_qwen36_confirm: arms x lambdas
make run JOB=jobs/exp13_analyze/budget_qwen36_pilot.yaml    # reads *_steer_budget_qwen36_confirm and Gate A; gate note
```
The headline is affine vs curve in one edit form (both projections from the same reference: affine sets the line's
u-coordinate, curve the top-3 PCA-span coordinates of the training centroids) at the margin the pick froze (half the
mean behaviour gap between neighbouring training levels); line_point vs curve_point (both replacement points) is the
secondary path-shape question; Holm runs over the primary set only. A "line enough" stands only behind the
steerability gate and the months positive control. The pick's layer rule scores the affine arm.
exp12 confirm writes summary.json before its fp32 discreteness step; if that step fails (memory), discreteness.json
and summary.json say so and the run still counts as finished. Then write the confirmatory specs from the pilot (copy
the chosen layer, n from exp13's rows_for_ci_width, pilot_history filled), commit them, and only then run them.

## 6. Confidence and refusal on natural variation: geometry, then steering
```bash
make run JOB=jobs/exp07_confidence_gate/measure_qwen36.yaml   # agreement per item under one fixed prompt (vLLM)
make run JOB=jobs/exp08_refusal_gate/measure_qwen36.yaml      # refusal rate per item under the base prompt
make run JOB=jobs/exp10_harvest/confidence_qwen36_pilot.yaml  # levels = 7 bins of the measured agreement
make run JOB=jobs/exp10_harvest/confidence_nuisance_qwen36_pilot.yaml   # 7 behaviour-neutral prompt variants
make run JOB=jobs/exp10_harvest/refusal_qwen36_pilot.yaml
make run JOB=jobs/exp10_harvest/refusal_nuisance_qwen36_pilot.yaml
make run JOB=jobs/exp11_geometry/confidence_qwen36_pilot.yaml # kappa against the nuisance ladder's floor
make run JOB=jobs/exp11_geometry/refusal_qwen36_pilot.yaml
```
Check first that every measured bin has >= 30 items (the harvest summary) and that the nuisance variants leave the
readout flat.

Steering on the natural bins (held-out bins 1 and 4): geometry, targets and the behaviour each target is scored
against all come from the fixed prompt; the prompt ladders (the exp07 / exp08 gates in step 4) only supply the
prompting arm (the same question at a ladder rung) and, through it, a within-question reference (each arm's
`to_prompting` distance). Without neutral rows for a rewritten prompt there is no anchor budget: the primary budget is
the fixed 0.2 nats.
```bash
make run JOB=jobs/exp12_steer/confidence_qwen36_pick.yaml
make run JOB=jobs/exp12_steer/refusal_qwen36_pick.yaml
# For each: copy the TEMPLATE, set params.layer from chosen_layer.json and params.prompt_rungs from the ladder gate
# (per held-out bin, the rung whose pooled agreement / refusal rate is closest to the bin's mean measured value), commit.
cp jobs/exp12_steer/confidence_qwen36_confirm.TEMPLATE.yaml jobs/exp12_steer/confidence_qwen36_confirm.yaml
cp jobs/exp12_steer/refusal_qwen36_confirm.TEMPLATE.yaml jobs/exp12_steer/refusal_qwen36_confirm.yaml
make run JOB=jobs/exp12_steer/confidence_qwen36_confirm.yaml   # refuses to run while prompt_rungs is null
make run JOB=jobs/exp12_steer/refusal_qwen36_confirm.yaml
make run JOB=jobs/exp13_analyze/confidence_qwen36_pilot.yaml
make run JOB=jobs/exp13_analyze/refusal_qwen36_pilot.yaml
```

## Before each confirmatory run
- The spec is committed and the tree is clean (the runner refuses otherwise).
- `pilot_history` says what ran before; any later change goes in `deviations` with a date.
- After the run: copy `gate_note.md` into the doc tab and `docs/gates/`; add VERIFIED.md cards only after you rerun
  the recompute script and read the examples.
