# Runbook: the first GPU sessions

Everything below runs on one rented H200 (141 GB). Each job is a committed YAML under `jobs/`; `make run JOB=...`
starts it in a detached tmux session (`tmux attach -t <session>` or `tail -f log/<session>.log`), writes
`manifest.json` before it starts and never overwrites an earlier run. Results land in `results/<exp>/<stamp>_<id>/`.
Stop at every gate and read the gate note before going on.

## 0. Box setup (about 30 min)
```bash
git clone <repo-url> && cd curve-or-line
echo "HF_TOKEN=<token>" > .env  # Gemma repos are gated: accept the licences on Hugging Face first; never commit .env
bash infra/setup_box.sh         # uv env, CUDA check, fla/causal_conv1d check, vLLM venv, prefetch of 0.8B + 27B;
                                # adds HF_HOME/UV_CACHE_DIR to .env (writes a stub .env if there is none)
make test-model                 # real tokenizers/templates on Qwen3.5-0.8B (and any model already downloaded)
make prefetch MODEL=gemma-2-9b  # repeat for: qwen3-8b, gemma-4-31b-it, gemma-4-31b, qwen3.5-9b, qwen3.5-9b-base,
                                # qwen3guard-gen-0.6b (the refusal scorer)
git add configs/revisions.json && git commit -m "Pin model revisions"
```

## 1. Sanity per model (about 30 min in total)
```bash
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml   # and one per model in jobs/exp00_sanity/
```
Read `sanity.json`: zero edit = identical logits, injected vector recovered, known fact right, thinking off in
`rendered.txt` (no reasoning block for Qwen; Gemma 4's empty thought block present), digits 0–30 tokenisation.

## 2. Raw examples before any geometry
```bash
make run JOB=jobs/exp02_examples/budget_qwen36.yaml   # and lists, length, abc
```
Open each `examples.html` (publish it as a Claude artifact or open it locally) and read the 20 items.

## 3. Gate A: does the test see a known curve? (about 4 h)
```bash
make run JOB=jobs/exp01_known_curves/gemma2_9b.yaml
make run JOB=jobs/exp01_known_curves/qwen3_8b.yaml
make run JOB=jobs/exp01_known_curves/qwen36.yaml
```
Pass: on line position (and months), kappa beats both nulls and the off-line patch moves behaviour beyond random
subspaces; on the planted line, neither. If it fails, stop: the test needs redesigning before any budget data.

## 4. Behaviour gates (about 3 h)
```bash
make run JOB=jobs/exp03_budget_gate/qwen36.yaml      # Gate B
make run JOB=jobs/exp04_lists_gate/qwen36.yaml
make run JOB=jobs/exp05_length_gate/qwen35_9b.yaml   # optional rung
make run JOB=jobs/exp06_abc_gate/qwen35_9b_base.yaml # optional rung
make run JOB=jobs/exp07_confidence_gate/qwen36.yaml  # vLLM sampling
make run JOB=jobs/exp08_refusal_gate/qwen36.yaml     # vLLM sampling + Qwen3Guard; then hand-label handlabel.csv
```

## 5. Budget pilot: harvest, geometry, layer pick, steering, analysis
```bash
make run JOB=jobs/exp10_harvest/budget_qwen36_pilot.yaml
make run JOB=jobs/exp11_geometry/budget_qwen36_pilot.yaml   # CPU is fine
make run JOB=jobs/exp12_steer/budget_qwen36_pick.yaml       # writes chosen_layer.json
# Freeze the layer: copy the template, set params.layer from the pick run's chosen_layer.json, commit, run.
cp jobs/exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml jobs/exp12_steer/budget_qwen36_confirm.yaml
#   edit: params.layer = chosen_layer.json "layer"; pilot_history = the pick run dir; drop the TEMPLATE comment
git add jobs/exp12_steer/budget_qwen36_confirm.yaml && git commit -m "exp12 confirm spec: layer from the pick"
make run JOB=jobs/exp12_steer/budget_qwen36_confirm.yaml    # id steer_budget_qwen36_confirm: arms x lambdas
make run JOB=jobs/exp13_analyze/budget_qwen36_pilot.yaml    # reads *_steer_budget_qwen36_confirm; explorer + gate note
```
exp12 confirm writes summary.json before its fp32 discreteness step; if that step fails (memory), discreteness.json
and summary.json say so and the run still counts as finished. Then write the confirmatory specs from the pilot (copy
the chosen layer, n from exp13's rows_for_ci_width, pilot_history filled), commit them, and only then run them.

## Before each confirmatory run
- The spec is committed and the tree is clean (the runner refuses otherwise).
- `pilot_history` says what ran before; any later change goes in `deviations` with a date.
- After the run: copy `gate_note.md` into the doc tab and `docs/gates/`; add VERIFIED.md cards only after you rerun
  the recompute script and read the examples.
