# Curve or line?

Can one direction in a model's residual stream set a graded, safety-relevant quantity — tool calls left, list items
left, words left, beats left in a bar, confidence, refusal firmness — to a chosen **held-out, in-between** level?
Where it can't, is the quantity curved, and does steering along the curve fix it?

Solo project by Zach Perlman. Status: code written and tested on CPU (tiny random models); no GPU results yet.

## Quick start
```bash
uv sync && make check          # ruff, pyright, unit tests (CPU, no network)
bash infra/setup_box.sh        # on the GPU box (one H200, driver >= 580, 500 GB disk): env, kernels, vLLM venv, prefetch
make test-model                # real tokenizers and templates (HF_TOKEN in .env; only google/gemma-2-9b is gated)
make run JOB=jobs/exp00_sanity/qwen36_27b.yaml
```
The order of runs, gates and what to read at each step: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Layout
```
src/curveline/      library: models, chat (thinking off), hooks (block-output edits in fp32), generate, readouts,
                    agent (tool loop), sample (vLLM, unsteered only), geometry, steer (arms: affine, curve,
                    curve_point, line_point, chord, snap, random), stats, pipeline (stages) with prompts / passes /
                    analysis / report,
                    run (job specs, manifests), pages (raw-example pages, explorers), plotting (Plotly)
src/curveline/tasks budget, lists, confidence, refusal, linepos, months, neutral, qa (held-out QA for capability
                    damage); length and abc are parked
scripts/expNN_*.py  one experiment each: main(spec, run_dir)
jobs/<exp>/*.yaml   pre-registered job specs, committed before the run
tests/              CPU tests on tiny models built from configs; `model` tests run on the box
docs/               SPEC, EXPERIMENTS, RUNBOOK, INTERFACE_NOTES, research report
VERIFIED.md         claims a human has recomputed (empty until the first gate)
```

## Rules
Agents and humans follow [AGENTS.md](AGENTS.md): manifest before every run, results never overwritten, approved
specs never edited (dated deviations instead), and nothing counts as a result until it is in VERIFIED.md.

## Licence
MIT. Datasets keep their own licences (see docs/research_report.md); TheSession, IrishMAN, ABC-Eval and Essen ABC
data are not used. Raw refusal completions are never committed.
