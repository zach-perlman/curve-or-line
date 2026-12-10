> **History, frozen on 10 Dec 2026:** the style digest the repo's conventions were drawn from (3 Dec), kept as written; do not edit.
> The conventions in force: AGENTS.md and SPEC.md ("Principles", "Tooling").

# Style digest: bridge-jspace (BJ) -> curveline

Sources: bridge-jspace (HEAD 42794188; history to 30 Oct) and curveline.

## 1. Style guide

- **Tooling.** uv only (never pip). Python 3.12; torch/transformers pinned, cu128 index on Linux. ruff line 120, `E F I B UP SIM RUF NPY PT`; pyright `basic`; pytest `-m 'not model and not slow'`. pre-commit runs ruff/pyright via `uv run`; whitespace hooks *exclude* `data|results|examples` (they rewrote pinned files: HISTORY.md pitfall 9). `make check` = lint + typecheck + test.
- **Code.** `from __future__ import annotations`, PEP 604/695 (`def progress[T]`), dataclasses, pathlib, `# fmt: skip` for aligned maths. Library raises `ValueError(f"... got {v!r}")`; scripts `assert cond, msg`.
- **Logging.** `get_logger` with timestamps; `progress()` = tqdm `mininterval=5` "so tee'd log files stay readable"; shell queues print `=== step HH:MM:SS`.
- **Docstrings.** First line says what the module is, then its conventions ("Layer l is the output of decoder block l"); returns in words ("(rate, lower, upper) of the Wilson score interval"). Comments say who/why ("amendment 42", with a date).
- **Config.** Part A: YAML + pydantic + dotted overrides (config.py). Part B (Zach): argparse with required `--name` and `--why`; model by env `BJ_TARGET`.
- **Naming.** `expNN_name`; `results/<exp>/<timestamp>/`; re-analysis in `<run>/analysis-<timestamp>/`; model-prefixed run names.
- **Experiments.** `manifest.json` before the run (config, git sha + dirty, packages, argv, env); `mkdir(exist_ok=False)` ("runs are written once"); sanity gate first. Prereg (jobs/*.yaml): question, why_it_matters, hypotheses with numeric predictions and a prior, decision_rule, controls, n, seeds. Report (AGENTS.md): `EXP <id> @ <commit> | model | n | seeds`, headline/baseline/control with CI, "Three dumbest ways this could be wrong", "Status: UNVERIFIED".
- **Numbers.** "Never type a number": each carries `<!-- src: file | key -->`; READMEs generated from templates with 14 marker kinds; `make check-numbers` resolves them.
- **Figures.** `plotting.finish()`: title asks the question, muted data note, legend below. Later styles-plot + `plotstyle.toml` (1,148 lines), `styles-plot check`, contact sheets. Rules: colour = role, grey = control only, hollow = post hoc, Okabe-Ito.
- **Commits.** One line: `<artifact/id>: <what> (<who/when>)`, e.g. "Hand-check (Zach): 25 random 27B items over four breadth claims, 25/25 agree with the grader". Commit when a figure exists and when verified; push after a human OK.
- **Agents.** AGENTS.md (agent implements/runs/reports; humans design, pick controls, recompute); `CLAUDE.md` = `@AGENTS.md`.
- **Verification.** VERIFIED.md card: Claim / Setup / Result ("19/63 = 30% [20-42%]") / Limits (Model, Data, Words, Control, Measure) / Checked ("[x] verification/a1_exp10.py run, numbers match"). verification/*.py: stdlib, raw files, "No code from this repo is imported". Hand-check: seeded sampling line, ids, agree table (docs/HANDCHECK_ZACH_1030.md). Dashboard marks -> `review/marks.jsonl` -> VERIFIED.md. Worked examples: fixed-seed picks per outcome group -> examples.md/HTML.

## 2. Worked vs over-engineered

**Worked:** manifest + never-overwrite (tests/test_experiment.py); pins + sha256 (caught a Hub history rewrite); sanity gate + Qwen3.5-0.8B CPU proxy; numeric prereg rules (a ±3-point rule caught H100 vs H200 drift); the 16 pitfalls (docs/archive/HISTORY.md); stdlib recounts; run.sh, setup_pod.sh; predictions before results.

**Over-engineered for solo/6 weeks:**
- scripts/: 509 .py files (~184k lines), 288 shell queues, 1,201 job specs; `ablate_v2.py` 1,746 lines, manifest keys `amendment72`, `amendment78`.
- Prereg became a change log: 69k words, 89 amendments in two weeks.
- Two experiment frameworks; 29 `BJ_*` env switches; pins.py 1,001 lines, 39 targets.
- jobq 1,010 lines; review/verify ~7,069; README builders ~5,734; figures ~5,941 over three style modules + TOML + styles-plot (`readme_sp.py` imports `figdata` under four aliases).
- After the sprint (1-13 Nov): 218 commits, +168k/−116k lines; 204/386 subjects are figures/docs; one figure touched in 10 commits. Docs ~587k words; results 14 GB; .git 2.9 GB.
- ~300 lines of model.py for DeepSeek, Bolt, gpt-oss, two-GPU splits.
- Drift: DEVELOPER.md says cu126, pyproject cu128.

## 3. Reuse table (src = `src/bridge_jspace/`)

| Module | Does | LOC | Deps | Specific | Verdict |
|---|---|---|---|---|---|
| stats.py | Wilson, bootstraps (paired, cluster), Ledoit-Wolf | 89 | numpy, torch | none | copy as-is |
| experiment.py + utils.py | run dir, manifest first, git/pkg state, seed, logger, progress | 122+71 | jlens, tqdm | lenses, switches | trim to ~60-line `start_run()` |
| model.py | forward hooks on decoder blocks: `run(record, edits)`, `generate_batch`, prefix-cache steering, `unembed` | 615 | transformers, kernels | pins, exotic models | trim to ~150 |
| tokens.py + chat.py | BOS-aware `raw_encoding`; template, thinking off, prefill | 65+124 | transformers | env FORMAT | trim (~50) |
| sanity.py | known fact, HF parity, jlens parity | 75 | jlens | half | keep known-fact + no-op-hook parity |
| plotting.py | `finish()` frame, percent axis | 158 | matplotlib | ~50% labels | trim (~70) |
| config.py | YAML + overrides | 95 | pydantic, yaml | low | skip (argparse + MODELS dict) |
| models.py, readout.py, run.py | jlens wrapper, readouts, bj-run | 56+149+44 | jlens | high | skip |
| examples.py | example tables/HTML | 806 | jlens | high | skip; 50-line md writer |
| scripts/jobq.py | box queue + ledger | 1,010 | stdlib | hosts | skip; keep its spec keys |
| scripts/run.sh | tmux + tee + exit line | 28 | tmux | 1 line | copy |
| infra/setup_pod.sh | uv, caches, driver/CUDA kernel check, prefetch | 101 | — | MODELS, fla | copy, trim |
| scripts/prefetch.py | snapshot download, 429 retries | 95 | hf_hub | lens files | trim |
| review + verify kit | dashboard, marks, recounts | ~7,069 | — | high | skip; keep VERIFIED card + stdlib recounts |
| figkit/styles-plot/plotstyle.toml | figure grammar | 5,941+1,148 | git dep | high | skip |
| Makefile | 33 targets | 159 | — | queues/review/readme | keep 8 |
| tests/test_experiment.py | manifest-first, no overwrite, dirty ignores results | 72 | — | low | copy |
| pyproject, pre-commit | | 96/34 | | | copy; drop jlens/styles-plot |

**Hooking.** Plain PyTorch `register_forward_hook` on `layers[l]` (edit in fp32 on `[seq, d]`, cast back, tuple outputs handled); jlens only for lens readouts; no nnsight or TransformerLens. Block-output hooks are architecture-agnostic, so gated-delta (Qwen3.5/3.6) and Mamba (Nemotron) needed no special hooks, only:
- flash-linear-attention for gated-delta speed. On Linux with fla installed even a CPU model calls triton and fails, so tests use cuda (qwen3.5-0.8b.yaml).
- Nemotron: `set_use_kernels(True)` (9-12x, NLL 2.4642 vs 2.4634); its final norm is `norm_f`.
- Hybrid caches: prefix reuse deep-copies KV plus recurrent/conv state; Bolt generates with `use_cache=False`.

**Model lessons.**
- Qwen3.5/3.6 checkpoints are `*ForConditionalGeneration`. `AutoModelForCausalLM` loads the text-only model. Norm gain is 1+weight (Gemma: weight).
- Gemma 4: `AutoModelForImageTextToText`, decoder at `hf.model.language_model`; needs BOS (template writes it; prepend for raw text, never twice); logits softcapped 30·tanh(x/30); same-size random patches broke most answers and knock-outs added 9.3 nats on plain text, so measure collateral damage first; OOM twice at ~2k tokens.
- Templates: `enable_thinking=False` + prefill; strip date lines (gpt-oss, Muse) and Mistral's default system prompt; raw text reads as a user message, and read position matters (pitfalls 15-16).
- Tokens: a trailing space becomes a lone token (27B: 21/93 vs 61/93 correct), and digits split.
- Speed/memory: generation is kernel-launch bound (batching edited rows 12-26x); `logits_to_keep=1`; TF32 5.1x; 27B bf16 ~54 GB (one 80 GB card); `expandable_segments:True`; HF_TOKEN against 429s, HF_HOME on the volume; 26 GB job checkouts filled a 97 GB disk.

## 4. Restructured curveline

Gaps: flat scripts with `sys.path` hacks, no pyproject/tests/git; BJ's ruff config finds 16 issues and would reformat 5/5 files; `validate.py` overwrites `results/validation_results.md`; 158 MB of generated jsonl in `data/`; README has ~751 typed decimals; generic `<|system|>` rendering, tokenizer-free counts; untested torch hook duplicating BJ's.

```
curveline/  pyproject.toml uv.lock Makefile AGENTS.md CLAUDE.md README.md VERIFIED.md .pre-commit-config.yaml .gitignore .env.example
  src/curveline/
    geometry.py   # geometry.py §0-5,7 (curvature, nulls, coordinates, power)
    steer.py      # §6 maps + steering_hooks KL damage
    model.py      # trimmed BJ model.py: MODELS {repo, revision, bos}, load, run(record, edits), generate_batch
    prompts.py    # chat-template render, BOS, read positions (real tokenizer)
    budget.py lists.py   # generators (seeded)
    run.py        # start_run(): results/<exp>/<stamp>/manifest.json
    stats.py plotting.py
  scripts/  exp00_synthetic.py exp01_budget_geometry.py exp02_list_geometry.py exp03_steer_inbetween.py run.sh
  verification/  e01_budget.py ...   # stdlib, raw files only
  tests/  test_geometry.py test_prompts.py test_run.py test_model.py(model marker) test_numbers.py
  infra/setup_pod.sh   docs/predictions.md docs/pitfalls.md
  data/ (generated: gitignored, seeds+sha256 in data/SOURCES.md)  results/ cache/ log/
```
Each `scripts/expNN_*.py` opens with a PREREG docstring (question, hypotheses with predictions, decision rule, controls, n, seeds), committed before running.

**Makefile:** `install fmt lint typecheck test test-model check data run verify numbers` (`numbers`: each `<!-- src -->` value matches; README hand-written).

**AGENTS.md (solo)** (draft: `AGENTS.draft.md`): uv only; `make check` before finishing; one model per GPU; runs via `make run`; manifest first, never overwrite; prereg before run, changes as dated notes, not amendments; ask if no control specified; report n/seeds/CI/baseline/control plus collateral KL; planted-line check on real residuals before a verdict; whitener from reference prompts only; resample by item; matched-norm random direction for every steer; no typed numbers; push only after Zach's OK.
