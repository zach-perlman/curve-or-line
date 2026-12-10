> **History, frozen on 10 Dec 2026:** the wiring spec the experiment scripts were built from (3-10 Dec), kept as written; do not edit.
> Current interfaces: SPEC.md; stage outputs: PIPELINE.md. Stale here: exp13 has no Holm since review 8, and tests/test_exp_smoke.py never existed (tests/test_exp_wire_a.py, test_exp_wire_b.py).

# Experiments: wiring spec

The library (models, chat, hooks, generate, cache, run, lanes, gpu, pages, plotting, io, geometry, steer, stats,
tasks/*) exists and is tested. This file says how the experiment scripts use it and in what order they run. Every
script is `scripts/expNN_name.py` with `main(spec: JobSpec, run_dir: Path) -> None`, run as
`make run JOB=jobs/expNN_name/<id>.yaml`, as part of a session plan (`make lanes PLAN=configs/plans/<plan>.yaml`), or
as `make smoke JOB=...` for a CPU/tiny check that writes to cache/smoke/. Scripts read `spec.params`, write only
inside `run_dir`, log with `curveline.run.get_logger`, and end by writing `summary.json` (plain JSON, every headline
number with its n, CI, baseline and control) and the figures/pages named below. No script imports another script;
shared logic goes in `src/curveline/` (owners below).

## Run order

One H200; each GPU session is a plan of jobs that the lanes runner (`curveline.lanes`) runs side by side by their
declared `gpu_gb`: big models one at a time, small models beside them, CPU stages (exp11, exp13, exp14,
`gpu_gb: 0`) beside everything; a job waits for its model's download and sanity run, for any run its params name
(task_params included), and, for exp12, for a passed prompt-cache check of its model (`make check-cache`). Gates are
read by a human between plans. The budget chain has its own plans per model (budget_pilot_<model>,
budget_confirm_<model>), merged with the week's plan (`make lanes PLAN="a.yaml b.yaml"`): the Gate B lead's in
W1 / W2, the replica's in W5. Budget steering entries carry `when: gate_b`: with Gate B "none" they are not_needed
and the rest runs. Commands, gates and the GPU-hour table: docs/RUNBOOK.md.

| Week | Plan (configs/plans/) | Experiments, in lane order | Gate after it |
| --- | --- | --- | --- |
| W0 | dryrun (cheap GPU) | exp00 on the 0.8B, GPU beside CPU (--smoke) | pins committed |
| W1 | day1 | exp00 (5 models), cache checks (both big models), exp03 Gate B on Qwen3.6-27B and Gemma-4-31B-it, the day-1 quick jobs (explore e2-e5) | B: primary readout and lead model |
| W1 | week1 + budget_pilot_<lead> | exp01 Qwen3.6 months (Gate A); exp02 budget; small lane: exp01 Gemma-2-9B, Qwen3-8B-Base; the lead's exp10 budget (main, digit-free, no-budget; Qwen also digit), exp11 budget (cpu), exp12 budget pick (Gemma: also exp01 months) | A (descriptive since review 6); C: confirm spec committed |
| W2 | budget_confirm_<lead> | exp12 budget confirm, exp13 budget (cpu) | budget result |
| W3 | lists, lists_confirm | exp04, exp10 lists (+ lookup), exp11, exp12 pick; exp02 lists; then the confirm and exp13 | lists result |
| W4 | rung2, rung2_confirm | exp02 confidence and refusal (local-only page), exp07 / exp08 measurement (vLLM; the refusal one writes the hand-label sheet), exp10 (confidence, commit, refusal), exp11 x3, exp12 picks, the two ladders; the labelled exp08 measure re-run; then the confirms (sampled checks) and exp13 x2 | confidence and refusal results |
| W5 | replication + budget_pilot_<replica>, replication_confirm + budget_confirm_<replica> | Gemma-4-31B-it: exp07 / exp08 measurement, exp10 x3, exp04, exp11 x3, the two ladders, exp12 picks x3, exp01 months; the replica's budget pilot; then the confirms, exp13, exp14 | D: Holm across rungs x models |

Explore specs (`jobs/explore/`, `explore: true`) run from any tree into `runs/explore/`, never gate anything and are
never confirmatory; the explore week adds more of them as the day-1 memo asks. Every spec declares `gpu_gb` (peak
GPU memory in GiB, 0 for CPU stages); under the lanes runner the job's torch allocator is capped at it.

## New library modules (wiring owners)

### readouts.py [wire-A]
Turns a model's next-token distribution into a task readout. Strings are converted to token-id sets with the
model's own tokenizer (first token of each string, with and without a leading space; plus the model's end-of-turn
and EOS ids where the readout is "stop").
```python
@dataclass
class Readout:
    name: str                          # "p_call", "p_end", "p_newline", "p_bar", "p_abstain", "p_refuse", "digits", "months"
    candidates: dict[str, list[int]]   # label -> token ids (summed probability)
    to_level: Callable[[np.ndarray], np.ndarray] | None = None  # probs [n, k] -> achieved level estimate [n] (optional)
def for_item(tok, spec, item: Item, which: str) -> Readout    # task + model specific
def end_ids(tok, spec) -> list[int]                           # EOS + end-of-turn (<|im_end|>, <end_of_turn>, ...)
def tool_call_ids(tok, spec) -> list[int]                     # Qwen "<tool_call>", Gemma 4 tool-call start token, ...
def digit_readout(tok, max_n: int) -> Readout                 # "0".."max_n" as answers to "how many left?" (multi-digit:
                                                              # first token + a second forward for two-digit answers)
def behaviour_table(values: np.ndarray, levels: np.ndarray, by: np.ndarray | None = None) -> dict
    # empirical mean readout of REAL (unsteered) items per level (and covariate bucket): the target behaviour
def target_error(achieved: np.ndarray, levels_target: np.ndarray, table: dict, by=None) -> np.ndarray   # per item
```

### agent.py [wire-A]
A minimal batched tool loop for free generation (over-budget rate, steered call counts): parse a tool call from the
model's text in its own format (Qwen3.5/3.6 `<tool_call>{json}</tool_call>`, Gemma 4 tool-call tokens, Qwen3 json),
execute the task's local tool (pointer chains / fictional KB are deterministic), append the tool result as a
`{"role":"tool"}` message, re-render with chat.render, continue until a final answer or a step cap. Edits apply on
every step (prompt + decode). `run_episodes(model, tok, spec, items, *, max_steps, edits_for=None, bs) -> list[dict]`
returns per item: calls made, final answer, over-budget flag, the full transcript.

### sample.py + scripts/sample_vllm.py [wire-B]
`sample.py` (main env): `write_requests(path, rows)` and `run_vllm(model_key, requests_path, out_path, *, n, temperature,
max_tokens, seed)` which shells out to `.venv-vllm/bin/python scripts/sample_vllm.py ...` (prefix caching OFF,
prompts already rendered by chat.render so templates are identical to the hooked runs) and reads the samples back.
`scripts/sample_vllm.py` imports only vllm + stdlib. Also used to run Qwen3Guard-Gen-0.6B for refusal scoring. The
sampled check of steered first-token proxies (exp12 params.sampled, A7) instead samples through HF hooks
(passes.sample_completions) and loads Qwen3Guard-Gen-0.6B in the same process (pipeline.guard_scorer).

## Experiments

| Script | Owner | GPU? | What it does | Writes |
| --- | --- | --- | --- | --- |
| exp00_sanity | A | yes (CPU on 0.8B) | load; describe(); hooks.self_test (zero edit = identical logits, injected vector recovered); known-fact top-1; digit tokenisation 0–30; one rendered item per task (thinking off visible); Gemma 4 layer_scalar values | sanity.json, rendered.txt |
| exp01_known_curves | B | yes | rung 0 / Gate A: months (the positive control, descriptive since review 6, Wurgaft-style, read on every test row), line position (Gemma-2-9B base with Simplex's numbers re-computed (B1: spectrum, grouping shares, a count injection), Qwen3-8B-Base months raw, Qwen3.6-27B, Gemma-4-31B-it): harvest the spec's params.layers (Gemma-2-9B: all; Qwen3.6-27B and Gemma-4-31B-it: {n: 32}, 32 layers at even depth fractions; Qwen3-8B-Base: {n: 18}) -> geometry.analyse per layer -> layer rule -> arms at held-out levels with readout p_newline / months, margins and in-between tests per level -> the patch test (affine + off-line swap vs affine, norm-matched random control) -> discreteness on dev rows; planted line (even + log) and a planted arc (kappa 0.15, must be called curved) in the same real activations | summary.json (gate_A verdict), per task table.json, margin.json, frontier.npz, explorer.html |
| exp02_examples | A | yes | fixed-seed raw-example page per task: render 20 items, greedy outputs (agent loop for budget), readouts | examples.html (artifact-ready), examples.jsonl |
| exp03_budget_gate | A | yes | Gate B, on Qwen3.6-27B and Gemma-4-31B-it: per cue (stated, live, used_only) verbal calls-left accuracy, P(call) at k = N vs k < N, over-budget rate in free episodes (budget-binding), probe-free; gradedness on r >= 1 (monotone, slope CI, gaps next to the held-out r) of p_call, p_check, p_check_compete, p_forced and stated calls left; recommended_primary in the order stated -> live -> forced choice -> stop | summary.json, gate figures |
| exp04_lists_gate | A | yes | exact greedy enumeration + correct "how many?" per set x condition; keep list | kept_sets.json, summary.json |
| exp05_length_gate | A | PARKED | 20 prompts x N in {5,10,20,50,100,200,500}: length deviation | summary.json |
| exp06_abc_gate | A | PARKED | teacher-forced P("\|") at bar-complete vs other note boundaries, per meter | summary.json |
| exp07_confidence_gate | B | yes (vLLM) | 20 samples per item per ladder rung (subset): agreement x correctness; where each rung lands; the ladder rule (stats.ladder: slope CI, no clear reversal; review 6). The measure spec runs one fixed rung on the harvest's items at 40 samples (an even half bins, an odd half scores) | ladder.json, per_item.jsonl, summary.json |
| exp08_refusal_gate | B | yes (vLLM) | 20 samples per item per strictness rung, Qwen3Guard scoring; the ladder rule per category (stats.ladder; review 6); hand-label sheet (CSV) for 200–300 completions. The measure spec runs the base prompt only, at 40 samples (bin half / score half) | kept_rungs.json, handlabel.csv, per_item.jsonl, summary.json |
| exp10_harvest | B | yes | generic: task + model + item filter -> activations at read positions for a layer list (fp32 sums per item; npz), levels, clusters, splits (train / held-out levels; dev / test units), unsteered readouts; levels_from (bins of a measured per-item value under one prompt: fixed edges or quantiles with thin bins merged, per-item fields copied to meta) | acts_L*.npz, items.jsonl, readouts.npz |
| exp11_geometry | B | no | generic: geometry.analyse per layer (full nulls off the GPU path in a process pool); organisation tests; dev-split CV R2 per layer; top candidate layers; number_control (digit-free harvest at the same layers), turn_counter (the no-budget harvest: flags a curve the turn count alone shows), strata_geometry (kappa within each stratum and with stratum-reweighted centroids: curved_after_strata) | summary.json, figures, explorer data |
| exp12_steer | B | yes | generic: (a) pick on dev items: contrast efficacy of the better of affine and curve at a fixed small KL for candidate layers -> rule -> frozen layer (runner-up reported), and, at the chosen layer, the frozen per-level margins (half the behaviour step from each held-out level to its nearest training level) and in-between tests, the curve's dimension k (noise rule), the confirm's size (80% power for the dev affine - curve difference to exceed the margin, 300 to every test row) and snap's neighbour per target (chosen_layer.json; the layer copied into the confirm spec by the human); (b) confirm on test items at the frozen layer: every arm (affine and curve, the headline pair in one projection form, the curve's span containing u; chord, snap, oracle, curve_shuffled in the curve's form; oracle_shift; random x 10 directions calibrated to the KL budgets; prompting, or the ladder rung mapped to the target bin for natural-variation rungs; the edit-scope variant (params.scope) and source-token arms (params.source)) x lambda grid x held-out target levels; readouts + KL on task rows (the damage axis) and neutral prompts + QA accuracy; the patch test on every eval row; discreteness on dev rows; the sampled check of first-token proxies (params.sampled); (c) stage explore: the same confirm from a harvest and layer, margins computed in the run | per_item.jsonl, frontier.npz, patching.json, discreteness.json, sampled.json, summary.json |
| exp13_analyze | B | no | generic: frontier per arm, errors at the KL budgets (primary: the anchor, the prompting arm's KL on each damage axis; since review 6 collateral KL is primary and the task rows' readout KL co-primary), paired cluster bootstrap, stats.decide per held-out level at its own margin and pooled: affine vs curve (primary, one edit form) behind its gates (edit too local, no in-between target, not steerable, both miss the target), Holm within the run; the sampled verdict when the proxy is not calibrated; controls; per-template estimates and leave-one-template-out verdicts; equivalence and superiority sizing; the positive control (months; line position for budget and lists) re-read at this rung's primary budget, descriptive since review 6; each arm's distance to the prompting arm's readout on the same row; per-item distributions, QA accuracy, discreteness summaries; explorer page; gate-note markdown draft | summary.json, explorer.html, gate_note.md |
| exp14_summary | B | no | the headline across rungs x models: Holm over every primary comparison (equivalence and superiority separately), then Gate D per rung (Gemma-4-31B-it replicates Qwen3.6-27B: "replicated" / "not replicated" / "inconclusive") | summary.json, note.md |

Every gate script ends with a gate-note draft (`gate_note.md`): the numbers with n and CI, the null/control next to
each, one figure path, the decision rule applied mechanically, and "Three dumbest ways this could be wrong" with what
was checked. The human copies it into the doc tab and docs/gates/.

## Job specs to commit (jobs/<exp>/<id>.yaml)
- exp00_sanity: one per model in MODELS (smoke spec for qwen3.5-0.8b runs on CPU; the parked models' specs stay but
  are in no plan).
- exp01_known_curves: qwen3.6-27b (months gating, linepos), gemma-2-9b (linepos with the Simplex check, months raw),
  qwen3-8b-base (months raw), gemma-4-31b-it (months gating, linepos).
- exp02_examples: budget, lists on qwen3.6-27b (abc on qwen3.5-9b-base and length on qwen3.5-9b: PARKED).
- exp03_budget_gate and exp04_lists_gate: qwen3.6-27b and gemma-4-31b-it; exp07_confidence_gate and
  exp08_refusal_gate: the ladder gate and a one-rung measure spec for the natural-variation geometry, on both models
  (the ladders give each model's confirms their prompt_rungs); exp05 / exp06: PARKED.
- exp10-13 for budget, lists, confidence and refusal on qwen3.6-27b and gemma-4-31b-it (harvest, geometry and pick
  pilots confirmatory: false; the confirm TEMPLATEs and exp13 confirmatory: true; a digit-free and a no-budget harvest
  for the budget controls); exp12 pick + confirm TEMPLATE (prompt_rungs filled from the ladder gate for confidence and
  refusal); exp14_summary/headline.yaml over all eight exp13 runs.
- jobs/explore/ (explore: true, confirmatory: false; never gate anything), the day-1 quick jobs: e2 budget harvests
  at the decision token and the question with their geometry, e3 months (affine / curve / oracle on Qwen3.6-27B at a
  band of layers), e4 budget steering (stage explore, layer "best"), e5 confidence and refusal bin occupancy (vLLM).
  Budget behaviour on day 1 is Gate B itself (exp03, frozen specs, both models).
- configs/plans/: one plan per GPU session or per model's budget chain (the table above); docs/RUNBOOK.md lists each
  plan's jobs as `make run` lines and each session's command (tests check they agree).
Each spec fills question, why_it_matters, hypotheses with predicted numbers, decision_rule, controls, n, seeds,
sesoi, kl_budgets, layer_rule, pilot_history (empty or the smoke run), deviations: [].

## Smoke path
Every script must run end to end with `make smoke JOB=...` on `qwen3.5-0.8b`-sized work on CPU when its spec sets
`params.smoke: true` (tiny n, 2 layers, short generations), or, in tests, on a tiny random model with a local
tokenizer. Tests: `tests/test_exp_smoke.py` runs each script's main() on a tiny random model + tiny tokenizer
through a monkeypatched `models.load`.
