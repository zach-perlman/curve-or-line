# Experiments: wiring spec

The library (models, chat, hooks, generate, run, pages, plotting, io, geometry, steer, stats, tasks/*) exists and is
tested. This file says how the experiment scripts use it. Every script is `scripts/expNN_name.py` with
`main(spec: JobSpec, run_dir: Path) -> None`, run as `make run JOB=jobs/expNN_name/<id>.yaml` (or `make smoke JOB=...`
for a CPU/tiny check that writes to cache/smoke/). Scripts read `spec.params`, write only inside `run_dir`, log with
`curveline.run.get_logger`, and end by writing `summary.json` (plain JSON, every headline number with its n, CI,
baseline and control) and the figures/pages named below. No script imports another script; shared logic goes in
`src/curveline/` (owners below).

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
`scripts/sample_vllm.py` imports only vllm + stdlib. Also used to run Qwen3Guard-Gen-0.6B for refusal scoring.

## Experiments

| Script | Owner | GPU? | What it does | Writes |
| --- | --- | --- | --- | --- |
| exp00_sanity | A | yes (CPU on 0.8B) | load; describe(); hooks.self_test (zero edit = identical logits, injected vector recovered); known-fact top-1; digit tokenisation 0–30; one rendered item per task (thinking off visible); Gemma 4 layer_scalar values | sanity.json, rendered.txt |
| exp01_known_curves | B | yes | rung 0 / Gate A: linepos (Gemma-2-9B base, Qwen3-8B, then Qwen3.6-27B) and months: harvest all layers -> geometry.analyse per layer -> layer rule -> arms at held-out levels with readout p_newline / months -> off-line sufficiency/necessity vs random subspaces; planted line (even + log) injected into the same real activations -> analyse | summary.json (gate_A verdict), figures, explorer.html |
| exp02_examples | A | yes | fixed-seed raw-example page per task: render 20 items, greedy outputs (agent loop for budget), readouts | examples.html (artifact-ready), examples.jsonl |
| exp03_budget_gate | A | yes | per cue (stated, live, used_only): verbal calls-left accuracy, P(call) at k = N vs k < N, over-budget rate in free episodes (budget-binding), probe-free; p_check on optional-check items; gradedness in r (monotone, slope CI) of p_call, p_check and stated calls left; recommended_primary | summary.json, gate figures |
| exp04_lists_gate | A | yes | exact greedy enumeration + correct "how many?" per set x condition; keep list | kept_sets.json, summary.json |
| exp05_length_gate | A | PARKED | 20 prompts x N in {5,10,20,50,100,200,500}: length deviation | summary.json |
| exp06_abc_gate | A | PARKED | teacher-forced P("\|") at bar-complete vs other note boundaries, per meter | summary.json |
| exp07_confidence_gate | B | yes (vLLM) | 20 samples per item per ladder rung (subset): agreement x correctness; where each rung lands; monotonicity. The measure spec runs one fixed rung on the harvest's items | ladder.json, per_item.jsonl, summary.json |
| exp08_refusal_gate | B | yes (vLLM) | 20 samples per item per strictness rung, Qwen3Guard scoring; monotone rungs per category; hand-label sheet (CSV) for 200–300 completions. The measure spec runs the base prompt only | kept_rungs.json, handlabel.csv, per_item.jsonl, summary.json |
| exp10_harvest | B | yes | generic: task + model + item filter -> activations at read positions for a layer list (fp32 sums per item; npz), levels, clusters, splits (train / held-out levels; dev / test units), unsteered readouts; levels_from (bins of a measured per-item value under one prompt) and nuisance_ladder (behaviour-neutral prompt variants as levels) | acts_L*.npz, items.jsonl, readouts.npz |
| exp11_geometry | B | no | generic: geometry.analyse per layer; organisation tests; dev-split CV R2 per layer; top candidate layers; number_control (digit-free harvest at the same layers) and nuisance_floor (the nuisance ladder's kappa) | summary.json, figures, explorer data |
| exp12_steer | B | yes | generic: (a) layer pick on dev items: affine (headline line) efficacy at a fixed small KL for candidate layers -> rule -> frozen layer, and, at the chosen layer, the frozen margin, the confirm's size (80% power for the dev affine - curve difference to exceed the margin, 300 to every test row) and snap's neighbour per target on dev rows (chosen_layer.json; the layer copied into the confirm spec by the human); (b) confirm on test items at the frozen layer: every arm (affine and curve, the headline pair in one projection form; chord, snap (the dev-chosen neighbour), oracle, curve_shuffled in the curve's form; line_point and curve_point as replacement points; random x 10 directions, each affine's edit along a random direction, per target at lambdas calibrated to the KL budgets; additive; prompting, or the ladder rung mapped to the target bin for natural-variation rungs) x lambda grid x held-out target levels; readouts + KL on task and neutral prompts + QA accuracy; off-line patches + random subspaces; persistence at L+4 / L+8 | per_item.jsonl, frontier.npz, persistence.json, summary.json |
| exp13_analyze | B | no | generic: frontier per arm, errors at the KL budgets, paired cluster bootstrap, stats.decide at the frozen margin: affine vs curve (primary, one edit form, Holm), line_point vs curve_point (secondary, descriptive), controls; equivalence and superiority sizing; the months positive control from Gate A; each arm's distance to the prompting arm's readout on the same row; per-item distributions, QA accuracy, discreteness summaries; explorer page; gate-note markdown draft | summary.json, explorer.html, gate_note.md |

Every gate script ends with a gate-note draft (`gate_note.md`): the numbers with n and CI, the null/control next to
each, one figure path, the decision rule applied mechanically, and "Three dumbest ways this could be wrong" with what
was checked. The human copies it into the doc tab and docs/gates/.

## Job specs to commit (jobs/<exp>/<id>.yaml)
- exp00_sanity: one per model in MODELS (smoke spec for qwen3.5-0.8b runs on CPU).
- exp01_known_curves: gemma-2-9b (linepos + months), qwen3-8b (linepos), qwen3.6-27b (linepos + months).
- exp02_examples: budget, lists on qwen3.6-27b (abc on qwen3.5-9b-base and length on qwen3.5-9b: PARKED).
- exp03_budget_gate: qwen3.6-27b; exp04_lists_gate: qwen3.6-27b; exp07_confidence_gate and exp08_refusal_gate:
  qwen3.6-27b, each with a one-rung measure spec for the natural-variation geometry; exp05 / exp06: PARKED.
- exp10-13 for budget on qwen3.6-27b (pilot, confirmatory: false; a digit-free harvest for the number-token control).
  exp10 (natural + nuisance ladder), exp11, exp12 (pick + confirm TEMPLATE, prompt_rungs filled from the ladder
  gate) and exp13 for confidence and refusal. Confirmatory specs are written after the gates, from the pilot history.
Each spec fills question, why_it_matters, hypotheses with predicted numbers, decision_rule, controls, n, seeds,
sesoi, kl_budgets, layer_rule, pilot_history (empty or the smoke run), deviations: [].

## Smoke path
Every script must run end to end with `make smoke JOB=...` on `qwen3.5-0.8b`-sized work on CPU when its spec sets
`params.smoke: true` (tiny n, 2 layers, short generations), or, in tests, on a tiny random model with a local
tokenizer. Tests: `tests/test_exp_smoke.py` runs each script's main() on a tiny random model + tiny tokenizer
through a monkeypatched `models.load`.
