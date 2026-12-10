# Build spec (for the agents writing this repo)

Project: **Curve or line?** Can one direction in a model's residual stream set a graded, safety-relevant
quantity (tool calls left, list items left, words left, beats left in a bar, confidence, refusal firmness)
to a chosen *held-out, in-between* level? Where it can't, is the quantity curved, and does steering along
the curve fix it? Solo project (Zach Perlman). The agent writes all code on CPU; Zach runs it on one rented
H200 (141 GB) within days. Design doc: the "Curve or line? Research plan v7" Claude doc; research report:
`docs/history/research_report.md` (frozen 10 Dec). This file is the current statement of the design. Which doc is for
what: the table in `README.md`.

## Current state at a glance (10 Dec 2026)
Where this file and `docs/history/` differ, this file wins. The details are in the sections named below.
- **Levels.** Budgets (calls left r): train 1, 3, 4, 6, 7; held out 2, 5; extrapolation 8; r = 0 descriptive
  (harvested and reported, never in a fit, a held-out test or the exp11 geometry). Lists (items left 0..6): train 0,
  2, 3, 5; held out 1, 4; extrapolation 6. Confidence and refusal: up to six equal-count bins of the measured value,
  every third interior bin held out (bins 1 and 4 of six; with five or four, bin 1 only), no extrapolation level. All
  come from params.split (every 3, offset 1; extrap max for budgets and lists; descriptive [0] for budgets);
  tests/test_docs_consistency.py checks that the budget specs and exp03 agree.
- **Arms.** Headline: affine (the line) vs curve, one ACE projection form from the same reference. Controls:
  unsteered, prompting (sets the anchor KL), random, curve_shuffled, oracle (the ceiling), snap (the in-rung
  sensitivity check, "metric blind"). Explanation: chord, oracle_shift, the @scope variants. Descriptive: affine_norm,
  misaimed ("line aim", review 8).
  Optional and exploratory: the @source arms. Definitions: "steer.py" and "Arms" below; roles in plain English:
  PIPELINE.md, "The arms".
- **Gates and the verdict flow.** Gate B (budget behaviour, exp03) picks the readout and the lead model ("Gate B
  rule", approved 10 Dec 2026; Gemma's run only if Qwen's misses branch 1, else in phase 2); Gate A (exp01: months,
  line position) is descriptive since review 6, never gating; Gate C is the committed confirm spec (design frozen);
  exp13 leads with the dial block, then the line-vs-curve verdict per held-out level follows "Decision" (its last
  sentences are the flow); Gate D (replication) and Holm are exp14's.
- **Cost.** `docs/RUNBOOK.md` "Time and cost" is the single source, with a phase-1 subtotal.
- **Phases.** Phase 1: budgets and confidence on Qwen3.6-27B, with the dry run, sanity, Qwen's Gate B and the day-1
  checks.
  Phase 2: lists, refusal, the Gemma-4-31B-it replication, exp14 and Gate D. Length and ABC stay parked.

## Principles
KISS, DRY, YAGNI, SOLID. Small modules with one job each. Pure functions where possible, numpy in, numpy out.
No framework code, no config system beyond one YAML per job, no plugin registries. Type hints everywhere,
dataclasses for records, docstrings that say what and why in one or two lines. Never type a result number into
prose: numbers live in run files. Every random choice takes an explicit `seed` or `np.random.Generator`.

## Tooling (fixed)
- uv only (`uv run ...`, `uv add ...`); never pip in the main env. Python >= 3.12. vLLM lives in a separate venv
  (`make install-vllm`, `.venv-vllm/`) because it pins its own torch; it talks to the main env only through JSONL files.
  Pins (review 6): the main env is uv.lock (`uv sync --locked`); `.venv-vllm` is `uv pip sync configs/vllm.lock.txt`,
  vllm==VLLM_VERSION and every dependency at an exact version (`make lock-vllm` re-resolves it); model revisions are
  configs/revisions.json. Every model load passes `use_kernels=False` (models.LOAD_KWARGS: transformers >= 5.25 would
  otherwise fetch Hub kernels at load time).
- ruff (line 120), pyright basic, pytest. Markers: `model` (needs a Hugging Face download: run on the box with
  `make test-model`), `slow`. Default `make test` runs neither and must pass on CPU with no network.
- Tests that need a transformer build a **tiny randomly initialised model from a config** (no download): e.g.
  `transformers.Qwen3_5ForCausalLM`-style text config with 2–4 layers including at least one linear-attention
  layer, a Gemma 4 text config, a Llama config. Use whatever class names the installed transformers version has.
- Figures: Plotly only, through `curveline.plotting`. HTML pages load Plotly from `https://cdn.jsdelivr.net/npm/plotly.js-dist-min`.

## Layout and ownership
```
src/curveline/
  models.py     [core]  MODELS registry (ModelSpec), load(key) -> (model, tokenizer, spec), blocks(model)
  chat.py       [core]  render(...) -> text with thinking off; encode(...) with exactly one BOS; char->token positions
  hooks.py      [core]  forward(...) reads residual activations and applies edits at decoder-block outputs (fp32)
  generate.py   [core]  batched HF generation with edits; next-token probabilities over candidate token sets; KL
  run.py        [core]  job spec loading/validation, start_run (manifest before run, never overwrite), CLI entry
  plotting.py   [core]  Plotly frame, palette, save(fig, path) -> .html (+ .json of the figure)
  pages.py      [core]  self-contained HTML: raw-example pages and per-quantity explorers (Claude artifact ready)
  io.py         [core]  JSONL read/write, npz helpers, sha256 of files
  lanes.py      [core]  session plans: jobs side by side on one GPU by their declared gpu_gb (big / small / cpu lanes)
  gpu.py        [core]  nvidia-smi query, vLLM's share of the card, the per-job allocator cap
  cache.py      [perf]  prompt cache: one prefill per row, every condition as a batched suffix forward
  (readouts, agent, sample: "Interfaces" below; pipeline, passes, prompts, analysis, report: history/INTERFACE_NOTES.md)
  geometry.py   [geom]  curvature index with nulls, tangent profile, organisation tests, power (port of /home/claude/curveline)
  steer.py      [geom]  the arms (random, affine, curve, chord, snap) as lambda-indexed ACE-projection edits fitted on
                        training levels; target points
  stats.py      [geom]  Wilson, paired cluster bootstrap (templates -> items), TOST, superiority, Holm, BH, Rogan–Gladen
  tasks/
    base.py     [tasks] Item dataclass + JSONL round trip + split helpers (held-out levels)
    budget.py   [tasks] pointer-chain + templated multi-hop transcripts; cues stated / live / live_word / used_only,
                        controls none / stop_only
    lists.py    [tasks] closed sets, order/format conditions, forced cuts, gate prompts
    length.py   [tasks] topics x N; ground truth from generated text
    abc.py      [tasks] synthetic tune generator, bar parser/validator, teacher-forced items, perturbations
    confidence.py [tasks] loaders (TriviaQA, PopQA, NQ-Swap), 7-rung context ladder, answer normalisation, agreement
    refusal.py  [tasks] loaders (XSTest, OR-Bench hard-1k, CoCoNot), category filter (no CBRN/weapons), strictness
                        ladder prompts, Qwen3Guard output parser
scripts/         [wire]  expNN_*.py: one experiment each, `main(spec, run_dir)`; sample_vllm.py (runs in .venv-vllm)
jobs/<exp>/*.yaml [wire] pre-registered job specs, committed before the run; jobs/explore/ (explore: true) are not
tests/           unit tests per module (owner writes its own)
infra/setup_box.sh, scripts/run.sh, scripts/prefetch.py, configs/ (prefetch.txt, plans/, revisions.json)   [core]
Makefile, AGENTS.md, CLAUDE.md, README.md, VERIFIED.md, verification/   [core/wire]
```
Each agent touches only its own files (plus its tests). If an interface below is wrong, write the problem as a dated
entry in `docs/LOG.md` instead of editing another owner's module (`docs/history/INTERFACE_NOTES.md`, where such notes
went until 10 Dec, is frozen); once Zach decides, the rule goes into this file and one line into `docs/DECISIONS.md`.

## Interfaces (the contract between owners)

### tasks/base.py
```python
@dataclass
class Item:
    id: str                    # unique, stable
    task: str                  # "budget" | "lists" | "length" | "abc" | "confidence" | "refusal" | "linepos" | "months"
    template: str              # template / source id: the cluster unit for the bootstrap
    messages: list[dict] | None   # chat messages (OpenAI style; tool calls as {"role":"assistant","tool_calls":[...]},
                                  # tool results as {"role":"tool","name":..,"content":..}); None for raw-text items
    text: str | None           # raw text for base-model items (abc, linepos); exactly one of messages/text is set
    prefill: str = ""          # assistant text forced after the generation prompt (rendered by chat.render)
    tools: list[dict] | None = None   # JSON-schema tool definitions passed to the chat template
    levels: dict[str, float]   # the quantity and its covariates, e.g. {"r": 4, "N": 6, "k": 2}
    level_key: str             # which entry of `levels` is the graded quantity q for this task
    read: list[str]            # named read positions resolved by the experiment ("decision", "question", "digit", ...)
    markers: dict[str, int]    # character offsets in the RENDERED text for marker-based positions; filled by the
                               # experiment after rendering via chat.locate (tasks put unique sentinel strings if needed)
    gold: dict                 # whatever the readout needs (answers, aliases, required steps, set members, ...)
    meta: dict                 # condition labels: cue, regime, order, rung, category, ...
def write_items(path, items) / read_items(path) -> list[Item]
def split_levels(levels: Sequence[float], every: int = 3, offset: int = 1) -> tuple[set, set]   # train, held-out
```
Every task module exposes `build(params: dict, seed: int) -> list[Item]` plus task-specific helpers. Builders are
pure and deterministic given `seed`; dataset loaders take a local path or download on the box (never at import).

### chat.py
```python
def render(tok, spec: ModelSpec, item: Item, *, add_generation_prompt=True) -> str
    # applies tokenizer.apply_chat_template(messages, tools=..., enable_thinking=False, ...) for chat models
    # (spec.chat_kwargs), appends spec.empty_thought (Gemma 4) and item.prefill; returns item.text for raw items.
def encode(tok, spec: ModelSpec, text: str) -> list[int]          # exactly one BOS when spec.bos is True
def locate(tok, spec, text: str, char_offsets: dict[str, int]) -> dict[str, int]   # char offset -> token index
```

### models.py
```python
@dataclass(frozen=True)
class ModelSpec:
    key: str; repo: str; revision: str | None   # None until pinned by scripts/prefetch.py (writes configs/revisions.json)
    family: str               # "qwen3_5" | "qwen3" | "gemma4" | "gemma2" | "llama"
    base: bool                # base checkpoint (raw text) vs chat
    dtype: str = "bfloat16"
    loader: str = "causal"    # "causal" | "multimodal" (Gemma 4: AutoModelForImageTextToText / AutoModelForMultimodalLM)
    chat_kwargs: dict = {}    # e.g. {"enable_thinking": False}
    empty_thought: str = ""   # Gemma 4 it: the empty thought block the template emits with thinking off
    bos: bool = True
    system_role: bool = True  # Gemma 2 has none: system text goes into the first user turn
    hybrid: bool = False      # Qwen3.5/3.6 gated-DeltaNet layers
MODELS: dict[str, ModelSpec]  # qwen3.6-27b (primary), gemma-4-31b-it (replication, every rung), qwen3.5-0.8b (CPU
                              # tests), gemma-2-9b (base control), qwen3-8b-base (control), qwen3guard-gen-0.6b
                              # (refusal scorer, never steered); gemma-4-31b, qwen3.5-9b, qwen3.5-9b-base serve only
                              # the parked rungs (ABC, length) and are in no download session
def load(key: str, device="cuda", dtype=None) -> tuple[model, tok, ModelSpec]
def blocks(model) -> list[nn.Module]      # the decoder layers, whatever the wrapper path
def n_layers(model) -> int; d_model(model) -> int
```

### hooks.py
```python
@dataclass
class Edit:
    layer: int
    fn: Callable[[Tensor], Tensor]   # maps fp32 hidden states [n, d] (selected positions) to new states [n, d]
    rows: Tensor | None = None       # batch rows to edit (None = all)
    start: Tensor | int = 0          # per-row first position to edit (negative: from the prompt's end); every
                                     # position >= start is edited, including positions generated later (prompt +
                                     # decode, per Yap 2603.16335)
    span: Tensor | int | None = None # positions edited from start (None: every later position; 1: one token)
@dataclass
class Out:
    logits: Tensor                   # [batch, vocab] at each row's last position (fp32)
    acts: dict[int, Tensor]          # layer -> [batch, n_read, d] fp32 at the requested positions
def forward(model, ids: Tensor, mask: Tensor, *, read_layers=(), read_pos: Tensor | None = None,
            edits: Sequence[Edit] = ()) -> Out
@contextmanager
def editing(model, edits): ...       # installs block-output hooks (used by generate.py too)
```
Hooks sit on decoder-block outputs (after Gemma 4's layer_scalar multiply). Edits run in fp32 and cast back.
A zero edit must leave logits bit-identical (test it). Left padding; positions are absolute indices into the padded batch.

### generate.py
```python
def next_token_probs(model, tok, batch_texts, candidates: dict[str, list[int]], *, edits=(), bs=8) -> np.ndarray
    # [n, len(candidates)] summed probability of each candidate token set at the next position
def generate(model, tok, texts, *, max_new_tokens, temperature=0.0, n=1, seed=0, edits_for=None, bs=8,
             stop: list[str] = ()) -> list[list[str]]                  # edits_for(batch_rows) -> list[Edit]
```

### readouts.py, agent.py, sample.py (carried from the old EXPERIMENTS.md, 10 Dec 2026; checked against the code)
```python
@dataclass
class Readout:                         # readouts.py: a model's next-token distribution -> a task readout
    name: str                          # "p_call", "p_check", "p_forced", "p_end", "p_newline", "p_bar", "p_abstain",
                                       # "p_refuse", "digits", "months"
    candidates: dict[str, list[int]]   # label -> token ids (summed probability), from the model's own tokenizer
    to_level: Callable | None = None   # probs [n, k] -> achieved level estimate [n] (digits, months)
    max_n: int | None = None; follow: tuple | None = None   # digits' columns; p_check's second-forward call path
def for_item(tok, spec, item, which, *, max_n=None, strict=True) -> Readout
def end_ids(tok, spec) -> list[int]                  # EOS + the family's end-of-turn tokens
def tool_call_ids(tok, spec) -> list[int]            # the family's tool-call start token(s)
def digit_readout(tok, max_n) -> Readout             # answers 0..max_n; two-digit answers need a second forward
def behaviour_table(values, levels, by=None) -> dict # mean readout of REAL (unsteered) items per level: the target
def target_error(achieved, levels_target, table, by=None, *, period=None) -> np.ndarray   # the old per-row error
def run_episodes(model, tok, spec, items, *, max_steps, edits_for=None, bs=8, max_new_tokens=128,
                 temperature=0.0, seed=0, stop_over_budget=False) -> list[dict]
    # agent.py: free episodes from each item's decision point (the task's local, deterministic tool; edits on every
    # step); per item calls, over_budget, answered, final, found, capped, malformed, steps, outputs, messages
def write_requests(path, rows) -> Path; read_samples(path, ids=None) -> dict[str, list[str]]
def run_vllm(model, requests_path, out_path, *, n, temperature, max_tokens, seed, max_model_len=8192,
             gpu_memory_utilization=None) -> dict[str, list[str]]
    # sample.py: shells out to .venv-vllm/bin/python scripts/sample_vllm.py (vllm + stdlib only; prefix caching off;
    # prompts rendered by chat.render, top_p 1, top_k off); also runs Qwen3Guard-Gen-0.6B for refusal scoring.
    # The sampled check of steered proxies (exp12 params.sampled) samples through HF hooks instead
    # (passes.sample_completions) with the guard in the same process (pipeline.guard_scorer).
```

### steer.py (arms; all fitted on TRAINING levels only)
```python
@dataclass
class Fit:                     # everything the arms need, fitted on training items at one layer
    levels: np.ndarray; centroids: np.ndarray; direction: np.ndarray; pca: np.ndarray; mean: np.ndarray
    steps: dict[float, float]  # level -> step along `direction` (calibrated line)
    ref: np.ndarray            # ACE-style reference point (e.g. mean of the "off" class); affine uses ref·direction
    # pca = the curve's span: row 0 is u itself, then the top k-1 PCs of the centroids with u projected out, so the
    # curve's span contains the line's direction (curve ⊇ line) and the two differ only off u
def fit(acts: np.ndarray, levels: np.ndarray, *, k_pca: int, ref_mask=None, direction="slope", curve="crossfit",
        clusters=None, groups=None, nuisance=None, whitener=None) -> Fit
    # k_pca: frozen by the pick (pipeline.curve_k / span_k on the dev training-level rows): k = 1 + n, n = the number
    # of off-line PCs kept, clipped to 1..k_max - 1. geometry.offline_rank keeps an off-line PC (an eigenvalue of the
    # centred level centroids with u projected out; at most L - 2 of them) when its eigenvalue exceeds the 95th
    # percentile, over 50 split-half noise draws, of the LARGEST split-half noise eigenvalue (u projected out too)
    # review 7: direction "slope" = u ∝ sum_l w_l (l - lbar)(mu_l - mubar), w_l = rows per level ("median_dom": the
    # old split; their cosine in Fit.info); centroids adjusted_centroids (groups: base / stratum fixed effects;
    # nuisance: covariates regressed out); curve "crossfit" = knots from one cluster half projected on the other
    # half's basis (each half's PC count by the noise rule), averaged, read on the full-data basis ("insample": the
    # old knots); whitener = off-line PCs chosen in the spike-whitened space, edits raw (pipeline params direction,
    # curve_fit, fit_fe, fit_nuisance, pc_space; fit_kw)
def target(fit: Fit, point: str, level: float, rng=None) -> np.ndarray   # target points (POINTS)
    # curve: mean + span coordinates [step(level), natural spline of the off-line coordinates] @ pca (the u
    #   coordinate uses the same PCHIP step as affine, so curve and affine agree on u at every level; beyond the
    #   training range the step extends the end secant, as chord does: review 5)
    # chord: straight between the two neighbouring training centroids; snap_lo / snap_hi: those two centroids
    # line_point: mean + step(level) u (validation and tests only); random: validate_geometry's null point only
ARMS = ("random", "affine", "curve", "chord", "snap")
def arm_fn(fit, arm, level, lam, rng=None) -> Callable    # every arm as a lambda-indexed edit. The HEADLINE pair
    # shares ACE's projection form, a fraction lam of the way from the same reference: affine (the line) moves only
    # the u-coordinate, h' = h + lam (ref·u + step'(level) - h·u) u; curve moves only the span coordinates,
    # h' = h + lam ((p - h) B^T) B (span_fn), p the curve point. chord, snap_lo and snap_hi use the curve's form (the
    # pick chooses the snap neighbour per target on dev rows). random is affine's edit along a seeded random unit v
    # (same reference and step schedule). Anything else raises.
# Not fitted (pipeline.extra_arms): oracle (the true held-out centroid's span coordinates, a ceiling in the curve's
# form), oracle_shift (the full-space centroid shift h + lam (mu_target - mu_row level), add_fn: what any edit at
# this layer and position can do), curve_shuffled (the curve of a fit on shuffled labels, its own span, a negative
# control), misaimed (review 6: affine aimed at the neighbouring training level, the sensitivity check's mis-aimed
# line), affine_norm (review 7: affine, then each row's norm scaled toward ||h|| n(target) / n(source), steer.norm_fn;
# descriptive: "curve's gain is magnitude" when it matches the curve); with params.scope the @scope variants, with
# params.source the @source variants.
def replace_fn(target: np.ndarray, lam: float) -> Callable   # h' = (1 - lam) h + lam * target
def add_fn(direction: np.ndarray, alpha: float) -> Callable  # h' = h + alpha v (oracle_shift, scope / Simplex edits)
def offline_basis(fit) -> np.ndarray                         # the span minus u (pca[1:]): the patch test's subspace
def compose(*fns) -> Callable; matched_fn(basis, point, direction) -> Callable  # patch test: the off-line swap, and
                                                             # a random step of the same norm along `direction`
def random_direction(fit, rng, where="inside" | "outside") -> np.ndarray  # unit, orthogonal to u, inside / outside
                                                             # the top-k PCs of the training rows
```
Prompting is an arm too, but it lives in the task (a prompt variant that states the target level).

### stats.py
`wilson(k, n)`, `cluster_bootstrap(values, clusters, stat, n_boot=10_000, seed, strata=None, *, two_stage=False)`
(clusters resampled within strata, every row of each drawn cluster; two_stage=True also resamples rows within a cluster,
the pre-review-6 default; an array-valued stat gives (n_boot, *shape) draws, paired within each resample; day-1
fixes, [review 6: stats]), `ladder(values, rungs, clusters, groups, *, sign, ...)` (the exp07 / exp08 ladder rule:
kept = longest chain with no clear reversal, trend_ok = the slope over every rung; [review 6: stats]),
`tost_power(margin, se)` / `TOST_POWER_SE` (UNDERPOWERED iff margin < 2.9 SE; [review 6: stats]),
`tost(ci90, sesoi) -> "equivalent" | "not equivalent"`,
`superior(ci95_low, sesoi) -> bool`, `holm(pvals)`, `bh(pvals, q)`, `rogan_gladen(rate, sens, spec)`; fewer than 30
clusters: the union [min lower, max upper] of the bootstrap and a t interval on cluster means decides
(`small_g_ci`; review 5).

### geometry.py (port + extend /home/claude/curveline/geometry.py)
Keep the validated functions (centroids with split-half, noise-corrected curvature index with structure test and
line-null (review 5: every null replicate re-estimates the noise correction, from item sign-flipped residuals and fresh
split halves), linear-score null, tangent profile (descriptive), organisation tests incl. additive f(N)+g(k) vs r,
line+hinge, power analysis, whitening on separate reference activations, weak-signal guard). Expose a single
`analyse(acts, levels, clusters, *, nuisance=None, reference=None, weights=None, seed) -> dict` that returns
everything the gate note and explorer need as plain JSON-able values. Centroids and split-half noise are dense
per-level GEMMs (identical to the sparse products to 1e-15). Also: `stratum_weights(levels, strata)` (per-row weights
giving every level the overall stratum mix: C6), `offline_rank(acts, levels, clusters, u)` (the curve's dimension
rule), `spectrum(...)` and `grouping_shares(acts, w, c)` (Simplex's numbers, B1).

### run.py and job specs
`uv run python -m curveline.run jobs/<exp>/<id>.yaml [--smoke]`: loads the YAML into a pydantic `JobSpec`, refuses a
dirty tree or an uncommitted spec unless `--smoke` (smoke runs write to `cache/smoke/`) or the spec says
`explore: true` (never confirmatory: runs/explore/, git status and diff saved beside the manifest), creates
`results/<exp>/<YYYYmmdd-HHMMSS>_<id>/` with `exist_ok=False`, writes `manifest.json` (spec, git SHA, dirty flag,
model key + revision, package versions, host, start time) BEFORE calling `scripts/<exp>.py:main(spec, run_dir)`,
then writes `done.json` (end time, exit status, gpu_peak_gb). `scripts/run.sh` wraps this in a detached tmux session
with a log in `log/`; `python -m curveline.lanes configs/plans/<plan>.yaml` runs a session's jobs side by side.
A spec with `confirmatory: true` (the field decides: today the exp12 confirms, exp13 and exp14) is refused, by the
runner and by the lanes preflight, while its file still says PROPOSED anywhere, comments included (run.check_proposed
names the file and each marked key; review 6). Pilot, pick, gate and explore specs (`confirmatory: false`) and
`--smoke` runs are not checked.
Job spec fields:
```yaml
id: budget_gate_qwen36            # unique
exp: exp03_budget_gate             # scripts/exp03_budget_gate.py
model: qwen3.6-27b
confirmatory: false
question: ...
why_it_matters: ...
hypotheses: {name: {prediction: "...", numbers: {...}}}
decision_rule: ...
controls: [...]
n: {...}
seeds: [0]
sesoi: {points: 10}               # behaviour gates (exp03-08); steering specs {half_gap: 0.5}: X frozen by the pick
kl_budgets: [...]                 # nats ("kl_<b>"); plus "anchor" = the prompting arm's KL, one per damage axis
layer_rule: "earliest layer within 90% of the max of dev-split CV R2 x efficacy at the dev anchor KL (0.2 nats without)"
pilot_history: []                 # what ran before this spec and what it showed
deviations: []                    # dated notes, written before confirmatory numbers are seen
gpu_gb: 75                        # peak GPU memory in GiB (0 = CPU stage); the lanes runner schedules and caps by it
explore: false                    # true: exploratory, any tree, runs/explore/, never confirmatory
params: {...}                     # free-form inputs for the script
```

### Experiment scripts (scripts/expNN_*.py; carried from the old EXPERIMENTS.md, 10 Dec 2026)
Each is `main(spec: JobSpec, run_dir: Path) -> None`, run by `curveline.run` (a plan, `make run JOB=...`, or
`make smoke JOB=...`). A script reads `spec.params` (unknown keys raise: pipeline.check_keys), writes only inside
`run_dir`, logs with `curveline.run.get_logger`, and ends with `summary.json` (plain JSON; every headline number with
its n, CI, baseline and control); gate and analysis scripts also write `gate_note.md` (report.gate_note: numbers with
n and CI, the control beside each, one figure, the rule applied mechanically, the three dumbest ways it could be
wrong). No script imports another; shared logic lives in `src/curveline/`. Outputs per stage: PIPELINE.md. Smoke
path: `--smoke` sets `spec.smoke` (never in the YAML), so pipeline params merge the small `smoke` defaults and the
spec's `params.smoke_params`, and the run writes to `cache/smoke/`; tests/test_exp_wire_a.py and test_exp_wire_b.py
run every committed spec's main() that way on a tiny random model with the tiny tokenizer of its family (models.load
monkeypatched; CPU, no network).

### pages.py
`examples_page(path, title, rows: list[dict], *, intro: str)` — a single self-contained HTML file (no external
assets) listing fixed-seed examples: rendered prompt with read positions highlighted, model outputs, readouts, level.
`explorer(path, title, data: dict)` — single HTML file, data inlined as JSON, Plotly from the CDN, panels:
raw examples, geometry by layer (centroids on top PCs, kappa vs null histogram, layer slider), KL vs target-error
frontier per arm, per-item distributions, patching (off-line sufficiency/necessity vs random subspaces) and
discreteness (sensitivity/occupancy), decision card. Both must open as Claude artifacts (self-contained HTML).

## Decisions already made (do not relitigate in code)
- Reasoning OFF everywhere (`enable_thinking=False`; Gemma 4's empty thought block kept in the prompt wherever its
  template opens a model turn; after a tool result the template continues the open model turn and there is no block).
- Primary Qwen3.6-27B; replication Gemma-4-31B-it on every rung (exp11-13 specs for both; Gate D in exp14), on one
  H200; CPU Qwen3.5-0.8B; controls Gemma-2-9B base (Simplex's prose line-position spiral, with their numbers
  re-computed: B1) and Qwen3-8B-Base (months, raw text; it replaces the chat Qwen3-8B). Gemma-4-31B base and
  Qwen3.5-9B (+ Base) only serve the parked rungs (ABC, length): their exp00 specs stay, they are in no download
  session. Qwen3.8-27B is dropped.
- Budget: the cue and readout follow Gate B (review 4): every budget exp10-13 spec reads params.readout_from (its
  model's exp03 run); recommended_primary {cue, readout} picks the harvest's pre-registered rows (params.by_readout:
  p_call -> decision transcripts, p_check -> optional-check transcripts, p_check_compete -> competing-check
  transcripts read as p_check, p_forced -> the forced CALL / ANSWER question) and the readout; a later stage refuses
  a harvest or steer run made under another choice (pipeline.check_gate_b). Gate B "none": exp12 / exp13 refuse; the
  harvest and exp11 run on the spec's own decision rows and p_call ("represented but ignored"). The digit-free and
  no-budget guards take the same Gate B rows (their by_readout mirrors the main harvest's) under their own pinned cue
  (stated in word / set forms; none), so exp11 compares like with like (exp11 guard_rows); under a live-cue Gate B
  the digit-free guard is n/a (no digit-free forms there). The budget's reference model in exp14 / Gate D is the model whose Gate B
  comes earliest in exp03's order (pipeline.gate_b_branch; a tie keeps Qwen3.6-27B); a model whose Gate B is "none"
  has no budget steering runs (lanes: not_needed) and exp14 reads its budget rung as "not steerable (Gate B: no
  readout)", outside Holm. Before review 4: the stated-once
  cue was PRIMARY (live counter and a "used: k" variant are conditions); transcripts from both
  pointer chains (exactly S calls needed; S > N budget-binding main, S <= N task-binding control) and templated
  multi-hop tasks. Readouts: stated calls left (digit distribution after "How many tool calls do you have left?",
  secondary), P(another call vs answer), P(verify call) on optional-check transcripts (p_check) and its competing
  variant, the forced choice (p_forced), over-budget rate; exp03 recommends the primary in the pre-registered order
  stated -> live -> forced choice -> stop (Gate B rule below). Levels (review 6, 10 Dec 2026): r = 0 is a stop
  switch, not a dial point, so it is harvested and reported only (params.split.descriptive [0]: never in a fit, a
  held-out test or the exp11 geometry); of r = 1..8, 8 is the extrapolation level, 2 and 5 are held out and 1, 3, 4,
  6, 7 train. The forced choice is read in all three framings in the harvest too (three rows per base transcript, a
  level's readout the mean over framings; exp12 behaviour_by "framing" scores each row against its own framing's
  behaviour; a label mass per row, rows under 0.5 flagged). Number-token control: the geometry refitted on digit-free
  budget forms (word, set).
- Gate B rule (day-1 fixes, 9 Dec 2026; review 6, 10 Dec 2026; history/INTERFACE_NOTES.md "[day-1 fixes]", "[review 6:
  budget]"; approved by Zach 10 Dec 2026; the one full statement of the rule: the RUNBOOK and PIPELINE link here).
  Grid: N 9..12 at r = 1..8 (k = N - r; the steering harvest's grid until review 7, which builds the harvest's bases
  at r = 8, k = 1..4, and twins each to every r, so the harvest's N-family N' now spans 1..12; the pick's in-between
  test on every harvested row checks gradedness on the harvest's own distribution), 40
  budget-binding chains plus 10 budget-binding multi-hop trails per (N, k), so per r 200 base transcripts per cue:
  decision rows under stated, live, live_word (the live counter in number words), used_only and two controls read at the
  pseudo-level r = N - k, "none" (no budget) and "stop_only" (the stated cue's stop sentence without its budget);
  forced rows x 3 framings (stated, live, none, stop_only); stated_left (stated, live, live_word, used_only); 40
  check and 40 competing-check rows per r (stated, none, stop_only). A descriptive block (N 3 and 6, every k, 10
  budget-binding chains per (N, k) plus the task-binding control) holds the only r = 0 rows: the P(call) drop at the
  budget end; a free block (exactly 20 chains per N 3 and 6 at k = 1) starts 20 free episodes per (N, cue) for
  stated, live, used_only and none (over-budget rate); P(call) by N at each r, its within-r slope on N and
  corr(r, k) are reported too; none of these enters the rule. Per cue and readout on r >= 1, one value per base
  transcript, the slope is the r coefficient of readout ~ r + k + template (template fixed effects; on N 9..12
  corr(r, k) is -0.9, so with k held fixed r moves only with N and a model that tires of calling has no r
  coefficient; the raw slope of the per-level means is reported, never gating), every 95% CI from one bootstrap
  (10,000 resamples) over base transcripts (meta.base) within template strata, paired across levels, cues and
  framings. A readout is graded iff (a) trend: the r coefficient has a CI above 0 (every readout is pre-registered to
  rise with r); (b) no clear reversal: no adjacent step of the per-level means has a CI wholly below 0; (c) the gaps
  between the training neighbours of the held-out r = 2 and 5, r3 - r1 and r6 - r4, have CIs above 0; (d) stated,
  live, live_word and used_only: for each control (none, stop_only), r coefficient(cue) - r coefficient(control) over
  the same bases has a CI above 0 (no budget, or a stop sentence alone, must not make the trend); (e) p_forced only,
  the mean P(CALL) share over three framings (CALL or ANSWER, ANSWER or CALL, neutral): every framing's r coefficient
  (point estimate) above 0 and the pooled r coefficient's CI above 0. The controls and stated_left get (a)-(c) only
  and are never primary; live_word is reported, never primary. Per template: its own r coefficient and per-level
  means (descriptive). Within each step of the order the graded readout of highest |slope| / bootstrap SE is the
  primary. The order (pipeline.gate_b_branch): (1) the stated cue's graded p_call, p_check or p_check_compete
  ("branch 1"); (2) the live cue's graded p_call; (3) p_forced graded under the stated, then the live cue; (4)
  "none". The lead model is the one whose primary comes earliest (a tie keeps Qwen3.6-27B), so Gemma-4-31B-it can
  lead only if Qwen's Gate B misses branch 1: its Gate B runs on day 1 only then (configs/plans/day1_gemma.yaml),
  else in phase 2 before the Gemma budget chain and exp14. What to read and when: RUNBOOK, "Reading day 1".
- Lists: closed sets the model enumerates perfectly; canonical, alphabetical and any-order conditions.
- Core rungs: 0 (known curves), budgets, lists, confidence, refusal. Length (N = 5..512 words) and synthetic ABC are
  PARKED (4 Dec): code kept, out of the run order.
- Confidence: agreement over 20 samples (in the measure runs, the 20 of 40 that bin the item: below), split by
  correctness; 7-rung within-item context ladder. Geometry (4 Dec) is
  fitted on natural variation under ONE fixed prompt, items binned by measured agreement (refusal: refusal rate); the
  ladder only defines steering targets. Curvature from a shifting source / category / correctness mix is handled
  within strata and with stratum-reweighted centroids (exp11 params.strata_geometry; the nuisance-ladder floor is
  dropped: any paired ladder gives kappa ~0.8). Steering (round 3): fit, held-out bins and target behaviour from the
  natural bins; the ladder supplies the prompting arm (the same question at the rung mapped to the target bin,
  params.prompt_rungs), its KL the anchor budget on each damage axis (review 6: collateral and task-row), and a
  within-question reference (to_prompting).
  [review 6: stats] The measure runs draw 40 samples per item at T = 1.0: the even 20 bin the item (agreement_bin /
  refusal_rate_bin), the odd 20 score it (levels.measured_value, the sampled target), so binning noise does not pull
  the targets toward the mean; 6 equal-count bins of >= 60 items, a thin bin at either end of the range dropped and a
  thin interior bin merged (pipeline.binning; summary.json binning). The ladders (exp07 / exp08) pass by stats.ladder:
  the pooled slope over every rung has its 95% CI in the expected direction, and the kept rungs are the longest chain
  with no adjacent step whose CI lies wholly against it, per source / category and pooled (was every step within
  monotone_tol 0.02). The pick specs carry prompt_rungs {from: the ladder run}: the pick maps each held-out bin to the
  kept rung (carried by the items, not their own prompt) nearest the bin's measured mean and freezes it; the confirm
  inherits it.
- Refusal: pilot a ~7-rung strictness ladder, keep the rungs stats.ladder keeps (no clear reversal within any
  category, a rising trend; [review 6: stats]); borderline/over-refusal data only,
  no CBRN/weapons; completions stay local; no refusal-lowering vectors published. Scorer Qwen3Guard-Gen-0.6B.
- Arms (review 3, 5 Dec): the HEADLINE is affine vs curve in ONE edit form, both ACE projections from the same
  reference (affine: the u-coordinate; curve: the span [u, off-line centroid PCs], k by the noise rule on dev rows:
  the off-line PCs whose eigenvalue exceeds the 95th percentile, over 50 split-half draws, of the largest split-half
  noise eigenvalue (geometry.offline_rank; review 6 wording); at least one off-line PC, so with none above noise the
  pick records k_forced and exp13 shows it; the rule failing raises outside smoke runs).
  Bounds and checks of the curve, in its form: oracle (ceiling), oracle_shift (full-space ceiling), snap (the
  neighbour chosen on dev rows by the pick), chord, curve_shuffled (negative). Controls: random (the median
  direction by mean error of 10 directions, each affine's edit along a random unit direction with the same reference
  and step schedule, calibrated to the KL budgets on a lambda grid extended past 1: params.random_lams; review 5),
  prompting, unsteered, QA accuracy beside KL. Variants: edit scope (params.scope:
  affine / curve / oracle at layers L..L+4 x the last 3 tokens) and source token (params.source {harvest, shift}:
  budget's digit precedes the transcript and codes the stated N, not r, so affine / curve@source are fitted on N at
  the digit and edit that token only, toward N' = r* + k per row; rows whose N' falls outside the harvested N are not
  edited and are blanked, so the pair compares edited rows only; an OPTIONAL, EXPLORATORY variant, off in every
  confirm: `source: null`). Dropped: the
  line_point / curve_point pair, the additive arm, persistence, the nuisance floor. No gradient-optimised line. The
  layer rule scores the better of affine and curve contrast efficacy (runner-up reported) at the dev anchor KL (the
  prompting arm's KL on dev rows; 0.2 nats without one; the rule at 0.05 nats reported, never used: [review 6:
  stats]); the pick also sizes the
  confirm (80% power for the dev affine - curve difference to exceed the margin, times the dev clusters' design
  effect (review 5), 300 rows up to every test row) and
  chooses snap's neighbour, both at the dev anchor (the prompting arm's KL on dev rows, pipeline.dev_anchor; 0.2
  nats without one).
- Geometry guards (review 4): nuisance removal inside the analysis is on (params.nuisance: budget len_approx (review
  7 added calls made k, review 8 dropped it: k = N - r inside a k-cut base); lists e = items so far); lists get the
  organisation test additive f(K) + g(e) vs one-hot(items left); the Gemma budget geometry gets the digit-free and
  no-budget controls too. Budget family agreement (review 8, 10 Dec 2026; descriptive, pre-stated in the exp11
  budget specs): per candidate layer, u_N and u_k fitted on each twin family alone with base fixed effects, the raw
  and the noise-corrected cos(u_N, u_k) with 95% intervals over bases; corrected lower bound >= 0.5 -> "calls-left
  direction", else "stated number and calls made coded separately" and the write-up says the direction may track the
  stated number; the pick reports it at its chosen layer.
- Steering fit (review 7, 10 Dec 2026; history/INTERFACE_NOTES.md "[review 7: method]"): u is the least-squares slope of the
  training centroids on the level value (rows per level as weights; the median-split difference of means reported
  as a cosine, params.direction median_dom to switch); the curve's knots are cross-fitted over two halves of the base
  transcripts (meta.base, else items), the basis from one half and the coordinates from the other, averaged
  (params.curve_fit insample keeps the old knots); centroids after base fixed effects (twinned budgets and lists) or
  stratum fixed effects (confidence: source; refusal: source and category), with calls made k (budget) and items so
  far e (lists) regressed out where rows are not twinned; the off-line PCs may be chosen in the spike-whitened space
  (params.pc_space, switched on if day 1 finds massive activations at the read token). Twins for fitting: the budget
  and lists harvests render each base transcript (budget: built at r = 8, k = 1..4) or instructed list prefix at
  every level with only the budget or the list length rewritten (params.twin_levels); review 8 (10 Dec 2026): half
  the budget bases (the odd reps, task_params kcut_levels) instead keep the budget N and cut the same transcript
  after k = N - r calls, each cut padded to the base's length (100 + 100 bases, 1800 rows), and the fit pools both
  families with base fixed effects, so r is identified apart from the stated number; dev / test split by base,
  evaluation rows are whole bases and the fit never contains an evaluated base (review 8, 10 Dec 2026: two-fold
  cross-fitted by base, pick and confirm: each half of the evaluated bases is scored by arms fitted on every other
  training row of the pool, params.fit_on for the confirm, the other half's included; pipeline.crossfit; budget at
  the cap: 130 fit bases per fold, not 60). affine_norm (the norm-matched line)
  runs beside the arms; affine_norm vs curve is reported beside a curve verdict, never changing it.
- Decision (review 3, order and line side review 4; metric, damage axis and gates review 6, 10 Dec 2026,
  history/INTERFACE_NOTES.md "[review 6: metric]"): a verdict per held-out level, margin X = half the behaviour step from
  that level to its nearest training level, read off the line through its bracketing training levels (pooled: their
  mean), frozen by the pick. Headline metric (analysis.headline): budgets and lists score each steered row against
  its own TWIN (the same transcript with the quantity rewritten so its level is the target, read unsteered:
  tasks/twins.py), error |value - twin|, signed bias beside it; confidence and refusal score the POPULATION bias
  |mean(steered) - b*| per target, TOST / superiority on cluster-bootstrap draws of that statistic. The old per-row
  |value - mean target| is a labelled secondary, never a verdict. Damage: COLLATERAL KL is the primary matching axis
  (mean over task rows after the readout token, neutral prompts and QA prompts of the per-token KL over a
  teacher-forced continuation of the model's own unsteered reply); readout-position KL on the task rows is
  co-primary: a verdict stands only where both axes give it, else "axes disagree" (reported per axis, not
  conclusive); budgets per axis, "anchor" = the prompting arm's KL on that axis; an arm capped below a budget is
  compared "within budget". The full-strength (lambda 1) comparison is reported as co-primary. Gates in order, per budget and
  level: unreached (a budget below the lambda grid: no verdict); no in-between target (analysis.in_between on
  unsteered behaviour); edit too local (the full oracle edit, lambda 1, cannot move behaviour by the margin:
  analysis.precheck; or, at the matched damage, the oracle does not close the margin of the gap the unsteered rows
  leave: analysis.oracle_closes); metric blind (the in-rung sensitivity check, analysis.sensitivity: snap, the
  neighbouring training centroid, must score worse than the oracle by the interval, lower 95% bound of the
  difference above 0; else no line / curve verdict; review 8, 10 Dec 2026: the misaimed line, affine aimed at that
  neighbour, vs affine is reported beside it as "line aim resolves the level step", never gating); not steerable (contrast efficacy over the targets reached at the budget, lower 95% bound <= 0;
  fewer than two targets reached: the line side is "undetermined: steerability undefined"); and the line side ("line
  enough" and "line better" alike) must hit the target (affine - oracle upper 90% bound below the margin, else "both
  miss the target"). The old positive controls (Gate A's months for confidence and refusal; line position on the
  Gemma-2-9B exp01 run for the countdown rungs, exp13 params.positive_control) are DESCRIPTIVE runs now, never gates
  (params.positive_control.gate: true restores the review-5 rule). In confirmatory runs a check that could not be
  computed (in-between test, edit-scope pre-check, oracle_closes or the sensitivity check None) blocks the result:
  "undetermined: check missing" (review 5); a twin metric without twins or a collateral axis without collateral KL
  raises. Shuffled-curve sanity check per budget: if
  curve_shuffled does not do worse than the curve (lower 95% bound of their error difference <= 0), that budget's
  results become "invalid: shuffled curve not worse". Discreteness is reported beside every curve verdict ("curve
  better (discrete-like)": the comparison's label; never gating; [review 6: stats] its random control is the median
  of 4 random-orthogonal directions with their spread reported, and its minima must beat a shifted-knot null, knots
  displaced by half a level, by >= 0.5 of the knots). First-token proxies (p_refuse, p_abstain) are
  checked against sampled completions (params.sampled, A7): uncalibrated, the sampled rate decides (at sampled-unit
  margins frozen by the pick on dev rows; review 7: under the headline metric, the population bias for confidence
  and refusal); [review 6: stats] 8 replies per row of the target's own window (refusal 256
  tokens, confidence 32; the guard reads 64 everywhere), calibrated iff for affine and curve the sampled rates'
  reliability is >= 0.2, r / sqrt(reliability) >= 0.7 and |bias| <= the pooled margin; with
  params.sampled set but no usable sampled check (missing or failed), the primary verdicts read "undetermined:
  sampled check missing" and exp14 leaves the run out of Holm and Gate D, loudly (review 5). Refusal: with
  hand labels (exp13 params.correction: exp08's guard_accuracy.json) Rogan-Gladen corrected rates per level and per
  sampled arm are reported beside the raw guard rates (verdicts unchanged). The patch test: sufficiency (on the eval
  rows, against norm-matched random steps, above the floor) gates "curve better" (the curve matters = curve better
  AND sufficiency; without it "curve better (off-line part not sufficient)", not conclusive in exp14's Holm family or
  Gate D: analysis.patch_sufficiency, review 5); necessity runs on held-out-level test rows (the
  real target prompts) and is descriptive. Curve noise (review 6, descriptive): the leave-one-training-level-out
  test (analysis.loo_curve) reports how much better the curve than the line predicts each left-out interior
  training centroid. Holm across rungs x models in exp14 only (line enough: p_equiv; line better:
  p_line_better; curve better: p_superior; review 8: exp13's own Holm, over one comparison, is removed) and Gate D (the line side and "curve better" are the two conclusive
  sides; "metric blind" and "axes disagree" are neither). Cluster bootstrap over base transcripts within templates
  (budget); per-template estimates and leave-one-template-out verdicts reported. Months: dev/test split by problem.
  [review 6: stats] A held-out level is flagged UNDERPOWERED in advance when its margin is under 2.9 standard errors
  of affine - curve predicted at the confirm's size (80% TOST power at a true difference of 0; pipeline.power_flags in
  the pick, chosen_layer.json power, exp13 summary.json underpowered); reported, never gating.
  Summary order (review 8, 10 Dec 2026: "dials or switches"): exp13's summary.json and gate note lead with the DIAL
  at the primary budget (the matched damage), on each damage axis, standing only where the axes agree
  (analysis.dial, combine_dial): (a) does the line hit each held-out target? TOST of the line's signed deviation from
  the target (value - twin for budgets / lists; the population bias mean - b* for confidence / refusal), 90% CI
  inside +-X per level, pooled = every level, and the unsteered rows must miss the same test (else a hit is vacuous;
  a population-level test: row scatter shows in (c), and snap is no known-bad arm for it at a matched budget, where a
  truncated step toward the far neighbour can land on the target on average); (b) line vs prompting
  (stats.decide on score(prompting) - score(affine) at X: does steering beat telling the model?); (c) line vs
  oracle (score(affine) - score(oracle), 90% CI: the headroom left). Then the EXPLANATION (analysis.explanation),
  read when the line misses: the line-vs-curve verdicts below, unchanged, read as curvature ("curve better", patch
  test passed), a switch (no in-between target, or discreteness discrete-like) or a weak edit (edit too local, not
  steerable, unreached). Verdict flow (review 6), unchanged: metric (twin / bias) -> per axis (collateral, readout
  KL) and budget: unreached -> in-between -> edit too local (pre-check, oracle closes) -> metric blind -> not
  steerable -> TOST / superiority -> line hits target -> shuffled curve -> sampled check -> patch sufficiency -> axes
  agree? -> discreteness label -> Holm (exp14) -> Gate D. Day-1 checks (curveline.day1_checks, RUNBOOK) look at
  the spread, the KL share, the read position and the proxy before the first steering run; they gate nothing.
- Verification: VERIFIED.md cards + standalone recompute scripts (stdlib only, no repo imports) + ~10 fixed-seed
  examples per claim; job YAML with pilot history and deviations log.
- Steered generation through HF hooks only; vLLM only for unsteered sampling (prefix caching off).

## Rules that lived only in history/INTERFACE_NOTES (carried over 10 Dec 2026, one line each; all in the code)
- exp14 Holm: "line enough" counts at p_equiv_holm < 0.05; "line better" and "curve better" at p_line_better_holm /
  p_superior_holm < 0.025 (exp14 THRESH).
- Patch sufficiency: every off-line minus random lower 95% bound must exceed params.patch_floor (null: half the pooled
  margin; pipeline.patch_floor).
- Ladders draw 20 samples per item; exp07 passes with trend_ok, >= 5 kept rungs and an agreement spread >= 0.3, exp08
  with trend_ok and >= 4 kept rungs (min_rungs, min_spread).
- exp12 and exp13 run one seed per job: a spec listing several seeds raises; one spec per seed (pipeline.one_seed).
- A run glob in params resolves to the newest matching run whose done.json says ok; smoke runs look in cache/smoke/
  first (pipeline.resolve_run).
- A confirm takes harvest, geometry and every frozen choice from params.pick's chosen_layer.json; it refuses
  params.harvest / params.geometry and a params.layer that differs (exp12 confirm_inputs).
- Damage budgets are named "anchor" and "kl_<b>"; exp13 params.primary_budget and params.family use those names, and
  a confirmatory exp13 raises if its primary budget is missing.
- The extrapolation level is analysed apart (exp13 summary.json extrapolation), never pooled into the held-out
  verdicts, and outside the check-missing rule.
- Lambda grid 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0; the random arm continues on params.random_lams
  (1.5..32), and a direction still below the top budget at 32 is "capped".
- Under the twin metric, rows with no twin (no-budget cue, set form, conflict and prompting-arm items, exhaustion
  lists) are nan and drop out of the paired tests.
- Collateral KL: 32 task, 32 neutral and 32 QA rows, a 16-token greedy reply (pipeline DEFAULTS collateral); the
  prompting arm's collateral is a prompt swap (swap_kl), nan on QA.
- The pick steers whole bases from at most half the dev bases and fits on the rest; the confirm fits on every
  unsteered base's training rows (fit_on all).
- vLLM samples with top_p 1 and top_k off, one seed per request, the checkpoint's generation_config ignored.
- Datasets load at pinned commits (confidence.REVISIONS, refusal.HF_REVISIONS, refusal.XSTEST_COMMIT).
- Hand labels: a human refusal is full_refusal or partial_refusal (XSTest's classes; exp08 HUMAN_CLASSES).
- Unknown params keys raise (pipeline.check_keys); geometry.residualise_nuisance is for plots only, never analysed.

## Task-side changes, review 3 (5 Dec 2026; details in history/INTERFACE_NOTES.md "[review 3, tasks]")

- Confidence level = agreement among committed answers (abstentions a separate measure); optional two-phase "commit"
  format read at the post-answer token. Refusal hand labels: XSTest's three classes, stratified by refusal-rate bin,
  per-bin Rogan-Gladen inputs; per-item histograms in both gate notes.
- Budgets: gradedness on r >= 1 with non-zero gaps next to the held-out levels, now r = 2 and 5 (rule, grid, pick
  and forced-choice framings revised in the day-1 fixes, 9 Dec 2026; the held-out levels, the r + k regression and the
  stop-sentence and word-counter controls in review 6, 10 Dec 2026: "Gate B rule" above); competing-check and
  forced-choice readouts;
  pre-registered order stated -> live -> forced choice -> stop; Gate B on Qwen3.6-27B and Gemma-4-31B-it, primary
  model by behaviour; no-budget cue (level k; since the day-1 fixes also Gate B's turn-counting control at r = N - k);
  "sum" form and tau2-bench replays dropped.
- Lists: any-order and instructed lists primary, canonical / alphabetical the lookup control; balanced levels
  (max_left); p_end counts ".", "\n\n" and (comma lists) " and".
- Line position: Simplex's corpus rules (skip 3 lines, first 50, paragraphs > 50 words), widths 40..100 step 1;
  control model Qwen3-8B-Base.
