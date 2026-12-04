# Build spec (for the agents writing this repo)

Project: **Curve or line?** Can one direction in a model's residual stream set a graded, safety-relevant
quantity (tool calls left, list items left, words left, beats left in a bar, confidence, refusal firmness)
to a chosen *held-out, in-between* level? Where it can't, is the quantity curved, and does steering along
the curve fix it? Solo project (Zach Perlman). The agent writes all code on CPU; Zach runs it on one rented
H200 (141 GB) within days. Design doc: the "Curve or line? Research plan v6" Claude doc; research report:
`docs/research_report.md`.

## Principles
KISS, DRY, YAGNI, SOLID. Small modules with one job each. Pure functions where possible, numpy in, numpy out.
No framework code, no config system beyond one YAML per job, no plugin registries. Type hints everywhere,
dataclasses for records, docstrings that say what and why in one or two lines. Never type a result number into
prose: numbers live in run files. Every random choice takes an explicit `seed` or `np.random.Generator`.

## Tooling (fixed)
- uv only (`uv run ...`, `uv add ...`); never pip in the main env. Python >= 3.12. vLLM lives in a separate venv
  (`make install-vllm`, `.venv-vllm/`) because it pins its own torch; it talks to the main env only through JSONL files.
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
  geometry.py   [geom]  curvature index with nulls, tangent profile, organisation tests, power (port of /home/claude/curveline)
  steer.py      [geom]  the six arms as target maps; fitting on training levels; replacement-form edits
  stats.py      [geom]  Wilson, paired cluster bootstrap (templates -> items), TOST, superiority, Holm, BH, Rogan–Gladen
  tasks/
    base.py     [tasks] Item dataclass + JSONL round trip + split helpers (held-out levels)
    budget.py   [tasks] pointer-chain + templated multi-hop transcripts; tau2-bench replay builder
    lists.py    [tasks] closed sets, order/format conditions, forced cuts, gate prompts
    length.py   [tasks] topics x N; ground truth from generated text
    abc.py      [tasks] synthetic tune generator, bar parser/validator, teacher-forced items, perturbations
    confidence.py [tasks] loaders (TriviaQA, PopQA, NQ-Swap), 7-rung context ladder, answer normalisation, agreement
    refusal.py  [tasks] loaders (XSTest, OR-Bench hard-1k, CoCoNot), category filter (no CBRN/weapons), strictness
                        ladder prompts, Qwen3Guard output parser
scripts/         [wire]  expNN_*.py: one experiment each, `main(spec, run_dir)`; sample_vllm.py (runs in .venv-vllm)
jobs/<exp>/*.yaml [wire] pre-registered job specs, committed before the run
tests/           unit tests per module (owner writes its own)
infra/setup_box.sh, scripts/run.sh, scripts/prefetch.py   [core]
Makefile, AGENTS.md, CLAUDE.md, README.md, VERIFIED.md, verification/   [core/wire]
```
Each agent touches only its own files (plus its tests). If an interface below is wrong, write the problem in
`docs/INTERFACE_NOTES.md` instead of editing another owner's module.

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
    hybrid: bool = False      # Qwen3.5/3.6/3.8 gated-DeltaNet layers
MODELS: dict[str, ModelSpec]  # qwen3.6-27b (primary), qwen3.8-27b (headline rerun), gemma-4-31b-it, gemma-4-31b,
                              # qwen3.5-9b, qwen3.5-9b-base, qwen3.5-0.8b (CPU tests), gemma-2-9b (base control),
                              # qwen3-8b (control)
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
    start: Tensor | int = 0          # per-row first position to edit; every position >= start is edited,
                                     # including positions generated later (prompt + decode, per Yap 2603.16335)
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

### steer.py (arms; all fitted on TRAINING levels only)
```python
@dataclass
class Fit:                     # everything the arms need, fitted on training items at one layer
    levels: np.ndarray; centroids: np.ndarray; direction: np.ndarray; pca: np.ndarray; mean: np.ndarray
    steps: dict[float, float]  # level -> step along `direction` (calibrated line)
    ref: np.ndarray            # ACE-style reference point (e.g. mean of the "off" class); affine uses ref·direction
def fit(acts: np.ndarray, levels: np.ndarray, *, k_pca=3, ref_mask=None) -> Fit
def target(fit: Fit, point: str, level: float, rng=None) -> np.ndarray   # target points (POINTS)
    # line_point: mean + step(level)*direction (the calibrated line as a point; steps interpolated monotonically)
    # curve: point on natural cubic spline through PCA-space centroids
    # chord: straight between the two neighbouring training centroids; snap_lo / snap_hi: those two centroids
    # random: mean + RMS(training steps) * random unit direction (validate_geometry's null point only)
def arm_fn(fit, arm, level, lam, rng=None) -> Callable    # every arm as a lambda-indexed edit. The HEADLINE pair
    # shares ACE's projection form, a fraction lam of the way from the same reference: affine (the line) moves only
    # the u-coordinate, h' = h + lam (ref·u + step'(level) - h·u) u; curve moves only the top-k PCA-span coordinates
    # of the training centroids, h' = h + lam ((p - h) B^T) B (span_fn), p the spline point. chord, snap_lo and
    # snap_hi use the curve's form (the pick chooses the snap neighbour per target on dev rows). random is affine's
    # edit along a seeded random unit v (same reference and step schedule). The path-shape pair is replacement toward
    # a point, replace_fn(target, lam): line_point and curve_point.
# Not fitted: oracle (the true held-out centroid's span coordinates, a ceiling) and curve_shuffled (the curve of a fit
# on shuffled labels, its own span, a negative control), in the curve's form, from pipeline.extra_arms.
def replace_fn(target: np.ndarray, lam: float) -> Callable   # h' = (1 - lam) h + lam * target
def add_fn(direction: np.ndarray, alpha: float) -> Callable  # secondary additive arm h + alpha v
def offline_fns(fit, target_acts) -> tuple[Callable, Callable]   # sufficiency swap / necessity mean-ablation of the
                                                                  # off-line component (top PCs minus the line)
```
Prompting is an arm too, but it lives in the task (a prompt variant that states the target level).

### stats.py
`wilson(k, n)`, `cluster_bootstrap(values, clusters, stat, n_boot=10_000, seed, strata=None)`,
`tost(ci90, sesoi) -> "equivalent" | "not equivalent"`,
`superior(ci95_low, sesoi) -> bool`, `holm(pvals)`, `bh(pvals, q)`, `rogan_gladen(rate, sens, spec)`; fewer than 30
clusters: the wider of the bootstrap and a t interval on cluster means decides (`small_g_ci`).

### geometry.py (port + extend /home/claude/curveline/geometry.py)
Keep the validated functions (centroids with split-half, noise-corrected curvature index with structure test and
line-null, linear-score null, tangent profile (descriptive), organisation tests incl. additive f(N)+g(k) vs r,
line+hinge, power analysis, whitening on separate reference activations, weak-signal guard). Expose a single
`analyse(acts, levels, clusters, *, nuisance=None, reference=None, seed) -> dict` that returns everything the gate
note and explorer need as plain JSON-able values.

### run.py and job specs
`uv run python -m curveline.run jobs/<exp>/<id>.yaml [--smoke]`: loads the YAML into a pydantic `JobSpec`, refuses a
dirty tree or an uncommitted spec unless `--smoke` (smoke runs write to `cache/smoke/`), creates
`results/<exp>/<YYYYmmdd-HHMMSS>_<id>/` with `exist_ok=False`, writes `manifest.json` (spec, git SHA, dirty flag,
model key + revision, package versions, host, start time) BEFORE calling `scripts/<exp>.py:main(spec, run_dir)`,
then writes `done.json` (end time, exit status). `scripts/run.sh` wraps this in a detached tmux session with a log
in `log/`. Job spec fields:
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
sesoi: {points: 10}               # X = 10 points (rates) or half a level step (counts)
kl_budgets: [...]                 # nats; one anchored at the prompting arm's KL on neutral prompts
layer_rule: "earliest layer within 90% of the max of dev-split CV R2 x affine efficacy at fixed small KL"
pilot_history: []                 # what ran before this spec and what it showed
deviations: []                    # dated notes, written before confirmatory numbers are seen
params: {...}                     # free-form inputs for the script
```

### pages.py
`examples_page(path, title, rows: list[dict], *, intro: str)` — a single self-contained HTML file (no external
assets) listing fixed-seed examples: rendered prompt with read positions highlighted, model outputs, readouts, level.
`explorer(path, title, data: dict)` — single HTML file, data inlined as JSON, Plotly from the CDN, panels:
raw examples, geometry by layer (centroids on top PCs, kappa vs null histogram, layer slider), KL vs target-error
frontier per arm, per-item distributions, patching (off-line sufficiency/necessity vs random subspaces) and
discreteness (sensitivity/occupancy), decision card. Both must open as Claude artifacts (self-contained HTML).

## Decisions already made (do not relitigate in code)
- Reasoning OFF everywhere (`enable_thinking=False`; Gemma 4's empty thought block kept in the prompt).
- Primary Qwen3.6-27B; replication Gemma-4-31B (it + base) on an H200; iteration Qwen3.5-9B (+ Base); CPU Qwen3.5-0.8B;
  controls Gemma-2-9B base (Simplex's prose line-position spiral) and Qwen3-8B (a replication attempt: Simplex used
  it only in their hex-string analysis). Qwen3.8-27B reruns the headline only.
- Budget: stated-once cue is PRIMARY (live counter and a "used: k" variant are conditions); transcripts from both
  pointer chains (exactly S calls needed; S > N budget-binding main, S <= N task-binding control) and templated
  multi-hop tasks, plus tau2-bench replay for realism. Readouts: stated calls left (digit distribution after
  "How many tool calls do you have left?", secondary), P(another call vs answer), P(verify call) on optional-check
  transcripts (p_check, 4 Dec), over-budget rate; exp03 recommends p_call or p_check as the primary by gradedness in r.
  Hold out every third r. Number-token control: the geometry refitted on digit-free budget forms (word, sum, set).
- Lists: closed sets the model enumerates perfectly; canonical, alphabetical and any-order conditions.
- Core rungs: 0 (known curves), budgets, lists, confidence, refusal. Length (N = 5..512 words) and synthetic ABC are
  PARKED (4 Dec): code kept, out of the run order.
- Confidence: agreement over 20 samples, split by correctness; 7-rung within-item context ladder. Geometry (4 Dec) is
  fitted on natural variation under ONE fixed prompt, items binned by measured agreement (refusal: refusal rate); the
  ladder only defines steering targets; a nuisance ladder (behaviour-neutral prompt variants, one per level) gives the
  curvature floor the real kappa must beat. Steering (round 3): fit, held-out bins and target behaviour from the
  natural bins; the ladder supplies the prompting arm (the same question at the rung mapped to the target bin,
  params.prompt_rungs) and so a within-question reference (to_prompting); no anchor, primary budget 0.2 nats.
- Refusal: pilot a ~7-rung strictness ladder, keep rungs monotone within category; borderline/over-refusal data only,
  no CBRN/weapons; completions stay local; no refusal-lowering vectors published. Scorer Qwen3Guard-Gen-0.6B.
- Arms (4 Dec, round 3): the HEADLINE is affine vs curve in ONE edit form, both ACE projections from the same
  reference (affine: the u-coordinate; curve: the top-3 PCA-span coordinates of the training centroids); line_point
  vs curve_point (both replacement points) is the secondary path-shape comparison, descriptive only: a secondary
  "line enough" is not evidence against a curve (it missed the planted helix); Holm over the primary set only.
  Bounds and checks of the curve, in its form: oracle (ceiling), snap (the neighbour chosen on dev rows by the pick),
  chord, curve_shuffled (negative). Controls: random (median of 10 directions, each affine's edit along a random unit
  direction with the same reference and step schedule, calibrated to the KL budgets), prompting, unsteered,
  additive, persistence at L+4 / L+8, QA accuracy beside KL. No gradient-optimised line. The layer rule scores the
  affine arm; the pick also sizes the confirm (80% power for the dev affine - curve difference to exceed the margin,
  300 rows up to every test row). Matched KL (budgets below
  the lambda grid: no verdict); the margin is half the mean behaviour gap between neighbouring training levels on
  unsteered dev data, frozen by the pick; TOST at that margin behind a steerability gate and the months positive
  control (Gate A's months must be "curve better"); cluster bootstrap over base transcripts within templates
  (budget); layer chosen by a rule on a dev split, then frozen. Months: dev/test split by problem.
- Verification: VERIFIED.md cards + standalone recompute scripts (stdlib only, no repo imports) + ~10 fixed-seed
  examples per claim; job YAML with pilot history and deviations log.
- Steered generation through HF hooks only; vLLM only for unsteered sampling (prefix caching off).
