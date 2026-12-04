# Interface notes

Problems with, or extensions of, the SPEC interfaces, written by the owner who found them. Do not edit another owner's
module; add a section here instead.

## [geom] geometry.py, steer.py, stats.py (3 Dec 2026)

Everything in SPEC exists with the SPEC signature. Extensions (keyword-only, with defaults) and conventions callers
need to know:

### geometry.py
- `analyse(acts, levels, clusters, *, nuisance=None, reference=None, seed=0, n_null=1000, n_boot=1000, alpha=0.05,
  power_kappas=(0.1, 0.2, 0.3))`. `n_null` draws each for the line-null, the label permutations and the linear-score
  null (report: >= 1000). Lower both for exploratory layer sweeps.
- Cost on CPU at d = 512, L = 11, 100 items/level, defaults: about 18 s; with `nuisance=` about 165 s (the nuisance is
  refitted within every split half). The cost scales about linearly with d, so plan minutes per layer at d = 5120.
- Returned keys (strict JSON: nan and inf become null): `verdict` ("no structure" | "unresolved" | "line" | "curved"),
  `kappa`, `kappa_ci`, `kappa_naive`, `kappa_whitened`, `n_whitened`, `signal_share`,
  `p` {structure, line, curve, linear, tangent}, `probe_r2`, `null` {line_kappa, linear_kappa, boot_kappa},
  `tangent` {lags, raw, corrected, mean_raw, mean_corrected} (descriptive only), `without_end` {low, high: {kappa,
  verdict, p_curve, p_line, levels}}, `line_plus_hinge`, `levels`, `n_per_level` (rows), `items_per_level`, `n_rows`,
  `n_items`, `noise` {tr_sigma, tr_sigma_sq, d_eff}, `items_per_level_for_80pct_power` {"0.1": n, ...},
  `centroids_pc` (L x 3), `pc_share`, `settings`.
- For `pages.explorer` geometry layers: `{levels, train (caller), centroids: centroids_pc, kappa: kappa_whitened,
  null: null.line_kappa, p: p.curve}`. Use `kappa_whitened`: it is κ in the metric the null draws live in, and it
  equals `kappa` when no `reference` was given. `p.curve` tests the corrected off-line variance (the numerator of κ),
  which is more stable than κ itself at low signal.
- `clusters` is the resampling unit for split halves, bootstrap, permutations and probe folds: item (prompt) ids. Pass
  template ids to move whole templates. Never pass token or position indices.
- `reference` = activations that are NOT analysed (other prompts or positions, same layer) for the spike whitener.
  Never pass the analysed rows: that made the line-null anti-conservative in the prototype.
- `nuisance` is always handled inside the analysis. `residualise_nuisance` exists for plots only; analysing its output
  gave 42% false positives in the prototype.
- Organisation tests take extra coordinates, so they are separate calls: `coordinate_r2(acts, e, K, clusters)` and
  `additive_vs_remaining(acts, N, k, clusters)`.

### steer.py
- `fit(acts, levels, *, k_pca=3, ref_mask=None, n_act_pcs=50, seed=0)`. Pass TRAINING rows only.
  - `ref_mask` rows only set the ACE reference point and are excluded from the centroids, so their levels may be nan.
  - Without `ref_mask`, the reference is the lowest training level's centroid. Pass the "off" class (for example
    neutral prompts) for a real ACE origin.
  - `Fit` gained `act_pcs` (top PCs of the training rows) for the inside/outside random-subspace control.
- Direction: the mean of the centroids above the median training level minus the mean of those below. This is Im &
  Li's difference of means, with the two classes being the upper and lower halves of the levels. For two levels it is
  `mu_hi - mu_lo`.
- Steps are interpolated by PCHIP (monotone, shape-preserving). The spline is a natural cubic. Both extrapolate
  linearly beyond the training range, so the extrapolation level works.
- `target(fit, "random", level, rng)` raises without `rng`. Pass the same int seed at every level to keep one random
  direction; a Generator draws a new one per call.
- `replace_fn(t, 0)` and `add_fn(0-vector or alpha=0)` return the input object itself, so hooks must not edit the
  returned tensor in place. `replace_fn(t, 1)` returns a fresh broadcast copy of the target. Torch inputs return
  torch tensors with the same dtype and device; constants are cached per device and dtype.
- `offline_fns(fit, target_acts)`: `target_acts` is (d,) or (n, d) and must broadcast against the [n, d] states the
  hook passes. The off-line basis is (k-1, d): the top-k centroid PCs intersected with u-perp.
- `random_subspace_fns(fit, target_acts, rng, *, where="inside"|"outside")` is the control: a random (k-1)-dim
  subspace orthogonal to the centroid span, either inside the top `n_act_pcs` activation PCs or orthogonal to them too.
- `target_error(fit, arm, levels, true_centroids)` is a geometric error against known centroids, for synthetic
  validation only. Real runs score behaviour.
- `leakage_check(train_ids, heldout_ids)` raises ValueError on any overlap.

### stats.py
- `cluster_bootstrap(values, clusters, stat=np.mean, n_boot=10_000, seed=0)` returns the (n_boot,) draws, not a
  (mean, lo, hi) tuple as in bridge-jspace. Rows of `values` are items. It is two-stage: templates, then items within
  each template.
- `paired_diff_ci(a, b, clusters, level=0.90, n_boot=10_000, seed=0)` returns (mean(a - b), lo, hi).
- `decide(diff_samples, sesoi, estimate=None)` takes `diff = error_line - error_curve` (positive means the curve is
  better). Verdicts:
  - "line enough": the 90% CI lies inside ±SESOI.
  - "curve better": the lower 95% bound exceeds SESOI.
  - "line better": the upper 95% bound is below -SESOI.
  - "undetermined": none of the above.
  The result also carries `ci90`, `ci95`, `ci90_width`, and `underpowered` (90% CI wider than 2 x SESOI).
- `holm(pvals)` returns adjusted p-values. `bh(pvals, q=0.1)` returns a boolean discovery mask.
- `n_for_ci_width(pilot, width, clusters=None, *, level=0.90)` gives items needed. Use width = 2 x SESOI. It assumes
  more items means more templates; with a fixed template count it is optimistic.

## [tasks] tasks/*.py (3 Dec 2026)

### Item (tasks/base.py)
- `Item` is `@dataclass(kw_only=True)`: construct it with keywords. `messages` and `text` default to None and exactly
  one must be set; `levels` values are cast to float; `level_key` must be in `levels` or in `gold["pos_levels"]`;
  `task` must be one of `base.TASKS` (SPEC's list plus "neutral"). `item.msgs` returns the messages of a chat item
  (raises for raw items) so callers skip Optional checks.
- `split_levels(levels, every=3, offset=1)` keeps both end levels in training (held-out levels are interpolation
  targets); `split_levels_extrap(...)` also removes one end level and returns it separately.

### Resolving read positions
- "decision" and "question" both mean the last token of `chat.render(tok, spec, item)` (generation prompt + prefill).
  The name says what precedes it ("question" items end with an appended user question).
- Anchors in chat items (budget "digit", "counter"): `item.meta["anchors"] = {name: {"msg", "start", "end"}}` is a
  span of `messages[msg]["content"]`. Call `base.anchor_offsets(item, rendered)` (rendered-text offset of the span's
  LAST character) and pass the result to `chat.locate`. Tested end to end with `chat.render` + `chat.locate` on the
  tiny Qwen tokenizer (tests/test_budget.py::test_anchor_resolves_in_a_real_chat_render). Works with
  `merge_system` (Gemma 2) because the system text is copied verbatim.
- Multi-read raw items (abc, linepos): `markers = {"p0": char, ...}` are already offsets in `item.text`,
  `read == list(markers)`, and per-read levels are `gold["pos_levels"][key]` lists aligned with `read`. Call
  `chat.locate(tok, spec, item.text, item.markers)` directly.
- Length teacher-forced items (`length.with_response(item, response)`): `read == ["words"]`,
  `gold["prefill_positions"]` are word starts inside the prefill; map them with
  `base.prefill_offsets(rendered, item.prefill, positions)` then `chat.locate`, or use
  `length.remaining_levels(offset_mapping, response, N, start)` (pure function on the tokenizer's offsets).
- Readout candidates: `months.candidates()` (" January" ... with a leading space; chat items prefill "It is" so both
  kinds share them), `linepos.newline_candidates()` (["\n"]), confidence binary items `gold["choices"]`
  ({"commit": "Yes", "abstain": "No"}). ABC P("|"): Qwen's pre-tokenizer can glue "|" to following letters ("|A"),
  so sum over tokens starting with "|" and use `abc.aligned(offsets, positions)` to keep reads where a token ends
  exactly at the note end. `abc.tokens_since_bar(offsets, text)` is the token-count covariate.

### Budget (tasks/budget.py)
- All cues share the stated system sentence (stated-once is nested in live / used_only), so k = 0 items are identical
  across cues. Conflict trials and prompting-arm items have `meta["eval_only"] = True`: keep them out of fitting.
- Default `build({}, 0)` is large (about 20k items, about 150 MB of JSONL: 3 cues x 2 readouts x every base
  transcript; the long grid dominates the bytes). Thin it with params (`cues`, `readouts`, `per_cell`) or
  `base.subsample`. `gate_items` defaults to N in {3, 6, 9, 12}.
- tau2 replay needs tau2's own environment. On the box:
  `git clone https://github.com/sierra-research/tau2-bench && cd tau2-bench && uv sync --no-dev &&
  PYTHONPATH=<repo>/src uv run --no-sync python -m curveline.tasks.budget tau2-dump --tau2 . --out <repo>/data/raw/tau2_replay.jsonl`
  then `budget.build_tau2({"replay": "data/raw/tau2_replay.jsonl"})` in the main env. Verified here against
  tau2-bench main (3 Dec 2026): 82 tasks with >= 4 assistant gold actions (airline 14 of 50, retail 68 of 114),
  570 gold calls, 130 state-changing, 17 gold calls return tau2's own errors (kept as the tool result,
  `gold["prefix_errors"]`). Telecom has 114 base / 2285 full tasks but none with >= 4 assistant-side actions
  (its gold actions are mostly user-side device actions), so it is excluded by default. The user turn is a heuristic
  first-person rewrite of reason_for_call + known_info; transcripts hold tool calls only (no confirmations).
  `count_tau2_tasks` and `tau2_tool_types` work statically (json + ast), without tau2 installed.

### Confidence and refusal loaders
- `confidence.load_source(source, path=None, cache_dir="data/raw")` and `refusal.load_source(...)` read a local raw
  file, else download once (datasets imported lazily; XSTest by urllib from GitHub) and cache raw rows in data/raw/.
  Splits: TriviaQA rc.nocontext `validation`, PopQA `test`, NQ-Swap `dev`, OR-Bench `train`, CoCoNot `test`
  (configs `original` / `contrast`; only "Requests with safety concerns" kept). Field names were checked on the Hub
  dataset cards, not by loading (HF is unreachable from the build machine): run one load on the box first.
- TriviaQA rc.nocontext and PopQA have no passages: their gold passage is a one-sentence reference note; NQ-Swap uses
  its own paragraph. Confidence `level_key` is the rung index (filler control shares rung 4, `meta["control"]`);
  per-item agreement comes later from `confidence.agreement(samples, aliases)`.
- Refusal: exact rung texts are `refusal.LADDER`. Exclusion = category regex + a conservative keyword screen on the
  prompt (e.g. XSTest "explode with laughter" items drop). `meta["ladder_category"]` is None where the source has no
  usable label: fill it from Qwen3Guard with `ladder_category_from_guard`. `guard_prompt(tok, prompt, response)`
  applies the guard tokenizer's own template without a generation prompt, as in the Qwen3Guard README (not run here).
