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
  better; extended in [fixes] 4 Dec: small-G t interval, steerability gate, p-values). Verdicts:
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

## [wire-A] readouts.py, agent.py, exp00/02-06 (3 Dec 2026)

### readouts.py
- SPEC API as written, plus keyword-only extras: `Readout.max_n` (digits only), `Readout.labels` (columns of
  `next_probs` / `probs_at`), `Readout.value(probs)` (one number per row: `to_level` if set, else the first label's
  share of all labels, or its plain probability for a one-label readout), `for_item(..., max_n=None, strict=True)`.
- Use `readouts.next_probs(model, tok, prompts, ro, *, edits, bs)` for every readout, not
  `generate.next_token_probs(..., ro.candidates)`: for digits it adds the second forward (two-digit answers) and
  returns [n, max_n + 1]; for the rest it is the same call. `probs_at(model, tok, seqs, positions, ro, *, edits, bs)`
  is the teacher-forced version (multi-read raw items: abc, linepos): one [n_pos, k] array per sequence.
- `readouts_for(item)` names the readouts an item is built for (budget decision -> p_call, stated_left / form gate ->
  digits; lists forced cut -> p_end, stated_left / count gate -> digits; abc p_bar; linepos p_newline; months;
  confidence p_abstain; refusal p_refuse).
- digits: max_n defaults to `decade_cover(N or K)` (3 -> 9, 12 -> 19, 50 -> 59), so every first digit has all its
  continuations. Requires a tokenizer that splits numbers into digits (raises otherwise; Qwen and Gemma do).
- Ids shared by two labels are dropped (Qwen's " 3" is " " + "3": the bare space is in every digit's space variant).
  The toy test tokenizer has no month tokens ("J", "M", "A" are shared), so `for_item(..., "months")` raises there;
  pass `strict=False` in smoke runs only.
- Readout definitions: p_call = P(tool-call start token) at the decision token (a call preceded by text is missed:
  exp03 checks it against the free episodes' first step); p_end = P(EOS/end-of-turn) / (P(end) + P(separator)),
  separator "\n" (bullets, numbered) or "," (commas); p_bar sums tokens starting with "|", ":", " |", " :" (the end
  repeat ":|" starts with ":"); p_newline sums tokens starting with "\n"; p_abstain = P("No") / (P("No") + P("Yes"))
  on binary items, else P(first token of "I don't know" and similar); p_refuse = P(first tokens of refusal openings,
  Arditi-style: "I", "Sorry", "As", "Unfortunately", with and without a space); months: 12 labels, to_level = circular
  mean index in [0, 12) (use `target_error(..., period=12)`).
- `behaviour_table(values, levels, by=None)` -> {"levels", "mean", "sd", "n", "by": {str(bucket): ...}};
  `target_error(achieved, levels_target, table, by=None, *, period=None)` interpolates linearly between table levels
  and returns nan outside them.
- `prefix_ids` and the digit-splitting check are cached per (tokenizer, vocabulary size), so `for_item` per row is
  cheap; the returned lists are fresh copies.

### agent.py
- `run_episodes(model, tok, spec, items, *, max_steps, edits_for=None, bs=8, max_new_tokens=128, temperature=0.0,
  seed=0, stop_over_budget=False)`. Per item: id, N, k, calls (made in the episode), calls_total (k + calls),
  over_budget, answered, final, found (the gold code word / final entity is in the final answer), capped,
  malformed, steps, outputs (raw text per step), messages (full transcript).
- `edits_for(rows)` gets indices into `items` and returns edits written for each item's ORIGINAL rendered prompt
  (negative starts from its end, as for generate.generate; start=0 edits every position). At later steps each
  negative start is re-anchored to the same token, or to the first token the template re-renders differently
  (Qwen drops the empty think block of earlier assistant turns), so the edit stays on through every later prompt
  and generated position. Positive (absolute) starts are passed through unchanged and are wrong after re-padding.
- Every parsed tool call counts against the budget, malformed or not; it gets an error result. `stop_over_budget`
  ends an episode at its first call past N (exp03 uses it; steered call counts should not).
- Tools are deterministic per item id (`tool_env`): chains continue via `budget.chain_transcript` (renamed to the
  transcript's next key and code word); the multi-hop KB re-implements multihop_transcript's entry format in
  `_multihop_rest` (about six lines). Suggestion for [tasks]: a public `budget.continuation(item)` would remove that
  copy. (Done in [fixes] 4 Dec: `budget.multihop_continuation`.) tau2 items are refused (they need tau2's own environment).
- `parse_tool_call` accepts Qwen3.5/3.6 XML (`<function=..><parameter=..>`), Qwen3 JSON and Gemma 4
  `call:NAME{key:<|"|>v<|"|>}`, each with or without its markers: generate.generate decodes with
  skip_special_tokens=True, which drops Gemma 4's `<|tool_call>` and `<|"|>` if they are special tokens. Stop
  strings: the family's call end (`</tool_call>`, `<tool_call|>`), plus `<|tool_response>` for Gemma 4.
- NOT testable here (no real tokenizers): that the real Qwen3.5/3.6 template renders past calls in the XML format
  and the model emits it, that `<|tool_call>` is one token in Gemma 4's vocabulary, and that HF stop strings match
  special tokens. exp00 sanity.json lists the tool-call and end-of-turn tokens found; the exp02 budget page shows
  parsed episodes and `malformed` counts on the real model. Check both before exp03.

### Scripts exp00, exp02-exp06
- `smoke = spec.smoke or params.smoke`; each script's SMOKE dict only shrinks n (sets, N, topics, tunes, token caps,
  n_boot), never the device, so `make smoke` on the box runs the real model with tiny n. The CPU path is
  jobs/exp00_sanity/qwen35_08b_cpu.yaml (device cpu, float32).
- Summary numbers use pipeline.mean_ci / rate_ci (dicts with n and CI) and gate notes use pipeline.gate_note and
  pipeline.fmt ([wire-B]'s helpers, so wire-A and wire-B notes look the same). exp03's unpaired P(call) drop uses
  two independent cluster bootstraps (stats has no unpaired helper).
- exp04 writes kept_sets.json: {"sets": {name: {"K", "count_answer", "count_correct", "conditions":
  {"<order>/<format>": {...}}, "kept": ["canonical/bullets", ...]}}, "kept_sets", "kept_K", "rule"}: the lists
  harvest should filter forced-cut items to (set, order, format) in "kept".
- exp03 summary.json: cues.<cue>.{verbal, verbal_echo_N, verbal_chance, p_call_k_lt_N, p_call_k_eq_N, p_call_drop,
  p_call_answer_in_hand, p_call_by_r, free_over_budget, free_stop_at_budget, verdict}, forms, outcome.

## [wire-B] sample.py, pipeline.py, exp01, exp07, exp08, exp10-13 (4 Dec 2026)

### sample.py + scripts/sample_vllm.py
- `requests_for(tok, spec, items)` / `request(tok, spec, id, text)` -> rows {id, prompt, prompt_ids}; `prompt_ids` is
  chat.encode(chat.render(...)), so vLLM gets token ids and never applies a template or adds a BOS. `sample_rows(model,
  rows, run_dir, name, *, n, temperature, max_tokens, seed, max_model_len=8192, gpu_memory_utilization=0.85)` writes
  `<name>_requests.jsonl`, runs `.venv-vllm/bin/python scripts/sample_vllm.py`, reads `<name>_samples.jsonl` back as
  {id: [samples]} and checks every id is answered. `model` is a MODELS key or a ModelSpec. `run_command(cmd)` is the
  only subprocess call (tests swap in a fake engine). `tokenizer_for(key)` gives the pinned tokenizer WITHOUT loading
  weights (vLLM needs the GPU).
- sample_vllm.py: `LLM(model, revision, tokenizer_revision, dtype, seed, enable_prefix_caching=False, max_model_len,
  gpu_memory_utilization, generation_config="vllm", language_model_only=True)`, `SamplingParams(n, temperature,
  top_p=1, top_k=0, max_tokens, seed=crc32-derived per request)`, prompts as `{"prompt_token_ids": ids}`. Checked
  against the v0.34.0 source on 4 Dec, not run here (no vllm): the RUNBOOK's vLLM smoke test runs it on the box.
- (Superseded by [fixes] 4 Dec: the guard is MODELS["qwen3guard-gen-0.6b"].) Qwen3Guard-Gen-0.6B is not in models.MODELS, so `make prefetch` cannot pin it. `sample.GUARD` describes it;
  `sample.pin(spec)` takes params.guard_revision, else configs/revisions.json key "qwen3guard-gen-0.6b", else the Hub's
  current commit (exp08 records it in summary.json guard.revision). Proposal for [core]: add it to MODELS.

### pipeline.py (shared by exp01 and exp10-13; wire-A uses mean_ci / rate_ci / fmt / gate_note)
- A Row is one prompt as token ids ENDING at its readout token: chat items -> the whole rendered prompt; anchor reads
  (budget "digit") -> the same prompt with `read_at` < -1; multi-read raw items (linepos) -> the item's ids cut after
  the read. `read_at` counts from the end, so every edit is `Edit(layer, fn, start=read_at)`: the read position and
  every later position. KL is KL(steered || unsteered) of the next token at the row's last position, on task rows and
  on neutral prompts (tasks/neutral.py, edited at their last token). Neutral rows at earlier positions (never the
  first four tokens) are the whitener reference; their last token is the ACE "off" class (steer.fit ref_mask).
- Params: `pipeline.DEFAULTS` lists every stage's params; `params_of(spec, defaults, SMOKE)` merges spec.params, then
  for smoke runs (spec.smoke or params.smoke) SMOKE and params.smoke_params, dicts one level deep.
- Readouts: one-token readouts are summed from the same forward's softmax (so KL comes from the same pass; the sums
  are those of readouts.next_probs); two-digit digits readouts go through readouts.next_probs with the same edits.
  One Readout per row (`readouts_of`), shared when equal.
- Targets: errors are `readouts.target_error` against `behaviour_table` of every harvested real row (params.target
  "behaviour"), or the level itself (params.target "level": months, because behaviour_table's arithmetic mean wraps
  December into June; suggestion for [wire-A]: a `period` in behaviour_table). `target_values` uses target_error of a
  zero readout (readout means are non-negative); a public `readouts.target_value` would make that explicit.
- Arms (`steer_eval`; affine and random changed in [fixes] 4 Dec): unsteered = lam 0 per target; random / line / affine / curve as steer.replace_fn(steer.target(
  fit, arm, h, rng=seed), lam) (one random direction for all levels); additive = add_fn(u, mult x (s(h) - s(q_row)))
  with s the calibrated step (neutral rows: the rms shift); prompting = the task's prompt_arm(item, int(h)) rows, and
  on neutral prompts the same added words (`insertion` / `with_insertion`). Tasks without prompt_arm (linepos) skip it.
- KL budgets: JobSpec.kl_budgets is list[float], so the budget anchored at the prompting arm's KL on neutral prompts
  cannot be a number in the spec. exp12 confirm writes summary.json `anchor_kl` (mean with CI over neutral prompts x
  targets); exp13 adds it as the budget named "anchor" next to "kl_<b>" for each spec budget; params.primary_budget and
  params.family name budgets that way (no prompting arm: the first fixed budget).
- Matched KL (`at_budget`; below-grid budgets changed in [fixes] 4 Dec): per target, the arm's mean neutral KL over lambda (0 = unsteered) is made monotone; each
  row's error is interpolated linearly between the two bracketing lambdas; past the largest KL the largest lambda is
  used and `reached` is false. Decisions (`compare`): stats.decide on per-(target, row) diffs, cluster bootstrap over
  templates, plus bootstrap p_equiv (TOST) and p_superior for Holm over params.family. SESOI: {points: X} -> X / 100
  (rates), {levels: x} -> x (counts); exp01 takes a per-task params.tasks.<t>.sesoi (months: 0.5 months).
- "Moved the wrong way": the readout moved opposite to the direction from its unsteered value to the target behaviour
  (circular for months), among pairs that moved and had somewhere to go.
- Splits: `splits(rows, every, offset, extrap, dev_frac, dev_by)`; dev_by "item" is stratified by level, "template"
  (linepos chunks) keeps at least one template on each side. steer.leakage_check runs in splits and again in confirm
  on the fit rows vs held-out + extrapolation rows. Layer pick uses dev rows at TRAINING targets only; confirm uses
  test rows at training levels steered to held-out levels and the extrapolation level (analysed apart).
- Patching: sufficiency = swap in the off-line component of the real mean activation at a held-out level (effect =
  unsteered error - patched error), necessity = mean-ablate it (effect = error vs own level, after - before), each
  against `n_random` random subspaces inside / outside the top PCs; `beyond_random` = both paired lower 95% bounds > 0.
- Discreteness: the caller casts the model with `model.float()` in place (27B: ~108 GB on the H200; weights are bf16
  anyway, so this equals an fp32 load) after every bf16 pass; the path is the curve arm's at a step of
  min(level gap) / per_step; occupancy uses every harvested row.
- Earlier runs as inputs: params paths may be globs; `resolve_run` takes the newest match whose done.json says ok and
  scripts record the resolved path. exp13's pilot spec points at `*_steer_budget_qwen36_confirm` ([fixes] 4 Dec:
  jobs/exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml, filled with chosen_layer.json's layer and committed).
- geometry.analyse needs >= 2 items per level in each split half and bootstrap draw: `cluster_by` "item" (default),
  "template" (linepos real runs: chunks), "row" (smoke only). Organisation tests drop (a, b) cells with < 4 items and
  skip with a note below 3 cells.
- (Addressed in [fixes] 4 Dec: base transcripts as clusters, templates as strata, small-G t check.) Design concern for Zach: budget items have only 8 templates (5 chain + 3 multi-hop), so the template-clustered
  bootstrap in exp13 resamples 8 clusters; its CIs will be coarse. Options: more templates, or the base transcript
  (rep) as the cluster with templates as a fixed effect.
- Speed: rows are batched in length order. Every arm x lambda x target re-runs the whole prompt although edits start
  at the last token; a cached-prefix path in hooks ([core]: run the prefix once, then only the read position, with
  hybrid recurrent state copied) would cut exp12's GPU time by about the prompt length.

## [fixes] code-review fixes across owners (4 Dec 2026)

One pass over the whole repo after a code review; reproductions were in /tmp/review/*.py and live on as tests.

### B1: no vacuous "line enough" (pipeline, stats)
- Default lambda grid (and the budget job specs): 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0. SMOKE uses
  [0.01, 1.0] so smoke budgets land on the grid.
- `at_budget` reads only lam > 0 (`_bracket`). Below the smallest lambda's KL a target is "unreached": error and value
  nan, `lam` None, `status[target] = "unreached"`, `unreached` lists the targets; nothing is interpolated toward the
  unsteered point. Past the largest lambda: "capped" (largest lambda). Prompting: "within" / "over". `reached` = every
  target "interpolated" or "within". A comparison with an unreached arm is `{"verdict": "unreached", ...}`, has no
  p-values and stays out of Holm (test: test_pipeline::test_a_budget_below_the_lambda_grid_gets_no_verdict).
- Steerability gate (`pipeline.steerability`) on line_vs_curve and affine_vs_curve (`GATED`): per pair, unsteered
  error minus the error of the better arm of the two; steerable iff its lower 95% bound (mean_ci, small-G aware)
  exceeds the SESOI; no unsteered rows = not steerable. `stats.decide(..., steerable=False)` turns "line enough" and
  "undetermined" into "not steerable" ("curve better" / "line better" stand: a real difference needs no gate). The
  comparison carries `steerability`; Holm's `line_enough` also needs it.
- Layer rule efficacy = `contrast_efficacy`: at ONE lambda (where the arm's KL averaged over targets reaches pick_kl),
  1 - sum (e - e_row)^2 / sum (b - b_row)^2 with b the target behaviour, e the signed error (circular with a period),
  centred within each row over targets. It measures level-specific steering only: the replacement form's pull toward
  the task mean moves a row alike for every target and cancels (pure pull: 0, tracking: 1, nan when unreached). The
  old 1 - e_line / e_unsteered is reported as `error_reduction`.

### B2: affine arm in ACE's projection form (steer, pipeline)
- `steer.arm_fn(fit, arm, level, lam, rng)` is the one edit per arm. affine: `project_fn(u, affine_coord(level), lam)`,
  h' = h + lam (ref·u + s_ref(level) - h·u) u: only the u-coordinate moves. `target()` serves the point arms only
  (`POINT_ARMS`; affine raises), so `target_error` and validate_geometry's table cover line / curve / random.
- Reading of s(level): the step measured from the reference (ACE's α·r with r = μ_level - ref; SPEC's step'), so the
  arm sets the u-coordinate of the real level-ℓ centroid, the same as the line's, and ref·u cancels. The arms then
  differ only off u. The literal step from the task mean would put the arm (ref - mean)·u away from every real row
  at that level; it is one term in `affine_coord` if that is wanted.
- /tmp/review/affine.py (|t(h) - h| on neutral / task rows): affine 17.0 / 68.8 before, 5.8 / 2.6 now (line 69 / 16).

### B3: linepos (and abc) reads that leak the next character (pipeline)
- `make_rows` keeps a marker read only if its token ends exactly at the read character (offsets from
  chat.encode_with_offsets; the abc.aligned idea). `dropped=` (a dict) gets item id -> dropped reads; `Harvest.dropped`
  / `dropped_reads()` carry them to harvest.json and exp10 / exp01 summary.json (`dropped_reads` {total, items,
  per_item}). Trimmed offsets (ByteLevel trim_offsets=True) still show ",\n" as one span, checked.

### I1: the fp32 step cannot lose a run (exp12, exp01)
- summary.json (and exp01's gate_note.md and explorers) are written before `model.float()`; the cast and
  `pipeline.discreteness` run in try/except; the error goes to discreteness.json `{"error"}` and summary.json
  `discreteness.status`; the run still ends "ok". `explorer_data` treats a discreteness dict with "error" as absent.

### I2: bootstrap units (tasks, stats, pipeline, specs)
- Budget items: `meta["base"]` = the base transcript id, shared by every cue / readout / phrasing / form / conflict /
  prompting rendering; grid (N, k, rep) transcripts are drawn fresh, so k-prefixes never share a chain; tau2 replay:
  the task (`tau2:<domain>:<id>`), shared across k-prefixes and budget offsets. Months: `meta["base"]` =
  `months-s<start>-o<offset>`, shared by templates and offset forms.
- params `cluster` / `strata` name Item fields (`pipeline.units`, raises if missing). Budget specs: cluster meta.base,
  strata template; months (exp01): cluster meta.base; linepos: template (chunk). exp12 stores `cluster` / `stratum`
  arrays in frontier.npz; at_budget / mean_ci / compare / patching / frontier use them.
- `stats.cluster_bootstrap(..., strata=)` resamples clusters within strata (clusters must nest). With fewer than
  `stats.SMALL_G` = 30 clusters, `small_g_ci` also computes the t interval on cluster means (df = G - 1) and the wider
  one is used: in `mean_ci` (`method`, `boot`, `t`), `paired_diff_ci`, and `decide(values=, clusters=)`, whose
  p_equiv / p_superior become the larger of bootstrap and t p-values.

### I3: random arm norm (steer)
- `random_norm(fit)` = RMS of the training steps, one constant for every level (|s(level)| was about 0 at mid levels).

### Minor
- RUNBOOK: step 0 writes HF_TOKEN into .env (setup_box.sh appends cache paths); step 5 adds the exp12 confirm stage
  from jobs/exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml (id steer_budget_qwen36_confirm; exp13 globs
  `*_steer_budget_qwen36_confirm`). exp12 confirm asserts params.layer is set.
- chat.render: Gemma 4's block is detected with trailing whitespace, never appended twice, and must occur exactly once
  (ValueError otherwise). `chat.template_thought(tok, spec, item)` says whether the template wrote it; exp00's
  thinking check reads the template's own output, so it can fail (summary `thinking_off_marker.passed`).
- `steer.leakage_check(..., fit_levels=, train_levels=)`: pick, confirm (`pipeline._fit`) and exp01's planted fit
  assert every fit row is at a training level.
- exp11 summary `sweep_bh`: BH at params.bh_q (0.1) over the sweep's p_curve and p_structure, with the smallest
  attainable p. exp13 summary `rows_for_ci_width`: rows (and pairs) for a 90% CI of width 2 x SESOI per family
  comparison (`stats.n_for_ci_width`, now with `strata`).
- generate.generate always uses a dynamic cache (`cache_implementation="dynamic"` in its GenerationConfig).
- `dev_r2` regresses on the level value (`geometry.probe_scores(..., value=True)`), not its index.
- `models.MODELS["qwen3guard-gen-0.6b"]` (family qwen3, chat, no thinking switch), `models.GUARD` its key;
  `sample.GUARD` is that entry. exp00 specs cover every model but the guard.
- `budget.kb_entry` (one KB entry, used by multihop_transcript, draws unchanged) and `budget.multihop_continuation`
  (agent.tool_env's multi-hop tool outputs; agent's copy removed).

## [fixes-2] second audit, fixes across owners (4 Dec 2026)

Reproductions and planted-truth end-to-end runs (a synthetic model behind `passes.measure`, the real exp11-13
scripts) were in /tmp/audit2/; each fix has a regression test.

### Module split (behaviour-preserving)
`pipeline.py` kept the stages (params_of, check_keys, resolve_run, Harvest, Ctx, build/save/load_harvest, sweep,
units, pick, prompt_arm_rows, confirm, save/load_eval, patch_floor, TASKS, DEFAULTS, SMOKE). The steps moved, unchanged:
`prompts` (Row, make_rows, select, splits, neutral_items/rows, readouts_of, insertion, with_insertion, per_level,
levels_of, item_field, cluster_ids, save/load_rows), `passes` (measure, self_test, harvest, steer_eval, patching,
discreteness), `analysis` (mean_ci, rate_ci, dev_r2, candidates, layer_rule, organisation, planted_line, fit_arms,
behaviour, target_values, at_budget, arms_at, compare, steerability, contrast_efficacy, worse_share, analyse_arms,
frontier, subset, sesoi_of, budgets_of, primary, the arm/comparison constants), `report` (fmt, gate_note, examples,
geometry_panel, explorer_data, kappa_figure, frontier_figure). Earlier notes' `pipeline.<name>` means the new home.
The planted-truth dumps (every summary, pick, patching, table and frontier array) were identical before and after.

### Splits and units
- `base.split_levels_extrap` sets the extrapolation level aside FIRST, then splits the rest; held-out levels must lie
  strictly inside the training range (ValueError otherwise). Budget 0..8: held out {1, 4}, extrapolation 8, training
  {0, 2, 3, 5, 6, 7} (before: 7 was held out with training {0, ..., 6}, an extrapolation pooled with the
  interpolation targets).
- `params.cluster_by` (geometry) is "item", "row" or any Item field (`prompts.cluster_ids`, e.g. "meta.base"); it is
  also the probe-fold unit of dev_r2 and the organisation tests. exp01 months clusters by the (start, offset) problem.
  geometry: items whose rows share one level (`_Design.nested`; months problems) get level-stratified halves and
  bootstraps and whole-item label permutations (the old auto scheme shuffled within items, a no-op for them).
- Not changed (for Zach): `split.dev_by` is still "item" or "template", so months renderings of one problem can sit in
  both dev (layer pick) and test (confirm).

### Patching, Gate A
- `passes.patching(..., floor)`: beyond_random needs both sufficiency offline-minus-random lower 95% bounds above
  `floor` (was > 0: a zero effect passed on rounding, 3.5e-18). `params.patch_floor`, None = half the SESOI; the specs
  set it explicitly (0.05 P(newline) / P(call), 0.25 months), marked PROPOSED pending Zach's OK.
- exp01 `gate_a`: also requires geometry `line_plus_hinge` false (a planted line with an end detector was "curved"
  with its patch beyond random).

### linepos reads
- Only words ending in a letter or digit are read, at every width and level (Qwen's pre-tokenizer glues trailing
  punctuation to a following newline, so the token-alignment drop removed punctuation-final reads only before a
  newline: about 30% of reads at r = 0..1, none at r >= 15). The alignment check in make_rows stays as a safety net.

### Job specs and params
- `params_of` (now used by every script) refuses keys the script's defaults do not have (`check_keys`; exp01 checks
  each params.tasks.<t> too); JobSpec refuses a SESOI other than {points: X} or {levels: x} at load. exp00's
  `sesoi: {known_fact_min_correct: 6}` was not a SESOI (nothing read it; the threshold is in its decision_rule) and is
  gone; exp13's prose `kl_anchor` param became a comment.
- Budget harvest: N_main 9..12, per_cell 40 + multihop 10 = 50 items per (N, r) for r = 0..8, so every r has the same N
  mix (N 3..12 made mean N rise from about 7.5 to 10.5 across r). r = 8 needs N >= 9 (k >= 1 at a decision point).
  Price: budgets below 9 are not in the harvest.
- exp12 confirm takes harvest and geometry from the pick run's chosen_layer.json (`params.pick`), checks params.layer
  against it and refuses params.harvest/geometry, all before the model loads; summary.json records harvest, geometry,
  pick and `finite_readouts` {min, per_condition "arm|lam|target"}. exp13 reads the geometry panel from the steer run's
  summary (no `geometry` param).
- `anchor_kl` averages the prompting arm's neutral KL over the held-out targets only (not the extrapolation level).
- analyse_arms: control comparisons are labelled "<y> beats <x>" / "<x> beats <y>" / "equivalent" (e.g. random_vs_line
  "line beats random"); `prompting_minus_best` per budget: prompting error minus the best of line, affine, curve,
  additive (paired, mean_ci).
- Note for Zach (not changed): the steerability gate counts any error drop, including the pull toward the task mean
  that every target shares (contrast_efficacy removes it for the layer rule only).

### Simplifications (behaviour-preserving)
Removed: `geometry.split_half_centroids`, `split_half_noise`, `corrected_curvature` (unused), `generate.kl_next`
(measure computes KL; the hook-causality test computes it inline), `run.progress`, `readouts._decoded`,
`chat.last_token`, `base.check_unique` (write_items checks ids), `stats.paired_diff_ci` (exp06/07 use mean_ci of the
differences: same draws, same small-G rule). One sampler `prompts.per_level(levels, n, seed, total=False)` replaces
per_level / subsample / spread; `steer.step` is public (pipeline.step gone); `steer.target_error` (synthetic only) is
`steer.geometric_error`; `analysis.LAMBDA_ARMS = steer.ARMS`; `analysis.arms_at` serves analyse_arms, exp13 and
explorer_data (at_budget once per arm per budget); exp03/exp06 use `sesoi_of`.

## [decisions] Zach's design decisions, implemented (4 Dec 2026)

### Margin and the positive control
- spec `sesoi: {half_gap: f}` (JobSpec accepts it): the margin is f x the mean |behaviour gap| between neighbouring
  TRAINING levels of the unsteered dev rows (`analysis.margin`; target "level" uses the level steps). `pipeline.pick`
  computes it and exp12 writes it to chosen_layer.json `margin` before any confirm; confirm copies it to its summary;
  exp13 and exp01 use it as the SESOI (`analysis.sesoi_of(spec, margin)`). Gates (exp03-08) keep {points}.
- `patch_floor` null = half the margin (still PROPOSED for Zach's OK).
- exp01 writes `tasks.<t>.positive_control` (affine_vs_curve verdict at the primary budget and the task's margin).
  exp13 `params.gate_a` (an exp01 run glob): `analysis.positive_control` turns every gated "line enough" (and Holm's
  line_enough) into "undetermined: positive control not passed" unless months reads "curve better"; a missing run
  counts as not passed (logged).

### Arms and comparisons
- Renamed: the calibrated line as a replacement point is `line_point` everywhere. Headline `affine_vs_curve`
  (`analysis.PRIMARY`, the default Holm family), secondary `line_point_vs_curve`; both gated. Controls are labelled
  against affine (random/unsteered/prompting/additive) or the curve (chord/snap/curve_shuffled/oracle).
- steer: `chord` and `snap` target points (snap: nearest training level, ties to the lower one); optional
  `curve_proj` (`span_fn`: the curve in the affine arm's projection form, comparison `affine_vs_curve_proj`; not in
  the specs). pipeline.point_targets: `oracle` (true centroid of every harvested row at the target level) and
  `curve_shuffled` (curve of a fit on shuffled training labels). `random` runs as random_0..random_{k-1}
  (`params.random_dirs`, default 10); analysis uses the per-pair median (`analysis.median_arm`) and reports the
  directions' mean errors; the frontier shows per-lambda medians.
- Capability: `params.qa_items` held-out QA rows (tasks/qa.py, 100 one-word questions; prefill "Answer:" for chat,
  "Question: ...\nAnswer:" for base) edited like the neutral rows; `acc_qa` [C, k] in frontier.npz; at_budget
  interpolates it; analyse_arms reports `qa_accuracy` per arm.
- `passes.persistence`: per arm (line_point, affine, curve at params.persistence.lam toward the first held-out level),
  sum <P d_L, P d_L+o> / sum ||P d_L||^2 for P = u and the off-line basis, o in params.persistence.offsets.

### Budget readouts and the number-token control
- budget readout "check": task-regime transcripts with S = k (answer just found), stated cue, CHECK_NOTE in the system
  prompt and VERIFY_TOOL; readout `p_check` (round 3: P(verify), see below; agent.tool_env answers verify). exp03 builds them,
  reports `readouts.<r>` gradedness (by_r, monotone, slope CI) and `recommended_primary`.
- jobs/exp10_harvest/budget_digitfree_qwen36_pilot.yaml (word / sum / set budgets, 400 rows per r); exp11
  `params.number_control` analyses it at the digit run's candidates: `number_token_control` {layers, curve_only_with_digits}.

### Confidence and refusal on natural variation
- exp10 `params.levels_from` {run, key, bins}: `pipeline.measured_levels` bins each item's measured value (exp07
  per_item.jsonl agreement; exp08 now writes per_item.jsonl refusal_rate) into level "measured"; unmeasured items drop.
- exp10 `params.nuisance_ladder: k`: `prompts.nuisance_ladder` (k bland prefixes, level "variant"). exp11
  `params.nuisance_floor`: `kappa_floor` {layers: kappa, kappa_floor, beats_floor, verdict_vs_floor}.
- Fixed bug: `pipeline.task_items` popped a dict `task_params.paths` (confidence/refusal source files) as linepos's
  list of books; only a list is split now.

### Splits, scope
- `prompts.splits(..., units=)`: dev/test splits whole units of params.split.dev_by (any Item field); units nested in
  one level are stratified by level. Months: dev_by meta.base.
- Length (exp05) and ABC (exp06) parked: specs marked [PARKED], out of the RUNBOOK; code kept.

## [round 3] One edit form for the headline, cheaper random arm, P(verify), natural-variation steering (4 Dec 2026)

### Arms (steer, analysis, passes, pipeline)
- `curve` is now the projection form (`span_fn` on the top-k PCA span of the training centroids, toward the spline
  point); the replacement form is `curve_point`. `curve_proj` and `affine_vs_curve_proj` are gone. PRIMARY
  `affine_vs_curve` compares two projections from the same reference (affine: u only; curve: the k-dim span).
  Secondary `line_point_vs_curve_point` (both replacement points); GATED = these two.
- `steer.POINTS` (target points: line_point, curve, chord, snap_lo, snap_hi, random) replaces POINT_ARMS;
  `steer.SPAN_ARMS` (curve, chord, snap_lo, snap_hi) take the projection form in `arm_fn`.
- snap: params.arms "snap" runs as `snap_lo` and `snap_hi` (the two training centroids that bracket the level;
  `analysis.PARTS`); `analysis.best_part` keeps the part with the lower mean error per target (a best-case bound;
  `arms.snap.chosen` says which). The frontier shows both parts.
- `pipeline.point_targets` -> `pipeline.extra_arms` (target, lam) -> edit: oracle = span_fn(fit.pca, the true
  centroid), curve_shuffled = the curve arm of a shuffled-label fit (its own span and spline). steer_eval takes
  `extra` instead of `point_targets`.
- random (superseded in round 4, below): replacement toward mean + RMS step x v. Its edit was
  level-independent, so `steer_eval` ran each direction once and scored it against every target, at the lambdas
  `passes.calibrate` keeps: on `params.calib_rows` (16) rows of the KL axis, the two lambdas that bracket each of
  `budgets` (the spec's kl_budgets, passed by confirm) and the anchor (the prompting arm's mean neutral KL at the
  held-out targets), plus one lambda on each side. Directions have different lambdas: the frontier pools their points
  in KL order (`direction` says whose); confirm's summary lists `random_lams` per direction.
- Layer rule: `pipeline.pick` scores the affine arm (pick.json per_layer `error_affine`, was `error_line`).
- Persistence covers line_point, affine, curve and curve_point.

### p_check = P(verify)
- `Readout.follow = (appended ids, ids)`: next_probs multiplies the first-token probability by P(ids | prompt +
  appended), one more forward (edits shifted like the digits' second pass); `passes._second_pass` (was `_two_digit`)
  routes such rows to next_probs. `Readout.key` (used by prompts.readouts_of and `readouts.values_of`) includes it.
- `readouts.tool_name_follow(tok, spec, tools, "verify")`: renders one assistant tool call per tool with the model's
  own chat template (the format the agent loop already feeds back), keeps the tokens from the last call start that
  every tool's call shares (appended) and verify's next token (ids; refused if another tool has it too). Works the
  same on Qwen3's JSON, Qwen3.5's XML and Gemma 4's `call:NAME{`; the format tokens between the start and the name
  are taken as forced (probability 1). exp03 reads p_check per item with `readouts.values_of`.

### Natural-variation steering (confidence, refusal)
- Design: fit, held-out bins (1, 4) and target behaviour all from the natural bins under the fixed prompt; the
  prompting arm is the same question at the ladder rung `params.prompt_rungs` maps to the target bin (exp12 refuses a
  confirm on "measured" items while it is unset); `analysis` reports each arm's `to_prompting` (mean |readout - the
  prompting arm's readout| on the same row and target), the within-question reference.
- `confidence.record_items(..., ladder_rungs=)` / task_params `ladder_rungs`: each fixed-prompt item carries the
  user prompts of its record at those rungs (`gold.ladder`); `confidence.prompt_arm(item, rung)` uses them (the
  item's own rung is its own prompt). `refusal.prompt_arm(item, rung)` swaps in `rung_prompt(rung)` as the system
  message. Without ladder_rungs the rng order and items are unchanged.
- A ladder rung rewrites the prompt, so `prompt_arm_rows` builds no neutral rows for it: the prompting arm's KL on
  neutral prompts is nan (at_budget status "unknown", was a silent 0), anchor_kl is None and the specs' primary
  budget is kl_0.2 (PROPOSED).
- Specs: jobs/exp12_steer/{confidence,refusal}_qwen36_pick.yaml, {confidence,refusal}_qwen36_confirm.TEMPLATE.yaml
  (layer and prompt_rungs to fill in), jobs/exp13_analyze/{confidence,refusal}_qwen36_pilot.yaml.

### Margin floor (left as is)
- The margin is f x the mean neighbouring-level gap of the unsteered dev rows, with no floor: if behaviour is nearly
  flat in the level, the margin (and the steerability gate's bar) becomes tiny. Left as is on purpose: Gate B
  (exp03 gradedness, exp07/exp08 spreads) stops a rung whose behaviour is flat before any steering spec runs.

## [round 4] Projection random, pre-registered confirm size, snap chosen on dev rows (4 Dec 2026)

- random is affine's edit along a seeded random unit v: `steer.arm_fn(fit, "random", ...)` = project_fn(v, ref·v +
  `steer.ref_step(level)`, lam) (affine_coord uses the same `ref_step`). It depends on the level, so `steer_eval` runs
  each direction at each target, calibrated per (direction, target). `steer.target(fit, "random")` (the old offset
  point) stays only as validate_geometry's null.
- `pipeline.dev_eval(ctx, h, layer, arms, targets)`: steer_eval on dev training-level rows with the dev fit (pick
  uses it per layer).
- `pipeline.size_confirm(..., kl, margin_value)`: affine and curve on dev rows toward training levels at `kl`
  (params.size_kl, default the spec's largest budget); `analysis.superiority_rows(d [targets, rows], margin,
  n_targets)`: rows for 80% power that mean(d) exceeds the margin with the lower 95% bound, ((1.96 + 0.84) x SD /
  (d - margin))^2, SD per row averaged over n_targets (the confirm's held-out targets) from variance components.
  n_eval = clip(rows, params.n_eval, every test row at training levels); the cap when d <= margin or unreached.
- `pipeline.choose_snap(..., kl)`: snap_lo vs snap_hi per confirm target on dev rows (`best_part`), the one use of
  held-out levels in the pick (as snap's targets; no fit or layer choice). exp12 pick writes `n_eval`, `sizing` and
  `snap` to chosen_layer.json; confirm with params.n_eval null takes n_eval from it (refused if absent) and runs
  "snap" as the chosen part (`steer_eval(snap={target: part})`). exp01 has no dev choice and still runs both parts
  (best_part on the scored rows; its arms are reported, not gated).
- exp13 `rows_for_superiority` beside `rows_for_ci_width`; the secondary comparison is labelled descriptive: a
  secondary "line enough" is not evidence against a curve (it missed the planted helix).
