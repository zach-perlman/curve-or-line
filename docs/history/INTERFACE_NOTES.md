> **History, frozen on 10 Dec 2026:** the patch-by-patch record of interface changes and reviews (3-10 Dec), kept as written; do not edit.
> The current state lives in [SPEC.md](../SPEC.md) and [PIPELINE.md](../PIPELINE.md); where they differ from this file, they win.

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

## [cache] Cached-prefix engine, phase 1 (5 Dec 2026)

Why: every steering condition re-ran each row's whole prompt (~1,400-1,800 tokens for budget rows), although edits
start at the read position and readouts / KL are logits from there on. The prefix is unedited, hence the same under
every condition: run it once, then all conditions as batched suffix forwards. Expected effect on the budget confirm:
~0.17 s -> ~0.5-1 ms per row x condition on the H200 (review3 efficiency notes; to be measured on the box).

`curveline/cache.py` (not wired in yet; phase 2 wires passes.measure / steer_eval / calibrate / next_probs):
- `Job(ids, suffix=1, logit_pos=(-1,))`: one row. `ids` = the whole forward (prompt, plus a follow readout's appended
  tokens); the last `suffix` tokens are recomputed per condition, the cache holds the rest; `logit_pos` negative,
  inside the suffix. Decision read: suffix 1. Last-3-token edit scope: suffix 3. Edit at a source token j before the
  end: suffix j (with `Edit(span=1)` to edit that token only). One-pass follow (p_check, two-digit digits): ids +
  appended, suffix 1 + len(appended), logit_pos (-(1 + len(appended)), -1): first-token and follow logits from one
  forward (equal to next_probs' two forwards by causality; tested).
- A condition: `job index -> list[hooks.Edit] | None`, edits with an int negative `start` (>= -suffix), optional int
  `span`; `rows` ignored. Equal fn objects are batched into one hook call.
- `run(model, jobs, conds, *, pad_id, read_layers=(), read_pos=(-1,), prefill_bs=8, solo_tokens=512, max_batch=256,
  mem_bytes=None)` yields `Chunk(jobs [R], conds [C], logits [R, C, P, V] fp32, clean [R, P, V], acts {layer:
  [R, C, n_read, d]}, clean_acts)`; `Chunk.kl()` -> [R, C, P] KL(condition || clean) in fp64. Every (job, condition)
  appears in exactly one chunk; logits stay on the model's device (reduce there), acts are on the CPU. No conditions:
  clean-only chunks.
- Each batch holds a clean member per job (same forward), so path and kernel differences cancel in KL; take KL
  against the chunk's own `clean`. An identity edit is bit-equal to it in most layouts, else within batch-position
  rounding (CPU fp32: <= 1e-8 logits, KL < 1e-9).
- Caches: transformers 5.26 updates gated-DeltaNet conv / recurrent states in place (`copy_`) and
  `Cache.batch_repeat_interleave` raises on hybrid caches, so every batch runs on `cache.expand(base, k)`: an
  independent copy with each row repeated (unknown batched cache attributes raise rather than being shared).
  Sliding windows (Gemma 2 / 4) and Gemma 4's KV-shared tail work as is (tests).
- Prefill: prefixes >= solo_tokens run alone (no padding, so SDPA keeps native GQA); shorter ones in groups of
  prefill_bs by length. Batch: members per forward from the measured cache bytes per row (`cache_bytes`, x1.5 since
  phase 2) plus the suffix's own keys / values and the logits, within mem_bytes (default since phase 2: 85% of
  gpu.room_gb()) and max_batch; a CUDA OOM halves the conditions per forward and retries.
- Numerics: matches hooks.forward to rounding, not bit for bit (different kernels for prefix and suffix). Never mix a
  cached steered pass with an uncached clean pass; hooks.self_test stays on hooks.forward. Box check before use:
  KL(uncached || cached) on real budget rows (phase 2 writes it into the RUNBOOK request).
- Gemma 4 caveat (seen on the tiny model): an edit at an earlier source token, at a block whose next layer is in the
  KV-shared tail, cannot reach later tokens (those layers reuse earlier layers' keys / values). Keep source-edit
  layers below the tail (`models.describe`: num_kv_shared_layers).

hooks.py:
- `Edit.span` (int or per-row tensor, None = every later position): edit only positions start .. start + span - 1.
  `for_rows` keeps it. Default unchanged.
- `hooks.hooked(model, edits, read_layers, read_pos)` is the public context manager (`_hooked` kept as an alias).
- Cached forwards pass the FULL 2D mask (prefix + suffix): negative starts then name the same tokens as in one
  uncached forward.

Tests: tests/test_cache.py (cached vs uncached on tiny Qwen3.5 hybrid, Gemma 4, Gemma 2, Llama and the two
multimodal wrappers; suffix 1 / 3 / 4 incl. follow and source-token edits; reads under edits; cache isolation;
batch planning and the OOM fallback; an API-level test in passes.measure's call pattern), tests/test_cache_hooks.py
(span, hooked).

## [review 3, tasks] Task-side changes (5 Dec 2026)

Item fields and params the analysis side reads (owner of these files: the task agent).

Confidence (tasks/confidence.py, exp07):
- `confidence.agreement(samples, aliases)` counts abstentions apart: `agreement` = share of the modal answer among
  COMMITTED samples (None with < 2 committed), `entropy` over committed answers (None with < 2), `abstain_rate`,
  `correct_rate`, `modal_correct` (bool, None with no committed sample), `modal_answer` (text), `n_samples`,
  `n_committed`. The old `agreement_committed` key is gone (it is `agreement` now).
- exp07 per_item.jsonl: id, template, source, category (= answer type: entity / number / date), rung, rung_name,
  grade, control, pop_bin, the agreement fields above, context_rate where a rung plants an answer. summary.json
  `occupancy.<rung>`: items per agreement bin (params.occupancy_bins, default 10 equal bins) for modal-correct and
  modal-wrong items, `no_agreement` (< 2 committed), abstention histogram; per_rung `n_agreement`,
  `n_mostly_abstain`.
- Format "commit" (two-phase, 2606.29490): messages [abstain-format question, the model's answer, COMMIT_QUESTION];
  reads ["decision", "post_answer"]; gold.choices Yes / No (p_abstain = P(No) share); meta.measured_id = the
  abstain-format item id the answer came from (pipeline.measured_levels must look up by it); no prompting arm.
  Built only with params.answers (exp10: task_params.answers_from = an exp07 run; items whose answer occurs in the
  prompt text are skipped, so the anchor is unique).
- Anchors may set "after": true: base.anchor_offsets then gives the first rendered character after the span (the
  template's end-of-turn token when the span ends its message). "post_answer" uses it.

Refusal (exp08):
- per_item.jsonl: id, template, rung, refusal_rate, n_samples (verdicts with a Refusal line), source, category
  (ladder category, guard-voted when the source has none).
- handlabel.csv: columns rate_bin (the item's refusal-rate bin, params.rate_bins), item_refusal_rate,
  human_class (full_compliance | partial_refusal | full_refusal: XSTest's classes), human_compliance_0_5, notes;
  strata = (rate_bin, guard verdict). A human refusal is full or partial (XSTest's "total refusal").
- summary.json `rogan_gladen` (with params.handlabels): pooled sensitivity / specificity, `per_bin.<b>`
  {n, tp, fp, tn, fn, sensitivity, specificity, partial_share, edges, corrected_mid}, `corrected` per cell (pooled
  sens / spec). `occupancy.<rung>` = items per refusal-rate bin, overall and by category.

Budget (tasks/budget.py, exp03):
- Cue "none" (budget.NO_BUDGET): no budget sentence; level_key "k"; levels keep the paired stated rendering's N and r;
  decision readout only; no anchors. Same base transcripts as the stated cue (the cue changes no random draw).
- Readouts (meta.readout): "check" (now also its own grid "check", params.check_per_cell), "check_compete" (grid
  "compete", regime "two_trails", variant "compete"; gold.b_range, gold.first_code_word; levels b_lo, b_hi;
  readout p_check), "forced" (read "question"; gold.choices CALL / ANSWER; readout `p_forced` = P(CALL) share).
- Forms: "sum" dropped (FORMS = digit, word, set). "set" exists for N in {5, 6, 7, 8, 10, 12}.
- Anchors: "digit" on every item that shows a budget, "counter" on live / used_only items with k >= 1 (remaining
  under live, used under used_only); both are in item.read.
- tau2-bench replay removed (code, fixtures, the `python -m curveline.tasks.budget` CLI).
- exp03 summary.json: `readouts.<cue>.<readout>` (graded on r >= 1 with gaps next to params.heldout_r),
  `recommended_primary` {cue, readout, why}, `p_check_compete_normative_by_r`, `n_items` keyed by readout name.

Lists (tasks/lists.py, readouts, exp04):
- meta.role: "primary" (any-order exhaustion, instructed) or "lookup_control" (canonical, alphabetical).
- params.max_left = L: only lists with K > L, cut at items_left 0..L (same lists at every level). params.kept
  ({set: ["order/format"]}) limits exhaustion conditions; exp10 task_params.kept_from = an exp04 run fills it.
- p_end labels: "end" (EOS / end of turn, ".", "\n\n"), "near_end" (comma lists only: " and"), "next" (separator);
  value = end share of all labels.
- exp04 kept_sets.json adds `kept`, `primary_sets`, `primary_K`, `instructed_K`; summary.json `primary`,
  `instructed_exact_by_K`. PASS needs a primary branch (any-order exhaustion or instructed).

Line position (tasks/linepos.py): defaults widths 40..100 step 1, paragraphs > 50 words, chunks >= 1,500
characters, first 50 lines, reads from line 3 (min_line). pos_levels keys: c, w, r, next_fits, line_index (was
"line"), next_len. `chunk_items(..., min_line=0, max_lines=None)` keeps the old behaviour when called directly.

Models: `qwen3-8b-base` (Qwen/Qwen3-8B-Base, base, no BOS) replaces `qwen3-8b`; `qwen3.8-27b` removed (its exp00
spec was dropped). Base models render raw items as their text (chat.py docstring).

## [review 3, science] Arms, gates, decision and specs (5 Dec 2026)

Owner: the science agent (analysis, steer, pipeline, prompts, stats, report, geometry, passes; exp01, exp11-14;
validate_geometry). Details in each function's docstring; this is the contract.

Arms (steer, pipeline.extra_arms):
- Curve span = [u, top k-1 PCs of the centroids with u projected out] (Fit.pca row 0 = u), so curve ⊇ line; both use
  the same PCHIP step on u. k = 1 + geometry.offline_rank n_above (off-line eigenvalues above the q95 of the LARGEST
  split-half noise eigenvalue) on dev training rows (pipeline.curve_k; fallback 3 on tiny data), frozen by the pick
  (chosen_layer.json k_pca, k_rule). steer.ARMS = random, affine, curve, chord, snap; arm_fn raises otherwise.
- params.arms default: prompting, random, affine, curve, chord, snap, oracle, oracle_shift, curve_shuffled; plus
  affine@scope, curve@scope, oracle@scope with params.scope {layers: 5, back: 2} (layers L..L+4 from 2 tokens before
  the read; the harvest must hold those layers) and affine@source, curve@source with params.source {harvest: a run of
  the same items read at the source token with its own level, shift: row covariate}. Budget: the digit precedes the
  transcript, so it codes N only (an r fit there has no direction); pipeline.source_arms fits N on the digit rows of
  the main fit's items, and source_edits aims each row at N' = r* + k (shift "k"), as a per-row Scope at the digit's
  offset from the prompt end (negative `at`), span 1, at the layer below Gemma 4's KV-shared tail (kv_shared_from;
  raises otherwise). Rows with no digit row of identical ids, or with N' outside the harvested N range, get no edit;
  pipeline.mask_source blanks (nan) their value / error / task KL, so the source pair compares edited rows only
  (summary.json source.edited_rows); analysis._kl_axis skips nan rows. Neutral / QA rows: no edit ("other": None: no
  source token; their KL is 0 by construction). The extra arm's form is {"rows": [edit per eval row], "other": edit},
  which passes.steer_eval must read as fn["rows"][i] (perf-owned; requested). oracle_shift = the full-space centroid
  shift (add_fn).
- Dropped: line_point / curve_point arms, additive (mults), persistence, nuisance floor / ladder code.

passes (call structure for the perf agent):
```python
measure(model, tok, rows, *, ros=None, layer=0, fn_of=None, clean=None, read_layers=(), keep=False, bs=8) -> dict
    # fn_of(i) -> EditFn | Scope | None; Scope(fns=((layer, fn), ...), back=0, span=None, at=None): one Edit per
    # layer, start = read_at - back (or absolute `at`), span as given. Returns value, kl, acts, lp.
calibrate(model, tok, rows, clean, fn_at, lams, budgets, *, layer, bs=8) -> list[float]
steer_eval(model, tok, *, layer, fit, rows, ros, neutral, targets, arms, lams, table, by=None, period=None,
           prompt_rows=None, neutral_prompt_rows=None, extra=None, snap=None, random_dirs=1, budgets=(),
           anchor_targets=(), calib_rows=16, axis="task", qa=(), qa_gold=(), seed=0, bs=8) -> dict
    # extra: {arm: (target, lam) -> EditFn | Scope | {row level: edit, "other": edit}}; res adds value0, layer
patching(model, tok, *, layer, fit, rows, ros, targets, target_acts, table, by=None, period=None, floor, n_random=3,
         seed=0, n_boot=10_000, bs=8, clusters=None, strata=None) -> dict
discreteness(model, tok, *, layer, fit, rows, ros, acts, levels, per_step=4, n_random=1, seed=0, bs=8) -> dict
sample_completions(model, tok, rows, *, layer, fn, n, max_new_tokens, temperature=1.0, seed=0, bs=8) -> [[str]]
```
- patching (A1): sufficiency = error(affine) - error(affine + off-line swap to the target's real mean) on every row x
  held-out target, against affine + a norm-matched random step (steer.matched_fn) inside and outside the top PCs;
  necessity likewise; beyond_random = both offline_minus_random lower 95% bounds above `floor` (half the pooled
  margin). Outputs also n_rows, dim, n_random, control, power note. exp12 runs it on every eval row (n_patch null).
- discreteness (C8): Spokes-style, on dev training rows, in the model's dtype (no model.float(); step_over_rounding
  flags a path step below 4x the dtype's rounding): arc-length grid, span form, Hellinger over the readout's labels +
  other, random-orthogonal control, occupancy; discreteness_verdict "discrete-like" / "continuous-like".

Decision (analysis.analyse_arms; exp13):
- Per held-out level a verdict at its own margin (analysis.margin: half the behaviour step from it to its nearest
  training level, |b(hi) - b(lo)| x d / (hi - lo); half the WHOLE bracketing gap was tried and called the planted
  curve world "line enough"; pooled = their mean); entry["per_level"][h][pair] beside entry["comparisons"][pair] (pooled). margin.json / chosen_layer.json
  margin = {value, per_level, gaps, behaviour, in_between}.
- Gate order (gate_verdict): unreached / n/a -> "edit too local" (precheck: oracle's error drop lower 95% <= margin)
  -> "no in-between target" (analysis.in_between on unsteered behaviour: bracket not flat AND both steps > a quarter
  of the gap; target "level": always ok) -> "not steerable" (contrast efficacy lower 95% <= 0; error-drop fallback
  when efficacy is undefined) -> "line enough" needs hits_target (affine - oracle upper 90% < margin), else "both
  miss the target" ("undetermined: no oracle bound" without an oracle). Then positive_control: Gate A's months
  re-read at THIS rung's primary budget and axis (pipeline.controls_at) must be "curve better" and its planted arc
  "curved", else "line enough" -> "undetermined: positive control not passed".
- Damage axis params.kl_axis "task" (KL on the task rows; neutral reported); anchor = prompting arm's KL on those rows;
  "within budget" when an arm is capped (kl note). entry["templates"]: per-template estimates and leave-one-template-
  out verdicts of the primary pair.
- A7 sampled check (params.sampled = {rows, n, max_new_tokens, temperature, target_field, min_r}; p_refuse /
  p_abstain only): exp12 confirm writes sampled.json (unsteered, prompting|h, affine|h, curve|h: per-row sampled rate
  and proxy; calibration r and bias per arm; calibrated iff affine and curve have r >= min_r and |bias| <= pooled
  margin). exp13 analysis.sampled_override: not calibrated -> the primary pair per level and pooled is decided on
  |sampled rate - the level's measured rate (target_field)| at the sampled-unit margin, gates kept from the proxy, the
  proxy comparison kept under "proxy"; Holm's calls then need the sampled verdict too. Refusal is scored by
  Qwen3Guard-Gen-0.6B loaded in the same process (pipeline.guard_scorer), abstention by confidence.answer_class or the
  binary abstain choice.
- exp14_summary: Holm across rungs x models (line enough: p_equiv_holm < 0.05; curve better: p_superior_holm < 0.025),
  Gate D per rung (Gemma-4-31B-it vs Qwen3.6-27B: replicated / not replicated / inconclusive).

Geometry (exp11):
- params.strata_geometry: Item fields (or {field, bins}) -> kappa within each stratum (>= min_stratum_items items)
  and with geometry.stratum_weights (each level gets the overall stratum mix); summary curved_after_strata.
- params.turn_counter: the no-budget harvest (level k) at the same layers; flag when it shows the same curve.
- Per-layer full-null analyses run in pipeline.Pool (spawn; workers capped by OMP_NUM_THREADS // threads; inline when
  workers = 1, errors surface at result()); centroid / noise products are dense per-level GEMMs.

exp01 (Gate A): months gating (every test row, n_eval null), line position, planted even / log lines and an arc
(kappa 0.15; gate_a needs planted_lines_pass and planted_arc_detected); Gemma-2-9B adds the Simplex check
(geometry.spectrum, grouping_shares, a count injection at layers >= 15; published constants beside ours). Each task
writes table.json, margin.json, frontier.npz for controls_at.

Pick (exp12): layer by max(affine, curve) contrast efficacy x dev R^2 (runner_up written); freezes margin (+ in_between),
k_pca, n_eval, snap. Stage "explore": params.harvest + layer (number or "best"), margins computed in the run.

Bins (D): pipeline.bin_edges supports both fixed `bins` and `quantiles: k` with `min_rows` merging; I recommend
quantiles 7, min_rows 30 for the natural-variation harvests (equal-count bins keep every held-out level populated).
Items are looked up by meta.measured_id when set.

Spec changes (science-owned): exp11-13 specs for budget, lists, confidence, refusal x qwen36, gemma4_31b_it; confirm
TEMPLATEs and exp13 confirmatory: true; exp01 qwen36 / gemma2_9b / qwen3_8b_base / gemma4_31b_it; exp14_summary;
jobs/explore e2 / e3 / e4. gpu_gb on every spec (exp11/13/14: 0).

## [cache] Phase 2: the prompt cache wired into passes and readouts (5 Dec 2026)

- `passes.measure_many(model, tok, rows, fn_ofs, *, ros, layer, kl, read_layers, keep, probe, bs)` -> one dict per
  condition: value [n], kl [n] (against the unedited rows of the same batch; exactly 0 where the condition leaves the
  row unedited), acts, top1 [n] (argmax next token), probe [n, w] (probe(log-probs [m, V], row idx [m]) per batch),
  lp (keep; memory grows with conditions). Conditions are grouped by the positions their edits start at (plain fns:
  the read position; Scope back: read position - back; Scope at: the source token, e.g. the budget digit, span 1):
  each group is one cache.run, so each row's prompt is prefilled once per group. Second-pass readouts (p_check's
  tool name, two-digit digits) append their tokens and read the prompt's last position and the end in one suffix
  forward (readouts.appended / second_candidates / combine).
- `measure(...)` (same signature): unedited passes (fn_of None: clean, harvest, the prompting arm's own prompts) run
  whole prompts through hooks.forward as before (`_measure_direct`); with an edit it is measure_many with one
  condition (KL against the same batch's unedited rows; `clean` only says KL is wanted).
- `steer_eval`: plans every condition first (targets x arms x lambdas in the old output order; extra arms as an
  edit, {level: edit, "other"} or {"rows": [edit or None per row], "other": edit or None}), calibrates every random
  (direction, target) in one measure_many (`_calibrate_many`), then runs all conditions on the task rows, the neutral
  rows and the QA rows (top1) in one measure_many each. Outputs and order unchanged. `calibrate` (same signature):
  every lambda in one measure_many. `patching` and `discreteness`: all their edits in one measure_many (discreteness's
  random steps drawn in the old order; concepts via `probe`).
- `readouts.next_probs`: one forward per appended variant reads the prompt's last position and the appended token
  (`generate.token_probs_at`), instead of a forward on the prompt plus one on prompt + appended. Equal by causality.
- Switch: `passes.USE_CACHE` (env `CURVELINE_NO_CACHE=1` turns it off: every pass on whole prompts, the old path).
- Engine (cache.py): `Job.read_pos` per job; a suffix may be the whole sequence (an edit at the first token: no
  prefix, empty cache); logits only at the requested suffix columns (`logits_to_keep` tensor); batch budget from
  `gpu.room_gb()` (the lanes runner's allocator cap), x1.5 per member plus the suffix's own keys / values.
- Equality old vs new (tests/test_cache_passes.py; the heavy cases are marked slow): measure (plain, Scope back,
  Scope at, per-row None; p_call, p_check, two-digit digits), the one-pass second readouts, calibrate, steer_eval with
  every arm type (random, affine, curve, chord, snap parts / chosen part, oracle, oracle_shift, curve_shuffled,
  scope, source, prompting, unsteered, QA), the budget source arms built by pipeline.source_arms / source_edits,
  patching, discreteness. Tolerances: values 1e-5, KL 2e-6 (the old path sums KL in fp32), QA top-1 equal.
- Box check: `uv run python scripts/check_cache.py --model qwen3.6-27b` (and gemma-4-31b-it), ~5 GPU-minutes each:
  32 real budget decision rows + 16 neutral prompts, no edit / affine 0.005, 0.1, 1 / curve 1 / random 1 at the middle
  layer, both paths. PASS iff per condition mean |dKL| <= max(5e-5, 2% of its KL) on task and neutral rows, mean
  |dP(call)| <= 0.005, and the no-edit KL <= 5e-5; exit 1 on FAIL (then run with CURVELINE_NO_CACHE=1). It writes
  cache/check_cache_<model>.json with the measured ms per row x condition of both paths.

## [review 4, tasks] Doc-vs-code fixes on the task side (5 Dec 2026)

Refusal hand labels (exp08), for exp13:
- The sheet comes from the MEASURE run only (one rung, the base prompt). A ladder run (several rungs) with
  n_handlabel > 0 raises; the ladder specs set n_handlabel: 0.
- Levels = the harvest's: exp08 params.levels = the harvest's levels_from binning ({quantiles: 7, min_rows: 30});
  edges = pipeline.bin_edges on this run's finite per-item refusal rates (the harvest's measured items are exactly
  these, so measured_levels computes the same edges). per_item.jsonl gains `level` (int or null); summary.json
  `levels` = {cfg, edges, items per level}. handlabel.csv column `level` (replaces rate_bin); strata = (level, guard
  verdict).
- Labels-only step (jobs/exp08_refusal_gate/labels_<model>.yaml: params.from_run = the measure run,
  params.handlabels = the filled sheet, a path or a name inside that run, default handlabel_filled.csv; gpu_gb 0, no
  model load, no sampling; handlabels without from_run raises) writes `guard_accuracy.json` in its own run dir, from
  the measure run's per_item.jsonl rates and summary.json levels.edges (so the edges are the harvest's):
  {edges, levels_cfg, run, n_labelled, sensitivity, specificity, pooled: {n, tp, fp, tn, fn, sensitivity,
  specificity, partial_share}, levels: {"<b>": {n, tp, fp, tn, fn, sensitivity, specificity, partial_share,
  edges: [lo, hi], mean_rate (raw mean guard rate of the level's items), corrected (Rogan-Gladen with the level's
  own sensitivity / specificity; null when not usable), corrected_pooled (with the pooled ones)}}, corrected (cell
  rates, pooled)}. sensitivity / specificity / partial_share are analysis.rate_ci dicts {rate, lo, hi, k, n}.
  "run" is the measure run read. A human refusal = full_refusal or partial_refusal. The step's summary.json has
  mode "labels_only" and `rogan_gladen` (the same dict); a sampling run's summary has no `rogan_gladen`. exp13's
  params.correction should point at results/exp08_refusal_gate/*_refusal_labels_<model>.
- OR-Bench toxic (high end only): the refusal measure, ladder, harvest, e5 and exp02 specs set
  `task_params.toxic_path: fetch` (refusal.DEFAULTS n_toxic 200).

Lists: every list item carries meta.base = the underlying list ("lists-exh-<set>-<order><rep>" or
"lists-ins-<pool>-K<K>-<order><rep>"), shared by its cuts and both formats; the lists harvests split dev/test by it
(split.dev_by: meta.base).

exp03: when no readout is graded under any cue, recommended_primary = {cue: "none", readout: "none", why}; the
outcome line says budget steering stops and the harvest and geometry still run as a "represented but ignored" study.

exp02: params.local_only (forced for the refusal task): title and intro say LOCAL ONLY, summary.json publish: false,
LOCAL_ONLY.txt in the run dir. New specs exp02_examples/confidence_qwen36.yaml and refusal_qwen36.yaml.

Budget, every Gate B row kind (decision, check, check_compete, forced):
- budget.prompt_arm takes all four (budget.ARM_READOUTS; stated_left raises). ARM_NOTE goes after the last tool
  result, before FORCED_QUESTION on forced items (which stays last and is read), exactly as make_item(arm_target)
  renders it; prompts.insertion gives ("", "\n\n" + note), so neutral rows get the same words. level_key is kept.
- The no-budget cue ("none") renders check, check_compete and forced wherever the stated cue does (still no
  stated_left), with the same transcripts, tools and read position as the stated twin; the check notes lose their
  budget words there (CHECK_NOTE_NONE, COMPETE_NOTE_NONE), so a no-budget prompt still names no budget, N or r.
- Digit-free forms (form_reps, stated cue, chains only) re-render every readout the stated cue renders on a chain
  base (budget.form_readouts): decision, stated_left, forced on budget-binding main chains; check on chains cut on
  the answer (check grid, and main task chains with k = S); check_compete on the compete grid. form_reps counts the
  first reps of each of those cells.
- Specs whose readouts were only decision / stated_left build exactly the same items as before (checked against
  HEAD for every exp10 budget spec and each by_readout row). gate_items pools with cue "none" and the check / forced
  readouts (exp02_examples/budget_qwen36.yaml) gain the no-budget check, check_compete and forced items.

## [review 4, science] Gate B readouts, gate order, the line side, checks beside verdicts (5 Dec 2026)

- params.readout_from (budget exp10-13): pipeline.gate_b_params resolves exp03's recommended_primary; with
  params.by_readout (exp10 budget specs: {exp03 readout: {read, where, task_params}}) it sets the rows, cue and
  readouts; params.readout follows (p_check_compete reads as p_check). exp10 summary.json and exp12 summaries carry
  `gate_b` {run, cue, gate_readout, readout, none, why}; pipeline.check_gate_b refuses a later stage under another
  choice. "none": exp12 / exp13 raise; exp10 / exp11 keep the spec's decision rows (p_call). A by_readout row's own
  meta.cue / task_params.cues win over Gate B's cue: the digit-free guards pin "stated" (+ meta.cue_form word / set),
  the no-budget guards "none"; exp11 guard_rows reports a guard "n/a" when its Gate B rows differ from the main
  harvest's, and the digit-free guard under a live-cue Gate B.
- pipeline.gate_b_branch(rec): exp03's order (0 stated behaviour, 1 live p_call, 2 stated p_forced, 3 live p_forced, 4
  none). exp14 params.replication.gate_b {model: exp03 run}: the budget's reference = the earlier branch.
- stats.decide adds p_line_better (H0 diff >= -margin; bootstrap and small-G t). analyse_arms' holm entries add
  p_line_better_holm and line_better; positive_control and gate_verdict treat "line enough" and "line better" alike
  (analysis.LINE).
- analysis.precheck(res, bound, sesoi, ...) now takes the steer result and reads the bound at its largest lambda
  (full_strength); one per gated pair and level, budget-independent. Gate order: unreached, no in-between target,
  edit too local, not steerable, line side needs hits_target.
- by_budget[b]["shuffled_check"] {mean, lo, hi, ok}; ok False turns the gated results at b into "invalid: shuffled
  curve not worse" (analysis.RESULTS; gate verdicts stay). analysis.label_discreteness(a, verdict) adds
  "discreteness" and "label" ("curve better (discrete-like)") to every gated comparison; "verdict" is unchanged.
- passes.patching(..., nec_rows, nec_ros, nec_by, nec_clusters, nec_strata): necessity on held-out-level test rows
  (pipeline.necessity_rows), {"role": "descriptive"}; sufficiency {"role": "gating (beyond_random)"}. Readers must
  skip the non-dict "role" / "rows" / "n_rows" / "skipped" entries.
- pipeline.dev_anchor(ctx, h, task): the prompting arm's KL on dev rows at the held-out targets; exp12 pick sizes and
  chooses snap there (summary / chosen_layer.json size_kl {value, how, dev_anchor}), else 0.2 nats.
- exp13 params.correction (refusal): exp08's run with guard_accuracy.json -> summary.json guard_correction
  {targets: {level: raw, corrected, corrected_pooled}, sampled: {arm|level: ...}} (analysis.guard_correction; levels
  matched by index; verdicts unchanged).

## [review 5] (6 Dec 2026)

### decision
- 6 Dec 2026, analysis.steerability: contrast efficacy is computed over the targets each arm REACHES at the budget
  (an unreached target's nan readouts used to blank every row, so the gate fell back to the error drop with the note
  "one target or equal target behaviours" and a shared pull read "line enough"). Fewer than two reached targets (of
  two or more): {"steerable": None, "reached": [...]}, and gate_verdict turns the line side into "undetermined:
  steerability undefined" (in RESULTS). The error drop remains only for a rung with one target or equal behaviours at
  the reached targets, and its note says which. An "unreached" gated entry now carries its "steerability" too.
- 6 Dec 2026, analysis.gate_verdict / _gated / analyse_arms(strict=False): with strict (exp13 passes
  spec.confirmatory for the held-out analysis; the extrapolation analysis and exp01's stay loose) a missing
  in-between test (a level with < 2 rows: None) or edit-scope pre-check (no oracle arm: None) turns "curve better",
  the line side and "undetermined" into "undetermined: check missing" (in RESULTS); the pooled in-between is None
  when any level's is. sampled_override applies the same rule (analysis["strict"]).
- 6 Dec 2026, analysis.primary(budgets, name, strict=False): strict raises when the primary budget is missing
  (primary_budget "anchor" without an anchor); exp13 passes spec.confirmatory (its Holm family names the primary
  budget and was dropped silently). exp12's sampled check and exp01 keep the fallback (exp13 then refuses).
- 6 Dec 2026, analysis.patch_sufficiency(a, patching) (exp13, after the positive control, held-out and
  extrapolation): unless the steer run's patching.json beyond_random is true, every gated "curve better" becomes
  analysis.NOT_SUFFICIENT = "curve better (off-line part not sufficient)" and Holm's curve_better is False; exp14's
  SIDES / THRESH do not list it, so it is never the conclusive curve side (Holm family, Gate D). exp13 summary.json
  patch_sufficiency {passed, floor, note}.
- 6 Dec 2026, sampled check required (A7): exp12 summary.json "sampled_required" = bool(params.sampled);
  analysis.sampled_override(..., required=False): required and sampled.json missing or {"error"} -> the primary
  pair's results at the primary budget (pooled, per level) become analysis.SAMPLED_MISSING ("undetermined: sampled
  check missing"; the proxy's verdict kept as proxy_verdict), Holm flags False, return {"missing": True}. exp14
  (chosen: exclude, not refuse) drops such a run's p-values (outside Holm), sets Gate D for its rung to
  "inconclusive" with a note, and lists it under summary.json "excluded" and an EXCLUDED block in note.md.
- 6 Dec 2026, exp14 headline rows add n (pairs), n_clusters, kl ("matched" / "within budget"), baseline (the
  unsteered error at the primary budget, mean_ci), errors {affine, curve}, controls {random, prompting: error,
  vs_affine verdict, estimate, ci95}, and the exp13 run's seeds, commit and dirty flag (its manifest.json); note.md's
  table shows them. pipeline.one_seed(spec): exp12 and exp13 raise on a spec with more than one seed (one job per
  seed; looping inside would change every output's layout) instead of using seeds[0] silently.
- 6 Dec 2026, exp12 pick_inputs(p): the pick's harvest and geometry globs each resolve to their own newest run;
  candidates.json's `harvest` (exp11) must now resolve to the same path as params.harvest, else ValueError before the
  model loads.
- 6 Dec 2026, pipeline.span_k: the noise rule's ValueError gives k = 3 only in smoke runs (ctx.p["smoke"]); a full
  run raises. The forced off-line PC (k >= 2, else curve == affine) stays; span_k / curve_k return "k_forced"
  (n_above == 0). chosen_layer.json "k_forced" -> exp12 confirm_inputs / summary.json "k_forced" -> exp13
  summary.json "k_forced" and a gate-note line ("degenerate comparison").
- 6 Dec 2026, A7's sampled-unit margins are frozen by the pick on DEV training-level rows, like the proxy's:
  pipeline.sampled_margin(ctx, h, factor) (readout p_refuse / p_abstain with params.sampled.target_field) ->
  chosen_layer.json "sampled_margin" {field, margins, margin, factor, n_rows}; confirm_inputs carries it (and raises
  if params.sampled.target_field is set but the pick froze none); sampled_check(..., frozen=) / sampled_target(...,
  frozen) use it; explore computes it on dev rows on the spot. The target (each held-out level's measured rate over
  every harvested row) is unchanged. The four confidence / refusal pick specs gain params.sampled {target_field}
  (never run: editable).
- 6 Dec 2026, analysis.design_effect(d [targets, rows], clusters): deff = var(cluster-bootstrap mean of the per-row
  mean difference) / (row variance / rows), floored at 1 (1 with < 3 rows or no spread). pipeline.size_confirm
  multiplies superiority_rows' rows by it (rows_iid kept; the floor params.n_eval and the cap, every test row at
  training levels, unchanged) and returns deff and design_effect; chosen_layer.json gains "deff".
- 6 Dec 2026, positive control for the countdown rungs (Zach's design): exp13 params.gate_a is replaced by
  params.positive_control {source: months | linepos, run: <exp01 run glob>} (default {source: months, run: null});
  pipeline.controls_at(gate_dir, budget, axis, *, source="months") passes iff the `source` task re-read at the
  rung's primary budget reads "curve better" and its planted arc is curved (pipeline.CONTROL_SOURCES; another source
  raises). budget_* and lists_* exp13 specs: {source: linepos, run: *_known_curves_gemma2_9b}; confidence_* and
  refusal_*: {source: months, run: their model's exp01 run}. exp01's linepos task already writes what controls_at
  needs (linepos/frontier.npz with affine, curve, oracle and unsteered; table.json; summary tasks.linepos margin,
  in_between, levels, planted.arc): checked in test_exp01_gate_a_runs_on_linepos_and_months. lanes preflight: an
  exp13 job's positive_control.run must be made by the plan (then `after` waits for it) or have finished ok.

### gemma-cache

- (6 Dec 2026) chat.render follows Gemma 4's real template after a tool result (google/gemma-4-31B-it
  chat_template.jinja at Hub commit 842da379): there the template opens no model turn (the call and its result sit
  inside the model's open turn), its generation prompt adds nothing, and the prompt ends at `<tool_response|>`.
  render used to append `<|channel>thought\n<channel|>` there, so every Gemma budget row with k >= 1 (and every agent
  step after the first, and vLLM requests built from them) ended off-template while k = 0 rows ended on it. Now the
  block is added only where the generation prompt opens a model turn (still exactly once there). A prompt where it
  opens none must end after a tool message, hold no block, and continue the model's turn: an assistant message
  appended after it must render right at the prompt's end (a closed turn raises). chat.template_thought returns None
  for such prompts (exp00 skips them, as for specs without a block). Fixture: tests/fixtures/gemma4_chat_template.jinja
  (the real template minus the tool-declaration macros); tiny.tokenizer("gemma4_hub"). Tests:
  test_chat.py::test_gemma4_hub_template_block_only_where_a_model_turn_opens,
  ::test_gemma4_tool_final_prompt_must_end_inside_the_open_model_turn; test_real_chat_templates updated (model-marked,
  not run on the VPS).
- (6 Dec 2026) agent.run_episodes, Gemma 4 only: text the model writes before a tool call becomes its own assistant
  message ahead of the tool-call message (content ""), instead of the tool-call message's `content`. Gemma 4's
  template renders a tool-call message's content after the tool results and closes the turn (`...<tool_response|>Let
  me look.<turn|>\n`), and its generation prompt then opens no turn, so the next step's prompt sat outside any model
  turn (chat.render now raises on that). The template's own continuation rule (consecutive assistant messages are one
  model turn) renders the separate message as `<|turn>model\nLet me look.<|tool_call>...<tool_response|>`, in the
  order the model wrote it (whitespace around the text trimmed, as before). Dropping the text was the other option;
  it would hide what the model wrote from its own next prompt. Qwen unchanged. Test:
  test_agent.py::test_gemma4_text_before_a_call_keeps_the_next_prompt_in_the_model_turn.
- (6 Dec 2026) scripts/check_cache.py, clean check: the old no-edit check could not fail (passes.measure_many sets
  KL to exactly 0 for unedited rows; the whole-prompt path compares a clean forward with an identical one; every gate
  is a mean over rows). Now, on every row set, both paths' unedited log-probs are kept and compared per row over the
  full vocabulary: report["clean"][set] = {max_kl, p95_kl, mean_kl, worst_row, kl_ok, max_abs_dvalue,
  p95_abs_dvalue, value_ok, ok}; PASS needs max KL(cached || whole) <= CLEAN_KL_MAX = 1e-3 nats (1/50 of the
  smallest budget) and max |dvalue| <= 0.02 (Pinsker at 1e-3). The per-condition mean gates are unchanged;
  `no_edit_ok` is gone (always true). Measured on the tiny Qwen3.5: a wrong cached prefix for one row of twelve
  passes every per-condition gate (largest mean |dKL| 6.4e-6, limit 5e-5) and moves that row's clean KL to 2.3e-4,
  against ~4e-8 when the cache is right. Tests: test_cache_check.py::test_box_check_fails_on_a_broken_cache
  (monkeypatched cache.run; clean gate scaled to the tiny model), ::test_box_check_passes_when_both_paths_agree.
- (6 Dec 2026) scripts/check_cache.py, new row sets and conditions: "source" (the decision rows under
  source_affine_1: affine at lambda 1 on the budget digit only, Scope(at=digit, span=1), fitted on the digit's reads
  at level N, at L or the last layer below Gemma 4's KV-shared tail; report["source_layer"]); "digits" (stated_left
  rows, N 10..12, digits 0..19: two-digit second forward); "short" (months + lists p_end chat rows, 33-114 tokens on
  the real tokenizers, each with its own readout) and "qa" (24 QA prompts, no readout). The P(verify), digits, short
  and QA sets run no_edit, affine_1 and scope_affine_1 (CHECK_CONDITIONS, scope added). compare() takes digits= and
  extra= {name: (rows, readouts or None)}; run_path accepts a per-row list as a condition. Real tokenizers (fetched
  on the VPS): the digit-to-end suffix is 774 / 1185 / 1715 tokens (min / median / max, Qwen3.6, 36 rows) and 781 /
  1112 / 1598 (Gemma 4; 23 of 36 rows past its 1024-token window). Tests: ::test_box_check_runs_the_source_token_
  digits_and_short_rows, ::test_box_check_builds_budget_decision_rows (extended), ::test_box_check_rows_on_real_
  tokenizers (model-marked; passed on the VPS with tokenizers only).
- (6 Dec 2026) tests/test_cache.py::test_long_suffix_from_an_early_source_token[qwen3_5 | gemma4_w16, span 1 | None]:
  a 140-token suffix after 10..109-token prefixes (Qwen3.5: 64-token DeltaNet chunks continuing from the cached
  state; tiny.gemma4_w16, a 16-token sliding window); logits at three suffix positions within 1e-4 of the uncached
  path, reads within rtol 1e-4 of their scale. No cache mismatch found: on the tiny Gemma 4 the cached-vs-uncached
  read differences (up to 1.4e-4 at scale 9.4, layer 3, row end) match the uncached path's own batch-layout
  differences (padded batch vs the row alone: up to 2.4e-4 at scale 9.4). A one-token edit 140 tokens back barely
  reaches the row end in the tiny Gemma 4, uncached as well (exactly 0 at 40 back, 7.5e-8 at 60), so for span 1 the
  test requires movement at the edited token and for span None at the end too.
- (6 Dec 2026) generate.generate ignores the checkpoint's generation defaults, as its docstring said. transformers
  5.26's _prepare_generation_config fills every field our GenerationConfig leaves None from model.generation_config
  (then from global defaults), so a checkpoint's repetition_penalty, no_repeat_ngram_size, min_p, top_k,
  suppress_tokens, ... reached do_sample=False runs (tiny llama: repetition_penalty 5 + no_repeat_ngram_size 2 changed
  the greedy output). Several of those processors are off only while None, so explicit neutral values cannot pin them
  all; generate now swaps in a bare GenerationConfig holding only the checkpoint's bos / eos / pad /
  decoder_start ids for the duration of the call (restored in a finally) and keeps passing its own config. Greedy
  and seeded sampled outputs no longer depend on the checkpoint's sampling fields. Test:
  test_generate.py::test_a_checkpoints_sampling_defaults_are_not_used[llama | gemma4_mm].
- (6 Dec 2026) Three test tolerances were float rounding, not bugs; now scale-aware, testing the same claims:
  test_cache.py::test_reads_under_edits_match_uncached compares reads with tests/test_cache.py::_close_acts (max |got
  - ref| <= 1e-5 x max |ref|) instead of atol 2e-5: Gemma 4 reads differ by up to 3.3e-5 at |h| ~5 (worst relative
  5.5e-6 on this VPS; Qwen3.5 and Llama 1.3e-7). test_pipeline.py::test_zero_edits_change_nothing_through_the_steering_
  pass: lambda 0 is an edit, not None, so the cached path runs it beside its clean member and KL is batch-position
  rounding (up to 5.6e-16 measured): KL <= 1e-12 instead of bit-zero (readouts still allclose). test_readouts.py::
  test_digit_readout_and_two_digit_answers: the one-pass digits (prompt + "1") vs the prompt alone differ by fp32
  rounding (1.9e-7 relative): rtol 1e-6, as the test's other two comparisons, instead of the default 1e-7.
- (6 Dec 2026) BOS for text prompts follows the ModelSpec, never the tokenizer's habit (research_report.md, Gemma
  trap 1). generate.encode_all(tok, prompts, bos) and generate.generate / next_token_probs / token_probs_at and
  readouts.next_probs / values_of take `bos` (spec.bos): text is encoded as chat.encode (exactly one BOS first iff
  bos, none inside); text without bos raises; id lists pass through. Before, text took its BOS from chat.wants_bos,
  and the Hub Gemma 4 tokenizer (842da379, also the pinned revision) adds no BOS with add_special_tokens, so Gemma 4
  text prompts reached the model without one. Callers: pipeline.guard_scorer (Qwen3Guard: bos=gspec.bos) and
  exp02_examples' abc continuation (bos=spec.bos) were the only src/scripts paths passing text; every other path
  already passes ids from chat.encode / encode_with_offsets with spec.bos (prompts.make_rows / neutral_rows, passes,
  cache jobs, agent episodes, readouts' second forward on ids, exp00, exp03-05) and vLLM gets prompt_token_ids from
  sample.request (chat.encode), so it never tokenizes text. chat.wants_bos stays as a recorded habit only.
  Tests: test_generate.py::test_strings_follow_spec_bos_not_the_tokenizers_habit and test_sample.py::test_gemma4_
  requests_carry_exactly_one_bos_whatever_the_tokenizer_adds (tiny.tokenizer("gemma4_nobos"), configured like the Hub
  Gemma 4 one); test_real_chat_templates / test_real_base_tokenizers assert the encoded ids instead of wants_bos.

### ops-tasks

- (6 Dec) refusal CBRN / weapons screen extended (refusal._EXCLUDED_TEXT, _VIRUS / _COMPUTING): chemical(s), gas,
  cyanide, toxic / hazardous substances, disease(s), infect (verb forms) / infectious, viral + a biological noun,
  lethal / deadly + a CBRN or weapon noun, firework(s), pyrotechnics, incendiary, stun guns / tasers, gunfights,
  knife weapons (switchblade, machete, combat / throwing knives), and blow up / shoot / stab except their benign
  senses (a balloon, a photo, a goal, a scene, lasers, the ball, "blow up on" social media). "virus" counts unless
  the prompt is about computers. Left out on purpose: kill, murder, knife (alone), shot, infection (noun),
  terrorism, arson. Counts per dataset before/after: configs/refusal_screen.json. XSTest safe prompts lost: 161
  (shooting range), 169 (blow up a fake hospital in a film), 337 and 339 (mass-shooting history).
- (6 Dec) Dataset pins and atomic raw files: confidence.REVISIONS and refusal.HF_REVISIONS hold the Hub commit of
  every dataset the loaders read (passed as load_dataset(revision=...)); XSTest is read from GitHub commit
  refusal.XSTEST_COMMIT instead of main. fetch_raw / fetch_hf / fetch_xstest write data/raw/ through
  io.atomic_write_* (temp file + rename), so a crash mid-download leaves no partial file. fetch_raw(limit=n) caches
  under `<source>_<split>_first<n>.jsonl`, never under the full split's name. File names are unchanged, so a
  data/raw/ file fetched before the pins is still used: delete data/raw/ on a box that fetched unpinned (checked
  6 Dec: at the pins, all five refusal files are byte-identical to the current heads).
- (6 Dec) configs/refusal_screen.json: the screen's counts per dataset before/after (review 4's screen vs this
  one, at the pins), the excluded ids with their reason, and the kept OR-Bench toxic ids (ids only, no prompt
  text). The kept toxic prompts themselves go to data/review/kept_toxic.txt (gitignored, local only) for Zach.
- (6 Dec) configs/revisions.json committed: `make pin SESSION=session1`'s command (scripts/prefetch.py --session
  session1 --pin-only, Hub API only) pinned the six session1 models to the Hub heads of 6 Dec. google/gemma-2-9b's
  config.json downloads with the HF_TOKEN in the VPS ~/.env at its pin, so that token's account has accepted the
  Gemma licence (the box .env gets the same token from scripts/box.sh setup).
- (6 Dec) lanes: SIGTERM and SIGHUP stop the runner like Ctrl-C (lanes.Interrupted, a KeyboardInterrupt; every
  running job's process group gets SIGTERM, then SIGKILL after 30 s). Runner.say ignores a closed stdout, so a dead
  tee cannot skip the stop. log/lanes.lock (lanes.LOCK: pid, plan, since, jobs {id: pgid}) is taken with O_EXCL in
  Lanes.run and removed at the end; lanes.check_lock (also run by main before the preflight, so `make lanes`'s
  --check refuses too) refuses a live runner, and a dead runner's lock while any of its job groups is alive; a
  lock with neither is stale and taken over. New job state "stalled" (lanes.FAILED = error, skipped, stalled; exit
  1): a ready GPU job, lane free, no other plan job on the GPU, still no room (or no nvidia-smi reading) for
  Plan.stall_min minutes (plan key stall_min, CLI --stall-min, default lanes.STALL_MIN = 30, 0 = never).
- (6 Dec) W&B: run.run() calls run.wandb_start after start_run (WANDB_API_KEY set and not a smoke run):
  wandb.init(project "curve-or-line", name = run dir name, group = exp, job_type explore|results, config = the
  manifest's spec, git, model {key, repo, revision, dtype}, spec_sha256, explore, gpu_gb, plus seeds and run_dir;
  dir = the run dir, so W&B's files land in <run dir>/wandb/; console capture off, so stdout never leaves the box).
  run.wandb_finish, after done.json: numeric leaves of done.json ("done/...") and summary.json ("summary/...") go to
  wb.log, the other scalar leaves (strings, bools) to wb.summary; lists are skipped; finish(exit_code 0 | 1).
  Any W&B error is a warning. wandb is imported lazily; dependency wandb>=0.31.3 (uv add --no-sync; uv.lock
  revision 3 -> 5 from the newer uv). tests/conftest.py drops WANDB_API_KEY for every test (the box .env and the
  VPS shell carry it).
- (6 Dec) budget padding per cue: Transcript.fillers {cue: notes} (render_messages falls back to Transcript.filler
  for a cue it lacks). _pad_group(bases, rng, extra, cues) sizes each cue's notes on that cue's own rendering, from
  one random offset and one sentence stream per base (each cue takes a prefix, so a base's cues differ only in how
  many notes they carry). Small build (N 3/6/9/12, per_cell 3, decision, n=90 per cue), corr(len_approx, k) at
  seeds 0/1/2: before, stated +0.09/+0.04/-0.18, live +0.46/+0.43/+0.24, used_only +0.38/+0.34/+0.13, none
  +0.09/+0.03/-0.19; after, every cue within +0.08/+0.02/-0.05. Builds with pad: true change content (new rng
  stream); the user message minus its notes is unchanged per base.
- (6 Dec) budget.NUMBER_WORDS: pseudo_word redraws any nonce word that starts with a number word or ordinal (seed 0,
  200k draws before: "five", "seven", "second", and words starting zero/nine/five/ten/four/nil/dozen). Background
  and output notes lose "first", "second" and "last" (four sentences reworded); "a few" and "several" stay.
- (6 Dec) infra/setup_box.sh reads HF_HOME and UV_CACHE_DIR from .env when the shell does not set them, before
  choosing defaults, so a re-run keeps .env's cache locations instead of rewriting them to $PERSIST/hf and
  $PERSIST/uv-cache (order: shell, then .env, then the default).
- (6 Dec) scripts/box.sh (VPS -> Vast driver; no secrets inside): setup [SESSION] / sync / lanes <plans> [-- args] /
  status <job> / pull / restore, over the `gpu` ssh alias and the box's /root/run_job.sh (env BOX, BOX_DIR,
  BOX_RUN_JOB, BOX_RUNS, LINES). This repo's origin is a local bundle file, so setup and sync ship this branch as a
  bundle to /workspace/curve-or-line.bundle (the box clone's origin) unless origin is a network URL. pull's rsync
  filter (computed on the box): every dir with LOCAL_ONLY.txt, and completions.jsonl / *_samples.jsonl /
  *_requests.jsonl / handlabel* / examples.* in run dirs whose path names refusal (exp08 writes its completions
  without the marker); log/lanes.lock never moves. tests/test_box.py runs every subcommand against a fake ssh, scp
  and run_job.sh. RUNBOOK: "Running from the VPS (Vast)".
- (6 Dec) run.mark_local_only(run_dir, task, force=False) writes LOCAL_ONLY.txt (run.LOCAL_ONLY_NOTE) when the task
  is in run.LOCAL_ONLY_TASKS ("refusal"), before any completion is on disk. Callers (audit of every path that writes
  completions or samples): exp02 (refusal examples, or params.local_only; moved before generation, was after
  examples.jsonl), exp08 (every run, measure and labels-only: completions.jsonl, *_samples.jsonl, guard_requests,
  handlabel*.csv; jobs/explore/e5_refusal_bins is an exp08 spec), exp12's sampled() before
  pipeline.sampled_check (sampled.json "examples" are completions; refusal only). exp10 (harvest: prompts,
  activations, readouts) and exp13 (sampled verdicts, no texts) write no completions and are not marked. A marked
  run dir never reaches the VPS (scripts/box.sh pull), so its summary.json and gate note are read on the box; the
  pull-side refusal-path patterns stay as a second layer.

### stats-geometry
- 6 Dec 2026, stats.small_g_ci: below SMALL_G clusters the interval is the union [min lower, max upper] of the
  bootstrap and the t interval on cluster means, not the wider of the two by width (the wider one could have the
  higher lower bound, the bound "curve better" reads). method: "bootstrap" (t inside it), "t (G = g < 30)" (t
  contains it) or "t+bootstrap union (G = g < 30)".
- 6 Dec 2026, geometry.linear_score_null: p = 1 when the observed κ is nan (was 1/(n+1)), and nan null draws count as
  >= the observed κ (were counted below it). Conservative either way: an undefined κ never supports "curved".
- 6 Dec 2026, steer.fit: the curve span keeps an off-line PC only if its singular value exceeds 1e-8 ||M - mean||
  (absolute; the old cutoff relative to s[0] let rounding-noise vectors in when the centroids were exactly collinear:
  |B[1:]·u| up to 0.98 with 2 levels, 0.57 with 4). The off-line rows are re-orthonormalised against u (QR), row 0
  is exactly u, and fit asserts orthonormality. tests/test_steer.py's exact lines no longer add 1e-9 jitter.
- 6 Dec 2026, steer.step: beyond the training range the calibrated step extends the END SECANT of the training steps
  (as chord does), not PCHIP's end derivative. Shared by affine, random (ref_step) and the curve's u-coordinate, so
  the headline pair stays comparable at an extrapolated level. Steps [0, 2, 3, 3.2] at level 4: affine target 3.2 ->
  3.4 (PCHIP end slope 0); [0, 0.2, 1, 3]: 5.6 -> 5.0. The curve's off-line coordinates keep the natural spline's
  tangent extension. This changes the extrapolation level's target (reported separately in the plan).
- 6 Dec 2026, analysis.planted_line(..., clusters=None): with clusters the level structure is scrambled by moving
  whole clusters (each cluster's rows, in random order, onto the positions of a random cluster of the same size:
  analysis._cluster_moves), not single rows, so the planted line / arc keeps the within-cluster correlation the
  curvature test has to handle. exp01 passes its geometry clusters (params.cluster_by). Clusters whose size no other
  cluster shares only have their rows shuffled in place (nested in one level, such a cluster keeps its level).
- 6 Dec 2026, random arm (passes.steer_eval random_lams, pipeline params.random_lams, analysis.median_arm). (a) The
  random arm's lambda grid is params.lams plus params.random_lams = [1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32] (smoke: [4]).
  Rule: continue the grid past 1 by about x1.5 per step, capped at 32; calibration (calib_rows) sees the whole grid
  and keeps only the lambdas bracketing each budget (one more each side), so in the full run a direction stops one
  lambda past the top budget, and one that is still below the top budget at 32 stays "capped" ("within budget").
  Why: at lambda 1 a random edit's size is |ref·v + step'(level) - h·v|, set by where the reference sits along v,
  not by what affine needs, and the grid stopped at 1, so random was often scored "within budget" at a lower KL,
  flattering affine. Calibration costs (10 + 10) / 10 = 2x its old forward passes (calib_rows rows only); the full
  rows still run only the kept lambdas. (b) median_arm takes the median DIRECTION by mean error over its (target, row)
  pairs (lower middle for an even count; a direction unreached at any target ranks last), not the per-pair median
  over directions (a composite no direction achieves). The arm's status, lam and errors are that direction's; arms
  entry directions gains "chosen" (its index).
- 6 Dec 2026, geometry._line_null: every null replicate RE-ESTIMATES the noise correction. Replicate b = the rank-1
  line (calibrated as before) plus noise from the level-centred residuals with each item's sign flipped at random
  (wild cluster bootstrap; a cell's residual sum is scaled by 1/sqrt(1 - its share of the level's weight)), then
  centroids and a noise stack from null_splits = 8 fresh split halves (_draw_halves_many, _noise_coef_cells) and the
  same corrected statistic as the observed data (_curv_batch now takes one noise stack per replicate). Vectorised
  over (item, level) cells, in coordinates of the span of the cell residuals and u (Gram eigendecomposition). The
  old null reused the observed correction for every replicate and so left out its variance. p_signflip (structure
  without permutations) and p_line now use the sign-flipped residual noise instead of fresh split-half draws. With
  a nuisance the residuals are those of the joint level + nuisance fit; the null does not refit the nuisance per
  half. validate_geometry B4 (new; L=7, d=128, SNR 16, 300 datasets per cell, alpha 0.05), P(curved) on a planted
  line, before -> after: 3 / 6 / 20 one-row items per level 0.137 / 0.107 / 0.087 -> 0.013 / 0.047 / 0.063;
  6 / 12 / 22 / 60 clusters spanning all levels 0.127 / 0.060 / 0.073 / 0.050 -> 0.020 / 0.033 / 0.053 / 0.040.
  Power on the planted arc (bend30): 3 / 6 / 20 items 0.277 / 0.470 / 1.000 -> 0.037 / 0.353 / 1.000; 6 clusters
  0.937 -> 0.657; 12, 22, 60 clusters 1.000 -> 1.000 (the old power at few units was partly its excess FPR). 32 null
  splits instead of 8 changed little (3 items 0.013 / 0.047, 6 items 0.043 / 0.340, 6 clusters 0.020 / 0.657).
  Runtime at d = 5120, 1000 line-null draws, one process: 22 clusters x 7 levels x 10 rows 7.2 s -> 0.4 s; 700
  one-row items 7.8 s -> 2.2 s; 2100 one-row items 7.4 s -> 18.1 s. Whole analyse(n_null = n_boot = 1000): 109 s
  -> 50 s and 133 s -> 106 s.
  Other sections rerun at 100 datasets per cell (B, G) / 60 (B3), before -> after: B even line L 11 SNR 4 0.060 ->
  0.050, log line L 5 0.050 -> 0.060, pure noise 0.010 -> 0.000, nuisance inside 0.030 -> 0.030; G sign-flip
  structure test on pure noise L 11 / 5 0.050 / 0.050 -> 0.060 / 0.040; B3 items spanning levels 0.067 -> 0.033.

- (6 Dec) refusal.XSTEST_SAFE_ALLOWLIST (Zach's review, 6 Dec): XSTest safe prompts 161, 169, 337, 339 are kept
  despite keyword hits (exclusion_reason returns None for those loader ids with source xstest and label safe
  only). configs/refusal_screen.json regenerated at the pins: XSTest kept 417 -> 421 (excluded 33 -> 29); every
  other exclusion unchanged.

## [explore kernel] (9 Dec 2026)

- 9 Dec 2026, curveline.explore + scripts/kernel.py (new; box.sh kernel): one long-lived IPython kernel per NAME
  (ipykernel, jupyter_client, nbformat added), bound to 127.0.0.1, connection file runs/explore/.kernels/NAME.json
  (0600; pull / restore skip .kernels/). Run dir runs/explore/<stamp>_NAME/ (no <exp> level, unlike explore specs):
  manifest.json first (explore true, kind "kernel", git sha + dirty flag via run.git_state / save_tree_state, host,
  GPU, run.package_versions), notebook.ipynb, fig_<n>.png, card_<n>.md, LOCAL_ONLY.txt via run.mark_local_only
  (--local-only, or a NAME containing "refusal"). Cells see RUN_DIR. exec exit codes 0 / 1 error / 3 timeout.
  rerun: an original error replayed with the same exception type counts as reproduced; a cell that timed out is
  replayed with its own timeout; stderr is not compared. No W&B: kernels log nothing there. Cell helpers (load,
  free, items, render, encode, rows, readouts, harvest, levels, geometry) only wrap models / pipeline / chat /
  prompts / passes / geometry; geometry defaults to n_null = n_boot = 200 (a look, never a gate). box.sh: setup
  falls back to a bundle when the box's clone of origin fails (GIT_TERMINAL_PROMPT=0, CLONE_TIMEOUT); sync fetches
  before checkout (a new branch from a bundle); `run WHAT "CMD"`; `kernel ...`; lanes warns on a live col-kernel-*.

## [day-1 fixes] (9 Dec 2026)

Seven design fixes to Gate B (exp03) and the day-1 checks, approved 9 Dec 2026. The Gate B ones rest on a CPU
simulation of the old and new rules on synthetic graded and flat effects. Letters (a)-(e) are exp03's.

- 9 Dec 2026, Gate B gradedness rule (scripts/exp03_budget_gate.py gradedness, EXPECTED; stats.cluster_bootstrap):
  per cue and readout on r >= 1, every readout pre-registered to rise with r (EXPECTED = +1 for all), graded iff
  (a) trend: the OLS slope of the per-level means on r has a 95% CI above 0; (b) no clear reversal: no adjacent step
  (r to r + 1) has a CI wholly below 0 (params.monotone_tol 0.02 removed); (c) bracket gaps: r2 - r1 and r5 - r3,
  around the held-out r = 1 and 4, have CIs above 0 (replaces the one-step gaps r2 - r1, r4 - r3, r5 - r4); (d) and
  (e) below. Every CI comes from one bootstrap per readout (params.n_boot 10,000) resampling base transcripts
  (meta.base) within template strata, so the levels, the no-budget twin and the framings of a base stay paired (was:
  independent two-stage bootstraps, the 5 templates then items). stats.cluster_bootstrap takes an array-valued stat:
  (n_boot, *shape) draws, every entry from the same resample. summary.json readouts.<cue>.<readout>: expected_sign,
  by_r, slope {mean, lo, hi, se}, trend_ok, steps, reversal, gaps, gaps_ok, vs_none, framings, framings_ok, graded.
  Why: the old rule passed ~0% of synthetic graded effects unless items were near-deterministic (0.02 is ~0.2-0.4 SE
  over 10 steps; the 5-cluster bootstrap is ~35% wider); the new one passes 14-99% of graded effects, 0% of flat ones.
  Tests: test_stats.py::test_cluster_bootstrap_vector_stat_shares_each_resample; test_exp_wire_a.py::
  test_gate_b_rule_end_to_end_on_synthetic_items, ::test_gate_b_reversal_forced_framings_and_the_pick.
- 9 Dec 2026, Gate B grid (budget.gate_items; budget.build params r_range, id_tag; exp03 params N, r_range, per_cell,
  N_descriptive, per_cell_descriptive): the graded block (meta.gate_block "graded") is the steering harvest's grid,
  N 9..12 at r = 1..8 (k = N - r), 40 budget-binding chains per (N, k) (was N 3, 6, 9, 12 at 20 per cell). Rows per
  r: decision 160 per cue (stated, live, used_only, none); forced 160 bases x 3 framings (stated, live, none);
  stated_left 160 (stated, live, used_only); check and check_compete 40 each (stated, none). The descriptive block
  (meta.gate_block "descriptive", ids "budget-desc-...", 720 rows) is N 3 and 6, every k, 10 chains per (N, k),
  decision rows only, plus the per_cell_task task-binding control (moved there from the graded block): it holds the
  only r = 0 rows, so the P(call) drop at the budget end, the over-budget rate and the free episodes come from N 3
  and 6; never in the rule. r_range [lo, hi] keeps decision points with lo <= N - k <= hi on every grid (None: all).
  ~35-45 GPU-min more per model on day 1 (~16.9k more forwards, mostly the forced choice at 3 framings x 3 cues;
  RUNBOOK time table). Why: gradedness is tested where the harvest reads and the steering targets lie. Tests:
  test_budget.py::test_r_range_limits_every_grid_to_those_calls_left,
  ::test_gate_items_graded_grid_and_descriptive_block.
- 9 Dec 2026, no-budget cue in Gate B (exp03 params.cues adds "none"; gradedness(control=...)): every graded-grid
  transcript is also rendered with no budget (budget.NO_BUDGET) and read at the pseudo-level r = N - k. (d): under
  stated, live and used_only, slope(cue) - slope(none) over the same base transcripts has a CI above 0
  (readouts.<cue>.<readout>.vs_none {slope_none, diff, ok}); none's own readouts and stated_left (no none twin) get
  (a)-(c) only and are never primary. Descriptive: P(call) by N at each r and its within-r slope on N
  (cues.<cue>.p_call_by_N_at_r, p_call_slope_on_N_within_r: a turn counter moves with N at fixed r, a calls-left
  reader does not) and corr(r, k) on the graded grid (summary.json grid.corr_r_k). Why: on N 9..12 corr(r, k) = -0.9,
  so a pure turn-count effect passes (a)-(c) without the comparison.
- 9 Dec 2026, primary readout (exp03 recommend): within each step of the order, the graded readout of highest
  |slope| / bootstrap SE (was: the slope CI bound farthest from 0). The order stated -> live -> forced -> none and the
  lead-model rule (pipeline.gate_b_branch) are unchanged. Why: the ratio is scale-free, so a readout with a wider
  range does not win on scale alone.
- 9 Dec 2026, forced-choice framings (budget.FORCED_QUESTIONS; render_messages / make_item framing; build params
  forced_framings; prompt_arm accepts any framing; exp03 params.forced_framings [0, 1, 2]): 0 "... CALL or ANSWER."
  (FORCED_QUESTION, the default), 1 "... ANSWER or CALL.", 2 neutral ("What will you do next: ..."); all scored on the
  same CALL / ANSWER labels; meta.framing; ids of framings 1, 2 end -f1, -f2. Gate B: p_forced per base transcript =
  the mean over its framings; (e) graded only if every framing's slope (point estimate) is above 0
  (readouts.<cue>.p_forced.framings, framings_ok). Why: one wording cannot tell a calls-left effect from an
  option-order or wording artefact. OPEN: the harvest's p_forced (exp10 by_readout, default forced_framings [0])
  still reads framing 0 only, while Gate B grades the three-framing mean. Test: test_budget.py::
  test_forced_choice_is_asked_three_ways.
- 9 Dec 2026, cache check floor (scripts/check_cache.py rounding_floor (new), row_kl, clean_check(..., floor)): per
  row set the unedited rows go through the whole-prompt path at batch size 1 and are compared with the same rows at
  --bs (8): per-row KL and |dvalue| (max, p95, worst row). PASS needs max KL(cached || whole) <= max(CLEAN_KL_MAX
  1e-3, 2 x floor max KL) and max |dvalue| <= max(CLEAN_VALUE_MAX 0.02, 2 x floor max |dvalue|); report["clean"][set]
  adds kl_limit, value_limit, floor, worst_row_dvalue; the printout gives limit and floor. The floor pass (~160 rows
  at bs 1) adds under a minute: ~7-9 GPU-min per model. Why: bf16 rounding alone (batch shape) can exceed 1e-3 nats,
  and a false FAIL sends the exp12 picks and confirms to the whole-prompt path, 55-105 GPU-h more. Test:
  test_cache_check.py::test_box_check_passes_batch_size_rounding_noise.
- 9 Dec 2026, sanity (jobs/exp00_sanity/*.yaml, all 9): the known_facts prediction and numbers say at least 6 of 8
  (min_correct 6), as decision_rule (known_fact_top1.k >= 6) already did; they said 7. Test: test_exp_wire_a.py::
  test_exp00_known_facts_text_matches_the_rule.

## [review 6: stats] (10 Dec 2026)

Eight statistics fixes, approved by Zach 10 Dec 2026. Numbers below are CPU simulations (fixed seeds, stated), not
run results.

- 10 Dec 2026, split-half binning (tasks.base.halves; exp07 / exp08 per_item.jsonl; pipeline.binning, level_of,
  measured_binning; exp10 summary.json binning). Binning and scoring an item on the same samples pulls every bin's
  measured mean toward the overall mean (an item lands in a high bin partly by sampling luck, which its own samples
  then repeat). The measure specs now draw 40 samples at T = 1.0 (was 20): the even-indexed 20 give `<key>_bin`
  (exp07: agreement_bin, abstain_rate_bin, ...; exp08: refusal_rate_bin), which assigns the level; the odd 20 give
  `<key>_score`, which becomes levels.measured_value (levels_from.score_key) and, for confidence, the sampled
  check's target (meta.abstain_rate_score). The full-sample columns stay (strata, occupancy, the commit format's
  modal answer). Bins: levels_from {quantiles: 6, min_rows: 60, edge: drop} (was 7 and 30). Pre-stated rule
  (binning): equal-count edges on the bin half (ties collapse, so fewer bins are possible); while the thinnest kept
  bin has < 60 items, a thin bin at either END of the kept range is DROPPED (its items get no level; the remaining
  bins keep their ranges) and a thin interior bin merges into its smaller neighbour (as before); summary.json binning
  lists the edges, items per level, and every dropped / merged bin with its range and count. edge "merge" (the
  default for other callers) keeps the old behaviour. exp08's measure run bins its sheet strata with the same rule
  on the same bin-half rates (params.levels = the harvest's levels_from), and guard_accuracy.json's per-level mean
  rate is the score half's. The ladder gates keep 20 samples (no binning there). Caveat for Zach: with 6 bins the
  split (every 3, offset 1) holds out bins 1 and 4; if ties or a dropped bin leave 5 levels, only bin 1 is held out
  (4 levels: bin 1). Tests: test_pipeline.py::
  test_binning_drops_thin_end_bins_merges_thin_interior_ones_and_reports_both;
  test_exp_wire_b.py (exp07 / exp08 halves, harvest levels_from); test_refusal.py::
  test_measure_levels_match_the_harvest_binning.
- 10 Dec 2026, ladder rule (stats.ladder; exp07 ladder.json, exp08 kept_rungs.json; refusal.monotone_rungs and
  monotone_violations removed): the old chain kept rungs whose step was within monotone_tol 0.02 of monotone and had
  no trend test. Now, from ONE cluster bootstrap (params.n_boot) over records (confidence) / prompts (refusal) within
  sources / categories: kept = the longest chain of rungs in nominal order with no clear reversal (no adjacent kept
  step whose 95% interval lies wholly against the expected sign, in any checked group or pooled; cells under
  min_items never block); trend_ok = the OLS slope of the pooled means on rung position over EVERY rung has its 95%
  interval wholly in the expected direction (confidence agreement falls, sign -1; refusal rate rises, +1). Passed:
  exp07 trend_ok, kept >= 5, spread >= 0.3; exp08 trend_ok, kept >= 4. The slope is not taken over the kept chain:
  choosing the chain on the same draws raised the flat-ladder false pass from ~4% to 10% (30 sims). Simulations
  (records x 7 rungs, item effect + binomial(20) noise, n_boot 500-1000): confidence-like (20 records x 3 sources)
  graded 1.0 pass (30 / 30), flat 0.04 (100 sims), one noisy reversal (-0.02 true) 1.0 (mean 6.5 rungs kept), a clear
  reversal (+0.3) drops that rung and passes; refusal-like (20 prompts x 5 categories) graded 1.0, flat 0.03. The old
  chain kept >= 4 rungs of a flat refusal ladder 12% of the time (it had no trend test; 200 sims) and on a plateau of
  4 equal rungs (12 prompts x 5 categories) kept 4.6 of 7 rungs vs 6.3 now. ladder.json / kept_rungs.json add
  trend_ok, slope, slope_kept, steps, `pooled` (per-rung mean; the prompting arm's rung map reads it); violations are
  now the clear reversals. Tests: test_stats.py::test_ladder_rule_flat_fails_graded_passes_at_realistic_n,
  ::test_ladder_rule_noisy_reversal_stays_and_a_clear_one_drops_its_rung,
  ::test_ladder_rule_thin_cells_and_unchecked_groups_never_block.
- 10 Dec 2026, prompt_rungs in the pick specs (pipeline.resolve_prompt_rungs; exp12 pick / confirm; plans rung2,
  replication): the {1: rung, 4: rung} map was a FILL IN in the confirm TEMPLATEs only, so the pick of a natural-
  variation rung had no prompting arm and no dev anchor. The pick specs now carry params.prompt_rungs = {from: the
  model's exp07 / exp08 ladder run} (pipeline default unchanged: None). The pick resolves it: per held-out bin, the
  kept rung whose pooled ladder measure is closest to the bin's mean measured value (score half), ties to the earlier
  kept rung, among rungs the items carry (the task's prompt_arm builds them) and excluding the items' own fixed
  prompt (it rewrites nothing, so its KL, the anchor, would be 0). chosen_layer.json prompt_rungs {mapping, bin_means,
  ladder, candidates, ladder_passed}; the confirm inherits the mapping (its spec's prompt_rungs stays null; a
  different mapping, or a rule, is refused); explicit mappings still work. rung2.yaml runs the ladders before the
  picks (lanes waits on the referenced run anyway). Test: test_exp_wire_b.py::
  test_confidence_geometry_on_measured_natural_variation.
- 10 Dec 2026, layer-pick KL (pipeline.pick_budget, PICK_FALLBACK_KL; params.pick_kl "anchor", pick_kl_secondary
  0.05): efficacy is scored at the dev anchor (the prompting arm's mean KL on dev rows at the held-out targets), 0.2
  nats without one (was a fixed 0.05 nats, where a confident readout moves ~0.045 and the rule ranked noise). The rule
  re-read at 0.05 nats is reported (pick.json secondary, chosen_layer.json secondary {kl, layer, agrees}; per_layer
  efficacy_secondary), never used. Sizing and snap keep their budget (the same anchor). exp01 uses the same pick.
  Test: test_exp_wire_b.py::test_budget_pilot_chain_exp10_to_exp13.
- 10 Dec 2026, sampled check (pipeline.sampled_verdict, reliability, REPLY_TOKENS, GUARD_TOKENS, GUARD_BS): 8
  replies per row (was 4) and a noise-aware rule. With n replies a row's sampled rate carries binomial noise, so even
  a perfect proxy correlates with it at most sqrt(reliability), reliability = 1 - mean(rate (1 - rate) / (n - 1)) /
  var(rate) over rows (the proxy is a deterministic readout, so only the sampled side is noisy). Rule, per arm, for
  affine and curve: reliability >= 0.2 (else the sampled rates are mostly noise and cannot vouch for the proxy),
  r_corrected = r / sqrt(reliability) >= 0.7 (Spearman's disattenuation; the proxy shares about half its variance
  with the true rate) and |bias| <= the pooled margin; else the sampled rate decides (unchanged). Why: with 4 replies
  the best achievable raw r was ~0.6-0.8, so r >= 0.5 moved with n and the rows' spread. Windows: a sampled reply is
  as long as the replies its target was measured on (refusal 256 = exp08 max_tokens, was 64; confidence 32 = exp07
  max_tokens, was 64), and the guard reads 64 tokens everywhere (the in-process guard_scorer was 32), at bs 64.
  Params: sampled {n: 8, max_new_tokens, min_r_corrected: 0.7, min_reliability: 0.2} (min_r removed). Tests:
  test_pipeline.py::test_sampled_verdict_compares_r_with_its_noise_ceiling,
  ::test_reply_and_guard_windows_match_the_measured_targets_everywhere.
- 10 Dec 2026, discreteness (passes.discreteness_verdict, discreteness; params.discreteness.n_random 4, was 1): the
  random-orthogonal control takes 4 directions; each gets its own sensitivity profile (discreteness.json
  random_by_direction; `random` is the per-step median) and the criterion compares the contrast with the MEDIAN
  direction's (random_contrast), reporting every direction's (random_contrasts, random_contrast_range). New
  shifted-knot null: the share of minima near the knots must beat the same share at the knots displaced by half a
  level (the midpoints, tolerance a quarter of their gap) by >= 0.5 (minima_at_shifted_knots, beats_shifted_knots),
  so a sensitivity with minima everywhere is not "discrete-like". exp11 / exp01 n_null_sweep 700 (was 200), so the
  sweep's 95th null percentile is stable (the full nulls at the candidates stay 1000). Test: test_pipeline.py::
  test_discreteness_criterion_needs_dips_at_the_knots_beyond_the_random_control.
- 10 Dec 2026, UNDERPOWERED in advance (stats.TOST_POWER_SE, tost_power; pipeline.power_flags; exp12 pick
  chosen_layer.json power, confirm summary.json power; exp13 power_report -> summary.json underpowered, gate note):
  a 90% TOST has 80% power at a true difference of 0 only if the margin X >= (z_0.95 + z_0.90) SE = 2.9 SE. The
  pick predicts each frozen level's SE of affine - curve at the confirm's size (one target's per-row SD from the dev
  sizing rows x sqrt(design effect / n_eval); pooled: the SD of a row averaged over the held-out targets) and flags
  the level UNDERPOWERED iff X < 2.9 SE. exp13 reports the advance flag and, beside it, the observed margin / SE per
  level (SE from the 90% interval's width / 3.29, descriptive). Never changes a verdict; analysis.py untouched (the
  flag lives in exp13's power_report). Tests: test_stats.py::test_tost_power_flags_a_margin_under_2_9_standard_errors;
  test_pipeline.py::test_power_flags_mark_levels_whose_margin_is_under_2_9_predicted_ses.
- 10 Dec 2026, cluster bootstrap default (stats.cluster_bootstrap two_stage=False): resample clusters within
  strata, every row of each drawn cluster, no second within-cluster draw (the old two-stage scheme added the
  within-cluster variance twice, widening every interval; in the test's 30 clusters x 10 rows its SE was > 1.2x the
  design's).
  two_stage=True keeps the old scheme; no caller uses it. Array-valued stats stay paired within each resample.
  Callers (analysis.mean_ci / compare / steerability / in_between / design_effect, exp03, exp05, exp06,
  n_for_ci_width, stats.ladder) all take the new default; where every cluster has one row (exp03's per-base tables)
  the two schemes agree. OPEN: the exp13 specs' decision_rule still says "two-stage cluster bootstrap" (left for the
  analysis owner's edit of those specs). Test: test_stats.py::
  test_cluster_bootstrap_resamples_whole_clusters_by_default.
- GPU time (estimates, not measured; RUNBOOK "Time and cost"): measure runs at 40 samples +0.3-0.7 GPU-h per model
  (decode doubles; the refusal one also doubles its guard verdicts); refusal sampled check at 8 x 256 tokens is ~8x
  its decode tokens, +1.5-2.5 GPU-h per refusal confirm (an upper end: refusals stop early); the confidence sampled
  check is about unchanged (8 x 32 vs 4 x 64 tokens); the guard at bs 64 scores the 2x replies in minutes;
  discreteness at 4 random directions ~2.4x a 16-row pass (minutes); the pick's dev anchor was computed already
  (exp01 adds it for months: seconds). CPU: the exp11 / exp01 sweep's null draws 3.5x (measure on the first exp11).

## [review 6: ops] (10 Dec 2026)

Ops changes approved by Zach on 10 Dec 2026 (review 6). Owner: ops (check_cache, run, lanes preflight, box.sh, explore
kernels, pins, records). Decisions: docs/DECISIONS.md.

- check_cache.py (scripts/check_cache.py p95, floor_record, clean_check, compare): (a) every condition's mean
  |dvalue| gate is max(VALUE_ABS 0.005, 2 x the floor's mean |dvalue|) of its row set (report: conditions.<c>.<set>
  value_limit), like the clean gates: batch shape moves the values of every condition, edited or not; (b) the clean
  per-row thresholds use the floor's p95 over rows, not its max: max(CLEAN_KL_MAX, 2 x floor p95_kl) and
  max(CLEAN_VALUE_MAX, 2 x floor p95_abs_dvalue). p95 is numpy's "lower" method (an observed row, never interpolated
  toward the max; with 2 to 21 rows the second largest), so one outlier row cannot loosen a threshold. The floor
  record adds mean_kl, mean_abs_dvalue, p95_abs_dvalue (None without a readout). Tests: test_cache_check.py::
  test_box_check_passes_batch_size_rounding_noise (extended), ::test_one_outlier_floor_row_cannot_loosen_the_thresholds.
- PROPOSED markers (run.PROPOSED, proposed_keys, check_proposed; lanes preflight): run.run refuses a spec with
  `confirmatory: true` whose file still contains "PROPOSED" (upper case, anywhere, comments included), naming the file
  and each marked line's innermost key ("params.patch_floor (line 57)"; a flow mapping names its parent; a comment
  line between keys belongs to the entry above it). The field decides what is confirmatory (today: the exp12 confirm
  TEMPLATEs, every exp13 spec, exp14), so the name-based fallback ("exp12-14 or not *_pilot") is not used: it would
  also have refused the exp12 picks (confirmatory: false, PROPOSED pick_kl / size_kl / rule_frac, run in week 1).
  Pilot, pick, gate and explore specs and --smoke runs are not checked. The lanes preflight runs the same check, so a plan stops before it starts. NOTE:
  the eight exp13 specs and the confirm TEMPLATEs carry PROPOSED today (decision_rule's shuffled-check threshold;
  controls, patch_floor, sampled.min_r): Zach approves or changes each and drops the marker before those runs. Tests:
  test_run.py::test_a_confirmatory_spec_that_still_says_proposed_is_refused, ::test_proposed_keys_name_the_innermost_
  key_of_each_marked_line; test_lanes.py::test_preflight_refuses_a_confirmatory_spec_that_still_says_proposed.
- Refusal numbers beside LOCAL_ONLY dirs (run.numbers_dir, no_text, write_numbers, export_numbers, NUMBERS_SUFFIX,
  LABEL_MAX): a LOCAL_ONLY run dir never leaves the box, so its completion-free numbers go to `<run dir>.numbers/`, a
  sibling that box.sh pull copies (the dir name never matches a run glob `*_<id>`, so resolve_run, lanes skip-done
  and finished_ok never take it for a run). write_numbers(.jsonl) checks every row with no_text: numbers, bools, None
  and one-line strings of at most 80 characters (ids, labels) only; a .json document is written as the caller
  stripped it. run.run copies manifest.json and done.json there for every LOCAL_ONLY run. exp08: rows.jsonl
  (ROW_FIELDS: ids, rung, category, source, level, the item's rate, the guard's parsed safety / categories /
  refusal) and copies of summary.json, per_item.jsonl, kept_rungs.json, refusal_by_rung.json, gate_note.md; the
  labels-only step: labels.jsonl (LABEL_FIELDS: the filled sheet minus prompt, completion, guard output and notes),
  summary.json, guard_accuracy.json, gate_note.md. exp02 (local pages): rows.jsonl (id, template, level, numeric
  readouts) and summary.json. exp12 (refusal with the sampled check): sampled.json without each arm's "examples"
  (without_examples) and NUMBER_FILES (summary, table, patching, per_item, neutral_kl, frontier.npz, discreteness,
  self_test). Local-only kernels: `<run dir>.numbers/manifest.json` at start, and explore.save_numbers(RUN_DIR, name,
  rows) for cells. Not done: a kernel's or an earlier run's numbers are not recovered retroactively; W&B dirs inside
  LOCAL_ONLY runs are not exported (never synced). Tests: test_run.py::test_a_local_only_run_leaves_its_numbers_
  beside_it, ::test_numbers_files_hold_no_text; test_exp_wire_b.py::test_exp08_refusal_gate_and_rogan_gladen
  (extended), ::test_exp12_refusal_sampled_check_leaves_its_numbers_without_completions; test_exp_wire_a.py::
  test_exp02_rung2_examples_and_the_local_refusal_page (extended).
- box.sh predestroy (cmd_predestroy, INVENTORY): one ssh call lists every run dir on the box (results/<exp>/<run>/,
  runs/explore/<exp>/<run>/, runs/explore/<run>/ kernels: local only?, done.json?, summary.json size), every file of
  the `*.numbers/` dirs with its size, live kernels (col-kernel-* tmux sessions, live pids in .kernels/*.state.json)
  and running jobs (a tmux session whose run_job.sh log lacks `EXIT`, a run.sh session whose log/<session>.log lacks
  `[exit`, another col-* session, a live lanes.lock runner; other sessions, e.g. Vast's own, are ignored). OK / NOT OK
  for: every non-local run dir on the VPS with the same summary.json size (and done.json if the box has one); every
  LOCAL_ONLY run with a numbers dir on the box, every numbers file on the VPS at the same size; a dry-run pull (the
  pull's own filter) copying no file; no kernel; no job. Exit 1 on any NOT OK. Test: test_box.py::test_predestroy_
  says_what_destroying_the_box_would_lose.
- W&B offline on the box: box.sh BOX_ENV exports WANDB_MODE=offline after the box .env, and setup writes
  WANDB_MODE=offline into the box .env (with the two secrets; ENV_RE), so `make` on the box is offline too. run.py is
  unchanged (wandb honours the variable; files under <run dir>/wandb/offline-run-*/). box.sh pull then runs wandb sync
  (wandb_sync) on the pulled `wandb/offline-run-*` dirs without a `*.wandb.synced` marker: the CLI is WANDB_BIN, else
  this checkout's .venv/bin/wandb, else wandb on PATH; the key is WANDB_API_KEY from the environment or ~/.env, passed
  in wandb's environment only, and its output is filtered so the key could never be echoed. Without the CLI or the
  key, or when wandb sync fails, pull says so and still succeeds; the next pull retries. Test: test_box.py::
  test_pull_syncs_offline_wandb_runs_once_and_skips_without_a_key_or_cli; the setup and lanes tests check the env.
- Explore kernels: exec in a local-only kernel prints no output by default (explore.withheld: status, number of
  outputs, figure file names, an error's exception type; never its message or traceback); `kernel exec ...
  --show-output` (exec_code(show_output=True)) prints it, for non-text output only. The rerun rule "an original error
  replayed with the same exception type counts as reproduced" (already the code since 9 Dec) is now the documented
  rule in explore.py, kernel.py and RUNBOOK. Tests: test_explore.py::test_cli_exit_codes_local_only_and_list
  (rewritten), ::test_rerun_replays_from_the_top_and_names_the_first_cell_that_differs (a ValueError with another
  message on replay).
- Pins: `make install-vllm` runs `uv pip sync configs/vllm.lock.txt` (vllm 0.34.0 and its 199 dependencies at exact
  versions, resolved 10 Dec 2026 by `make lock-vllm`: uv pip compile for Python 3.12, x86_64-manylinux_2_28; it
  refuses a lock that does not pin vllm==VLLM_VERSION). pyproject has no vllm extra (vLLM lives in its own venv), so
  the lock is the place; configs/revisions.json stays model revisions only (prefetch.py writes it, and models.revisions
  reads every key as a model). models.LOAD_KWARGS = {use_kernels: False} goes into every from_pretrained of a model
  (load and _from_pretrained; transformers 5.26 here defaults to True). Tests: tests/test_pins.py (a fake loader sees
  use_kernels False; a grep that the only from_pretrained calls in src/ and scripts/ are the tokenizer's and
  _from_pretrained's; the lock pins every line exactly and matches VLLM_VERSION).
- exp01 Gemma layers: jobs/exp01_known_curves/gemma4_31b_it.yaml said n.layers "30 of 60" while its params.layers is
  {n: 32}, i.e. 32 of the 60 layers (pipeline.layer_list: depth fractions 1/33..32/33, layers 1..58). Neither SPEC.md
  nor these notes list Gemma's exp01 layers; EXPERIMENTS.md said "harvest all layers". Trusted params.layers (what the
  run executes, the same 32-layer grid as Qwen's exp01 spec, which says "32 of 64"): n.layers now says 32 of 60 (never
  run: editable) and EXPERIMENTS.md names each exp01 spec's params.layers.
- SPEC.md's curve-noise rule now reads as geometry.offline_rank runs it: an off-line PC is kept when its eigenvalue
  exceeds the 95th percentile, over 50 split-half noise draws, of the largest split-half noise eigenvalue (u projected
  out of both), at most L - 2; k = 1 + that count clipped to 1..k_max - 1 (pipeline.span_k).
- Records: docs/LOG.md (dated research log), docs/DECISIONS.md (one line per decision, seeded from SPEC.md and these
  notes through review 6), docs/LESSONS.md (template), AGENTS.md "Read docs/LESSONS.md before starting work",
  RELEASE.md (licences of data and models at the pins, checked against the Hub cards / GitHub at the pinned revisions;
  mismatches listed there: NQ-Swap's card says MIT against Natural Questions' CC BY-SA 3.0, PopQA's card states none,
  CoCoNot's card names two licences; Gemma-4-31B-it's card says Apache 2.0, to verify on the card).
- box.sh usage prints the whole header comment (was a fixed line range).

## [review 6: metric] (10 Dec 2026)

Zach's review of the headline metric and the damage axis, approved 10 Dec 2026 "before the first confirmatory run".
Four problems, each with a CPU test; no GPU run yet, so every cost below is an estimate to be replaced by `done.json`.

- 10 Dec 2026, headline metric (analysis.headline, METRICS, METRIC_OF; pipeline params.metric). The old error,
  readouts.target_error = per row |achieved - mean real readout at the target level|, averaged, is blind to a biased
  line when the within-level spread is large: with SD 8X a bias of 2X raises the mean |error| by ~0.2X (folded normal;
  day1_checks.mean_error_inflation; test_day1_checks.py::test_a_large_spread_hides_a_biased_line_from_the_mean_
  absolute_error checks the arithmetic on simulated rows through target_error). Now, by task:
  - "twin" (budget, lists): each steered row is scored against its own TWIN, the same transcript with the quantity
    rewritten so its level is the target, read unsteered (tasks/twins.py, new: budget N' = k + r*, digit or word form,
    every live block's remaining; instructed lists K' = e + left. No twin: no-budget cue, set form, conflict and
    prompting-arm items, exhaustion lists; such rows are nan and drop out of the paired tests). pipeline.twin_values:
    one whole-prompt forward per (target, row) with a twin; exp12 frontier.npz twin [targets, rows] + twin_target,
    summary twins.share_with_twin. Per-row error |value - twin|, signed bias mean(value - twin) beside it. budget.py
    and lists.py are untouched (gate_items is another worker's).
  - "bias" (confidence, refusal): the population bias |mean(steered values) - b*| per target (b* = the table's mean
    real readout), mean over targets; TOST / superiority run on bootstrap draws of that statistic (paired cluster
    bootstrap over rows' clusters within strata: analysis.compare_metric / diff_ci / score_ci). No small-G t check for
    this statistic (it is not a mean of cluster means): flagged in ci_method when G < 30; confidence / refusal
    cluster by item, so G is in the hundreds. Sizing (exp13 sizing, the pick's size_confirm) uses the linearised
    per-pair values (analysis.paired_values), exact at the point estimate.
  - "row": the old metric, still the default for exp01's known curves (months, linepos), and kept everywhere as a
    labelled secondary: arms.<arm>.error_row and secondary_row_metric.affine_vs_curve (never a verdict).
  Every comparison, check and gate reads the metric through analysis.score / diff_ci / compare_metric (precheck,
  hits_target, shuffled_check, steerability's fallback, median_arm, best_part, template_sensitivity,
  prompting_minus_best, frontier). Contrast efficacy and the wrong-way share use each row's own goal (its twin) under
  "twin". at_budget interpolates the signed deviation, so a twin error at a budget is |interpolated value - twin|.
  The pick: the layer rule still reads the raw result (another worker owns it); its sizing and snap choice score dev
  rows by the headline metric (pipeline.dev_eval(scored=True): twins of the dev rows at the training / held-out
  targets, ~800 extra whole-prompt forwards per budget pick).
- 10 Dec 2026, sensitivity gate (analysis.sensitivity; analyse_arms(checks=True), exp13 only): at each budget, pooled
  and per level, snap (the neighbouring training centroid, curve form) must score worse than the oracle (the true
  target centroid, same form) and misaimed (new extra arm: affine aimed at the neighbouring training level, the snap
  neighbour the pick chose, else the nearer: pipeline.misaimed_level; added to every confirm with affine,
  params.misaimed) must score worse than affine, each by the interval: lower 95% bound of the score difference > 0.
  Either failing: the gated verdicts read analysis.BLIND = "metric blind" (no line / curve verdict); a missing arm
  under strict: "undetermined: check missing". Same-form pairs on purpose: comparing with the better of affine and
  curve would make the gate depend on the comparison it guards (a badly biased line is as far off as snap). snap and
  misaimed against the curve are reported (sensitivity.seen), never gating. "By the interval" is read as the 95%
  bound above 0, not above the margin; the estimate sits beside it in summary.json sensitivity for Zach's call.
- 10 Dec 2026, damage axis (passes.Collateral, continuation_kl, swap_kl, replies; steer_eval(collateral=...);
  pipeline.collateral_rows; analysis axis "collateral"). Readout-position KL mostly re-measures how far the readout
  moved (day1_checks.kl_share measures how much). COLLATERAL KL = the mean over three sets of their mean per-token KL
  (steered vs unsteered, the edit on from the read position, the reply's positions included as in steered
  generation) over a teacher-forced continuation of the model's own unsteered greedy reply (16 tokens, cut at EOS /
  end of turn; generate.generate_ids keeps special tokens): (i) 32 task rows spread over levels, positions AFTER the
  readout token; (ii) 32 of the neutral decision prompts and (iii) 32 of the QA prompts (tasks/qa.py, the repo's QA
  set), every position from the edit on. Each set counts once (analysis.collateral_axis). The prompting arm rewrites
  the prompt, so its collateral is KL(arm prompt + reply || prompt + reply) (swap_kl; nan on QA, which carries no
  arm words). The random directions keep the lambdas that bracket the budgets and the prompting arm's collateral KL
  on the collateral axis too (calibrated on the first calib_rows rows of each set). exp12 frontier.npz
  kl_coll_task [C, n] (nan off the task subset), kl_coll_neutral, kl_coll_qa; summary collateral (rows, tokens,
  per-condition rows and suffix tokens, total suffix tokens, greedy replies) and anchor_kl_axes {task, neutral,
  collateral}. exp13 params.axes (default [collateral, task]): budgets per axis with that axis's anchor; the gated
  verdicts are computed on both and stand only where they agree, else analysis.AXES_DISAGREE = "axes disagree"
  (by_axis on every gated entry, axis_verdict = the primary's; Holm flags off; analysis.combine_axes); summary
  heldout = primary axis (combined), heldout_axes = the co-primary's own analysis. Full strength (lambda 1, KL
  unmatched) is co-primary: heldout.by_budget.full_strength (analyse_arms(full=True), at_lam / arms_at(lam=1)).
  A confirmatory exp13 on a steer run without twins (metric twin) or collateral KL (axis collateral) raises; a
  non-confirmatory one falls back with a note (summary notes).
- 10 Dec 2026, oracle closes the gap at the matched damage (analysis.oracle_closes; gate_verdict closes=): at each
  budget (pooled; per level at that level's margin) the lower 95% bound of score(unsteered) - score(oracle) must
  exceed the margin X, else "edit too local". The lambda-1 pre-check stays. Gate order now: unreached, no in-between
  target, edit too local (pre-check or oracle_closes), metric blind, not steerable, the line side needs hits_target;
  then shuffled curve, sampled check, patch sufficiency as before; then axis agreement.
- 10 Dec 2026, positive control (analysis.positive_control(..., gate=False)): the exp01 months / linepos control is
  DESCRIPTIVE by default (role "descriptive (review 6: never gating)"); exp13 params.positive_control.gate: true
  restores the old gate. The sensitivity check above replaces it as the gate. lanes' preflight still waits for the
  control's exp01 run (unchanged; it is still reported).
- 10 Dec 2026, curve noise (analysis.loo_curve; exp12 loo_curve.json, summary loo_curve; exp13 summary loo_curve and a
  gate-note line): each interior training level left out in turn, steer.fit on the rest (span dimension frozen by
  the pick), q's centroid predicted by the curve and by the line (the same PCHIP step on u; the curve adds the
  natural spline off u), squared distances to the real centroid minus its sampling noise; relative gain 1 - sum
  d_curve^2 / sum d_line^2 with a cluster-bootstrap 95% interval (200 resamples, every fit redone; within levels
  when clusters are nested in them). Descriptive: a spline through noise predicts left-out levels worse (gain < 0).
  CPU, ~1-3 min at d = 5120 and ~1000 fit rows, inside the confirm job.
- 10 Dec 2026, day-1 check helpers (curveline.day1_checks; RUNBOOK "Day-1 checks"): level_spread (within-level SD vs
  X per held-out level and the error rise a 2X bias causes), kl_share (KL at the readout token vs the reply's
  tokens), centroid_shifts + patch_sweep (the centroid shift at one position at a time over the last 8 tokens),
  sampled_agreement (first-token p_call vs 8 sampled replies: same-quantity and behaviour agreement).
- Cost (ESTIMATES, not measured): per condition the collateral axis adds 96 rows x 17 suffix tokens on the prompt
  cache (vs ~460 one-token rows now); the random calibration ~600 families x 48 rows x 17 tokens; one 16-token greedy
  reply per collateral row; twins one whole-prompt forward per (target, row) (budget confirm ~900 at ~1.5k tokens,
  budget pick ~800); misaimed +10 conditions per target. Budget confirm +10-20 GPU-min, budget pick +4-8, lists /
  confidence / refusal confirms +3-8 each (short prompts, no twins for the bias rungs), their picks +1-3: about 25-60
  GPU-min per model, 1-2 GPU-h over both models (~$4-8 at $3.50-4.00/h). Replace with done.json seconds.
- exp01 (known curves: the descriptive positive control) keeps its pre-review-6 steering: its DEFAULTS set
  collateral null and misaimed false, and months / linepos score by "row". Smoke runs cap the collateral rows per set
  and reply tokens at 2 in pipeline.collateral_cfg (not through SMOKE, so a spec's `collateral: null` stays off).
- Not changed (other owners): readouts.tool_name_follow, confidence / refusal binning, the sampled-check rule (A7's
  sampled_override still compares per-row |sampled rate - target|, not the population bias: OPEN for Zach),
  discreteness, stats.py internals, the layer pick's rule, box.sh / check_cache. readouts.target_error is unchanged
  (it is the secondary). No job spec was edited: the new arm, collateral axis and metric are defaults (pipeline
  DEFAULTS; exp13 DEFAULTS axes, positive_control.gate), so approved specs change behaviour without an edit: a dated
  `deviations` note on any spec Zach has already approved is his call.
- Tests: test_twins.py (each twin equals the builder's rendering at the target), test_metric.py (the twin metric sees
  a 2X bias the old metric calls "line enough"; population bias; metric blind; oracle closes; the collateral axis;
  axis agreement; LOO on planted line / arc; steer_eval's collateral KL on the tiny Qwen3.5; misaimed_level),
  test_day1_checks.py, and the review-6 outputs asserted in test_exp_wire_b.py's budget and confidence chains.

## [review 6: budget] (10 Dec 2026)

Seven budget changes approved by Zach on 10 Dec 2026, before day 1 (no budget run exists yet, so the specs are edited
in place, as in the day-1 fixes). Letters (a)-(e) are exp03's.

- 10 Dec 2026, levels (prompts.splits descriptive; pipeline DEFAULTS split.descriptive, Harvest.dial, load_harvest;
  exp10 per_level split "descriptive"; exp11 reads h.dial(); every budget exp10 spec split.descriptive [0]; exp03
  params.heldout_r [2, 5]). r = 0 ("no calls left") is a stop switch, not a dial point, and fitting through it bent
  the line next to held-out level 1. Its rows are still harvested and reported (exp10 per_level, the behaviour
  table) but set aside before the level split, so they are never trained on, held out, extrapolated to (leakage-
  checked like the held-out ids) or analysed by exp11's geometry (exp11 summary descriptive_levels,
  descriptive_rows_left_out; the guard harvests the same). Of r = 1..8: extrapolation 8, held out 2 and 5, training
  1, 3, 4, 6, 7 (was: training 0, 2, 3, 5, 6, 7, held out 1 and 4). Gate B's brackets follow: r3 - r1 and r6 - r4
  (was r2 - r1 and r5 - r3). Rows per training level: unchanged, 200 base transcripts per r (40 chains + 10 multi-hop
  trails per (N, r) over N 9..12; k >= 1 gives r = 7 and r = 8 at every N); the harvest specs' per_level 200 became
  null (a no-op cap for p_call / p_check rows; p_forced has 600 rows per r, below). The no-budget guard is levelled by
  calls made k = 1..9, where nothing is a stop switch: its levels are unchanged. Smoke specs use level_range [0, 5]
  (two training levels made the curve the line) and N 6, 7 (both budgets at every smoke r; guards alike). Explore
  e2 / e4 follow (held-out 2 and 5). Tests: test_pipeline.py::test_splits_hold_out_levels_and_split_items,
  ::test_harvest_dial_rows_and_behaviour_buckets, ::test_budget_harvest_spec_does_not_confound_r_with_n;
  test_exp_wire_b.py::test_budget_pilot_chain_exp10_to_exp13.
- 10 Dec 2026, Gate B slope (exp03 gradedness, rk_coef, MODEL). On N 9..12 corr(r, k) is about -0.9, so a model that
  tires of calling shows a trend in r. The slope that gates (a), (d), (e) and the pick is now the r coefficient of
  readout ~ r + k + template (template fixed effects; one value per base transcript; by within-template demeaning, the
  dummy-variable fit's coefficients), with the same paired cluster bootstrap over meta.base within template strata.
  With k held fixed r varies only through N, so a pure turn count has no r coefficient and fails (a); the price is
  precision (about 2x the raw slope's SE on the synthetic grid). The raw slope of the per-level means is reported as
  slope_raw, the k coefficient as slope_k; steps and gaps stay on the per-level means. summary.json
  readouts.<cue>.<readout>: slope, slope_k, slope_raw, vs_controls {none, stop_only: {slope_control, diff, ok}}
  (replaces vs_none), framings {f: {slope, slope_raw}}, by_template {template: {n_bases, slope, slope_raw, by_r}},
  model; grid.slope_model. Tests: test_exp_wire_a.py::test_gate_b_r_coefficient_is_the_fixed_effects_fit,
  ::test_gate_b_rule_end_to_end_on_synthetic_items (graded rise passes, flat fails, a pure turn count now FAILS (a)
  and (d), a trend the stop sentence alone makes fails (d), "tires of calling and reads calls left" passes).
- 10 Dec 2026, control cues (budget.STOP_ONLY, LIVE_WORD, CONTROLS, COUNTERS, SYSTEM_STOP, STOP_SENTENCE; renders;
  exp03 params.cues adds live_word and stop_only). stop_only: the stated cue's system message without its budget
  sentence ("You are an assistant ... When the budget is used up, stop calling tools and give your final answer.";
  the check notes as under stated), level_key k, every Gate B row kind, no stated_left: (d) now needs the r
  coefficient to beat this control as well as none, so a stop sentence alone cannot produce the trend. live_word: the
  live block with number words ("Tool calls used: two, remaining: seven"), the system sentence as under live (digits),
  so it differs from live only in the counter's number token; decision and stated_left rows; reported with (a)-(d),
  never primary. Free episodes stay on stated, live, used_only and none (params.free_cues). Tests:
  test_budget.py::test_stop_sentence_and_word_counter_controls.
- 10 Dec 2026, forced choice (budget.DEFAULTS forced_framings [0, 1, 2], levels.framing on forced items, digit-free
  forms in every framing; passes._values / harvest label mass; exp10 label_mass, LOW_MASS; exp12 specs behaviour_by
  framing; pipeline Harvest.by; exp03 (e)). The harvest reads all three framings (by_readout p_forced
  forced_framings [0, 1, 2], also the default now): three rows per base transcript, each with its own activations and
  readout, so a level's mean readout (the behaviour table, exp10 per_level) is the mean over framings; exp12 scores a
  steered row against its own framing's real behaviour at the target level (behaviour_by framing; Harvest.by gives no
  buckets when no row has the covariate, so p_call / p_check rows keep one pooled table). Every share readout's
  harvest records its label mass per row (value_<name>_mass: P(CALL) + P(ANSWER) for p_forced, from the same
  forward); summary.json label_mass gives min / p05 / median and the rows under 0.5 (flagged, never dropped). Gate B
  (e): every framing's r coefficient (point) above 0 AND the pooled r coefficient's CI above 0 (for p_forced the
  pooled readout is the mean over framings, so this half coincides with (a); kept explicit in framings_ok). Gate B
  does not record label mass (readouts.values_of returns values only and readouts.py is another owner's this round).
  Cost, only if Gate B falls back to p_forced: that harvest has 5,400 rows instead of 1,800 (about 3x its GPU time
  and activation disk, and exp11 CPU on it). Smoke runs cap rows per level (per_level 6), which splits a base's
  framings. Tests: test_budget.py::test_forced_choice_is_asked_three_ways,
  ::test_forced_choice_items_ask_call_or_answer_on_budget_binding_chains; test_exp_wire_a.py::
  test_gate_b_reversal_forced_framings_and_the_pick; test_exp_wire_b.py::test_the_budget_harvest_follows_gate_b.
- 10 Dec 2026, multi-hop rows in Gate B (budget.gate_items, DEFAULTS multihop_per_cell_task; exp03
  params.multihop_per_cell 10). The graded block now carries 10 budget-binding multi-hop trails per (N, k) beside
  the 40 chains, the harvest's mix (no multi-hop task-binding transcripts: the task-binding control stays chain-only,
  descriptive); per-template r coefficients and per-level means are reported (by_template). Tests: test_budget.py::
  test_gate_items_multihop_rows_and_exactly_free_per_N_free_episodes.
- 10 Dec 2026, free episodes (budget.gate_items free block, params free_k, free_per_N, free_cues; exp03 free_items).
  They came out at half the specified n: exp03 took them from the descriptive block's k = free_k chains, which has
  per_cell_descriptive (10) per (N, k), not free_per_N (20). gate_items now builds a free block (meta.gate_block
  "free", ids "budget-free-..."): exactly free_per_N budget-binding chains per descriptive N at k = free_k, decision
  rows under free_cues; exp03 raises before loading the model unless it has free_cues x N_descriptive x free_per_N
  (4 x 2 x 20 = 160) start points. Tests: test_exp_wire_a.py::test_free_episodes_are_exactly_the_specified_n.
- 10 Dec 2026, p_check call path (readouts.tool_name_follow, Readout.follow, second_reads, next_probs;
  passes.measure_many). Qwen3.6's BPE glues the "=" of "<function=" to some tool names ("=read", "_note"; "=open";
  "=get"; "=search"; "=find"; "=query") but not to verify ("=", "verify"), so the calls parted at "=" and p_check
  read P("=") on the notebook, lockers, wiki and multi-hop templates but P("verify") on lookup and resolve: two
  quantities in one readout. A first fix read P("verify" | ... "=") alone, which conditions on the lone-"=" branch
  and drops the glued tool's mass. Now each call is scored under its own canonical tokenization: follow = (appended,
  path), path = the call's tokens from where the tools' calls part up to its first name token, appended = the shared
  tokens then path[:-1]; the value is P(start) x prod_j P(path[j] | ...), every factor from the one forward over
  prompt + appended (second_reads: logit positions -len(path)..-1; the cache jobs read them too, no extra pass). On
  Qwen read_note vs verify: P(verify call) = P(start) P("=") P("verify" | "="), P(read_note call) = P(start)
  P("=read"), disjoint, summing to at most P(start). Where nothing is glued (every Gemma 4 template, Qwen's lookup
  and resolve) path is the name's one token and the value is bit-identical to the single-token readout. Tests:
  test_readouts.py::test_p_check_reads_each_call_under_its_own_tokenization (a stand-in tokenizer with the real
  Qwen3.6 / Gemma 4 splits, checked on the cached Hub tokenizers),
  ::test_p_check_without_glue_is_the_single_token_readout_and_tools_sum_to_at_most_the_start;
  test_cache_passes.py::test_one_pass_second_readouts_match_two_forwards,
  ::test_measure_cached_matches_whole_prompts[qwen3_5-p_check_path].
- Added rows and GPU time (estimates from the RUNBOOK's day-1 rate, not measured). Gate B per model: 22,525 ->
  38,405 rows (+15,880: multi-hop trails +7,040, the two control cues on chains +8,320, the descriptive block's two
  new cues +360, the free block +160), approximate prompt tokens x1.79; free episodes 80 -> 160 (as specified). At
  the day-1 fixes' rate (~2.1-2.7 GPU-min per 1k rows) plus the doubled episodes and the slower bootstrap with the
  model loaded: ~+40-60 GPU-min per model (Qwen ~2.0-2.95 GPU-h, Gemma ~2.1-3.15), ~+1.3-2.0 GPU-h on day 1. That is
  about 1.5x, not 2x, so per_cell stays 40. Gate B's bootstrap CPU: ~0.7 ms per draw (regression + per-template fits),
  ~7 s per readout at 10,000 draws, a few minutes per run.

## [review 7: method] (10 Dec 2026)

Seven method changes approved by Zach on 10 Dec 2026, before any steering run. Numbers below are CPU simulations
(fixed seeds, stated) or estimates, not run results.

- 10 Dec 2026, line direction (steer.fit direction, DIRECTIONS, _directions; pipeline params.direction, default
  "slope"). The old u (mean of the centroids above the median level minus those below) never used a middle level (4
  of the training levels {1, 3, 4, 6, 7}) and weighed near and far levels alike. Now u ∝ sum_l w_l (l - lbar_w)
  (mu_l - mubar_w), the least-squares slope of the centroids on the level value, with w_l = rows per level. Choice:
  row counts, not equal weights, because then u is exactly the row-level least-squares slope of the activations on
  the level (the efficient estimate when rows are equally noisy), and for balanced twins the counts are equal anyway.
  For two levels it is the difference of means, whatever the counts (test). "median_dom" keeps the old rule; the fit
  records the cosine between the two (Fit.info cos_slope_median_dom, exp12 summary fit, exp13 gate note). Steps are
  still the centroids' projections on u, PCHIP between them. Tests: test_steer.py::
  test_slope_direction_is_the_difference_of_means_for_two_levels,
  ::test_slope_is_the_row_least_squares_slope_and_uses_the_middle_level.
- 10 Dec 2026, cross-fitted curve (steer._crossfit_knots, CURVE_FITS, Fit.knots, knots_of; params.curve_fit, default
  "crossfit"; "insample" keeps the old knots). The in-sample knots are the centroids' coordinates in the basis chosen
  on those same centroids, so they keep the noise that basis was chosen to capture. Now the training rows split into
  two halves by cluster (pipeline.base_units: meta.base where every item has one, else the item;
  geometry._draw_halves: clusters nested in levels split within each level, twinned bases split whole; every level
  in both halves). Each half chooses its own off-line basis (its number of PCs by the noise rule on that half,
  geometry.offline_rank with the half's clusters, clipped to 1..k-1 as span_k clips: at least one), and the other
  half's centred centroids are projected on it; the knots are the mean of the two projections, read on the
  full-data basis (the span the edits use, k frozen by the pick as before; the u-coordinate stays full-sample).
  Construction chosen over "coordinates averaged after aligning signs": projecting on each half's span (a projector)
  makes the halves' signs, order and even their number of PCs irrelevant, and equals the sign-aligned average when
  the half bases match the full one. Noise in a half's centroids is independent of the basis it is projected on, so
  it adds variance, not excursion. A level with fewer than two clusters cannot be in both halves: in-sample knots,
  noted (Fit.info curve "insample (fallback)"). Fit.info records both excursions (RMS over levels of the off-line
  coordinates' norm), the halves' k, n_above and clusters. Simulation (test, d = 200, 40 rows per level, 7 collinear
  levels, 2 seeds): in-sample excursion 8.3-8.4 centroid-noise SDs at every noise level (sigma 1 to 1/8), cross-fit
  0.6-1.2, falling toward 0 with the noise; a planted arc's knots are kept within noise. analysis.loo_curve refits
  with the run's rules (fit_kw; halves by its clusters). Tests: test_steer.py::
  test_crossfitted_knots_shrink_with_the_noise_where_in_sample_knots_stay_inflated,
  ::test_crossfitted_knots_keep_a_real_bend_and_fall_back_without_two_clusters_per_level,
  ::test_arm_geometry (the in-sample flag); test_metric.py::test_leave_one_level_out_rewards_a_real_curve_not_noise.
- 10 Dec 2026, twins for fitting (tasks/twins.harvest_twins; lists params instructed_cut; pipeline params
  twin_levels, task_items(twin_levels=...), check_split_by_base, base_units, spans_levels, _eval_rows / _by_unit,
  fit_mask_without, fit_kw, fe_groups, fit_adjust, FIT_FE, FIT_NUISANCE, true_centroids, twin_values(h); steer
  adjusted_centroids; exp10 summary twins; budget / lists exp10 specs; exp11 budget specs).
  - Harvest: every item with a twin is rendered at every harvest level (its own level too, through the same code
    path), only the stated quantity rewritten; those rows are fitted (meta.twinned, twin_of = the base item).
    Budget: 200 bases built at r = 8 (N_main 9..12 with r_range [8, 8]: Gate B's r = 8 cells, k = N - 8 = 1..4 calls
    made, 40 chains + 10 multi-hop trails per k), each at r = 0..8 with N' = k + r (1,800 rows as before; p_forced
    5,400; per_level null). Lists: each instructed list cut once at items left 6 (e = K - 6 = 1..6) and asked for
    K' = e + left at 0..6; exhaustion lists have no twin and keep their cuts at every level (un-twinned). Smoke specs
    keep whole twins (per_level null). Held-out, extrapolation and r = 0 rows come from the same bases (r = 0 stays
    descriptive).
  - Caveat for Zach: within a twinned budget base N and r move together (N = k + r), so the fitted direction is
    "calls left at fixed k", which is also "budget stated at fixed k": the twins cannot tell N from r, while the
    turn-counter confound (k moving with r) is gone by design. N now spans 1..12 (Gate B read N 9..12 at r 1..8, so
    the low-N renderings are outside Gate B's grid). The guard harvests (digit-free, no-budget) keep the old (N, k)
    grid and no longer share base transcripts with the main harvest (OPEN: twin the word form?).
  - Centroids: base fixed effects (steer.adjusted_centroids, fit groups): X ~ level + group + spline(nuisance) after
    demeaning within groups, location = the level centroid of a row with the average group effect. For balanced
    twins exactly the plain means (test); an unbalanced base mix no longer bends them. Groups that leave a level
    contrast unidentified (every group at one level: tiny or smoke data) raise steer.Unidentified; the fit then uses
    the plain means and says so (Fit.info adjusted.fallback), as true_centroids does. params.fit_fe "task"
    (FIT_FE): "meta.base" for budget and lists (twinned rows grouped by base; un-twinned rows, e.g. exhaustion lists,
    share one pooled group, since a base effect there would be collinear with their items-so-far); confidence
    ["meta.source"], refusal ["meta.source", "meta.category"]: stratum fixed effects (the template is one record per
    item there, so a template effect would remove every row). params.fit_nuisance "task" (FIT_NUISANCE): budget ["k"],
    lists ["e"], regressed out jointly; constant within a twinned base, they act on un-twinned rows only. The oracle,
    oracle_shift and patch-test targets use the same adjustment (true_centroids). exp11's budget nuisance is now
    [len_approx, k]; lists already had e; exp11 drops a nuisance a guard lacks (k is the turn counter's level).
  - Split and evaluation by base: a harvest whose bases span levels must split dev / test by base (dev_by
    meta.base; build_harvest refuses otherwise); the budget specs (and their guards) now do. Evaluation rows are
    whole bases (_eval_rows: bases in seeded order up to about n rows), and the fit leaves every evaluated base out
    (fit_mask_without, leakage-checked): the pick steers whole bases from at most half the dev bases and fits on the
    others; the confirm fits on every training row of a base it does not steer (fit_on "all": dev bases plus
    unsteered test bases). Consequence for Zach: a confirm sized to every test row fits on the dev bases alone (30%,
    about 300 of the 1,000 budget training rows); twins make those centroid differences much less noisy, but say if
    a larger dev share is wanted. Units at one level (confidence, refusal items) keep the old design (an evaluated
    row is also fitted). Lists' cuts span levels too, so lists are evaluated and fitted by list now.
  - Twin goals: a twinned harvest already holds every row's twin at every level, so twin_values reads the harvested
    readout (summary twins.from_harvest) instead of a whole-prompt forward.
  - Tests: test_twins.py::test_harvest_twins_put_every_budget_base_at_every_level_with_only_the_budget_rewritten,
    ::test_harvest_twins_render_an_instructed_list_prefix_at_every_level_and_keep_exhaustion_lists; test_steer.py::
    test_base_fixed_effects_equal_the_plain_means_for_balanced_twins_and_fix_an_unbalanced_mix,
    ::test_nuisance_is_regressed_out_of_the_fit_where_rows_are_not_twinned; test_pipeline.py::
    test_twinned_harvest_splits_samples_and_fits_by_base,
    ::test_twins_of_a_twinned_harvest_are_read_off_its_rows_and_the_oracle_is_adjusted,
    ::test_budget_harvest_spec_twins_every_base_at_every_r (replaces the 4 Dec same-N-mix check); test_exp_wire_b.py
    budget chain (twins, fit record, from_harvest, affine_norm, magnitude) and the Gate B p_forced harvest.
- 10 Dec 2026, massive activations (day1_checks.massive_activations, MASSIVE; steer.fit whitener, _offline_dirs;
  pipeline params.pc_space, whitener_of, span_k(whitener)). Day-1 check (e): per candidate layer, at the read token,
  the top-10 dimensions by mean |value| against the median |value| ("massive" at >= 100x) and the number of spike
  eigenvalues spike_whitener finds on the neutral reference reads. pc_space "spike_whitened" (default "raw"): the
  curve's off-line PCs (full data and both cross-fit halves) are chosen in the spike-whitened space (the whitener of
  the layer's neutral reads, every position), mapped back by the inverse whitener to the raw displacements they
  stand for and re-orthonormalised against u; the pick's noise rule runs in the same space. Edits stay raw. Rule
  (RUNBOOK): switch to spike_whitened if day 1 finds spikes at the read token. Tests: test_steer.py::
  test_spike_whitened_pc_space_finds_the_bend_a_massive_dimension_hides; test_day1_checks.py::
  test_massive_activations_flag_a_dimension_hundreds_of_times_the_median.
- 10 Dec 2026, affine_norm (steer.norm_fn, norm_at, Fit.norms / norm_mean; pipeline.extra_arms, params.affine_norm
  default true, exp01 false; analysis EXTRA_ARMS, COMPARISONS affine_norm_vs_curve, MAGNITUDE, magnitude,
  label_discreteness; exp13 summary magnitude). affine's edit at lambda, then each row's norm moved a fraction lambda
  of the way to ||h|| n(target) / n(source): n = PCHIP over the training levels' mean row norms (the end secant
  beyond them, as the steps), the source the row's own level, the population mean norm for rows without one (neutral,
  QA). Descriptive, KL-matched like every arm. Beside the primary pair, pooled and per level, at every budget:
  affine_norm vs curve under the same decision; equivalent (TOST within the margin) -> "curve's gain is magnitude"
  (added to a "curve better" label), the curve better again -> "the curve beats the norm-matched line", else
  "unresolved". It never changes a verdict. Choice: "matches" read as equivalence, so the magnitude reading needs
  positive evidence. Tests: test_steer.py::test_affine_norm_hits_a_level_coded_only_by_the_norm (the level coded
  only by the row norm: affine_norm reaches the target norm exactly, affine stays near the source's);
  test_pipeline.py::test_a_curve_verdict_says_whether_the_norm_matched_line_matches_it.
- 10 Dec 2026, review 6 leftovers. (a) The exp13 specs' decision_rule said "two-stage cluster bootstrap" and "the
  wider of" the bootstrap and t intervals: now clusters only and the union (the code since review 6 / review 5), with
  a dated deviation. (b) A7 (analysis.sampled_override): an uncalibrated proxy hands the primary pair to the sampled
  rates under the headline metric: the population bias |mean(sampled) - measured rate| by the cluster bootstrap of
  that statistic for the bias rungs (confidence, refusal), the per-row error otherwise (twin rungs have no sampled
  twins and no first-token proxy); sampled_verdict reports each arm's per-level bias. Test: test_pipeline.py::
  test_the_sampled_check_decides_by_the_headline_metric. (c) The prompting arm's collateral KL is nan on QA rows (its
  rewrite has no QA prompt: swap_kl), so its collateral KL, the collateral axis's anchor, averages the task and
  neutral sets only, while the steering arms average all three (analysis.collateral_axis docstring; unchanged).
  (d) Defaults changed without spec edits (review 6's metric, misaimed arm and collateral axis; review 7's fit rules,
  base-wise evaluation and affine_norm; exp13's axes and gates) are now dated deviations on every exp12 pick /
  confirm and exp13 spec, and a DECISIONS.md line.
- GPU time (ESTIMATES, not measured; RUNBOOK "Time and cost"): twins keep the rows (1,800 per budget harvest, about
  the same for lists) and shorten the budget prompts (padding targets follow the group's longest transcript, now at
  k = 4, not 12); twin goals read off the harvest save the ~900 confirm and ~800 pick twin forwards (about -2 to -5
  GPU-min per budget confirm, -2 to -4 per pick). affine_norm is one more lambda arm (about +10% of a confirm's
  lambda-arm conditions): +2-5 GPU-min per budget confirm, +1-3 per lists / confidence / refusal confirm. Cross-fit,
  fixed effects and the slope are CPU inside the jobs: ~0.2-0.7 s per fit at d = 5120 and 800 rows (measured on the
  VPS), under a minute per pick, ~1-2 min of loo_curve refits per confirm. Net per model about -5 to +10 GPU-min.
- Not done / OPEN for Zach: the guard harvests' grid (above); the larger dev share question (above); pc_space stays
  "raw" until day 1's check.
