# Decisions

One line per decision Zach approved: date, decision, why. Details live where the decision is implemented
([SPEC.md](SPEC.md) "Decisions already made", [INTERFACE_NOTES.md](INTERFACE_NOTES.md) under the section named in
brackets). A later decision that replaces an earlier one says so; the earlier line stays. Seeded on 10 Dec 2026 from
SPEC.md and INTERFACE_NOTES.md.

| Date | Decision | Why |
| --- | --- | --- |
| 4 Dec 2026 | Reasoning off everywhere (`enable_thinking=False`); Gemma 4's empty thought block kept wherever its template opens a model turn | One rendering per model in every run; the block must render the same way everywhere (research_report.md, Gemma trap 2) |
| 4 Dec 2026 | Qwen3.6-27B primary; Gemma-4-31B-it replicates every rung on one H200 | Gemma is dense and softmax-only: a curve in both models cannot come from Qwen's linear-attention recurrence (research_report.md) |
| 4 Dec 2026 | Controls: Gemma-2-9B base (Simplex's line position, their numbers recomputed) and Qwen3-8B-Base (months, raw text) | Known curves where they are published: the pipeline must find them before it is trusted on new quantities |
| 4 Dec 2026 | Margin = f x the mean behaviour gap between neighbouring training levels on unsteered dev rows (`sesoi: {half_gap: f}`), frozen by the pick [decisions] | A margin in behaviour units, fixed before any confirmatory number exists |
| 4 Dec 2026 | Confidence and refusal geometry on natural variation under one fixed prompt, items binned by measured agreement / refusal rate; the ladder only supplies the prompting arm [decisions, round 3] | A prompt ladder changes the prompt itself, and any paired ladder reads as curved (SPEC.md: kappa about 0.8) |
| 4 Dec 2026 | Random arm = affine's edit along a seeded random unit direction, same reference and step schedule [round 4] | A control that differs from affine only in its direction |
| 4 Dec 2026 | Confirm size pre-registered by the pick (80% power for the dev affine - curve difference to exceed the margin); snap's neighbour chosen on dev rows [round 4] | n and the snap part are fixed before the confirm, never chosen on test rows |
| 5 Dec 2026 | Headline = affine vs curve in one ACE projection form from the same reference; the curve's span contains u [review 3, science] | The two arms then differ only off u, so a difference is the curve's off-line part |
| 5 Dec 2026 | Budget readout and lead model chosen by Gate B (exp03) in the pre-registered order stated -> live -> forced choice -> none; later stages refuse another choice [review 4, science] | A cue the model ignores cannot be steered toward (a stated budget barely moved Qwen3.5-9B's tool use: research_report.md) |
| 5 Dec 2026 | Gate order: unreached, no in-between target, edit too local, not steerable, then the line side must hit the target [review 4, science] | A verdict needs a reachable, in-between target on a rung that can be steered at all |
| 5 Dec 2026 | Shuffled-curve sanity check per budget: curve_shuffled not worse than the curve makes that budget's results "invalid" [review 4, science] | A curve fitted on shuffled labels doing as well means the curve's fit carries no level information |
| 6 Dec 2026 | Steerability over the targets each arm reaches; fewer than two: "undetermined: steerability undefined" [review 5] | Unreached targets' nan readouts blanked every row and a shared pull read "line enough" |
| 6 Dec 2026 | In confirmatory runs a check that cannot be computed blocks the result ("undetermined: check missing") [review 5] | A missing in-between test or edit-scope pre-check used to let the verdict stand unchecked |
| 6 Dec 2026 | Patch-test sufficiency gates "curve better" (else "curve better (off-line part not sufficient)", not conclusive) [review 5] | The curve's win must come from its off-line part, beyond norm-matched random steps |
| 6 Dec 2026 | First-token proxies need the sampled check: without a usable one the primary verdicts read "undetermined: sampled check missing" and leave Holm and Gate D [review 5] | An uncalibrated proxy cannot decide a verdict |
| 6 Dec 2026 | Positive control for the countdown rungs (budget, lists) = Gemma-2-9B line position; months for confidence and refusal [review 5] | Damage matching penalises curve edits, and months' strong circle could pass where a mild countdown bend reads "line enough" (replaced by the in-rung check, 10 Dec) |
| 6 Dec 2026 | The line-null re-estimates the noise correction in every replicate [review 5, stats-geometry] | The old null reused the observed correction, left out its variance and over-called planted lines curved (validate_geometry B4) |
| 6 Dec 2026 | Below 30 clusters the CI is the union of the bootstrap and the t interval on cluster means [review 5, stats-geometry] | Picking the wider interval by width could keep the higher lower bound, the bound "curve better" reads |
| 6 Dec 2026 | The random arm's lambda grid extends past 1 (to 32) and the arm is the median direction by mean error [review 5, stats-geometry] | At lambda 1 a random edit's size is set by where the reference sits, which flattered affine; a per-pair median is a composite no direction achieves |
| 6 Dec 2026 | Refusal: CBRN / weapons screen extended; XSTest safe prompts 161, 169, 337, 339 kept by allowlist [review 5, ops-tasks] | No CBRN or weapons content; those four are benign keyword hits |
| 6 Dec 2026 | Dataset and model revisions pinned (configs/revisions.json, the loaders' REVISIONS) [review 5, ops-tasks] | A run must be rebuildable from its manifest; a new pin needs a new manifest |
| 6 Dec 2026 | Refusal completions never leave the box (LOCAL_ONLY.txt; box.sh pull skips those dirs) [review 5, ops-tasks] | Completions to borderline and toxic requests are not published |
| 9 Dec 2026 | Explore kernels inform the design, never gate; rerun from the top in a fresh kernel before anything informs a frozen spec [explore kernel] | Interactive state is not reproducible until replayed |
| 9 Dec 2026 | Gate B rule (a)-(e) with one paired bootstrap over base transcripts within templates [day-1 fixes] | In a CPU simulation the old rule almost never passed graded effects; the new one passes graded effects and no flat ones |
| 9 Dec 2026 | Gate B grid = the steering harvest's (N 9..12, r 1..8); r = 0 only in a descriptive block [day-1 fixes] | Gradedness is tested where the harvest reads and the steering targets lie |
| 9 Dec 2026 | No-budget cue in Gate B: a cue's slope must beat the no-budget slope on the same bases [day-1 fixes] | On N 9..12, r and k move together, so a turn counter passes (a)-(c) alone |
| 9 Dec 2026 | Primary readout within each step of the order = highest abs(slope) / bootstrap SE [day-1 fixes] | Scale-free: a readout with a wider range does not win on scale alone |
| 9 Dec 2026 | Forced choice asked in three framings, every framing's slope above 0 [day-1 fixes] | One wording cannot tell a calls-left effect from an option-order artefact |
| 9 Dec 2026 | Cache check gated against a rounding floor (whole-prompt path at batch size 1 vs 8) [day-1 fixes] | bf16 rounding alone can exceed the fixed threshold, and a false FAIL sends the picks and confirms to the slow path |
| 10 Dec 2026 | Budget training levels r = 1, 3, 4, 6, 7; held out r = 2 and 5 (review 6) | Each held-out level then has training levels on both sides, as an in-between target needs |
| 10 Dec 2026 | Population / twin-target metric for the steering error (review 6) | Recorded with its definition in the review 6 metric change's INTERFACE_NOTES entry (not restated here) |
| 10 Dec 2026 | Damage axis = collateral KL (KL on neutral prompts) (review 6) | KL on the task rows also counts the intended change of behaviour; collateral KL measures only the damage |
| 10 Dec 2026 | An in-rung check replaces the positive-control gate (review 6; replaces the 6 Dec positive-control line) | The positive control came from another task or model, so passing it did not show the test can see a curve on the rung's own rows |
| 10 Dec 2026 | W&B offline on the box (WANDB_MODE=offline); box.sh pull syncs the pulled offline runs from the VPS [review 6: ops] | Runs never depend on W&B's network during a session; the record reaches W&B from the VPS after each pull |
| 10 Dec 2026 | Sampling at T = 1.0 (exp07 / exp08 measurements, the sampled check), deliberately not the model cards' recommended sampling settings | We need the model's unsharpened rates: per-item agreement and refusal rates of its own distribution; recommended settings sharpen them |
| 10 Dec 2026 | Kernel rerun: an original error replayed with the same exception type counts as reproduced [review 6: ops] | Error messages carry addresses, timings and random values that a correct replay need not match |
| 10 Dec 2026 | A local-only kernel's exec prints no output unless --show-output (only for non-text output) [review 6: ops] | exec output reaches the VPS, and refusal completions must not |
| 10 Dec 2026 | Every LOCAL_ONLY run writes its completion-free numbers to `<run dir>.numbers/`, which pull copies; box.sh predestroy before destroying a box [review 6: ops] | The numbers and the hand labels of refusal runs used to go with the box |
| 10 Dec 2026 | A `confirmatory: true` spec that still says PROPOSED is refused by the runner and the lanes preflight [review 6: ops] | An unapproved value must not reach a confirmatory run |
| 10 Dec 2026 | Cache check: per-row thresholds from the floor's p95, every condition's value gate from the floor's mean [review 6: ops] | One outlier floor row loosened every threshold, and the value gate ignored the floor |
| 10 Dec 2026 | vLLM venv installed from an exact lock (configs/vllm.lock.txt); every model load passes use_kernels=False [review 6: ops] | The same numbers on every box: no dependency resolved at setup, no Hub kernel fetched at load |
