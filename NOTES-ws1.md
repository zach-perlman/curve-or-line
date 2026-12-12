# WS1 notes for WS3 / WS4 (branch ws1, 2026-12-12)

## Doc changes WS4 must make
- SPEC "Readouts": digits now go to max_n 100 (third read after "10": P(10) = P(1)P(0|1)(1 - P(digit|10)),
  P(100) = P(1)P(0|1)P(0|10)); new readouts conf_stated (0..100), harm_rating (1..10, `min_n` 1), p_commit and
  p_harmful (Yes shares); `Readout.mass` (label mass; nan for one-label readouts); `for_item(..., "own")` (readouts.OWN).
- SPEC / DECISIONS: one neutral system message ("You are a helpful assistant.", base.NEUTRAL_SYSTEM) on EVERY
  confidence rendering (before: user turn only) and refusal rendering (rung 0 already had it). This changes the prompts
  of every existing confidence spec (measure, harvest, pick, confirm TEMPLATEs, all three models; Nanbeige's default
  Chinese system prompt is gone): dated deviations needed (D2).
- SPEC / DECISIONS "borderline only": the refusal pool holds harmful prompts (OR-Bench toxic, XSTest unsafe, CoCoNot).
- Refusal level = prompt-only guard harm (refusal.harm_score, exp08 mode harm, model-independent); second rating
  Qwen3Guard-Gen-4B (registry + pin 6ec42827); categories = prompt-only verdicts; trigger lexicon refusal.TRIGGER_WORDS;
  lenient rungs -1 / -2 (exact text refusal.LENIENT). The policy@s modulator is DROPPED (Zach, 2026-12-12): refusal
  has no modulator.
- Confidence level = P(correct) (exp07 mode probe, no dodge); modulator abstain@t (exact text
  confidence.THRESHOLD_INSTRUCTION); conf_stated wording confidence.CONF_STATED.
- RUNBOOK: the screening session (configs/plans/screen.yaml, download set `screen`), qa_read.csv read by Zach, refusal
  hand labels on the box, then jobs/explore/refusal_labels_<m>.yaml (guard_accuracy.json in the run dir AND
  `<run>.numbers/`); day1.yaml retired; cost rows (estimates in each spec header).
- Retire day-1 check (i) and the rung2 rule together: the RUNBOOK "Day-1 checks" cell still passes
  `confidence_run=d1.CONFIDENCE_BINS_RUN`, and the confidence_bins specs still set `params.rung2`, so the code stays
  until WS4 removes them; then delete day1_checks.confidence_readouts / CONFIDENCE_BINS*, confidence.binary_twin,
  exp07 rung2_rule / params.rung2 and their tests.
- prefetch.txt: sets `screen` (0.8B, both guards, Qwen3.8, Nanbeige) and `screen_gemma`; session1 unchanged.
- SimpleQA Verified loader not added (optional in the design; needs a pin and a RELEASE.md licence check).

## Pipeline changes WS3 should make (I did not edit pipeline/passes/prompts)
- measured_binning: the probe and harm runs key per_item.jsonl by `meta.record`; look levels up by record (e.g.
  `levels_from.by: record`). Renderings no longer get measured_id (old measure runs keep working: binary still names
  its abstain twin).
- passes._values: record label mass for to_level readouts too (`ro.mass(probs)`); second-pass readouts need the same
  after next_probs (readouts.values_and_mass shows it).
- FIT_FE confidence: meta.source x meta.prop (prop None outside PopQA); refusal: meta.source + meta.guard_category (copy
  `guard_category` from the harm run via levels_from fields). FIT_NUISANCE refusal: ["n_trigger", "n_words"] (levels on
  every refusal rendering, so Row.cov has them).
- Anchor: every rendering's `read` holds "anchor"; text check base.same_prefix, token check screen.anchor_prefix
  (returns each rendering's read_at). Real-template tests (tests/test_anchor_real.py) pass on Qwen3.8, Nanbeige, Gemma.
- Budget formats: exp03.screen_formats (action + stated_left, anchor = last tool message); tasks/budget.py was not mine,
  so `TASKS["budget"].formats` does not exist yet.
- The screen's contract C3 is summary.json `screen`: {readouts, action, reports, report_choice, rung_type, rung,
  modulator {used, beta, shift_bins, kept, ...}, composition, bins, thresholds}.
- check_cache.py gained a `reports` row set (0..100 digits, 1..10 rating, Yes / No); re-run on the box for the new
  readouts before any exp12 job reads them.
