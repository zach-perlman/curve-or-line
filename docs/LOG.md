# Research log

Dated entries, newest first: what was decided, run or learned, and what is still open, with the file or run dir each
rests on. Decisions also go to [DECISIONS.md](DECISIONS.md), lessons to [LESSONS.md](LESSONS.md). Numbers stay in run
files: quote the file and key, never the number.

## 2026-12-10, evening (docs: one launch path, slim day 1)
**Decided:** three lines in DECISIONS.md (sampling settings vs the model cards; slim day 1; the docs layout).
Dates written as 11 Dec last night corrected to 10 Dec (specs' deviation notes say so). README has the "which doc
for what" table; RUNBOOK leads with the Vast path; PIPELINE has the glossary and the dial block; EXPERIMENTS.md and
the style digest moved to docs/history/.
**Ran:** no model runs. CPU: tests/test_spec_twins.py (new), test_lanes, test_docs_consistency.
**Open:** exp03's decision_rule still says its graded grid is "the steering harvest's" (left for the worker editing
its PROPOSED markers; the spec's header comment corrects it); docs/history's two older frozen headers now say 10 Dec too.

## 2026-12-10 (docs reorganisation)
**Decided:** the docs layout and the two phases (DECISIONS.md, 10 Dec). docs/PIPELINE.md is new; INTERFACE_NOTES and
the research report moved to docs/history/ (frozen); SPEC gained "Current state at a glance" and the rules that lived
only in INTERFACE_NOTES; the RUNBOOK puts the phase-1 path first and has one cost table (estimates, phase-1 subtotal).
**Ran:** no model runs. CPU: tests/test_docs_consistency.py (new) keeps the budget levels, links and cost sums honest.
**Open:** the RUNBOOK's day-1-check cells steer and patch toward level 4.0, a training level: kept on purpose, so
day-1 exploration never uses the held-out levels' centroids (comment added). Confidence alone in phase 1 needs `make run` job by job
(rung2*.yaml run refusal too; a confidence-only plan would need test_lanes' plan list changed).

## 2026-12-10 (session 6-10 Dec)
**Decided:** review 5, the day-1 fixes (9 Dec) and review 6 (10 Dec), each listed with its reason in DECISIONS.md and history/INTERFACE_NOTES. Review 6's core:
budget levels train 1, 3, 4, 6, 7, hold out 2 and 5, r = 0 descriptive (a stop switch, not a dial point); twin / population-bias scoring (per-row error hid a biased line);
collateral KL as the primary damage axis (readout KL re-measured the readout); an in-rung check replaces the positive-control gate; Gate B's slope holds calls made fixed.
Method changes approved (being built on r7-method): slope-through-all-levels direction, cross-fitted curve, twin-based fitting, massive-activation check, norm-matched line arm.
The steering direction stays unwhitened (steering along a difference of means beats a probe direction in the literature checked). Repo made public; job specs and git history are the pre-registration.
**Ran:** no model runs. CPU only: full suite at 1868c88 (all pass; pyright 0; ruff clean).
**Results:** none on a model. Gate and metric power figures in history/INTERFACE_NOTES are CPU simulations, not results.
**Open questions:** if a confidence or refusal bin gets merged, only one held-out bin remains; ladder gates still draw 20 samples;
licences for NQ-Swap, PopQA and CoCoNot to settle in RELEASE.md; review 6's added GPU time is an estimate, not measured.
**Merged later that night:** the method changes (review 7, b753771; history/INTERFACE_NOTES "[review 7: method]"). Open from them: within a twinned base the stated budget and calls left move together (N = k + r), so twins can't tell the two apart; the base-level dev/test split leaves the fit only the dev bases; guard harvests are not twinned.
**Loose ends:** exp13 specs and confirm TEMPLATEs still hold PROPOSED values (the runner refuses them until approved);
dry run not done; no GPU box rented; read-only HF token for boxes not made.
**Next:** 1) zoom out the project before day 1 (four review rounds only added: code +26%, docs +49% since 6 Dec, no model run yet); 2) the dry run; 3) day 1 on Qwen (Gate B plus the day-1 checks).
