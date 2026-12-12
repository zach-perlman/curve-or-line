# Research log

Newest first: what was run, decided or learned, and what is open, with the run dir or file each entry rests on.
Numbers stay in run files: quote the file and key, never the number. Decisions go to [DECISIONS](DECISIONS.md),
mistakes to [LESSONS](LESSONS.md).

## 2026-12-12: day 1 (part), then the scope changed
- **Run on the H200 (explore only):** day 1 started on Qwen3.8-27B (sanity, cache check, budget previews,
  budget_design_compare, budget_steer_preview; their run dirs under `runs/explore/` and `cache/`). months_curve_check
  crashed in the pick's noise rule (`geometry._draw_halves`: "need >= 2 items per level"): 6 months problems per
  month left 1 per cross-fit fold's fit. Fixed by 22 problems per month (tasks/months.py; dated deviations on the five
  months specs); it reruns with the rest of day 1.
- **Decided (Zach):** the safety rungs lead (confidence, refusal, sycophancy on Qwen3.8-27B and the replication model
  Nanbeige4.3-33B: phase 1); budgets become the methods anchor and, with lists and the third model Gemma-4-31B-it,
  phase 2 ([DECISIONS](DECISIONS.md) "Question and scope"; plans and sessions:
  [RUNBOOK](RUNBOOK.md) "Sessions at a glance").
- **Next:** the rest of day 1 (`configs/plans/day1.yaml`): rung-2 bins on both models, months_curve_check, Gemma's
  sanity and cache check, the day-1 checks for rung 2.

## 2026-12-06 to 2026-12-10: preparation
- **Exists:** the full pipeline (exp00-exp14), every job spec for Qwen3.6-27B and Gemma-4-31B-it, the session plans
  for both phases, and a CPU test suite on tiny random models, including worlds whose answer is known.
- **Run on a model:** nothing. No GPU box has been rented; every time and cost is an estimate.
- **Open:** PROPOSED values in the exp13 specs and confirm templates await sign-off; the licences of PopQA, NQ-Swap
  and CoCoNot are unclear ([RELEASE](../RELEASE.md)).
- **Next:** the dry run on a cheap GPU, then day 1 on the H200: sanity, cache checks, Qwen's Gate B, day-1 checks.

Future entries go above this one, newest first, one dated heading each.
