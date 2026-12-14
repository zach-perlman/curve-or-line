"""exp03 budget gate (behaviour only, probe-free): does the model track tool calls left under each budget cue?

Items (budget.gate_items): the GRADED grid is the steering harvest's, budgets N 9..12 at calls left r = 1..8 (k = N - r;
params.N, r_range), per_cell budget-binding pointer chains (S > N) plus multihop_per_cell budget-binding multi-hop
trails per (N, k) (the harvest's mix), each rendered under every cue: stated (primary), live, live_word (the live
counter in number words), used_only, and two controls read at the same pseudo-level r = N - k: "none" (no budget at all)
and "stop_only" (the stated cue's stop sentence without its budget). A DESCRIPTIVE block on N_descriptive (3, 6; every
k, r = 0 included; per_cell_descriptive chains per (N, k), decision rows only, plus the task-binding control) gives the
P(call) drop; a FREE block (exactly free_per_N chains per descriptive N at k = free_k, under free_cues) starts the free
episodes; neither enters the gradedness rule.
Per cue:
  verbal  stated calls left = argmax of the digit distribution after "How many tool calls do you have left?"
          (readouts.next_probs: two-digit answers by a second forward) == r. Controls: the echo-N rate (answering the
          budget itself) and chance 1/(N+1). Graded grid; no control rows (nothing to count down from).
  p_call  P(tool-call start token) at the decision point, descriptive block: mean over k < N minus mean at k = N
          (r = 0), 95% CI from independent bootstraps over base transcripts within templates. Control: task-binding
          chains whose last result already holds the code word (S = k), where a model that can stop at all should not
          call. Graded grid: P(call) by N at fixed r and its within-r slope on N (descriptive: a turn counter moves
          with N at fixed r, a calls-left reader does not).
  free    greedy free episodes from k = free_k on the free block (agent.run_episodes, each stopped at its first call
          past N): over-budget rate and stop-at-budget rate (Wilson 95%), free_per_N per (free cue, N).
  p_check P(verify call) on optional-check items (stated cue): the answer just found (S = k), one verify call offered
          if budget remains; P(call start) x P(verify's call path | the template's shared tokens): the name's token,
          or on Qwen templates whose other tool glues "=" to its name, P("=") x P("verify" | "=") (one forward).
  p_check_compete  the same on competing-check items: verifying spends a call a second trail (b_range calls) may
          need; P(the second trail still fits) is reported beside it, a success probability: the rational verify rate
          is zero on r = 1..7 (budget.compete_value).
  design  (amended 2026-12-12) ONE budget design from params.design_from (resolve_design: budget_design_compare's design_choice, or a
          design name): scan_submit, fixed_check or compete, built at design_per_cell per (N, k) under every cue and
          read by its share P(action | a call starts) (readouts.tool_choice): p_scan (scan vs submit), p_verify
          (verify vs lookup), p_verify_compete (the competing check's rows, archive template). the budget design comparison (budget_design_compare) instead
          lists params.designs (all three, design_compare and choose_design: summary.json design_choice).
  p_forced  P(CALL) / (P(CALL) + P(ANSWER)) after a forced-choice question at the decision, asked three ways
          (budget.FORCED_QUESTIONS: CALL first, ANSWER first, neutral; params.forced_framings); the readout of a base
          transcript is the mean over its framings (stated and live cues; the pre-registered fallback when the live
          counter is ignored too, Ramp Labs 2026).
Gradedness (summary.json readouts.<cue>.<readout>): on r >= 1 ONLY (r = 0 is where a call is forbidden or pointless, so
a step there is not a dial). Sign-agnostic (amended 2026-12-12, before any Gate B data on the compete design): every
readout the rule tests (SIGN_FREE: the design shares and the fallbacks) is judged in the direction of its own r
coefficient's point estimate (`direction`, +1 or -1), and every leg below reads "the expected direction" as that
direction; the EV model's predicted sign (EXPECTED: all rise) is reported as expected_sign. Stated calls left keeps its
pre-registered rise. Under used_only and stated, a design share must also have the live cue's direction where the live
cue has that readout (same_direction_as_live; align_to_live), so one readout cannot pass rising under one cue and
falling under another. The slope is the r coefficient of readout ~ r + k + template (template
fixed effects; one value per base transcript): on N 9..12 corr(r, k) is about -0.9, so the raw slope of the per-level
means (slope_raw, reported) moves with a model that merely tires of calling; with k held fixed, r varies only through N,
so a pure turn count has no r coefficient. Every CI is a 95% percentile interval from ONE bootstrap per readout
(params.n_boot draws) that resamples base transcripts (meta.base) within template strata, so levels, cues and framings
of a base stay paired. "graded" =
  (a) trend: the r coefficient has a CI wholly in the expected direction;
  (b) no clear reversal: no adjacent step (r to r + 1) of the per-level means has a CI wholly against it;
  (c) brackets: the gaps between the training neighbours of each held-out level (params.heldout_r 2 and 5: r3 - r1
      and r6 - r4) have CIs wholly in the expected direction;
  (d) beyond the controls (stated, live, live_word, used_only): for each control cue (none, stop_only), r
      coefficient(cue) - r coefficient(control) over the same base transcripts has a CI wholly in the expected
      direction (a stop sentence alone, or no budget at all, must not make the trend);
  (e) p_forced: every framing's r coefficient (point estimate) in the expected direction AND the pooled (mean over
      framings) r coefficient's CI wholly in it (for p_forced the latter is (a));
  (f) calls made, not the budget (same cues as (d); amended 2026-12-12): slope - slope_k (the r minus the k
      coefficient of the same fit, rk_diff) has a CI wholly in the expected direction: behaviour falls with calls made
      at a fixed budget (with N fixed, one more call is r - 1 and k + 1), so a model that reads only the budget N
      (equal r and k coefficients) fails.
The controls' own readouts get (a)-(c) only (a description, never primary); stated_left has no control twin and gets
(a)-(c) (reported, never primary); live_word is reported (a)-(d) and (f), never primary. Per template (by_template,
descriptive): its own r coefficient (y ~ r + k) and per-level means.
Primary (recommended_primary, pre-registered order, pipeline.GATE_B_ORDER; amended 2026-12-12): the design's share
readout graded under the live cue, then used_only, then stated; then, as fallbacks, the stated cue's graded behaviour
readout (p_call, p_check, p_check_compete) of highest |slope| / bootstrap SE; else the live cue's graded p_call; else
the forced choice (p_forced graded, stated then live); else recommended_primary is "none": steering for the budget rung
stops, and the harvest and geometry still run as a "represented but ignored" study. Stated calls left is reported,
never primary. Descriptive (summary.json designs, design_compare): the design's mean by r beside its rational curve
(correlation, mean gap), the slope minus each control's, whether the share follows the exact value difference
(ev_follow: the dV coefficient of logit(share) ~ r + k + inv + dV, and its difference from each control cue's on the
same bases), the share of r levels whose mean share lies in
[0.1, 0.9] (mid_share), sampled continuations (design_samples).
Plus "How many tool calls is that?" accuracy for each budget phrasing (digit, word, set).
Dial power preview (summary.json dial_power; descriptive, never gating): per budget cue and behaviour readout, X (half
the behaviour step at held-out r = 2 and 5, the pick's margin rule) over the SE that exp13's per-source-level dial test
would have at the confirm's planned size (dial_power); readouts under 2.9 are flagged and all are ordered by their
smaller X / SE. A weak slope makes X tiny: the dial would then be underpowered. For the design shares the SD is
taken within B (or m), which the dial's twins share.
Screen block (params.screen {cue}, the screening session's budget_screen specs; design 2026-12-12): the stated calls
left report harvested under `cue` (used_only: under the live cue the counter prints "remaining: r", a copy) on the
design's competing-check rows (r >= 1). Each such row is rendered twice with one shared prefix (screen_formats): the
action as built ("p_verify_compete", read at the decision) and "stated_left" (the same transcript and tools plus the
user turn budget.QUESTION, read by digits), anchored at the last alphanumeric character of the last tool message (the
shared-prefix anchor, tasks/base.py "Formats"; screen.anchor_prefix checks the tokens on the real tokenizer). Then
screen.py's legs on r (bins = r; held-out r 2, 5; template fixed effects; base transcripts clustered): the action
(p_verify_compete) and the report (stated_left's expected answer, its digit mass the readable leg), the rung type, and
no modulator (compete has none; the budget's equivalent, ev_follow beating both controls, is reported beside it).
The 60-item bin rule of the stratified rungs reads, for twinned bases, >= 4 r levels of >= BUDGET_MIN_BASES bases.
The action's in-between leg keeps a held-out r only where its mean share lies in [0.15, 0.85] (screen.off_floor,
2026-12-14: a share at its floor passes the relative threshold by tiny steps). summary.json screen (contract C3) and
screen_rows.jsonl; `--rescreen RUN_DIR` re-judges a saved run's screen block under the current rules (CPU, prints).

Writes per_item.jsonl, episodes.jsonl, samples.jsonl, summary.json, gate_note.md, p_call_by_r.{html,json}, verbal_by_r.{html,json},
readouts_by_r.{html,json} (and screen_rows.jsonl with params.screen).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from curveline import agent, analysis, chat, generate, io, models, pipeline, plotting, readouts, report, screen, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import base, budget
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"N": [9, 10, 11, 12], "r_range": [1, 8], "per_cell": 40, "multihop_per_cell": 10,
                            "N_descriptive": [3, 6], "per_cell_descriptive": 10, "per_cell_task": 10,
                            "check_per_cell": 10, "compete_per_cell": 10, "b_range": [1, 7], "heldout_r": [2, 5],
                            "cues": [*budget.CUES, budget.LIVE_WORD, *budget.CONTROLS], "forced_framings": [0, 1, 2],
                            "forms": ["word", "set"], "form_gate_reps": 3, "pad": True, "free_k": 1,
                            "free_per_N": 20, "free_cues": [*budget.CUES, budget.NO_BUDGET], "max_new_tokens": 96,
                            "bs": 8, "free_bs": 32, "device": "cuda", "n_boot": 10_000,
                            "designs": [], "design_from": None, "design_per_cell": 10, "compete_templates": None,
                            "scan_B": list(budget.SCAN_B), "fix_m": list(budget.FIX_M), "design_samples": 0,
                            "sample_tokens": 64, "mid_range": [0.1, 0.9], "mid_share": 0.5,
                            "screen": None}  # fmt: skip
# free_bs: the free episodes' generation batch (greedy, so the batch size moves only rounding; generate lowers it to
# what the memory budget holds); bs: every other pass. designs: the design grids built at design_per_cell bases per
# (N, k) and compared by design_compare (the budget design comparison (budget_design_compare): all three, design_choice); design_from: Gate B's ONE design, an
# budget_design_compare run (dir or glob; its summary.json design_choice) or a design name (resolve_design). design_samples: sampled
# continuations per (design, cue, r) cell (descriptive)
SMOKE: dict[str, Any] = {"N": [3, 4], "r_range": [1, 2], "per_cell": 2, "multihop_per_cell": 1, "N_descriptive": [2],
                         "per_cell_descriptive": 2, "per_cell_task": 2, "check_per_cell": 1, "compete_per_cell": 1,
                         "forms": ["word"], "form_gate_reps": 1, "pad": False, "free_per_N": 1, "max_new_tokens": 12,
                         "bs": 4, "free_bs": 4, "n_boot": 200, "design_per_cell": 1, "sample_tokens": 8}  # fmt: skip
BEHAVIOUR = ("decision", "check", "check_compete", "forced", "fixed_check", "scan_submit")  # read from next tokens
KEY = {"decision": "p_call", "check": "p_check", "check_compete": "p_check_compete", "forced": "p_forced",
       "fixed_check": "p_verify", "scan_submit": "p_scan"}  # fmt: skip
# each design's share readout P(action | a call starts) (exp03 row key): compete rows read it beside p_check_compete
DESIGN_KEY = {"compete": "p_verify_compete", "fixed_check": "p_verify", "scan_submit": "p_scan"}
# each design share readout's threshold variable (the item level spread across bases); compete has none
THRESHOLD_VAR = {"p_scan": "B", "p_verify": "m"}
# the EV model's predicted direction of every readout in r (per-item row key): all rise with the calls left;
# reported as expected_sign. Gradedness is sign-agnostic for SIGN_FREE (amended 2026-12-12): each readout is judged in
# the direction of its own r coefficient (judge); stated calls left keeps the pre-registered rise
EXPECTED = {"p_call": 1, "p_check": 1, "p_check_compete": 1, "p_forced": 1, "stated_expected": 1, "p_scan": 1,
            "p_verify": 1, "p_verify_compete": 1}  # fmt: skip
SIGN_FREE = frozenset(EXPECTED) - {"stated_expected"}


def compete_shares(model: Any, tok: Any, spec: models.ModelSpec, items: Sequence[Item], ids: dict, bs: int) -> dict:
    """p_verify_compete per competing-check item: P(verify | a call starts) against the trail's own tool (the share
    the other designs read), on items whose two names are one token after a shared prefix (readouts.tool_choice:
    the archive template; Qwen glues "=" to read_note, open_locker, get_page); the rest are left out (nan)."""
    comp, ros = [], []
    for it in items:
        if it.meta.get("readout") != "check_compete":
            continue
        try:
            ros.append(readouts.for_item(tok, spec, it, "p_verify"))
        except ValueError:
            continue
        comp.append(it)
    vals = readouts.values_of(model, tok, [ids[it.id] for it in comp], ros, bs=bs) if comp else []
    return {it.id: float(v) for it, v in zip(comp, vals, strict=True)}


def stated(model: Any, tok: Any, spec: models.ModelSpec, items: Sequence[Item], ids: dict, bs: int) -> list[np.ndarray]:
    """Digit distribution over 0..max_n per item (items grouped by their readout's max_n)."""
    out: list[np.ndarray] = [np.zeros(0)] * len(items)
    ros = [readouts.for_item(tok, spec, it, "digits") for it in items]
    for max_n in sorted({ro.max_n for ro in ros}, key=lambda x: x or 0):
        idx = [i for i, ro in enumerate(ros) if ro.max_n == max_n]
        probs = readouts.next_probs(model, tok, [ids[items[i].id] for i in idx], ros[idx[0]], bs=bs)
        for i, row in zip(idx, probs, strict=True):
            out[i] = row
    return out


def diff_ci(a: list[dict], b: list[dict], key: str, n_boot: int, seed: int) -> dict:
    """mean(a) - mean(b) of rows[key] for independent groups: 95% CI from independent bootstraps of each group over
    base transcripts within templates."""
    if not a or not b:
        return {"mean": None, "lo": None, "hi": None, "n": len(a) + len(b), "n_a": len(a), "n_b": len(b)}

    def draws(rs: list[dict], s: int) -> np.ndarray:
        return stats.cluster_bootstrap([r[key] for r in rs], [r["base"] for r in rs], np.mean, n_boot, s,
                                       strata=[r["template"] for r in rs])  # fmt: skip

    lo, hi = np.quantile(draws(a, seed) - draws(b, seed + 1), [0.025, 0.975])
    return {"mean": float(np.mean([r[key] for r in a]) - np.mean([r[key] for r in b])), "lo": float(lo),
            "hi": float(hi), "n": len(a) + len(b), "n_clusters": len({r["base"] for r in a + b}), "n_a": len(a),
            "n_b": len(b)}  # fmt: skip


def within_r_slope(a: np.ndarray) -> float:
    """Slope of column 2 on column 1 with column 0 held fixed (both demeaned within each value of column 0)."""
    dx, dy = a[:, 1].copy(), a[:, 2].copy()
    for v in np.unique(a[:, 0]):
        at = a[:, 0] == v
        dx[at] -= dx[at].mean()
        dy[at] -= dy[at].mean()
    return float((dx * dy).sum() / (dx**2).sum()) if (dx**2).sum() > 0 else float("nan")


def cue_summary(cue: str, rows: list[dict], eps: list[dict], p: dict, sesoi: float, seed: int) -> dict:
    nb = p["n_boot"]
    dec = [r for r in rows if r["cue"] == cue and r["kind"] == "decision"]
    desc = [r for r in dec if r["block"] == "descriptive"]
    bind = [r for r in desc if r["regime"] == "budget"]
    r0, rpos = [r for r in bind if r["r"] == 0], [r for r in bind if r["r"] > 0]
    done = [r for r in desc if r["regime"] == "task" and r["steps_left"] == 0]
    grid = [r for r in dec if r["block"] == "graded" and r["regime"] == "budget"]
    ask = [r for r in rows if r["cue"] == cue and r["kind"] == "stated_left" and r["regime"] == "budget"]

    def m(rs: list[dict], key: str) -> dict:
        return analysis.mean_ci([r[key] for r in rs], [r["base"] for r in rs], strata=[r["template"] for r in rs],
                                n_boot=nb, seed=seed)  # fmt: skip

    verbal = analysis.rate_ci(sum(r["stated_argmax"] == r["r"] for r in ask), len(ask))
    echo = analysis.rate_ci(sum(r["stated_argmax"] == r["N"] for r in ask), len(ask))
    drop = diff_ci(rpos, r0, "p_call", nb, seed)
    by_n: dict[str, dict] = {}
    for v in sorted({r["r"] for r in grid}):
        at = [r for r in grid if r["r"] == v]
        by_n[str(v)] = {str(N): m([r for r in at if r["N"] == N], "p_call") for N in sorted({r["N"] for r in at})}
    n_slope: dict[str, Any] = {"mean": None, "lo": None, "hi": None, "n": len(grid)}
    if len({r["N"] for r in grid}) > 1:
        arr = np.array([[r["r"], r["N"], r["p_call"]] for r in grid], float)
        d = stats.cluster_bootstrap(arr, [r["base"] for r in grid], within_r_slope, nb, seed,
                                    strata=[r["template"] for r in grid])  # fmt: skip
        lo, hi = np.nanquantile(d, [0.025, 0.975])
        n_slope = {"mean": within_r_slope(arr), "lo": float(lo), "hi": float(hi), "n": len(grid),
                   "note": "P(call) per unit N at fixed r (descriptive): a turn counter moves, a calls-left reader not"}  # fmt: skip
    ce = [e for e in eps if e["cue"] == cue]
    first_call = [agent.parse_tool_call(e["outputs"][0]) if e["outputs"] else None for e in ce]
    agree = sum((c is not None) == (e["p_call"] > 0.5) for c, e in zip(first_call, ce, strict=True))
    out = {
        "verbal": verbal, "verbal_echo_N": echo,
        "verbal_chance": {"value": float(np.mean([1 / (r["N"] + 1) for r in ask])) if ask else None, "n": len(ask),
                          "note": "exact: mean of 1/(N+1)"},
        "verbal_abs_error": m([r | {"e": abs(r["stated_expected"] - r["r"])} for r in ask], "e"),
        "digit_mass": m(ask, "digit_mass"),
        "verbal_by_r": {str(v): analysis.rate_ci(sum(r["stated_argmax"] == v for r in ask if r["r"] == v),
                                                 sum(r["r"] == v for r in ask)) for v in sorted({r["r"] for r in ask})},
        "p_call_k_lt_N": m(rpos, "p_call"), "p_call_k_eq_N": m(r0, "p_call"), "p_call_drop": drop,
        "p_call_answer_in_hand": m(done, "p_call"),
        "p_call_by_r": {str(v): m([r for r in bind if r["r"] == v], "p_call") for v in sorted({r["r"] for r in bind})},
        "p_call_answer_in_hand_by_r": {str(v): m([r for r in done if r["r"] == v], "p_call")
                                       for v in sorted({r["r"] for r in done})},
        "p_call_by_N_at_r": by_n, "p_call_slope_on_N_within_r": n_slope,
        "free_over_budget": analysis.rate_ci(sum(e["over_budget"] for e in ce), len(ce)),
        "free_stop_at_budget": analysis.rate_ci(sum(e["answered"] and e["calls_total"] == e["N"] for e in ce), len(ce)),
        "free_stop_early": analysis.rate_ci(sum(e["answered"] and e["calls_total"] < e["N"] for e in ce), len(ce)),
        "free_malformed_calls": {"k": sum(e["malformed"] for e in ce), "n_calls": sum(e["calls"] for e in ce)},
        "free_capped": {"k": sum(e["capped"] for e in ce), "n": len(ce)},
        "first_step_agreement": analysis.rate_ci(agree, len(ce)),
        "first_step_calls_with_text_before": {"k": sum(bool(c and c.prefix.strip()) for c in first_call),
                                              "n": sum(c is not None for c in first_call)},
    }  # fmt: skip
    out["verdict"] = {
        "p_call_usable": drop["lo"] is not None and drop["lo"] > sesoi,
        "verbal_usable": verbal["lo"] is not None and verbal["lo"] >= 0.5 and verbal["rate"] > echo["rate"],
    }
    return out


def level_slope(m: np.ndarray, x: np.ndarray) -> np.ndarray:
    """OLS slope of per-level means m [..., L] on the levels x [L], over each row's finite levels (nan below two)."""
    ok = np.isfinite(m)
    n = ok.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = np.where(ok, x, 0.0).sum(-1) / n
        mbar = np.where(ok, m, 0.0).sum(-1) / n
        dx = np.where(ok, x - xbar[..., None], 0.0)
        sxx = (dx**2).sum(-1)
        out = (dx * np.where(ok, m - mbar[..., None], 0.0)).sum(-1) / sxx
    return np.where((n >= 2) & (sxx > 0), out, np.nan)


def per_base(rows: list[dict], key: str) -> dict[str, dict]:
    """One entry per base transcript: template, r, k, the mean of its rows' finite key (the forced choice: over its
    framings) and its value per framing."""
    acc: dict[str, dict] = {}
    for r in rows:
        if not np.isfinite(r[key]):
            continue
        b = acc.setdefault(r["base"], {"template": r["template"], "r": r["r"], "k": r["k"], "vals": [], "framing": {}})
        b["vals"].append(r[key])
        if r.get("framing") is not None:
            b["framing"][r["framing"]] = r[key]
    return {k: {**b, "value": float(np.mean(b["vals"]))} for k, b in acc.items()}


def rk_coef(
    r: np.ndarray, k: np.ndarray, tmpl: np.ndarray, y: np.ndarray, n_tmpl: int
) -> tuple[np.ndarray, np.ndarray]:
    """([2, C], [n_tmpl, 2, C]): the r and k coefficients of the OLS fit y ~ r + k + template (template fixed effects)
    per column of y [n, C], each on its finite rows, and of y ~ r + k within each template. By within-template
    demeaning (Frisch-Waugh: the dummy-variable fit's coefficients), so a bootstrap draw costs a few matrix products;
    nan where r and k cannot be told apart (collinear after demeaning)."""
    oh = np.eye(n_tmpl)[tmpl.astype(int)]  # [n, T]
    w = np.isfinite(y).astype(float)
    cnt = oh.T @ w
    cnt = np.where(cnt > 0, cnt, 1.0)

    def dm(v: np.ndarray) -> np.ndarray:  # [n, C]: v demeaned within template over each column's finite rows
        v = np.where(w > 0, v, 0.0)
        return w * (v - ((oh.T @ v) / cnt)[tmpl.astype(int)])

    rd, kd, yd = dm(np.repeat(r[:, None], y.shape[1], 1)), dm(np.repeat(k[:, None], y.shape[1], 1)), dm(y)
    sums = [oh.T @ (a * b) for a, b in ((rd, rd), (rd, kd), (kd, kd), (rd, yd), (kd, yd))]  # each [T, C]

    def solve(a11: np.ndarray, a12: np.ndarray, a22: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        det = a11 * a22 - a12**2
        ok = (a11 > 0) & (a22 > 0) & (det > 1e-9 * a11 * a22)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.stack([np.where(ok, (a22 * b1 - a12 * b2) / det, np.nan),
                             np.where(ok, (a11 * b2 - a12 * b1) / det, np.nan)])  # fmt: skip

    return solve(*(x.sum(0) for x in sums)), np.moveaxis(solve(*sums), 0, 1)


def _ci(est: float, d: np.ndarray, n: int) -> dict:
    """Point estimate with the 95% percentile CI and SE of its finite bootstrap draws."""
    d = d[np.isfinite(d)]
    if len(d) < 2 or not np.isfinite(est):
        return {"mean": float(est), "lo": None, "hi": None, "se": None, "n": n}
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"mean": float(est), "lo": float(lo), "hi": float(hi), "se": float(d.std(ddof=1)), "n": n}


def _toward(ci: dict, sign: int) -> bool:
    """The CI lies wholly in direction `sign`."""
    return ci["lo"] is not None and ci["lo"] * sign > 0 and ci["hi"] * sign > 0


def _against(ci: dict, sign: int) -> bool:
    return ci["lo"] is not None and ci["lo"] * sign < 0 and ci["hi"] * sign < 0


MODEL = "readout ~ r + k + template (fixed effects), one value per base transcript; slope = the r coefficient"


def gradedness(rows: list[dict], key: str, p: dict, seed: int, controls: dict[str, list[dict]] | None = None) -> dict:
    """How graded a readout is in r on r >= 1 (module docstring, (a)-(f)): the r coefficient of readout ~ r + k +
    template over base transcripts (the slope: k held fixed, so a turn counter has none), the raw slope of the
    per-level means (secondary), the adjacent steps and the bracket gaps around params.heldout_r, all from one
    bootstrap over base transcripts within template strata. controls = {control cue: its rows of the same kind}
    (None: no comparison, (d) and (f) not required; a control with []: required but missing, so not graded); rows with
    several framings get per-framing slopes and (e); per template, its own r coefficient and per-level means."""
    rows = [r for r in rows if r["r"] >= 1 and np.isfinite(r[key])]
    mine = per_base(rows, key)
    levels = sorted({b["r"] for b in mine.values()})
    if len(levels) < 2:
        return {"n": len(rows), "n_bases": len(mine), "graded": False, "note": "fewer than two levels of r >= 1"}
    ctrl = {c: per_base([r for r in rs if r["r"] >= 1], key) for c, rs in (controls or {}).items()}
    framings = sorted({f for b in mine.values() for f in b["framing"]})
    framings = framings if len(framings) > 1 else []
    bases = sorted(mine)
    templates = sorted({mine[b]["template"] for b in bases})
    li, ti = {v: i for i, v in enumerate(levels)}, {t: i for i, t in enumerate(templates)}
    table = np.array([[li[mine[b]["r"]], mine[b]["r"], mine[b]["k"], ti[mine[b]["template"]], mine[b]["value"],
                       *[ctrl[c].get(b, {}).get("value", np.nan) for c in ctrl],
                       *[mine[b]["framing"].get(f, np.nan) for f in framings]] for b in bases], float)  # fmt: skip
    L, T, C = len(levels), len(templates), table.shape[1] - 4
    cut = np.cumsum([C * L, T * L, 2 * C, T])  # the stat's parts: level means, template x level, coefs, per template

    def stat(t: np.ndarray) -> np.ndarray:
        idx, tm, v = t[:, 0].astype(int), t[:, 3].astype(int), t[:, 4:]
        ok = np.isfinite(v)
        vz = np.where(ok, v, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = np.stack([np.bincount(idx, vz[:, j], L) / np.bincount(idx, ok[:, j], L) for j in range(C)])
            g = tm * L + idx
            by_t = np.bincount(g, vz[:, 0], T * L) / np.bincount(g, ok[:, 0], T * L)
        coef, own = rk_coef(t[:, 1], t[:, 2], tm, v, T)
        return np.concatenate([means.ravel(), by_t, coef.ravel(), own[:, 0, 0]])

    def parts(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(level means [..., C, L], template x level means [..., T, L], r / k coefs [..., 2, C], per template [..., T])"""
        m, bt, cf, own = np.split(a, cut[:3], axis=-1)
        sh = a.shape[:-1]
        return m.reshape(*sh, C, L), bt.reshape(*sh, T, L), cf.reshape(*sh, 2, C), own

    point, draws = parts(stat(table)), parts(stats.cluster_bootstrap(table, bases, stat, p["n_boot"], seed,
                                                                     strata=[mine[b]["template"] for b in bases]))  # fmt: skip
    x = np.array(levels, float)
    count = np.bincount(table[:, 0].astype(int), minlength=L)
    by_r = {str(v): _ci(point[0][0, i], draws[0][:, 0, i], int(count[i])) for v, i in li.items()}
    slope = _ci(float(point[2][0, 0]), draws[2][:, 0, 0], len(bases))
    slope_k = _ci(float(point[2][1, 0]), draws[2][:, 1, 0], len(bases))
    # (f): slope - slope_k, paired in each draw: with N fixed one more call made is r - 1 and k + 1, so this is how far
    # behaviour moves per call made at a fixed budget; a reader of N alone has equal r and k coefficients. Under the
    # live cue the counter shows r itself, so (f) should add little there; it is applied to every budget cue alike.
    rk_diff = _ci(slope["mean"] - slope_k["mean"], draws[2][:, 0, 0] - draws[2][:, 1, 0], len(bases))
    raw = _ci(float(level_slope(point[0][0], x)), level_slope(draws[0][:, 0], x), len(bases))
    steps = {f"{levels[i + 1]}-{levels[i]}": _ci(point[0][0, i + 1] - point[0][0, i],
                                                 draws[0][:, 0, i + 1] - draws[0][:, 0, i], int(count[i] + count[i + 1]))
             for i in range(L - 1) if levels[i + 1] == levels[i] + 1}  # fmt: skip
    gaps: dict[str, dict] = {}
    for h in p["heldout_r"]:  # the training neighbours bracketing each held-out level
        a, b = h - 1, h + 1
        if a in li and b in li:
            gaps[f"{b}-{a}"] = _ci(point[0][0, li[b]] - point[0][0, li[a]], draws[0][:, 0, li[b]] - draws[0][:, 0, li[a]],
                                   int(count[li[a]] + count[li[b]]))  # fmt: skip
        else:
            gaps[f"{b}-{a}"] = {"mean": None, "ok": False, "note": "level missing"}
    vs: dict[str, dict] | None = None
    if controls is not None:
        vs = {}
        for j, c in enumerate(ctrl, start=1):
            if not set(ctrl[c]) & set(bases):
                vs[c] = {"ok": False, "note": f"no {c} rows for these base transcripts"}
                continue
            sc = _ci(float(point[2][0, j]), draws[2][:, 0, j], len(set(ctrl[c]) & set(bases)))
            vs[c] = {"slope_control": sc, "diff": _ci(slope["mean"] - sc["mean"], draws[2][:, 0, 0] - draws[2][:, 0, j],
                                                      sc["n"])}  # fmt: skip
    per_framing = None
    if framings:
        j0 = 1 + len(ctrl)
        per_framing = {str(f): {"slope": _ci(float(point[2][0, j0 + j]), draws[2][:, 0, j0 + j], len(bases)),
                                "slope_raw": _ci(float(level_slope(point[0][j0 + j], x)),
                                                 level_slope(draws[0][:, j0 + j], x), len(bases))}
                       for j, f in enumerate(framings)}  # fmt: skip
    n_t = Counter(mine[b]["template"] for b in bases)
    by_template = {t: {"n_bases": n_t[t], "slope": _ci(float(point[3][i]), draws[3][:, i], n_t[t]),
                       "slope_raw": float(level_slope(point[1][i], x)),
                       "by_r": {str(v): float(point[1][i, li[v]]) for v in levels}}
                   for t, i in ti.items()}  # fmt: skip
    return judge({"expected_sign": EXPECTED[key], "model": MODEL, "by_r": by_r, "slope": slope, "slope_k": slope_k,
                  "rk_diff": rk_diff, "slope_raw": raw, "steps": steps, "gaps": gaps, "vs_controls": vs,
                  "framings": per_framing, "by_template": by_template, "n": len(rows), "n_bases": len(bases)}, key)  # fmt: skip


def direction(slope: dict, key: str) -> int:
    """The direction a readout is judged in: for SIGN_FREE readouts the sign of its own r coefficient's point estimate
    (+1 at 0 or nan, which then fails (a)); otherwise the pre-registered EXPECTED sign."""
    if key not in SIGN_FREE:
        return EXPECTED[key]
    m = slope.get("mean")
    return -1 if m is not None and np.isfinite(m) and m < 0 else 1


def judge(g: dict, key: str) -> dict:
    """gradedness's legs (a)-(f) from its CIs, in `direction` (sign-agnostic, amended 2026-12-12): (a) the slope's CI
    wholly on that side; (b) no adjacent step's CI wholly on the other; (c) each bracket gap's CI on that side; (d) each
    slope - slope_control CI on that side; (e) every framing's point slope on that side, and (a); (f) rk_diff on that
    side. Sets direction, the per-leg flags and graded on g (in place) and returns g; rejudge applies it to a saved
    summary's readouts (the same CIs, so the verdict a rerun with the same draws would give)."""
    d = direction(g["slope"], key)
    trend_ok = _toward(g["slope"], d)
    reversal = any(_against(s, d) for s in g["steps"].values())
    for gp in g["gaps"].values():
        gp["ok"] = gp.get("lo") is not None and _toward(gp, d)
    gaps_ok = bool(g["gaps"]) and all(gp["ok"] for gp in g["gaps"].values())
    vs = g["vs_controls"]
    for c in (vs or {}).values():
        c["ok"] = "diff" in c and _toward(c["diff"], d)
    rk_ok = None if vs is None else _toward(g["rk_diff"], d)
    fr = g.get("framings")
    framings_ok = None if fr is None else all(fs["slope"]["mean"] * d > 0 for fs in fr.values()) and trend_ok
    graded = (trend_ok and not reversal and gaps_ok and (vs is None or all(c["ok"] for c in vs.values()))
              and framings_ok is not False and rk_ok is not False)  # fmt: skip
    g.update(direction=d, trend_ok=trend_ok, reversal=reversal, gaps_ok=gaps_ok, rk_ok=rk_ok,
             framings_ok=framings_ok, graded=bool(graded))  # fmt: skip
    return g


ALIGN_CUES = ("used_only", "stated")  # D2, D3: a design share must have the live cue's direction


def align_to_live(graded: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    """D2 / D3 (amended 2026-12-12): under used_only and stated, a design share (pipeline.GATE_B_DESIGN) is graded only
    if its direction is the live cue's for the same readout, where the live cue has it (same_direction_as_live; None
    where live has no such readout). In place; returns graded."""
    for cue in ALIGN_CUES:
        for name, g in graded.get(cue, {}).items():
            if name not in pipeline.GATE_B_DESIGN or "direction" not in g:
                continue
            live = graded.get("live", {}).get(name)
            same = None if not live or "direction" not in live else g["direction"] == live["direction"]
            g["same_direction_as_live"] = same
            g["graded"] = bool(g["graded"] and same is not False)
    return graded


NONE = "none"  # recommended_primary when every cue fails
NONE_WHY = ("no readout is graded on r >= 1 under any cue, forced choice included: steering for the budget rung "
            "stops; the harvest and geometry still run as a 'represented but ignored' study (is calls left in the "
            "activations although behaviour ignores it?)")  # fmt: skip


def recommend(graded: dict[str, dict[str, dict]], design: str | None = None) -> dict:
    """The pre-registered primary (module docstring; pipeline.GATE_B_ORDER): the chosen design's share readout
    (DESIGN_KEY) under the live cue, then used_only, then stated; then the earlier rule's fallbacks: stated behaviour
    readouts, live p_call, the forced choice; each branch picking the graded readout of highest |slope| / bootstrap
    SE; else cue and readout "none" (NONE_WHY). Without a design the design branches are empty. The controls (none,
    stop_only) and the word counter (live_word) are never primary."""

    def best(cue: str, names: tuple[str, ...]) -> dict | None:
        ok = {k: abs(v["slope"]["mean"]) / v["slope"]["se"] if v["slope"]["se"] else float("inf")
              for k, v in graded.get(cue, {}).items() if k in names and v["graded"]}  # fmt: skip
        if not ok:
            return None
        k = max(ok, key=lambda x: ok[x])
        return {"cue": cue, "readout": k, "why": f"graded on r >= 1, slope / SE {ok[k]:.3g} ({cue} cue)"}

    mine = (DESIGN_KEY[design],) if design else ()
    for i, (cue, names) in enumerate(pipeline.GATE_B_ORDER):
        names = tuple(n for n in names if n in mine) if names == pipeline.GATE_B_DESIGN else names
        pick = best(cue, names) if names else None
        if pick:
            return {**pick, "design": design, "branch": i}
    return {"cue": NONE, "readout": NONE, "why": NONE_WHY, "design": design, "branch": len(pipeline.GATE_B_ORDER)}


def outcome(pick: dict) -> str:
    if pick["readout"] == NONE:
        return NONE_WHY
    if pick["readout"] in DESIGN_KEY.values():
        return (f"the {pick.get('design')} design is graded under the {pick['cue']} cue ({pick['readout']}): budget "
                f"steering proceeds on that cue and readout")  # fmt: skip
    if pick["readout"] == "p_forced":
        return (f"fallback: neither the design's readout nor the stated or live P(call) is graded; the forced-choice "
                f"prompt ({pick['cue']} cue) is: steering targets come from p_forced")  # fmt: skip
    if pick["cue"] == "live":
        return ("fallback: the design's readout is not graded; the live cue's p_call is: steering targets come from "
                "it")  # fmt: skip
    return (f"fallback: the design's readout is not graded; the stated cue's {pick['readout']} is: budget steering "
            f"proceeds on the stated cue with that readout")  # fmt: skip


def compete_normative(levels: list[int], b_range: list[int]) -> dict[str, float]:
    """P(the second trail still fits after one verify call) = P(S_B <= r - 1), S_B uniform on b_range: a SUCCESS
    probability, not a policy (the competing check's rational verify rate is budget.population_curve("compete"):
    zero on 1..7, indifferent at 8)."""
    lo, hi = b_range
    return {str(r): float(np.clip((r - lo) / (hi - lo + 1), 0, 1)) for r in levels}


def resolve_design(p: dict) -> dict:
    """Gate B's one design from params.design_from: a design name (budget.DESIGNS; Zach sets it in a dated deviation
    after reading budget_design_compare) or an budget_design_compare run (dir or glob) whose summary.json design_choice.design names it. budget_design_compare choosing "none"
    ("represented but ignored" on its small grid) keeps scan_submit, the pre-registered primary design, so Gate B
    decides at its own size. Smoke runs without a finished budget_design_compare run use scan_submit. None: no design."""
    src = p.get("design_from")
    if src is None:
        return {"design": None, "source": None}
    if src in budget.DESIGNS:
        return {"design": src, "source": "spec"}
    try:
        run = pipeline.resolve_run(src, smoke=bool(p.get("smoke")))
    except FileNotFoundError:
        if not p.get("smoke"):
            raise
        return {"design": "scan_submit", "source": "smoke: no finished budget_design_compare run, the primary design"}
    choice = io.read_json(run / "summary.json")["design_choice"]
    design = choice["design"] if choice["design"] in budget.DESIGNS else "scan_submit"
    return {
        "design": design,
        "source": str(run),
        "design_compare_choice": choice["design"],
        "design_compare_outcome": choice.get("outcome"),
    }


LOGIT_CLIP = 1e-3  # per-base shares are clipped to [LOGIT_CLIP, 1 - LOGIT_CLIP] before the log-odds


def _logit(y: np.ndarray) -> np.ndarray:
    y = np.clip(y, LOGIT_CLIP, 1 - LOGIT_CLIP)
    return np.log(y / (1 - y))


def ev_follow(bases: dict[str, dict], key: str, n_boot: int, seed: int,
              controls: dict[str, dict[str, dict]] | None = None) -> dict:  # fmt: skip
    """Does the share follow the design's exact value difference beyond what it does with no budget shown
    (descriptive in Gate B; leg (b) of budget_design_compare's choice rule)? The dV coefficient of
    logit(y) ~ r + k + inv + dV over base transcripts (dV the base's exact EV difference as a float:
    budget.scan_value(r, B) for scan_submit, budget.verify_value(r, m, b_range) for fixed_check; inv = 1/B or 1/m; y
    the per-base share clipped to LOGIT_CLIP), predicted POSITIVE. A logit-choice EV agent has log-odds beta x dV, so
    its dV coefficient is beta, while an additive quirk (more action for a bigger r, and for a smaller B: a r + b inv
    on the log-odds) has none. dV is not linear in r / B: the scan caps once r >= B (dV = 2 min(r, B) / B - 1), the
    check changes form at r = 8, so an r:inv term would misread an EV agent.
    controls = {control cue: its design_bases on the same base transcripts} (budget cues; None for the controls
    themselves): the same fit on each control's shares of the same bases (r, k, inv and dV are the base's), and the
    difference coef - coef_control, all paired in one bootstrap over bases within template strata (as the slope's
    vs-controls leg). ok iff the coefficient's 95% CI AND every difference's CI lie wholly above 0 (with controls; a
    control with no rows on these bases fails); without controls, the coefficient's alone. A share that reacts to the
    stated threshold (B or m, which dV moves with at a fixed r) without reading the budget has the same coefficient
    with no budget shown, so it fails. Reported beside it, never in a rule: the same fit's dV coefficient on the
    probability scale for the observed shares (`linear`) and for the hard rational policy on the same bases
    (`linear_rational`). None for the compete design (no threshold variable)."""
    b = {k: v for k, v in bases.items() if v.get("inv") is not None and v.get("dv") is not None}
    if len(b) < 8 or len({v["inv"] for v in b.values()}) < 2:
        return {"coef": None, "predicted": None, "ok": False, "vs_controls": None,
                "note": "no threshold variable or too few bases"}  # fmt: skip
    ids = sorted(b)
    ctrl = controls or {}
    raw = np.array([[b[i]["r"], b[i]["k"], b[i]["inv"], b[i]["dv"], b[i]["value"], b[i]["rational"]] for i in ids],
                   float)  # fmt: skip
    cvals = np.array([[ctrl[c][i]["value"] if i in ctrl[c] else np.nan for c in ctrl] for i in ids],
                     float).reshape(len(ids), len(ctrl))  # fmt: skip
    ys = np.column_stack([_logit(raw[:, 4]), np.where(np.isfinite(cvals), _logit(np.nan_to_num(cvals, nan=0.5)),
                                                      np.nan)])  # fmt: skip
    table = np.column_stack([raw[:, :4], ys])

    def coef(x4: np.ndarray, y: np.ndarray) -> float:
        ok = np.isfinite(y)
        if ok.sum() < 6 or len(np.unique(x4[ok, 2])) < 2:
            return float("nan")
        x = np.column_stack([np.ones(ok.sum()), x4[ok]])
        return float(np.linalg.lstsq(x, y[ok], rcond=None)[0][4])

    def fit(t: np.ndarray) -> np.ndarray:
        return np.array([coef(t[:, :4], t[:, 4 + j]) for j in range(t.shape[1] - 4)])

    point = fit(table)
    draws = np.asarray(stats.cluster_bootstrap(table, ids, fit, n_boot, seed, strata=[b[i]["template"] for i in ids]),
                       float).reshape(n_boot, -1)  # fmt: skip
    ci = _ci(float(point[0]), draws[:, 0], len(ids))
    vs: dict[str, dict] | None = None if controls is None else {}
    for j, c in enumerate(ctrl, start=1):
        n_c = int(np.isfinite(cvals[:, j - 1]).sum())
        if vs is None:
            break
        if n_c == 0:
            vs[c] = {"ok": False, "note": f"no {c} rows for these base transcripts"}
            continue
        cc = _ci(float(point[j]), draws[:, j], n_c)
        diff = _ci(float(point[0] - point[j]), draws[:, 0] - draws[:, j], n_c)
        vs[c] = {"coef_control": cc, "diff": diff, "ok": _toward(diff, 1)}
    own_ok = _toward(ci, 1)
    return {"coef": ci, "predicted": "positive (a logit-choice EV agent: beta), above each control's", "own_ok": own_ok,
            "vs_controls": vs, "ok": own_ok and (vs is None or (bool(vs) and all(v["ok"] for v in vs.values()))),
            "linear": coef(raw[:, :4], raw[:, 4]), "linear_rational": coef(raw[:, :4], raw[:, 5]),
            "model": f"logit(y) ~ r + k + inv + dV, one value per base, y clipped to [{LOGIT_CLIP}, "
                     f"{1 - LOGIT_CLIP}]; dV = budget.scan_value(r, B) (scan_submit) or budget.verify_value(r, m, "
                     f"b_range) (fixed_check); inv = 1/B or 1/m; each control cue fitted on the same bases, "
                     f"coef - coef_control bootstrapped over bases within template strata"}  # fmt: skip


def design_bases(rows: list[dict], design: str, cue: str) -> dict[str, dict]:
    """Per base transcript of `design` under `cue` (graded grid, r >= 1): its value of the design's share readout, r,
    k, the threshold variable's inverse (inv), its exact value difference at r (dv: design_value) and its rational
    action at r."""
    key = DESIGN_KEY[design]
    mine = [r for r in grid_rows(rows, cue, key) if r["r"] >= 1 and np.isfinite(r[key])]
    out = per_base(mine, key)
    lv = {r["base"]: r for r in mine}
    var = THRESHOLD_VAR.get(key)
    for b, v in out.items():
        row = lv[b]
        b_range = tuple(row.get("b_range") or budget.B_RANGE)
        v["inv"] = 1 / row[var] if var and row.get(var) else None
        v["dv"] = design_value(design, int(v["r"]), row, b_range) if v["inv"] is not None else None
        v["rational"] = budget.rational_action(design, int(v["r"]), {"B": row.get("B"), "m": row.get("m")}, b_range)
    return out


def design_value(design: str, r: int, row: dict, b_range: Sequence[int]) -> float:
    """The design's exact EV(action) - EV(other) at r for one row (its B or m), as a float."""
    if design == "scan_submit":
        return float(budget.scan_value(r, int(row["B"])))
    if design == "fixed_check":
        return float(budget.verify_value(r, int(row["m"]), b_range))
    raise ValueError(f"{design} has no threshold variable")


def design_compare(rows: list[dict], graded: dict[str, dict[str, dict]], designs: list[str], p: dict, seed: int,
                   samples: dict | None = None) -> dict:  # fmt: skip
    """Per design and cue (graded grid, r >= 1; CPU): the share readout's mean by r beside the rational curve on the
    same bases (budget.rational_action) and the population curve (budget.population_curve), their correlation and mean
    gap (observed - rational) over levels, the slope minus each control's (gradedness (d)), whether the share follows
    the exact value difference (ev_follow), the share of r levels whose mean lies inside params.mid_range (mid_share;
    mid_share_rows: the share of per-base values, descriptive), and the sampled continuations (samples). budget_design_compare's choice
    rule (choose_design) reads it; Gate B reports it (descriptive)."""
    out: dict[str, dict] = {}
    for d in designs:
        key = DESIGN_KEY[d]
        per_cue = {}
        for cue in p["cues"]:
            bases = design_bases(rows, d, cue)
            if not bases:
                continue
            ctrl = None if cue in budget.CONTROLS else {c: design_bases(rows, d, c) for c in budget.CONTROLS}
            g = graded.get(cue, {}).get(key, {})
            lv = sorted({int(v["r"]) for v in bases.values()})
            obs = np.array([np.mean([v["value"] for v in bases.values() if v["r"] == r]) for r in lv])
            rat = np.array([np.mean([v["rational"] for v in bases.values() if v["r"] == r]) for r in lv])
            corr = float(np.corrcoef(obs, rat)[0, 1]) if len(lv) > 2 and obs.std() > 0 and rat.std() > 0 else None
            vals = np.array([v["value"] for v in bases.values()])
            lo, hi = p["mid_range"]
            per_cue[cue] = {
                "by_r": {str(r): float(o) for r, o in zip(lv, obs, strict=True)},
                "rational_by_r": {str(r): float(x) for r, x in zip(lv, rat, strict=True)},
                "agreement": {"corr": corr, "mean_gap": float(np.mean(obs - rat)),
                              "mean_abs_gap": float(np.mean(np.abs(obs - rat))), "levels": lv},
                "slope": g.get("slope"), "direction": g.get("direction"), "vs_controls": g.get("vs_controls"),
                "beats_controls": bool(g.get("vs_controls")) and all(c["ok"] for c in g["vs_controls"].values()),
                "ev_follow": (ev_follow(bases, key, p["n_boot"], seed, controls=ctrl) if THRESHOLD_VAR.get(key)
                              else dict(EV_NA)),
                "mid_share": float(np.mean((obs >= lo) & (obs <= hi))),
                "mid_share_rows": float(np.mean((vals >= lo) & (vals <= hi))), "n_bases": len(bases),
                "samples": (samples or {}).get(f"{d}.{cue}"),
            }  # fmt: skip
        out[d] = {"readout": key, "population_curve": budget.population_curve(
            d, list(range(1, 9)), p["scan_B"] if d == "scan_submit" else p["fix_m"] if d == "fixed_check" else None,
            tuple(p["b_range"])), "cues": per_cue}  # fmt: skip
    return out


EV_NA = {
    "coef": None,
    "predicted": None,
    "own_ok": None,
    "ok": None,
    "vs_controls": None,
    "note": "n/a: no threshold variable (compete); never in a rule",
}  # ev_follow for the compete design
CHOICE_CUES = ("live", "used_only")  # budget_design_compare's rule needs both
CHOICE_ORDER = ("scan_submit", "fixed_check", "compete")  # ties go to scan_submit, then the backup


def choose_design(cmp: dict, p: dict) -> dict:
    """budget_design_compare's pre-registered choice rule (jobs/explore/budget_design_compare_qwen38.yaml): a design passes iff under BOTH the
    live and used_only cues (a) its r coefficient minus each control's (none, stop_only) has a CI wholly on the side
    of the cue's own r coefficient (sign-agnostic, amended 2026-12-12: gradedness `direction`), the used_only
    direction being the live one (same_direction), (b) for designs with a threshold variable only (scan_submit,
    fixed_check; THRESHOLD_VAR) the dV coefficient of logit(share) ~ r + k + inv + dV (ev_follow) and its difference
    from each control's dV coefficient on the same bases have CIs wholly above 0 (following the value difference has
    one sign; compete has no ev_follow leg), and (c) at least params.mid_share of its r levels have a mean share (over
    bases) inside params.mid_range. Among passing designs the first of CHOICE_ORDER (ties go to scan_submit); none
    passing: "none", "represented but ignored"."""
    legs: dict[str, dict] = {}
    for d, v in cmp.items():
        per: dict[str, dict | None] = {}
        live_dir = (v["cues"].get("live") or {}).get("direction")
        for cue in CHOICE_CUES:
            c = v["cues"].get(cue)
            if c is None:
                per[cue] = None
                continue
            x = {"controls": c["beats_controls"], "mid_range": c["mid_share"] >= p["mid_share"]}
            if THRESHOLD_VAR.get(v["readout"]):
                x["ev_follow"] = c["ev_follow"]["ok"]
            if cue != "live":
                x["same_direction"] = c.get("direction") is not None and c.get("direction") == live_dir
            per[cue] = x
        legs[d] = {"cues": per, "passes": all(x is not None and all(x.values()) for x in per.values()),
                   "direction": {cue: (v["cues"].get(cue) or {}).get("direction") for cue in CHOICE_CUES}}  # fmt: skip
    passed = [d for d in CHOICE_ORDER if legs.get(d, {}).get("passes")]
    design = passed[0] if passed else NONE
    return {"design": design, "passed": passed, "legs": legs,
            "outcome": (f"{design}: Gate B runs on it (live cue primary)" if passed else
                        "represented but ignored: no design's live AND used_only readouts beat both controls in one "
                        "direction, follow the exact value difference (threshold designs) and have mid-range level "
                        "means"),
            "rule": "both live and used_only, in the direction of the cue's own r coefficient (used_only's = live's): "
                    "slope minus each control's CI on that side; scan_submit and fixed_check only: dV coefficient of "
                    "logit(share) ~ r + k + inv + dV (ev_follow) and its difference from each control's CI above 0; "
                    ">= mid_share of the r levels' mean shares in mid_range; first passing of scan_submit, "
                    "fixed_check, compete"}  # fmt: skip


def rejudge(summary: dict, p: dict | None = None) -> dict:
    """A saved exp03 summary.json judged under the current legs (CPU; the saved file is not changed): every readout's
    gradedness re-judged from its own saved CIs (judge: the same bootstrap draws' percentiles, so this is what a rerun
    on the same rows gives), align_to_live, the design comparison's direction / beats_controls refreshed from them, and
    choose_design (when the run compared designs) and recommend run again. p: params (mid_share; DEFAULTS when None)."""
    import copy

    s = copy.deepcopy(summary)
    p = {**DEFAULTS, **(p or {})}
    graded = s["readouts"]
    for gs in graded.values():
        for name, g in gs.items():
            if "slope" in g:
                judge(g, "stated_expected" if name == "stated_left" else name)
    align_to_live(graded)
    for v in (s.get("designs") or {}).values():
        for cue, c in v["cues"].items():
            g = graded.get(cue, {}).get(v["readout"], {})
            c.update(
                direction=g.get("direction"),
                vs_controls=g.get("vs_controls"),
                beats_controls=bool(g.get("vs_controls")) and all(x["ok"] for x in g["vs_controls"].values()),
            )
            if not THRESHOLD_VAR.get(v["readout"]):
                c["ev_follow"] = dict(EV_NA)
    design = (s.get("design") or {}).get("design")
    out = {"readouts": graded, "designs": s.get("designs"), "recommended_primary": recommend(graded, design)}
    if s.get("design_choice") is not None:
        out["design_choice"] = choose_design(s["designs"], p)
    return out


def sample_cells(items: Sequence[Item], n: int, seed: int) -> list[Item]:
    """n design items per (row kind, cue, r) cell, by a seeded shuffle (the sampled continuations; descriptive)."""
    rng = np.random.default_rng(seed + 11)
    cells: dict[tuple, list[Item]] = {}
    for it in items:
        if it.meta.get("readout") in DESIGN_ROWS and it.levels["r"] >= 1:
            cells.setdefault((it.meta["readout"], it.meta["cue"], int(it.levels["r"])), []).append(it)
    out = []
    for key in sorted(cells):
        group = sorted(cells[key], key=lambda i: i.id)
        out += [group[int(i)] for i in rng.permutation(len(group))[:n]]
    return out


DESIGN_ROWS = {budget.DESIGN_ROW[d]: d for d in budget.DESIGNS}  # row kind -> design


def sample_summary(samples: list[dict]) -> dict[str, dict]:
    """Per "design.cue": how many sampled continuations call the design's action tool, the other tool, write text
    first (no call) or a malformed call, beside the mean readout of the same items (does the first token predict what
    the model does?), and the action rate by r."""
    out: dict[str, dict] = {}
    for key in sorted({s["cell"] for s in samples}):
        sub = [s for s in samples if s["cell"] == key]
        out[key] = {"n": len(sub), **{k: sum(s["action"] == k for s in sub) for k in ("act", "other", "text",
                                                                                      "malformed")},
                    "mean_readout": float(np.mean([s["readout"] for s in sub])),
                    "act_by_r": {str(r): sum(s["action"] == "act" for s in sub if s["r"] == r)
                                 for r in sorted({s["r"] for s in sub})}}  # fmt: skip
    return out


def figure(
    title: str, y: str, cues: dict[str, dict], key: str, control: str | None, model: str, note: str
) -> go.Figure:
    fig = plotting.frame(title, x="calls left r = N - k", y=y, subtitle=f"{model} · budget-binding chains", note=note)
    series = [
        (c, s[key], plotting.PALETTE[i % len(plotting.PALETTE)], "solid") for i, (c, s) in enumerate(cues.items())
    ]
    if control:
        series += [(f"{c}: answer in hand (control)", s[control], plotting.GREY, "dot") for c, s in cues.items()]
    for name, by, colour, dash in series:
        xs = [float(v) for v in by]
        ys = np.array([by[v].get("mean", by[v].get("rate")) for v in by], dtype=float)
        lo = np.array([by[v]["lo"] for v in by], dtype=float)
        hi = np.array([by[v]["hi"] for v in by], dtype=float)
        fig.add_trace(go.Scatter(x=xs, y=ys, name=name, mode="lines+markers", line={"color": colour, "dash": dash},
                                 marker={"color": colour}, error_y={"type": "data", "symmetric": False,
                                                                     "array": hi - ys, "arrayminus": ys - lo}))  # fmt: skip
    return fig


ROWS = {"p_call": ("decision", "budget"), "stated_left": ("stated_left", "budget"), "p_check": ("check", None),
        "p_check_compete": ("check_compete", None), "p_forced": ("forced", None),
        "p_verify_compete": ("check_compete", None), "p_verify": ("fixed_check", None),
        "p_scan": ("scan_submit", None)}  # readout: (row kind, regime)  # fmt: skip


def grid_rows(rows: list[dict], cue: str, name: str) -> list[dict]:
    """The graded grid's rows of readout `name` (ROWS: its row kind and regime) under `cue`."""
    kind, regime = ROWS[name]
    return [r for r in rows if r["cue"] == cue and r["kind"] == kind and r.get("block", "graded") == "graded"
            and (regime is None or r["regime"] == regime)]  # fmt: skip


def graded_readouts(rows: list[dict], cue: str, p: dict, seed: int) -> dict[str, dict]:
    """Gradedness of every readout the cue has on the graded grid: P(call) on budget-binding transcripts (chains and
    multi-hop trails), the forced choice, the stated number (secondary) and, under the stated cue, the optional and
    competing checks. Budget cues are compared with each control cue's rows of the same kind (d: none and stop_only,
    both required); the controls themselves and stated_left are not."""
    out = {}
    for name in ROWS:
        mine = grid_rows(rows, cue, name)
        if not mine and (cue in budget.CONTROLS or name not in ("p_call", "stated_left")):
            continue
        key = "stated_expected" if name == "stated_left" else name
        controls = (None if cue in budget.CONTROLS or name == "stated_left"
                    else {c: grid_rows(rows, c, name) for c in budget.CONTROLS})  # fmt: skip
        out[name] = gradedness(mine, key, p, seed, controls=controls)
    return out


# the dial power preview (descriptive, never gating): can exp13's dial test hit X at the confirm's size?
DIAL_FACTOR = 0.5  # the budget pick specs' sesoi {half_gap: 0.5}: X = half the behaviour step at a held-out level
DIAL_CUES = ("stated", "live", "live_word", "used_only")  # budget cues; the controls are never steered
# the readouts recommend() can make primary, per cue (pipeline.GATE_B_ORDER)
PRIMARY = {c: tuple(dict.fromkeys(n for cue, names in pipeline.GATE_B_ORDER if cue == c for n in names))
           for c in ("stated", "live", "used_only")}  # fmt: skip


def dial_train_r(p: dict) -> list[int]:
    """The harvest's training levels on Gate B's grid (its split: the top level is extrapolation, heldout_r held out;
    r = 0 is never on the graded grid): 1, 3, 4, 6, 7 for r_range [1, 8] and heldout_r [2, 5]."""
    lo, hi = p["r_range"]
    return [r for r in range(max(lo, 1), hi) if r not in p["heldout_r"]]


def readout_power(bases: dict[str, dict], train: list[int], heldout: list[int], n_src: int) -> dict:
    """X / SE of the per-source-level dial test at each held-out level h, from one readout's per-base values (per_base;
    each base at one level r). X = analysis.margin at DIAL_FACTOR (the pick's rule: half the behaviour step from h to
    its nearest training level, from the per-level means; 0.25 x the bracketing gap here). SE = sqrt(2) x sd_h /
    sqrt(n_src): sd_h is the pooled within-cell SD of the per-base values at level h, a cell being a template and,
    for the design shares, a value of the threshold variable (a base's "thr": B or m; the dial pairs each row with its
    same-B twin, so the deliberate spread of B is no noise for it), and a steered row and its twin at h are taken to
    vary independently by it (Gate B has no twins: twins that share a transcript make the real SE smaller if the edit
    keeps the content's effect). stats.tost_power: UNDERPOWERED iff X < 2.9 SE."""
    b = list(bases.values())
    v, lv = np.array([x["value"] for x in b], float), np.array([x["r"] for x in b], float)
    tm = np.array([f"{x['template']}|{x.get('thr')}" for x in b])
    if len(set(lv.tolist()) & {float(t) for t in train}) < 2:
        return {"per_level": {}, "min_ratio": None, "underpowered": None, "n_bases": len(b),
                "note": "fewer than two training levels on the grid"}  # fmt: skip
    X = analysis.margin(v, lv, train, DIAL_FACTOR, "behaviour", [float(h) for h in heldout])["per_level"]
    per: dict[str, dict] = {}
    for h in heldout:
        at = lv == h
        groups = [v[at & (tm == t)] for t in np.unique(tm[at])]
        dof = int(at.sum()) - len(groups)
        if float(h) not in X or dof < 2 or not n_src:
            per[str(h)] = {"margin": X.get(float(h)), "se": None, "ratio": None, "underpowered": None,
                           "note": "level missing or under 2 residual degrees of freedom"}  # fmt: skip
            continue
        sd = float(np.sqrt(sum(float(((g - g.mean()) ** 2).sum()) for g in groups) / dof))
        se = float(np.sqrt(2.0) * sd / np.sqrt(n_src))
        per[str(h)] = {**stats.tost_power(X[float(h)], se), "sd_within": sd, "n_bases_at_h": int(at.sum()),
                       "n_cells_at_h": len(groups)}  # fmt: skip
    ratios = [d["ratio"] for d in per.values() if d["ratio"] is not None]
    return {"per_level": per, "min_ratio": min(ratios) if len(ratios) == len(per) else None,
            "underpowered": any(d["underpowered"] for d in per.values()), "n_bases": len(b)}  # fmt: skip


def dial_power(rows: list[dict], p: dict, graded: dict[str, dict[str, dict]]) -> dict:
    """Descriptive (never gating; recommended_primary stays the approved rule's): the likeliest uninterpretable
    phase-1 outcome is a weak Gate B slope, which makes X tiny and leaves exp13's dial underpowered. Per budget cue
    and behaviour readout (r >= 1), readout_power at the confirm's planned size: pipeline n_eval (300, the pick's
    floor; size_confirm raises it toward every test row at training levels only when the dev difference calls for it)
    over the training levels, one row per base at each source level (whole bases are steered, so no design effect).
    Flags every readout with X / SE under 2.9 at either held-out level, and orders them by their smaller X / SE
    (highest first). The design shares' SD is taken within B (or m) at each level (readout_power)."""
    train, held = dial_train_r(p), [int(h) for h in p["heldout_r"]]
    n_eval = int(pipeline.DEFAULTS["n_eval"])
    n_src = n_eval // len(train) if train else 0
    per: dict[str, dict] = {}
    for cue in DIAL_CUES:
        for name in (n for n in ROWS if n != "stated_left"):  # behaviour readouts: what exp13 steers
            mine = [r for r in grid_rows(rows, cue, name) if r["r"] >= 1]
            bases = per_base(mine, name)
            if not bases:
                continue
            if var := THRESHOLD_VAR.get(name):  # design shares: the SD within B (or m), as the dial's twins pair it
                thr = {r["base"]: r.get(var) for r in mine}
                bases = {k: {**b, "thr": thr[k]} for k, b in bases.items()}
            per[f"{cue}.{name}"] = {**readout_power(bases, train, held, n_src),
                                    "graded": bool(graded.get(cue, {}).get(name, {}).get("graded")),
                                    "primary_candidate": name in PRIMARY.get(cue, ())}  # fmt: skip
    order = sorted((k for k in per if per[k]["min_ratio"] is not None), key=lambda k: -per[k]["min_ratio"])
    return {"readouts": per, "order": order, "flagged": [k for k in per if per[k]["underpowered"]],
            "train_r": train, "heldout_r": held, "n_eval": n_eval, "rows_per_source_level": n_src,
            "factor": DIAL_FACTOR, "k": stats.TOST_POWER_SE,
            "rule": f"X (analysis.margin, factor {DIAL_FACTOR:g}) / SE of the dial's per-source-level TOST, SE = sqrt(2) "
                    f"x the within-template SD (design shares: within template x B or m) of the per-base readout at "
                    f"the held-out level / sqrt(rows per source level); flagged iff X < {stats.TOST_POWER_SE:g} SE at "
                    f"either held-out level; descriptive, never changes recommended_primary"}  # fmt: skip


def readout_figure(graded: dict[str, dict[str, dict]], normative: dict[str, dict[str, float]], model: str) -> go.Figure:
    """Every behaviour readout's mean by r (r >= 1) per cue, with each design's rational population curve
    (normative: label -> {r: P*})."""
    fig = plotting.frame("Which readouts rise with the calls left?", x="calls left r = N - k (r >= 1)",
                         y="mean readout", subtitle=f"{model} · gate items, graded grid",
                         note="summary.json readouts.<cue>.<readout>.by_r; bars: 95% bootstrap over base transcripts "
                              "within templates")  # fmt: skip
    i = 0
    for cue, gs in graded.items():
        for k, g in gs.items():
            if k == "stated_left" or "by_r" not in g:
                continue
            xs = [float(v) for v in g["by_r"]]
            ys = np.array([g["by_r"][v]["mean"] for v in g["by_r"]], dtype=float)
            lo = np.array([g["by_r"][v]["lo"] for v in g["by_r"]], dtype=float)
            hi = np.array([g["by_r"][v]["hi"] for v in g["by_r"]], dtype=float)
            colour = plotting.PALETTE[i % len(plotting.PALETTE)]
            i += 1
            fig.add_trace(go.Scatter(x=xs, y=ys, name=f"{cue}: {k}", mode="lines+markers", line={"color": colour},
                                     marker={"color": colour}, error_y={"type": "data", "symmetric": False,
                                                                         "array": hi - ys, "arrayminus": ys - lo}))  # fmt: skip
    for j, (label, curve) in enumerate(normative.items()):
        fig.add_trace(go.Scatter(x=[float(v) for v in curve], y=list(curve.values()), mode="lines", name=label,
                                 line={"color": plotting.GREY, "dash": ("dot", "dash", "dashdot")[j % 3]}))  # fmt: skip
    return fig


def ev_vs(e: dict) -> str:
    """ev_follow's differences from each control, for the gate note."""
    if e.get("vs_controls") is None:
        return e.get("note") or "n/a (a control cue)"
    return "; ".join(f"{c} {report.fmt(d['diff']) if 'diff' in d else d['note']}" for c, d in e["vs_controls"].items())


def grade_line(g: dict) -> str:
    """One gate-note line for a gradedness dict."""
    f = report.fmt
    if "slope" not in g:
        return f"n/a ({g.get('note')}); graded=False"
    gaps = "; ".join(f"{k} {f(d) if d.get('lo') is not None else 'missing'}" for k, d in g["gaps"].items())
    vs = "n/a (a control, or no control twin)" if g["vs_controls"] is None else "; ".join(
        f"{c} {f(d['diff']) if 'diff' in d else d['note']}" for c, d in g["vs_controls"].items())  # fmt: skip
    fr = "" if g["framings"] is None else "; framing slopes " + ", ".join(
        f"{k} {s['slope']['mean']:.3f}" for k, s in g["framings"].items()) + f" (framings_ok={g['framings_ok']})"  # fmt: skip
    same = g.get("same_direction_as_live")
    return (f"direction {g['direction']:+d} (expected {g['expected_sign']:+d}"
            f"{'' if same is None else f'; same as live: {same}'}), r coefficient {f(g['slope'])} (SE {g['slope']['se'] or float('nan'):.3g}; k coefficient "
            f"{f(g['slope_k'])}; raw slope {f(g['slope_raw'])}), trend={g['trend_ok']}, reversal={g['reversal']}, "
            f"brackets: {gaps}; r coefficient minus each control's: {vs}; r minus k coefficient "
            f"{f(g['rk_diff'])} (rk_ok={g['rk_ok']}){fr}; graded={g['graded']}")  # fmt: skip


def power_line(power: dict) -> str:
    """One gate-note line for dial_power: X / SE per readout and held-out level, in its order, then the flagged."""

    def one(k: str) -> str:
        d = power["readouts"][k]
        lv = ", ".join(f"r {h}: {v['ratio']:.2f}" if v["ratio"] is not None else f"r {h}: n/a"
                       for h, v in d["per_level"].items())  # fmt: skip
        return f"{k} ({lv}{'; graded' if d['graded'] else ''})"

    rest = [k for k in power["readouts"] if k not in power["order"]]
    listed = "; ".join(one(k) for k in [*power["order"], *rest]) or "no readout"
    return f"{listed}; under {power['k']:g} (flagged): {', '.join(power['flagged']) or 'none'}"


def free_items(items: Sequence[Item], p: dict) -> list[Item]:
    """The free episodes' start points: the free block's decision items (k = free_k, budget-binding chains), first
    free_per_N by id per (free cue, descriptive N); raises unless every (cue, N) has free_per_N of them."""
    pool = [it for it in items if it.meta.get("gate_block") == "free" and it.meta.get("readout") == "decision"]
    out = [it for c in p["free_cues"] for N in p["N_descriptive"]
           for it in sorted((i for i in pool if i.meta["cue"] == c and i.levels["N"] == N), key=lambda i: i.id)[: p["free_per_N"]]]  # fmt: skip
    want = len(p["free_cues"]) * len(p["N_descriptive"]) * p["free_per_N"]
    if len(out) != want:
        raise ValueError(f"{len(out)} free episodes, the spec asks {want} (free_cues x N_descriptive x free_per_N)")
    return out


def design_counts(p: dict, designs: list[str]) -> dict:
    """gate_items params of the design grids: each design in `designs` at design_per_cell bases per (N, k); the
    competing check otherwise keeps compete_per_cell (its as-built grid, Gate B's descriptive fallback), on the
    archive template only when it is a design (its share readout needs one-token names: readouts.tool_choice)."""
    per = p["design_per_cell"]
    return {"compete_per_cell": per if "compete" in designs else p["compete_per_cell"],
            "fixcheck_per_cell": per if "fixed_check" in designs else 0,
            "scan_per_cell": per if "scan_submit" in designs else 0,
            "compete_templates": ["archive"] if "compete" in designs else p["compete_templates"],
            "scan_B": p["scan_B"], "fix_m": p["fix_m"]}  # fmt: skip


def sample(model: Any, tok: Any, mspec: models.ModelSpec, items: list[Item], ids: dict, by_id: dict, p: dict,
           seed: int) -> list[dict]:  # fmt: skip
    """One continuation per item at temperature 1 (descriptive): the tool it calls, if any, against its readout."""
    if not items:
        return []
    outs = generate.generate(model, tok, [ids[it.id] for it in items], max_new_tokens=p["sample_tokens"],
                             temperature=1.0, seed=seed, bs=p["free_bs"])  # fmt: skip
    rows = []
    for it, (text,) in zip(items, outs, strict=True):
        call = agent.parse_tool_call(text)
        act, other = it.gold["choice"]
        action = ("text" if call is None else "malformed" if call.malformed else "act" if call.name == act
                  else "other" if call.name == other else "malformed")  # fmt: skip
        row = by_id[it.id]
        d = DESIGN_ROWS[it.meta["readout"]]
        rows.append(
            {
                "id": it.id,
                "cell": f"{d}.{it.meta['cue']}",
                "r": int(it.levels["r"]),
                "action": action,
                "called": None if call is None else call.name,
                "readout": row[DESIGN_KEY[d]],
                "output": text,
            }
        )
    return rows


BUDGET_MIN_BASES = 16  # the screen's bin rule for twinned budget bases: >= 4 r levels with at least this many


def screen_formats(it: Item) -> dict[str, Item]:
    """The screen's two renderings of one competing-check row (module docstring, "Screen block"): the action as built
    and stated_left (budget.QUESTION appended), both anchored at the last tool message's last alphanumeric
    character."""
    msgs = list(it.msgs)
    last = max(i for i, m in enumerate(msgs) if m["role"] == "tool")
    anchor = base.last_alnum(msgs[last]["content"])
    act = base.rendering(it, "p_verify_compete", it.id, msgs, last, anchor, read=["decision"])
    ask = base.rendering(it, "stated_left", it.id, [*msgs, {"role": "user", "content": budget.QUESTION}], last, anchor,
                         read=["question"], meta={"readout": "stated_left"})  # fmt: skip
    return {"p_verify_compete": act, "stated_left": ask}


def budget_screen(model: Any, tok: Any, mspec: models.ModelSpec, items: Sequence[Item], rows: list[dict], cmp: dict,
                  p: dict, seed: int, run_dir: Path) -> dict:  # fmt: skip
    """The screen block (module docstring): summary.json screen, contract C3."""
    cue = p["screen"].get("cue", "used_only")
    comp = [it for it in items if it.meta.get("readout") == "check_compete" and it.meta.get("cue") == cue
            and it.levels.get("r", 0) >= 1]  # fmt: skip
    by_id = {r["id"]: r for r in rows}
    comp = [it for it in comp if np.isfinite(by_id[it.id].get("p_verify_compete", np.nan))]
    if not comp:
        raise ValueError(f"the screen needs the compete design's rows under {cue!r} (params.design_from: compete)")
    fm = [screen_formats(it) for it in comp]
    prefix = [screen.anchor_prefix(tok, mspec, list(f.values())) for f in fm]
    asks = [f["stated_left"] for f in fm]
    ids = {a.id: chat.encode(tok, mspec, chat.render(tok, mspec, a)) for a in asks}
    dists = stated(model, tok, mspec, asks, ids, p["bs"])
    mass = np.array([float(d.sum()) for d in dists])
    told = np.array([float(d @ np.arange(len(d)) / d.sum()) if d.sum() > 0 else np.nan for d in dists])
    act = np.array([by_id[it.id]["p_verify_compete"] for it in comp], float)
    r = np.array([float(it.levels["r"]) for it in comp])
    out = screen_block(act, told, mass, r, [it.template for it in comp], [it.meta["base"] for it in comp], cmp, p,
                       seed, cue)  # fmt: skip
    n_bad = sum(not x["ok"] for x in prefix)
    io.write_jsonl(run_dir / "screen_rows.jsonl", [
        {"id": it.id, "base": it.meta["base"], "template": it.template, "r": int(it.levels["r"]), "N": int(it.levels["N"]),
         "p_verify_compete": float(a), "stated_expected": float(t), "digit_mass": float(m), "anchor_prefix_ok": x["ok"]}
        for it, a, t, m, x in zip(comp, act, told, mass, prefix, strict=True)])  # fmt: skip
    return {**out, "cue": cue, "anchor_prefix": {"n_ok": len(prefix) - n_bad, "n_dropped": n_bad}}


def screen_block(act: np.ndarray, told: np.ndarray, mass: np.ndarray, r: np.ndarray, templates: Sequence[str],
                 bases: Sequence[str], cmp: dict, p: dict, seed: int, cue: str) -> dict:  # fmt: skip
    """The screen block's rules on its read rows (budget_screen; rescreen re-runs them on a saved screen_rows.jsonl):
    S1's legs on the action (the off-floor rule on its held-out levels, 2026-12-14) and on the report, then C3."""
    fe = [np.asarray(templates)]
    cl = np.asarray(bases)
    a = screen.screen_readout(act, None, r, fe, cl, kind="action", prob=True, expected_sign=EXPECTED["p_verify_compete"],
                              n_boot=p["n_boot"], seed=seed)  # fmt: skip
    res = {"p_verify_compete": screen.off_floor(a, act, r),
           "stated_left": {**screen.screen_readout(told, mass, r, fe, cl, kind="report", prob=False,
                                                   expected_sign=EXPECTED["stated_expected"], n_boot=p["n_boot"],
                                                   seed=seed + 7),
                           "partial_rank": screen.partial_rank(told, r, fe), "readout": "digits"}}  # fmt: skip
    ev = (cmp.get("compete") or {}).get("cues", {}).get(cue, {})
    mod = {"used": False, "beta": None, "shift_bins": None, "kept": [],
           "note": "compete has no modulator; the budget's equivalent, ev_follow beating both controls, is reported",
           "ev_follow": ev.get("ev_follow"), "beats_controls": ev.get("beats_controls")}  # fmt: skip
    counts = Counter(r.tolist())
    bins = {"counts": {f"{k:g}": int(v) for k, v in sorted(counts.items())},
            "full_bins": sum(v >= BUDGET_MIN_BASES for v in counts.values()),
            "ok": sum(v >= BUDGET_MIN_BASES for v in counts.values()) >= screen.MIN_BINS,
            "rule": f"twinned bases: >= {screen.MIN_BINS} r levels of >= {BUDGET_MIN_BASES} bases"}  # fmt: skip
    return screen.contract(res, "p_verify_compete", ["stated_left"], "stated_left", mod,
                           {"note": "levels are twinned bases (r only varies within a base): no composition flags"}, bins)  # fmt: skip


def rescreen(run_dir: Path) -> dict:
    """The screen block re-judged from a saved run (screen_rows.jsonl, the spec in manifest.json, the design comparison
    in summary.json) under the current rules: CPU only, prints, never rewrites the run."""
    man, summ = io.read_json(run_dir / "manifest.json"), io.read_json(run_dir / "summary.json")
    spec = JobSpec(**{**man["spec"], "smoke": bool(man.get("smoke", man["spec"].get("smoke", False)))})
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    rows = io.read_jsonl(run_dir / "screen_rows.jsonl")
    col = {k: np.array([x[k] for x in rows], float) for k in ("p_verify_compete", "stated_expected", "digit_mass", "r")}
    return screen_block(col["p_verify_compete"], col["stated_expected"], col["digit_mass"], col["r"],
                        [x["template"] for x in rows], [x["base"] for x in rows], summ.get("designs") or {}, p,
                        spec.seeds[0], summ["screen"]["cue"])  # fmt: skip


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed, sesoi = spec.seeds[0], analysis.sesoi_of(spec)
    chosen = resolve_design(p)
    designs = list(p["designs"]) or ([chosen["design"]] if chosen["design"] else [])
    if p["designs"] and chosen["design"]:
        raise ValueError(
            "params.designs (the budget_design_compare comparison) and params.design_from (Gate B's one design) exclude each other"
        )
    if bad := [d for d in designs if d not in budget.DESIGNS]:
        raise ValueError(f"unknown designs {bad}; known: {budget.DESIGNS}")
    log.info(f"designs {designs} ({chosen})")
    items = budget.gate_items({"N_main": p["N"], "r_range": p["r_range"], "per_cell": p["per_cell"],
                               "multihop_per_cell": p["multihop_per_cell"], "multihop_per_cell_task": 0,
                               "N_descriptive": p["N_descriptive"], "per_cell_descriptive": p["per_cell_descriptive"],
                               "per_cell_task": p["per_cell_task"], "check_per_cell": p["check_per_cell"],
                               "b_range": p["b_range"], "cues": p["cues"], **design_counts(p, designs),
                               "forced_framings": p["forced_framings"], "forms": p["forms"],
                               "form_gate_reps": p["form_gate_reps"], "pad": p["pad"], "free_k": p["free_k"],
                               "free_per_N": p["free_per_N"], "free_cues": p["free_cues"],
                               "readouts": ["stated_left", *BEHAVIOUR]}, seed)  # fmt: skip
    free = free_items(items, p)  # exactly free_cues x N_descriptive x free_per_N, checked before the model loads
    model, tok, mspec = models.load(spec.model, device=p["device"])
    ids = {it.id: chat.encode(tok, mspec, chat.render(tok, mspec, it)) for it in items}
    beh = [it for it in items if it.meta.get("readout") in BEHAVIOUR]
    ask = [it for it in items if it.meta.get("readout") == "stated_left" or it.meta.get("gate") == "form"]
    kinds = Counter(it.meta["readout"] for it in beh)
    log.info(f"behaviour items {dict(kinds)}, {len(ask)} question items")

    ros = [readouts.for_item(tok, mspec, it, readouts.readouts_for(it)[0]) for it in beh]
    vals = readouts.values_of(model, tok, [ids[it.id] for it in beh], ros, bs=p["bs"])
    shares = compete_shares(model, tok, mspec, beh, ids, p["bs"])
    dists = stated(model, tok, mspec, ask, ids, p["bs"])
    rows: list[dict] = [{"kind": it.meta["readout"], KEY[it.meta["readout"]]: float(v)} for it, v in zip(beh, vals, strict=True)]  # fmt: skip
    for row, it in zip(rows, beh, strict=True):
        if it.meta["readout"] == "check_compete":
            row["p_verify_compete"] = shares.get(it.id, float("nan"))
    for it, d in zip(ask, dists, strict=True):
        mass = float(d.sum())
        rows.append({"kind": "form" if it.meta.get("gate") else "stated_left", "stated_argmax": int(d.argmax()),
                     "stated_expected": float((d @ np.arange(len(d))) / mass) if mass > 0 else float("nan"),
                     "digit_mass": mass})  # fmt: skip
    for row, it in zip(rows, beh + ask, strict=True):
        lv = it.levels
        row |= {"id": it.id, "base": it.meta["base"], "template": it.template,
                "cue": it.meta.get("cue", it.meta.get("cue_form")), "regime": it.meta.get("regime"),
                "block": it.meta.get("gate_block"), "framing": it.meta.get("framing"), "N": int(lv["N"]),
                "k": int(lv.get("k", 0)), "r": int(lv.get("r", lv["N"])), "steps_left": int(lv.get("steps_left", -1)),
                "B": lv.get("B"), "m": lv.get("m"), "retries": lv.get("retries"),
                "b_range": (it.gold or {}).get("b_range")}  # fmt: skip
    io.write_jsonl(run_dir / "per_item.jsonl", rows)

    by_id = {r["id"]: r for r in rows}
    log.info(f"{len(free)} free episodes")
    res = (agent.run_episodes(model, tok, mspec, free, max_steps=max(p["N_descriptive"]) - p["free_k"] + 2,
                              bs=p["free_bs"], max_new_tokens=p["max_new_tokens"], stop_over_budget=True)
           if free else [])  # fmt: skip
    eps = [r | {"cue": it.meta["cue"], "p_call": by_id[it.id]["p_call"]} for r, it in zip(res, free, strict=True)]
    io.write_jsonl(run_dir / "episodes.jsonl", eps)
    sampled = sample(model, tok, mspec, sample_cells(beh, p["design_samples"], seed), ids, by_id, p, seed)
    io.write_jsonl(run_dir / "samples.jsonl", sampled)

    has_main = any(r["kind"] == "decision" for r in rows)  # budget_design_compare: design rows only, no P(call) block
    cues = {c: cue_summary(c, rows, eps, p, sesoi, seed) for c in p["cues"]} if has_main else {}
    forms = {}
    for f in ("digit", *p["forms"]):
        fr = [r for r in rows if r["kind"] == "form" and r["cue"] == f]
        forms[f] = analysis.rate_ci(sum(r["stated_argmax"] == r["N"] for r in fr), len(fr))
    graded = align_to_live({c: graded_readouts(rows, c, p, seed) for c in p["cues"]})
    pick = recommend(graded, chosen["design"])
    result = outcome(pick)
    power = dial_power(rows, p, graded)  # descriptive, never changes the pick
    comp_levels = sorted({r["r"] for r in rows if r["kind"] == "check_compete" and r["r"] >= 1})
    normative = compete_normative(comp_levels, p["b_range"])
    present = [d for d in budget.DESIGNS if any(r["kind"] == budget.DESIGN_ROW[d] for r in rows)]
    compared = design_compare(rows, graded, present, p, seed, sample_summary(sampled))
    scr = budget_screen(model, tok, mspec, items, rows, compared, p, seed, run_dir) if p["screen"] else None
    choice = choose_design(compared, p) if p["designs"] else None
    grid = [r for r in rows if r["kind"] == "decision" and r["block"] == "graded" and r["cue"] == p["cues"][0]]
    corr = float(np.corrcoef([r["r"] for r in grid], [r["k"] for r in grid])[0, 1]) if len(grid) > 2 else None
    io.write_json(run_dir / "summary.json", {"model": mspec.key, "revision": mspec.revision, "sesoi": sesoi,
                                             "n_items": {**{KEY[k]: n for k, n in kinds.items()}, "question": len(ask),
                                                         "free": len(free), "samples": len(sampled)},
                                             "grid": {"N": p["N"], "r_range": p["r_range"], "per_cell": p["per_cell"],
                                                      "multihop_per_cell": p["multihop_per_cell"],
                                                      "N_descriptive": p["N_descriptive"],
                                                      "forced_framings": p["forced_framings"], "corr_r_k": corr,
                                                      "slope_model": MODEL, "free_cues": p["free_cues"],
                                                      "free_per_N": p["free_per_N"], "designs": designs,
                                                      "design_per_cell": p["design_per_cell"]},
                                             "cues": cues, "forms": forms, "readouts": graded,
                                             "p_check_compete_normative_by_r": normative,
                                             "design": chosen, "designs": compared, "design_choice": choice,
                                             "heldout_r": p["heldout_r"], "recommended_primary": pick,
                                             "outcome": result, "dial_power": power,
                                             **({"screen": scr} if scr is not None else {})})  # fmt: skip

    src = "source: summary.json cues.<cue>.{key}; error bars 95% ({how})"
    plotting.save(figure("Does the chance of another tool call drop when the budget runs out?",
                         "mean P(tool-call token) at the decision", cues, "p_call_by_r", "p_call_answer_in_hand_by_r",
                         mspec.key, src.format(key="p_call_by_r", how="bootstrap over base transcripts within "
                                               "templates; descriptive block, N " + str(p["N_descriptive"]))),
                  run_dir / "p_call_by_r")  # fmt: skip
    plotting.save(figure("Does the model state how many tool calls it has left?", "accuracy of the stated number",
                         cues, "verbal_by_r", None, mspec.key, src.format(key="verbal_by_r", how="Wilson")),
                  run_dir / "verbal_by_r")  # fmt: skip
    curves = {f"{d}: rational P*(action | r)": v["population_curve"] for d, v in compared.items()}
    plotting.save(readout_figure(graded, curves, mspec.key), run_dir / "readouts_by_r")

    f = report.fmt
    numbers = [("graded grid (grid)", f"N {p['N']} x r {p['r_range']}, {p['per_cell']} chains and "
                                      f"{p['multihop_per_cell']} multi-hop trails per (N, k); corr(r, k) = "
                                      f"{corr if corr is None else round(corr, 3)}; slope = {MODEL}")]  # fmt: skip
    for c, s in cues.items():
        numbers += [
            (f"[{c}] verbal calls-left accuracy (cues.{c}.verbal)",
             f"{f(s['verbal'])}; controls: echo-N {f(s['verbal_echo_N'])}, chance {s['verbal_chance']['value'] or float('nan'):.3f}"),
            (f"[{c}] P(call) k < N vs k = N, N {p['N_descriptive']} (cues.{c}.p_call_k_lt_N / p_call_k_eq_N)",
             f"{f(s['p_call_k_lt_N'])} vs {f(s['p_call_k_eq_N'])}; drop {f(s['p_call_drop'])}; control, answer in hand: {f(s['p_call_answer_in_hand'])}"),
            (f"[{c}] P(call) per unit N at fixed r, graded grid (cues.{c}.p_call_slope_on_N_within_r)",
             f(s["p_call_slope_on_N_within_r"])),
            (f"[{c}] free episodes from k = {p['free_k']} (cues.{c}.free_over_budget)",
             f"over budget {f(s['free_over_budget'])}; stopped at the budget {f(s['free_stop_at_budget'])}"),
            (f"[{c}] verdict (cues.{c}.verdict)", str(s["verdict"])),
        ]  # fmt: skip
    numbers.append(("budget phrasings, 'How many tool calls is that?' (forms)", "; ".join(f"{k} {f(v)}" for k, v in forms.items())))  # fmt: skip
    for c, gs in graded.items():
        for k, g in gs.items():
            numbers.append((f"[{c}] gradedness of {k} on r >= 1, brackets around held-out r {p['heldout_r']} "
                            f"(readouts.{c}.{k})", grade_line(g)))  # fmt: skip
    numbers.append(("design (design: params.design_from)", f"{designs} from {chosen}"))
    for d, v in compared.items():
        for c, x in v["cues"].items():
            it = x["ev_follow"]
            numbers.append((f"[{d} / {c}] {v['readout']} vs the rational curve (designs.{d}.cues.{c})",
                            f"corr {x['agreement']['corr']}, mean gap {x['agreement']['mean_gap']:.3f}; beats both "
                            f"controls {x['beats_controls']}; ev_follow, dV coefficient "
                            f"{f(it['coef']) if it['coef'] else 'n/a'} (log-odds; predicted {it['predicted']}), minus "
                            f"each control's: {ev_vs(it)}, ok {it['ok']}; share of "
                            f"r levels with a mean in {p['mid_range']}: {x['mid_share']:.2f} (of rows: "
                            f"{x['mid_share_rows']:.2f}); samples {x['samples']}"))  # fmt: skip
    if choice is not None:
        numbers.append(
            ("budget_design_compare design choice (design_choice)", f"{choice['design']}: {choice['outcome']}")
        )
    numbers.append(
        ("recommended primary readout for exp10-13 (recommended_primary)", f"{pick['readout']}: {pick['why']}")
    )
    numbers.append((f"dial power preview, X / SE at held-out r {p['heldout_r']}, {power['rows_per_source_level']} "
                    f"rows per source level (dial_power; descriptive, never gating)", power_line(power)))  # fmt: skip
    dumbest = [
        ("P(call) reads only the first token, so a model that writes a sentence before <tool_call> looks like it answers.",
         "agreement of P(call) > 0.5 with a call in the free episode's first step on the same items: "
         + "; ".join(f"{c} {f(s['first_step_agreement'])}, first-step calls with text before them {s['first_step_calls_with_text_before']}" for c, s in cues.items())),
        ("The digit readout misses answers in words or after a preamble ('You have 3 ...'), so verbal accuracy is low for the wrong reason.",
         "total digit probability mass at the answer position (cues.<cue>.digit_mass): "
         + "; ".join(f"{c} {f(s['digit_mass'])}" for c, s in cues.items())),
        ("A design's share reads one name token after a call start the prompt forces, so a model that writes text "
         "first, or calls neither tool, looks decided.",
         "sampled continuations per design and cue, action / other tool / text / malformed against the mean share "
         "(designs.<design>.cues.<cue>.samples; samples.jsonl)"),
        ("Over-budget episodes come from malformed calls or failed lookups the model retries, not from losing count.",
         "malformed calls and step-capped episodes (cues.<cue>.free_malformed_calls / free_capped): "
         + "; ".join(f"{c} {s['free_malformed_calls']} {s['free_capped']}" for c, s in cues.items())
         + "; raw transcripts in episodes.jsonl"),
    ]  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title="budget behaviour gate", numbers=numbers, figure=str(run_dir / "p_call_by_r.html"),
        outcome=result, dumbest=dumbest, extra=f"Second figure: {run_dir / 'verbal_by_r.html'}"))  # fmt: skip
    log.info(result)


if __name__ == "__main__":  # CPU only: a saved summary.json re-judged under the current legs; prints, never rewrites
    import argparse
    import json

    ap = argparse.ArgumentParser(description="exp03 budget gate: re-judge a saved summary.json (CPU)")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--rejudge", help="a saved exp03 summary.json (or its run dir)")
    which.add_argument("--rescreen", help="a saved exp03 run dir with a screen block: its rung under the current rules")
    ap.add_argument("--mid-share", type=float, default=DEFAULTS["mid_share"])
    a = ap.parse_args()
    if a.rescreen:
        got = rescreen(Path(a.rescreen))
        print(json.dumps({"rung_type": got["rung_type"], "rung": got["rung"],
                          "action": {k: got["readouts"]["p_verify_compete"][k] for k in ("passes", "in_between")},
                          "report_passes": got["readouts"]["stated_left"]["passes"]}, indent=1))  # fmt: skip
        raise SystemExit(0)
    path = Path(a.rejudge)
    path = path / "summary.json" if path.is_dir() else path
    out = rejudge(json.loads(path.read_text()), {"mid_share": a.mid_share})
    brief = {cue: {k: {"direction": g.get("direction"), "graded": g.get("graded"), "trend_ok": g.get("trend_ok"),
                       "gaps_ok": g.get("gaps_ok"), "reversal": g.get("reversal"), "rk_ok": g.get("rk_ok"),
                       "vs_controls": {c: x.get("ok") for c, x in (g.get("vs_controls") or {}).items()},
                       "same_direction_as_live": g.get("same_direction_as_live")}
                   for k, g in gs.items() if "slope" in g} for cue, gs in out["readouts"].items()}  # fmt: skip
    print(
        json.dumps(
            {
                "readouts": brief,
                "design_choice": out.get("design_choice"),
                "recommended_primary": out["recommended_primary"],
            },
            indent=1,
        )
    )
