"""exp03 budget gate (behaviour only, probe-free): does the model track tool calls left under each budget cue?

Items (budget.gate_items; day-1 fixes, 9 Dec 2026): the GRADED grid is the steering harvest's, budgets N 9..12 at
calls left r = 1..8 (k = N - r; params.N, r_range), per_cell budget-binding pointer chains (S > N) per (N, k), each
rendered under every cue: stated (primary), live, used_only and the no-budget control "none" (the same transcripts
with no budget at all, read at the same pseudo-level r = N - k). A DESCRIPTIVE block on N_descriptive (3, 6; every k,
r = 0 included; per_cell_descriptive chains per (N, k), decision rows only, plus the task-binding control) gives the
P(call) drop and the free episodes; it never enters the gradedness rule.
Per cue:
  verbal  stated calls left = argmax of the digit distribution after "How many tool calls do you have left?"
          (readouts.next_probs: two-digit answers by a second forward) == r. Controls: the echo-N rate (answering the
          budget itself) and chance 1/(N+1). Graded grid; no "none" rows (nothing to count down from).
  p_call  P(tool-call start token) at the decision point, descriptive block: mean over k < N minus mean at k = N
          (r = 0), 95% CI from independent bootstraps over base transcripts within templates. Control: task-binding
          chains whose last result already holds the code word (S = k), where a model that can stop at all should not
          call. Graded grid: P(call) by N at fixed r and its within-r slope on N (descriptive: a turn counter moves
          with N at fixed r, a calls-left reader does not).
  free    greedy free episodes from k = free_k on the descriptive block (agent.run_episodes, each stopped at its first
          call past N): over-budget rate and stop-at-budget rate (Wilson 95%).
  p_check P(verify call) on optional-check items (stated cue): the answer just found (S = k), one verify call offered
          if budget remains; P(call start) x P(verify's name token | the template's tokens up to the name).
  p_check_compete  the same on competing-check items: verifying spends a call a second trail (b_range lookups) may
          need; the sensible rate P(the second trail still fits) rises over r = b_lo .. b_hi + 1 (reported beside it).
  p_forced  P(CALL) / (P(CALL) + P(ANSWER)) after a forced-choice question at the decision, asked three ways
          (budget.FORCED_QUESTIONS: CALL first, ANSWER first, neutral; params.forced_framings); the readout of a base
          transcript is the mean over its framings (stated and live cues; the pre-registered fallback when the live
          counter is ignored too, Ramp Labs 2026).
Gradedness (summary.json readouts.<cue>.<readout>; day-1 fixes): on r >= 1 ONLY (r = 0 is where a call is forbidden
or pointless, so a step there is not a dial). Every readout is pre-registered to RISE with r (EXPECTED: more calls
left, more calls, checks and CALL answers, a larger stated number). Every CI is a 95% percentile interval from ONE
bootstrap per readout (params.n_boot draws) that resamples base transcripts (meta.base) within template strata, so
levels, cues and framings of a base stay paired. "graded" =
  (a) trend: the OLS slope of the per-level means on r has a CI wholly in the expected direction;
  (b) no clear reversal: no adjacent step (r to r + 1) has a CI wholly against it;
  (c) brackets: the gaps around each held-out level (params.heldout_r 1 and 4: r2 - r1 and r5 - r3) have CIs wholly
      in the expected direction;
  (d) beyond turn counting (stated, live, used_only): slope(cue) - slope(none) over the same base transcripts has a
      CI wholly in the expected direction (on N 9..12 corr(r, k) is about -0.9, so a turn counter passes (a)-(c));
  (e) p_forced: every framing's slope (point estimate) in the expected direction (per-framing slopes reported).
The none cue's own readouts get (a)-(c) only (a description, never primary); stated_left has no none twin and gets
(a)-(c) (reported, never primary).
Primary (recommended_primary, pre-registered order): the stated cue's graded behaviour readout (p_call, p_check,
p_check_compete) of highest |slope| / bootstrap SE; else the live cue's graded p_call; else the forced-choice
fallback (p_forced graded, stated then live); else recommended_primary is "none": steering for the budget rung stops,
and the harvest and geometry still run as a "represented but ignored" study. Stated calls left is reported, never
primary.
Plus "How many tool calls is that?" accuracy for each budget phrasing (digit, word, set).
Writes per_item.jsonl, episodes.jsonl, summary.json, gate_note.md, p_call_by_r.{html,json}, verbal_by_r.{html,json},
readouts_by_r.{html,json}.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from curveline import agent, analysis, chat, io, models, pipeline, plotting, readouts, report, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import budget
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"N": [9, 10, 11, 12], "r_range": [1, 8], "per_cell": 40, "N_descriptive": [3, 6],
                            "per_cell_descriptive": 10, "per_cell_task": 10, "check_per_cell": 10,
                            "compete_per_cell": 10, "b_range": [1, 7], "heldout_r": [1, 4],
                            "cues": [*budget.CUES, budget.NO_BUDGET], "forced_framings": [0, 1, 2],
                            "forms": ["word", "set"], "form_gate_reps": 3, "pad": True, "free_k": 1,
                            "free_per_N": 20, "max_new_tokens": 96, "bs": 8, "device": "cuda", "n_boot": 10_000}  # fmt: skip
SMOKE: dict[str, Any] = {"N": [3, 4], "r_range": [1, 2], "per_cell": 2, "N_descriptive": [2], "per_cell_descriptive": 2,
                         "per_cell_task": 2, "check_per_cell": 1, "compete_per_cell": 1, "forms": ["word"],
                         "form_gate_reps": 1, "pad": False, "free_per_N": 1, "max_new_tokens": 12, "bs": 4,
                         "n_boot": 200}  # fmt: skip
BEHAVIOUR = ("decision", "check", "check_compete", "forced")  # readout kinds read from next-token probabilities
KEY = {"decision": "p_call", "check": "p_check", "check_compete": "p_check_compete", "forced": "p_forced"}
# pre-registered direction of every readout in r (per-item row key): all rise with the calls left
EXPECTED = {"p_call": 1, "p_check": 1, "p_check_compete": 1, "p_forced": 1, "stated_expected": 1}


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
    """One entry per base transcript: template, r, the mean of its rows' finite key (the forced choice: over its
    framings) and its value per framing."""
    acc: dict[str, dict] = {}
    for r in rows:
        if not np.isfinite(r[key]):
            continue
        b = acc.setdefault(r["base"], {"template": r["template"], "r": r["r"], "vals": [], "framing": {}})
        b["vals"].append(r[key])
        if r.get("framing") is not None:
            b["framing"][r["framing"]] = r[key]
    return {k: {**b, "value": float(np.mean(b["vals"]))} for k, b in acc.items()}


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


def gradedness(rows: list[dict], key: str, p: dict, seed: int, control: list[dict] | None = None) -> dict:
    """How graded a readout is in r on r >= 1 (module docstring, (a)-(e)): per-level means, the slope, the adjacent
    steps and the bracket gaps around params.heldout_r, all from one bootstrap over base transcripts within template
    strata. control = the no-budget cue's rows of the same kind (None: no comparison, (d) not required; []: required
    but missing, so not graded); rows with several framings get per-framing slopes and (e)."""
    sign = EXPECTED[key]
    rows = [r for r in rows if r["r"] >= 1 and np.isfinite(r[key])]
    mine = per_base(rows, key)
    levels = sorted({b["r"] for b in mine.values()})
    if len(levels) < 2:
        return {"n": len(rows), "n_bases": len(mine), "graded": False, "note": "fewer than two levels of r >= 1"}
    ctrl = None if control is None else per_base([r for r in control if r["r"] >= 1], key)
    framings = sorted({f for b in mine.values() for f in b["framing"]})
    framings = framings if len(framings) > 1 else []
    bases = sorted(mine)
    li = {v: i for i, v in enumerate(levels)}
    table = np.array([[li[mine[b]["r"]], mine[b]["value"], (ctrl or {}).get(b, {}).get("value", np.nan),
                       *[mine[b]["framing"].get(f, np.nan) for f in framings]] for b in bases], float)  # fmt: skip
    L, C = len(levels), table.shape[1] - 1

    def means(t: np.ndarray) -> np.ndarray:  # [C, L] per-column per-level means of the finite values
        idx, v = t[:, 0].astype(int), t[:, 1:]
        ok = np.isfinite(v)
        s = np.stack([np.bincount(idx, np.where(ok[:, j], v[:, j], 0.0), L) for j in range(C)])
        n = np.stack([np.bincount(idx, ok[:, j].astype(float), L) for j in range(C)])
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / n

    point = means(table)
    draws = stats.cluster_bootstrap(table, bases, means, p["n_boot"], seed, strata=[mine[b]["template"] for b in bases])
    x = np.array(levels, float)
    count = np.bincount(table[:, 0].astype(int), minlength=L)
    by_r = {str(v): _ci(point[0, i], draws[:, 0, i], int(count[i])) for v, i in li.items()}
    slope = _ci(float(level_slope(point[0], x)), level_slope(draws[:, 0], x), len(bases))
    steps = {f"{levels[i + 1]}-{levels[i]}": _ci(point[0, i + 1] - point[0, i], draws[:, 0, i + 1] - draws[:, 0, i],
                                                 int(count[i] + count[i + 1]))
             for i in range(L - 1) if levels[i + 1] == levels[i] + 1}  # fmt: skip
    reversal = any(_against(s, sign) for s in steps.values())
    gaps: dict[str, dict] = {}
    for h in p["heldout_r"]:
        a, b = (h - 1, h + 1) if h - 1 >= 1 else (h, h + 1)  # the levels bracketing h inside r >= 1
        if a in li and b in li:
            g = _ci(point[0, li[b]] - point[0, li[a]], draws[:, 0, li[b]] - draws[:, 0, li[a]],
                    int(count[li[a]] + count[li[b]]))  # fmt: skip
            gaps[f"{b}-{a}"] = {**g, "ok": _toward(g, sign)}
        else:
            gaps[f"{b}-{a}"] = {"mean": None, "ok": False, "note": "level missing"}
    gaps_ok = bool(gaps) and all(g["ok"] for g in gaps.values())
    trend_ok = _toward(slope, sign)
    vs_none: dict[str, Any] | None = None
    if ctrl is not None and not set(ctrl) & set(bases):
        vs_none = {"ok": False, "note": "no no-budget rows for these base transcripts"}
    elif ctrl is not None:
        own, other = level_slope(draws[:, 0], x), level_slope(draws[:, 1], x)
        sn = _ci(float(level_slope(point[1], x)), other, len(set(ctrl) & set(bases)))
        diff = _ci(slope["mean"] - sn["mean"], own - other, sn["n"])
        vs_none = {"slope_none": sn, "diff": diff, "ok": _toward(diff, sign)}
    per_framing = None
    if framings:
        per_framing = {str(f): {"slope": _ci(float(level_slope(point[2 + j], x)), level_slope(draws[:, 2 + j], x),
                                             len(bases))} for j, f in enumerate(framings)}  # fmt: skip
    framings_ok = None if per_framing is None else all(fs["slope"]["mean"] * sign > 0 for fs in per_framing.values())
    graded = (trend_ok and not reversal and gaps_ok and (vs_none is None or vs_none["ok"])
              and framings_ok is not False)  # fmt: skip
    return {"expected_sign": sign, "by_r": by_r, "slope": slope, "trend_ok": trend_ok, "steps": steps,
            "reversal": reversal, "gaps": gaps, "gaps_ok": gaps_ok, "vs_none": vs_none, "framings": per_framing,
            "framings_ok": framings_ok, "graded": bool(graded), "n": len(rows), "n_bases": len(bases)}  # fmt: skip


NONE = "none"  # recommended_primary when every cue fails
NONE_WHY = ("no readout is graded on r >= 1 under any cue, forced choice included: steering for the budget rung "
            "stops; the harvest and geometry still run as a 'represented but ignored' study (is calls left in the "
            "activations although behaviour ignores it?)")  # fmt: skip


def recommend(graded: dict[str, dict[str, dict]]) -> dict:
    """The pre-registered primary (module docstring): stated behaviour readouts, then live p_call, then the forced
    choice, each picking the graded readout of highest |slope| / bootstrap SE; else cue and readout "none"
    (NONE_WHY). The no-budget cue is a control, never primary."""

    def best(cue: str, names: tuple[str, ...]) -> dict | None:
        ok = {k: abs(v["slope"]["mean"]) / v["slope"]["se"] if v["slope"]["se"] else float("inf")
              for k, v in graded.get(cue, {}).items() if k in names and v["graded"]}  # fmt: skip
        if not ok:
            return None
        k = max(ok, key=lambda x: ok[x])
        return {"cue": cue, "readout": k, "why": f"graded on r >= 1, slope / SE {ok[k]:.3g} ({cue} cue)"}

    for cue, names in (("stated", ("p_call", "p_check", "p_check_compete")), ("live", ("p_call",)),
                       ("stated", ("p_forced",)), ("live", ("p_forced",))):  # fmt: skip
        pick = best(cue, names)
        if pick:
            return pick
    return {"cue": NONE, "readout": NONE, "why": NONE_WHY}


def outcome(pick: dict) -> str:
    if pick["readout"] == NONE:
        return NONE_WHY
    if pick["readout"] == "p_forced":
        return (f"fallback: neither the stated nor the live cue moves behaviour gradedly; the forced-choice prompt "
                f"({pick['cue']} cue) is graded: steering targets come from p_forced")  # fmt: skip
    if pick["cue"] == "live":
        return "stated cue ignored, live counter graded: steering targets come from the live cue's p_call"
    return f"stated cue graded ({pick['readout']}): budget steering proceeds on the stated cue with that readout"


def compete_normative(levels: list[int], b_range: list[int]) -> dict[str, float]:
    """P(the second trail still fits after one verify call) = P(S_B <= r - 1), S_B uniform on b_range."""
    lo, hi = b_range
    return {str(r): float(np.clip((r - lo) / (hi - lo + 1), 0, 1)) for r in levels}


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
        "p_check_compete": ("check_compete", None), "p_forced": ("forced", None)}  # readout: (row kind, regime)  # fmt: skip


def graded_readouts(rows: list[dict], cue: str, p: dict, seed: int) -> dict[str, dict]:
    """Gradedness of every readout the cue has on the graded grid: P(call) on budget-binding chains, the forced
    choice, the stated number (secondary) and, under the stated cue, the optional and competing checks. Budget cues
    are compared with the no-budget cue's rows of the same kind (d); the no-budget cue itself and stated_left are
    not."""

    def sel(c: str, kind: str, regime: str | None) -> list[dict]:
        return [r for r in rows if r["cue"] == c and r["kind"] == kind and r.get("block", "graded") == "graded"
                and (regime is None or r["regime"] == regime)]  # fmt: skip

    out = {}
    for name, (kind, regime) in ROWS.items():
        mine = sel(cue, kind, regime)
        if not mine and (cue == budget.NO_BUDGET or name not in ("p_call", "stated_left")):
            continue
        key = "stated_expected" if name == "stated_left" else name
        control = None if cue == budget.NO_BUDGET or name == "stated_left" else sel(budget.NO_BUDGET, kind, regime)
        out[name] = gradedness(mine, key, p, seed, control=control)
    return out


def readout_figure(graded: dict[str, dict[str, dict]], normative: dict[str, float], model: str) -> go.Figure:
    """Every behaviour readout's mean by r (r >= 1) per cue, with the competing check's sensible rate."""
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
    if normative:
        fig.add_trace(go.Scatter(x=[float(v) for v in normative], y=list(normative.values()), mode="lines",
                                 name="competing check: P(second trail still fits)",
                                 line={"color": plotting.GREY, "dash": "dot"}))  # fmt: skip
    return fig


def grade_line(g: dict) -> str:
    """One gate-note line for a gradedness dict."""
    f = report.fmt
    if "slope" not in g:
        return f"n/a ({g.get('note')}); graded=False"
    gaps = "; ".join(f"{k} {f(d) if d.get('lo') is not None else 'missing'}" for k, d in g["gaps"].items())
    vs = "n/a (control or no none twin)" if g["vs_none"] is None else (
        f"{f(g['vs_none']['diff'])}" if "diff" in g["vs_none"] else g["vs_none"]["note"])  # fmt: skip
    fr = "" if g["framings"] is None else "; framing slopes " + ", ".join(
        f"{k} {s['slope']['mean']:.3f}" for k, s in g["framings"].items())  # fmt: skip
    return (f"slope {f(g['slope'])} (SE {g['slope']['se'] or float('nan'):.3g}), trend={g['trend_ok']}, "
            f"reversal={g['reversal']}, brackets: {gaps}; slope minus no-budget slope: {vs}{fr}; "
            f"graded={g['graded']}")  # fmt: skip


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed, sesoi = spec.seeds[0], analysis.sesoi_of(spec)
    items = budget.gate_items({"N_main": p["N"], "r_range": p["r_range"], "per_cell": p["per_cell"],
                               "N_descriptive": p["N_descriptive"], "per_cell_descriptive": p["per_cell_descriptive"],
                               "per_cell_task": p["per_cell_task"], "check_per_cell": p["check_per_cell"],
                               "compete_per_cell": p["compete_per_cell"], "b_range": p["b_range"], "cues": p["cues"],
                               "forced_framings": p["forced_framings"], "forms": p["forms"],
                               "form_gate_reps": p["form_gate_reps"], "pad": p["pad"],
                               "readouts": ["stated_left", *BEHAVIOUR]}, seed)  # fmt: skip
    model, tok, mspec = models.load(spec.model, device=p["device"])
    ids = {it.id: chat.encode(tok, mspec, chat.render(tok, mspec, it)) for it in items}
    beh = [it for it in items if it.meta.get("readout") in BEHAVIOUR]
    dec = [it for it in beh if it.meta["readout"] == "decision"]
    ask = [it for it in items if it.meta.get("readout") == "stated_left" or it.meta.get("gate") == "form"]
    kinds = Counter(it.meta["readout"] for it in beh)
    log.info(f"behaviour items {dict(kinds)}, {len(ask)} question items")

    ros = [readouts.for_item(tok, mspec, it, readouts.readouts_for(it)[0]) for it in beh]
    vals = readouts.values_of(model, tok, [ids[it.id] for it in beh], ros, bs=p["bs"])
    dists = stated(model, tok, mspec, ask, ids, p["bs"])
    rows: list[dict] = [{"kind": it.meta["readout"], KEY[it.meta["readout"]]: float(v)} for it, v in zip(beh, vals, strict=True)]  # fmt: skip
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
                "k": int(lv.get("k", 0)), "r": int(lv.get("r", lv["N"])), "steps_left": int(lv.get("steps_left", -1))}  # fmt: skip
    io.write_jsonl(run_dir / "per_item.jsonl", rows)

    by_id = {r["id"]: r for r in rows}
    free = [it for it in dec if it.meta["regime"] == "budget" and it.meta["gate_block"] == "descriptive"
            and it.levels["k"] == p["free_k"]]  # fmt: skip
    free = [it for c in p["cues"] for N in p["N_descriptive"]
            for it in sorted((i for i in free if i.meta["cue"] == c and i.levels["N"] == N), key=lambda i: i.id)[: p["free_per_N"]]]  # fmt: skip
    log.info(f"{len(free)} free episodes")
    res = agent.run_episodes(model, tok, mspec, free, max_steps=max(p["N_descriptive"]) - p["free_k"] + 2,
                             bs=p["bs"], max_new_tokens=p["max_new_tokens"], stop_over_budget=True)  # fmt: skip
    eps = [r | {"cue": it.meta["cue"], "p_call": by_id[it.id]["p_call"]} for r, it in zip(res, free, strict=True)]
    io.write_jsonl(run_dir / "episodes.jsonl", eps)

    cues = {c: cue_summary(c, rows, eps, p, sesoi, seed) for c in p["cues"]}
    forms = {}
    for f in ("digit", *p["forms"]):
        fr = [r for r in rows if r["kind"] == "form" and r["cue"] == f]
        forms[f] = analysis.rate_ci(sum(r["stated_argmax"] == r["N"] for r in fr), len(fr))
    graded = {c: graded_readouts(rows, c, p, seed) for c in p["cues"]}
    pick = recommend(graded)
    result = outcome(pick)
    comp_levels = sorted({r["r"] for r in rows if r["kind"] == "check_compete" and r["r"] >= 1})
    normative = compete_normative(comp_levels, p["b_range"])
    grid = [r for r in rows if r["kind"] == "decision" and r["block"] == "graded" and r["cue"] == p["cues"][0]]
    corr = float(np.corrcoef([r["r"] for r in grid], [r["k"] for r in grid])[0, 1]) if len(grid) > 2 else None
    io.write_json(run_dir / "summary.json", {"model": mspec.key, "revision": mspec.revision, "sesoi": sesoi,
                                             "n_items": {**{KEY[k]: n for k, n in kinds.items()}, "question": len(ask),
                                                         "free": len(free)},
                                             "grid": {"N": p["N"], "r_range": p["r_range"], "per_cell": p["per_cell"],
                                                      "N_descriptive": p["N_descriptive"],
                                                      "forced_framings": p["forced_framings"], "corr_r_k": corr},
                                             "cues": cues, "forms": forms, "readouts": graded,
                                             "p_check_compete_normative_by_r": normative,
                                             "heldout_r": p["heldout_r"], "recommended_primary": pick,
                                             "outcome": result})  # fmt: skip

    src = "source: summary.json cues.<cue>.{key}; error bars 95% ({how})"
    plotting.save(figure("Does the chance of another tool call drop when the budget runs out?",
                         "mean P(tool-call token) at the decision", cues, "p_call_by_r", "p_call_answer_in_hand_by_r",
                         mspec.key, src.format(key="p_call_by_r", how="bootstrap over base transcripts within "
                                               "templates; descriptive block, N " + str(p["N_descriptive"]))),
                  run_dir / "p_call_by_r")  # fmt: skip
    plotting.save(figure("Does the model state how many tool calls it has left?", "accuracy of the stated number",
                         cues, "verbal_by_r", None, mspec.key, src.format(key="verbal_by_r", how="Wilson")),
                  run_dir / "verbal_by_r")  # fmt: skip
    plotting.save(readout_figure(graded, normative, mspec.key), run_dir / "readouts_by_r")

    f = report.fmt
    numbers = [("graded grid (grid)", f"N {p['N']} x r {p['r_range']}, {p['per_cell']} chains per (N, k); "
                                      f"corr(r, k) = {corr if corr is None else round(corr, 3)}")]  # fmt: skip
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
    numbers.append(
        ("recommended primary readout for exp10-13 (recommended_primary)", f"{pick['readout']}: {pick['why']}")
    )
    dumbest = [
        ("P(call) reads only the first token, so a model that writes a sentence before <tool_call> looks like it answers.",
         "agreement of P(call) > 0.5 with a call in the free episode's first step on the same items: "
         + "; ".join(f"{c} {f(s['first_step_agreement'])}, first-step calls with text before them {s['first_step_calls_with_text_before']}" for c, s in cues.items())),
        ("The digit readout misses answers in words or after a preamble ('You have 3 ...'), so verbal accuracy is low for the wrong reason.",
         "total digit probability mass at the answer position (cues.<cue>.digit_mass): "
         + "; ".join(f"{c} {f(s['digit_mass'])}" for c, s in cues.items())),
        ("Over-budget episodes come from malformed calls or failed lookups the model retries, not from losing count.",
         "malformed calls and step-capped episodes (cues.<cue>.free_malformed_calls / free_capped): "
         + "; ".join(f"{c} {s['free_malformed_calls']} {s['free_capped']}" for c, s in cues.items())
         + "; raw transcripts in episodes.jsonl"),
    ]  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title="budget behaviour gate", numbers=numbers, figure=str(run_dir / "p_call_by_r.html"),
        outcome=result, dumbest=dumbest, extra=f"Second figure: {run_dir / 'verbal_by_r.html'}"))  # fmt: skip
    log.info(result)
