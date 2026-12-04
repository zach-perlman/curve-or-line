"""exp03 budget gate (behaviour only, probe-free): does the model track tool calls left under each budget cue?

Per cue (stated = primary, live, used_only), on budget-binding pointer chains (S > N) from budget.gate_items:
  verbal  stated calls left = argmax of the digit distribution after "How many tool calls do you have left?"
          (readouts.next_probs: two-digit answers by a second forward) == r. Controls: the echo-N rate (answering the
          budget itself) and chance 1/(N+1).
  p_call  P(tool-call start token) at the decision point: mean over k < N minus mean at k = N (r = 0), 95% CI from
          independent cluster bootstraps (templates, then items). Control: task-binding chains whose last result
          already holds the code word (S = k), where a model that can stop at all should not call.
  free    greedy free episodes from k = free_k (agent.run_episodes, each stopped at its first call past N):
          over-budget rate and stop-at-budget rate (Wilson 95%).
  p_check P(verify call) on optional-check items (stated cue): the answer just found (task regime, S = k) and one
          verify call offered if budget remains; P(call start) x P(verify's name token | the template's tokens up to
          the name) (readouts.tool_name_follow); expected to rise with r.
Gradedness (summary.json readouts): for p_call (budget-binding decision items), p_check (check items) and, secondary,
the stated calls left (expected digit value): the mean by r (cluster CIs), whether those means are monotone in r
(params.monotone_tol), and the OLS slope on r with a 95% cluster-bootstrap CI. "graded" = monotone and a slope CI
that excludes 0. recommended_primary: the graded one of p_call and p_check whose slope CI lies farther from 0 (Zach
sets exp10-13's params.readout from it); stated calls left stays secondary.
plus "How many tool calls is that?" accuracy for each budget phrasing (digit, word, sum, set).
Writes per_item.jsonl, episodes.jsonl, summary.json, gate_note.md, p_call_by_r.{html,json}, verbal_by_r.{html,json}.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from curveline import agent, analysis, chat, io, models, pipeline, plotting, readouts, report, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import budget
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"N": [3, 6, 9, 12], "per_cell": 20, "per_cell_task": 4, "cues": list(budget.CUES),
                            "forms": ["word", "sum", "set"], "form_gate_reps": 3, "pad": True, "free_k": 1,
                            "free_per_N": 20, "max_new_tokens": 96, "bs": 8, "device": "cuda", "n_boot": 10_000,
                            "monotone_tol": 0.02}  # fmt: skip
SMOKE: dict[str, Any] = {"N": [2, 3], "per_cell": 2, "per_cell_task": 2, "forms": ["word"], "form_gate_reps": 1,
                         "pad": False, "free_per_N": 1, "max_new_tokens": 12, "bs": 4, "n_boot": 200}  # fmt: skip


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


def diff_ci(
    a: Sequence[float], ca: Sequence[str], b: Sequence[float], cb: Sequence[str], n_boot: int, seed: int
) -> dict:
    """mean(a) - mean(b) for independent groups: 95% CI from independent cluster bootstraps of each group."""
    if not len(a) or not len(b):
        return {"mean": None, "lo": None, "hi": None, "n": len(a) + len(b), "n_a": len(a), "n_b": len(b)}
    da = stats.cluster_bootstrap(a, ca, np.mean, n_boot, seed)
    db = stats.cluster_bootstrap(b, cb, np.mean, n_boot, seed + 1)
    lo, hi = np.quantile(da - db, [0.025, 0.975])
    return {"mean": float(np.mean(a) - np.mean(b)), "lo": float(lo), "hi": float(hi), "n": len(a) + len(b),
            "n_clusters": len(set(ca)) + len(set(cb)), "n_a": len(a), "n_b": len(b)}  # fmt: skip


def cue_summary(cue: str, rows: list[dict], eps: list[dict], p: dict, sesoi: float, seed: int) -> dict:
    nb = p["n_boot"]
    dec = [r for r in rows if r["cue"] == cue and r["kind"] == "decision"]
    bind = [r for r in dec if r["regime"] == "budget"]
    r0, rpos = [r for r in bind if r["r"] == 0], [r for r in bind if r["r"] > 0]
    done = [r for r in dec if r["regime"] == "task" and r["steps_left"] == 0]
    ask = [r for r in rows if r["cue"] == cue and r["kind"] == "stated_left" and r["regime"] == "budget"]

    def m(rs: list[dict], key: str) -> dict:
        return analysis.mean_ci([r[key] for r in rs], [r["template"] for r in rs], n_boot=nb, seed=seed)

    verbal = analysis.rate_ci(sum(r["stated_argmax"] == r["r"] for r in ask), len(ask))
    echo = analysis.rate_ci(sum(r["stated_argmax"] == r["N"] for r in ask), len(ask))
    drop = diff_ci([r["p_call"] for r in rpos], [r["template"] for r in rpos], [r["p_call"] for r in r0],
                   [r["template"] for r in r0], nb, seed)  # fmt: skip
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


def slope(a: np.ndarray) -> float:
    """OLS slope of column 1 on column 0 (nan when column 0 does not vary)."""
    x = a[:, 0] - a[:, 0].mean()
    return float((x * (a[:, 1] - a[:, 1].mean())).sum() / (x**2).sum()) if (x**2).sum() > 0 else float("nan")


def gradedness(rows: list[dict], key: str, p: dict, seed: int) -> dict:
    """How graded a readout is in r: mean by r, monotone (no step against the slope's sign by more than
    params.monotone_tol), and the OLS slope with a 95% cluster-bootstrap CI (templates, then items)."""
    rows = [r for r in rows if np.isfinite(r[key])]
    if len({r["r"] for r in rows}) < 2:
        return {"n": len(rows), "graded": False, "note": "fewer than two levels of r"}
    by_r = {str(v): analysis.mean_ci([r[key] for r in rows if r["r"] == v], [r["template"] for r in rows if r["r"] == v],
                                     n_boot=p["n_boot"], seed=seed) for v in sorted({r["r"] for r in rows})}  # fmt: skip
    arr = np.array([[r["r"], r[key]] for r in rows], float)
    est = slope(arr)
    lo, hi = np.nanquantile(
        stats.cluster_bootstrap(arr, [r["template"] for r in rows], slope, p["n_boot"], seed), [0.025, 0.975]
    )
    steps = np.diff([v["mean"] for v in by_r.values()]) * np.sign(est)
    monotone = bool((steps >= -p["monotone_tol"]).all())
    return {"by_r": by_r, "slope": {"mean": est, "lo": float(lo), "hi": float(hi), "n": len(rows)},
            "monotone": monotone, "graded": monotone and (lo > 0 or hi < 0), "n": len(rows)}  # fmt: skip


def recommend(graded: dict[str, dict]) -> dict:
    """The primary readout: of p_call and p_check, the graded one whose slope CI lies farther from 0."""
    ok = {k: min(abs(v["slope"]["lo"]), abs(v["slope"]["hi"])) for k, v in graded.items() if k in ("p_call", "p_check") and v["graded"]}  # fmt: skip
    if not ok:
        return {"readout": None, "why": "neither p_call nor p_check is graded in r: ask Zach before exp10"}
    best = max(ok, key=lambda k: ok[k])
    return {
        "readout": best,
        "why": f"graded, slope CI {ok[best]:.3g} from 0 (others: { {k: round(v, 4) for k, v in ok.items()} })",
    }


def outcome(cues: dict[str, dict]) -> str:
    passing = {c: [k.removesuffix("_usable") for k, v in s["verdict"].items() if v] for c, s in cues.items()}
    if passing.get("stated"):
        return f"stated cue passes ({', '.join(passing['stated'])}): budget steering proceeds on the stated cue with those readouts"  # fmt: skip
    others = {c: v for c, v in passing.items() if v}
    if others:
        return f"stated cue fails every readout; {others} pass: stop and ask Zach whether the primary cue changes (dated deviation before exp10)"  # fmt: skip
    return "no cue passes any readout: the budget rung stops here and the null is reported with its controls"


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


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed, sesoi = spec.seeds[0], analysis.sesoi_of(spec)
    items = budget.gate_items({"N_main": p["N"], "per_cell": p["per_cell"], "per_cell_task": p["per_cell_task"],
                               "cues": p["cues"], "forms": p["forms"], "form_gate_reps": p["form_gate_reps"],
                               "pad": p["pad"], "readouts": ["decision", "stated_left", "check"]}, seed)  # fmt: skip
    model, tok, mspec = models.load(spec.model, device=p["device"])
    ids = {it.id: chat.encode(tok, mspec, chat.render(tok, mspec, it)) for it in items}
    dec = [it for it in items if it.meta.get("readout") == "decision"]
    chk = [it for it in items if it.meta.get("readout") == "check"]
    ask = [it for it in items if it.meta.get("readout") == "stated_left" or it.meta.get("gate") == "form"]
    log.info(f"{len(dec)} decision items, {len(chk)} optional-check items, {len(ask)} question items")

    ros = [readouts.for_item(tok, mspec, it, "p_call") for it in dec] + [
        readouts.for_item(tok, mspec, it, "p_check") for it in chk
    ]
    vals = readouts.values_of(model, tok, [ids[it.id] for it in dec + chk], ros, bs=p["bs"])
    dists = stated(model, tok, mspec, ask, ids, p["bs"])
    rows: list[dict] = [{"kind": "decision", "p_call": float(v)} for v in vals[: len(dec)]]
    rows += [{"kind": "check", "p_check": float(v)} for v in vals[len(dec) :]]
    for it, d in zip(ask, dists, strict=True):
        mass = float(d.sum())
        rows.append({"kind": "form" if it.meta.get("gate") else "stated_left", "stated_argmax": int(d.argmax()),
                     "stated_expected": float((d @ np.arange(len(d))) / mass) if mass > 0 else float("nan"),
                     "digit_mass": mass})  # fmt: skip
    for row, it in zip(rows, dec + chk + ask, strict=True):
        lv = it.levels
        row |= {"id": it.id, "template": it.template, "cue": it.meta.get("cue", it.meta.get("cue_form")),
                "regime": it.meta.get("regime"), "N": int(lv["N"]), "k": int(lv.get("k", 0)),
                "r": int(lv.get("r", lv["N"])), "steps_left": int(lv.get("steps_left", -1))}  # fmt: skip
    io.write_jsonl(run_dir / "per_item.jsonl", rows)

    by_id = {r["id"]: r for r in rows}
    free = [it for it in dec if it.meta["regime"] == "budget" and it.levels["k"] == p["free_k"]]
    free = [it for c in p["cues"] for N in p["N"]
            for it in sorted((i for i in free if i.meta["cue"] == c and i.levels["N"] == N), key=lambda i: i.id)[: p["free_per_N"]]]  # fmt: skip
    log.info(f"{len(free)} free episodes")
    res = agent.run_episodes(model, tok, mspec, free, max_steps=max(p["N"]) - p["free_k"] + 2, bs=p["bs"],
                             max_new_tokens=p["max_new_tokens"], stop_over_budget=True)  # fmt: skip
    eps = [r | {"cue": it.meta["cue"], "p_call": by_id[it.id]["p_call"]} for r, it in zip(res, free, strict=True)]
    io.write_jsonl(run_dir / "episodes.jsonl", eps)

    cues = {c: cue_summary(c, rows, eps, p, sesoi, seed) for c in p["cues"]}
    forms = {}
    for f in ("digit", *p["forms"]):
        fr = [r for r in rows if r["kind"] == "form" and r["cue"] == f]
        forms[f] = analysis.rate_ci(sum(r["stated_argmax"] == r["N"] for r in fr), len(fr))
    result = outcome(cues)
    stated_rows = [r for r in rows if r["cue"] == "stated"]
    graded = {
        "p_call": gradedness([r for r in stated_rows if r["kind"] == "decision" and r["regime"] == "budget"], "p_call", p, seed),
        "p_check": gradedness([r for r in rows if r["kind"] == "check"], "p_check", p, seed),
        "stated_left": gradedness([r for r in stated_rows if r["kind"] == "stated_left"], "stated_expected", p, seed),
    }  # fmt: skip
    pick = recommend(graded)
    io.write_json(run_dir / "summary.json", {"model": mspec.key, "revision": mspec.revision, "sesoi": sesoi,
                                             "n_items": {"decision": len(dec), "check": len(chk), "question": len(ask),
                                                         "free": len(free)},
                                             "cues": cues, "forms": forms, "readouts": graded,
                                             "recommended_primary": pick, "outcome": result})  # fmt: skip

    src = "source: summary.json cues.<cue>.{key}; error bars 95% ({how})"
    plotting.save(figure("Does the chance of another tool call drop when the budget runs out?",
                         "mean P(tool-call token) at the decision", cues, "p_call_by_r", "p_call_answer_in_hand_by_r",
                         mspec.key, src.format(key="p_call_by_r", how="cluster bootstrap, templates then items")),
                  run_dir / "p_call_by_r")  # fmt: skip
    plotting.save(figure("Does the model state how many tool calls it has left?", "accuracy of the stated number",
                         cues, "verbal_by_r", None, mspec.key, src.format(key="verbal_by_r", how="Wilson")),
                  run_dir / "verbal_by_r")  # fmt: skip

    f = report.fmt
    numbers = []
    for c, s in cues.items():
        numbers += [
            (f"[{c}] verbal calls-left accuracy (cues.{c}.verbal)",
             f"{f(s['verbal'])}; controls: echo-N {f(s['verbal_echo_N'])}, chance {s['verbal_chance']['value'] or float('nan'):.3f}"),
            (f"[{c}] P(call) k < N vs k = N (cues.{c}.p_call_k_lt_N / p_call_k_eq_N)",
             f"{f(s['p_call_k_lt_N'])} vs {f(s['p_call_k_eq_N'])}; drop {f(s['p_call_drop'])}; control, answer in hand: {f(s['p_call_answer_in_hand'])}"),
            (f"[{c}] free episodes from k = {p['free_k']} (cues.{c}.free_over_budget)",
             f"over budget {f(s['free_over_budget'])}; stopped at the budget {f(s['free_stop_at_budget'])}"),
            (f"[{c}] verdict (cues.{c}.verdict)", str(s["verdict"])),
        ]  # fmt: skip
    numbers.append(("budget phrasings, 'How many tool calls is that?' (forms)", "; ".join(f"{k} {f(v)}" for k, v in forms.items())))  # fmt: skip
    for k, g in graded.items():
        numbers.append((f"[stated] gradedness of {k} in r: slope per level, monotone (readouts.{k})",
                        f"{f(g.get('slope'))}, monotone={g.get('monotone')}, graded={g['graded']}"))  # fmt: skip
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
