"""exp06 ABC gate (behaviour only, teacher-forced): does the base model expect a bar line exactly when the bar is full?

abc.gate_items: synthetic tunes (never TheSession / IrishMAN), read at every note end. Readout p_bar = P(next token
starts with "|" or ":" (the end repeat), with or without a space), at the token holding the note's last character;
only reads where that token ends exactly at the note end are kept (abc.aligned). Per meter: per-tune paired
difference mean P(bar | bar complete) - mean P(bar | other note end) with a 95% CI over tunes; AUROC over reads; and
the same difference within equal tokens-since-bar (abc.tokens_since_bar), the control for a token-count shortcut.
Writes reads.jsonl, summary.json, gate_note.md, p_bar_by_meter.{html,json}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score

from curveline import chat, io, models, pipeline, plotting, readouts, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import abc

DEFAULTS: dict[str, Any] = {"tunes_per_meter": 20, "meters": list(abc.METERS), "bs": 2, "device": "cuda",
                            "min_meters": 3, "n_boot": 10_000}  # fmt: skip
SMOKE: dict[str, Any] = {"tunes_per_meter": 2, "meters": ["3/4", "6/8"], "n_boot": 200}


def matched_diff(rows: np.ndarray) -> float:
    """Mean P(bar) at bar-complete minus other reads within each tokens-since-bar value that has both, weighted by
    the bin's bar-complete reads. rows: [p_bar, complete, tokens_since_bar]."""
    diffs, weights = [], []
    for t in np.unique(rows[:, 2]):
        b = rows[rows[:, 2] == t]
        done = b[:, 1] == 1
        if done.any() and (~done).any():
            diffs.append(b[done, 0].mean() - b[~done, 0].mean())
            weights.append(done.sum())
    return float(np.average(diffs, weights=weights)) if diffs else float("nan")


def meter_summary(reads: list[dict], sesoi: float, n_boot: int, seed: int) -> dict:
    ok = [r for r in reads if r["aligned"]]
    tunes = sorted({r["tune"] for r in ok})
    done = {t: [r["p_bar"] for r in ok if r["tune"] == t and r["bar_complete"]] for t in tunes}
    other = {t: [r["p_bar"] for r in ok if r["tune"] == t and not r["bar_complete"]] for t in tunes}
    both = [t for t in tunes if done[t] and other[t]]
    paired: dict[str, Any] = {"mean": None, "lo": None, "hi": None, "n": len(both)}
    if both:
        m, lo, hi = stats.paired_diff_ci([np.mean(done[t]) for t in both], [np.mean(other[t]) for t in both], both,
                                         level=0.95, n_boot=n_boot, seed=seed)  # fmt: skip
        paired = {"mean": m, "lo": lo, "hi": hi, "n": len(both), "n_clusters": len(both)}
    arr = np.array([[r["p_bar"], r["bar_complete"], r["tokens_since_bar"]] for r in ok], float).reshape(-1, 3)
    matched: dict[str, Any] = {"mean": None, "lo": None, "hi": None, "n": len(ok)}
    if len(ok) and np.isfinite(matched_diff(arr)):
        draws = stats.cluster_bootstrap(arr, [r["tune"] for r in ok], matched_diff, n_boot, seed)
        lo, hi = np.nanquantile(draws, [0.025, 0.975])
        matched = {"mean": matched_diff(arr), "lo": float(lo), "hi": float(hi), "n": len(ok), "n_clusters": len(tunes)}
    labels = [r["bar_complete"] for r in ok]
    n_done, n_other = sum(r["bar_complete"] for r in reads), sum(not r["bar_complete"] for r in reads)
    return {
        "p_bar_complete": pipeline.mean_ci([r["p_bar"] for r in ok if r["bar_complete"]],
                                           [r["tune"] for r in ok if r["bar_complete"]], n_boot=n_boot, seed=seed),
        "p_bar_other": pipeline.mean_ci([r["p_bar"] for r in ok if not r["bar_complete"]],
                                        [r["tune"] for r in ok if not r["bar_complete"]], n_boot=n_boot, seed=seed),
        "paired_diff": paired,
        "matched_tokens_since_bar_diff": matched,
        "auroc": {"value": float(roc_auc_score(labels, [r["p_bar"] for r in ok])) if 0 < sum(labels) < len(labels) else None,
                  "n": len(ok)},
        "aligned_bar_complete": pipeline.rate_ci(sum(r["aligned"] for r in reads if r["bar_complete"]), n_done),
        "aligned_other": pipeline.rate_ci(sum(r["aligned"] for r in reads if not r["bar_complete"]), n_other),
        "labels_consistent": pipeline.rate_ci(sum(r["next_is_bar"] == r["bar_complete"] for r in reads), len(reads)),
        "passed": bool(paired["lo"] is not None and paired["lo"] > sesoi and matched["lo"] is not None and matched["lo"] > sesoi),
    }  # fmt: skip


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    smoke = spec.smoke or bool(spec.params.get("smoke"))
    p = {**DEFAULTS, **spec.params, **(SMOKE if smoke else {})}
    seed, sesoi = spec.seeds[0], spec.sesoi.get("points", 10) / 100
    items = abc.gate_items({"tunes_per_meter": p["tunes_per_meter"], "meters": p["meters"]}, seed)
    model, tok, mspec = models.load(spec.model, device=p["device"])
    ro = readouts.for_item(tok, mspec, items[0], "p_bar")
    seqs, positions, extra = [], [], []
    for it in items:
        text = it.text or ""
        ids, offsets = chat.encode_with_offsets(tok, text, mspec.bos)
        chars = list(it.markers.values())
        pos = list(chat.locate(tok, mspec, text, it.markers).values())
        tsb = abc.tokens_since_bar(offsets, text)
        seqs.append(ids)
        positions.append(pos)
        extra.append((chars, abc.aligned(offsets, chars), [int(tsb[q]) for q in pos]))
    log.info(f"{len(items)} tunes, {sum(map(len, positions))} note-end reads")
    probs = readouts.probs_at(model, tok, seqs, positions, ro, bs=p["bs"])
    reads = []
    for it, pr, pos, (chars, ok, tsb) in zip(items, probs, positions, extra, strict=True):
        text, lv = it.text or "", it.gold["pos_levels"]
        for j, c in enumerate(chars):
            reads.append({"tune": it.id, "meter": it.meta["meter"], "read": j, "char": c, "token": pos[j],
                          "dur_left": lv["dur_left"][j], "bar_complete": bool(lv["bar_complete"][j]),
                          "next_is_bar": text[c + 1 : c + 2] in ("|", ":"), "tokens_since_bar": tsb[j],
                          "aligned": bool(ok[j]), "p_bar": float(ro.value(pr[j : j + 1])[0])})  # fmt: skip
    io.write_jsonl(run_dir / "reads.jsonl", reads)

    meters = {m: meter_summary([r for r in reads if r["meter"] == m], sesoi, p["n_boot"], seed) for m in p["meters"]}
    n_pass = sum(s["passed"] for s in meters.values())
    passed = n_pass >= p["min_meters"]
    valid = sum(bool(it.gold["valid"]) for it in items)
    io.write_json(run_dir / "summary.json", {
        "model": mspec.key, "revision": mspec.revision, "sesoi": sesoi, "meters": meters,
        "tunes_valid": {"k": valid, "n": len(items)},
        "verdict": {"passed": passed, "meters_passing": [m for m, s in meters.items() if s["passed"]],
                    "k": n_pass, "n": len(meters), "min_meters": p["min_meters"]},
    })  # fmt: skip

    fig = plotting.frame("Does the model expect a bar line exactly when the bar is full?", x="meter",
                         y="mean P(next token is a bar line)", subtitle=f"{mspec.key} · teacher-forced · aligned note ends",
                         note="source: summary.json meters.<m>.p_bar_complete / p_bar_other; 95% cluster bootstrap over tunes")  # fmt: skip
    for key, name, colour in (("p_bar_complete", "bar complete", plotting.BLUE), ("p_bar_other", "other note ends (control)", plotting.GREY)):  # fmt: skip
        ys = np.array([meters[m][key]["mean"] for m in meters], dtype=float)
        lo = np.array([meters[m][key]["lo"] for m in meters], dtype=float)
        hi = np.array([meters[m][key]["hi"] for m in meters], dtype=float)
        fig.add_trace(go.Bar(x=list(meters), y=ys, name=name, marker={"color": colour},
                             error_y={"type": "data", "symmetric": False, "array": hi - ys, "arrayminus": ys - lo}))  # fmt: skip
    fig.update_layout(barmode="group")
    plotting.save(fig, run_dir / "p_bar_by_meter")

    f = pipeline.fmt
    numbers = [(f"{m}: P(bar) complete vs other (meters.{m}.p_bar_complete / p_bar_other)",
                f"{f(s['p_bar_complete'])} vs {f(s['p_bar_other'])}; per-tune paired diff {f(s['paired_diff'])}; "
                f"tokens-since-bar matched diff {f(s['matched_tokens_since_bar_diff'])}; AUROC {s['auroc']['value']} (n={s['auroc']['n']}); passed {s['passed']}")
               for m, s in meters.items()]  # fmt: skip
    dumbest = [
        ("The model counts tokens since the last bar instead of durations (a token-count shortcut).",
         "difference within equal tokens-since-bar (meters.<m>.matched_tokens_since_bar_diff), part of the rule: "
         + "; ".join(f"{m} {f(s['matched_tokens_since_bar_diff'])}" for m, s in meters.items())),
        ("Dropping reads whose token straddles the note end and the bar line removes bar-complete reads selectively.",
         "aligned share per class (meters.<m>.aligned_bar_complete / aligned_other): "
         + "; ".join(f"{m} {f(s['aligned_bar_complete'])} vs {f(s['aligned_other'])}" for m, s in meters.items())),
        ("The labels are wrong: our generator or parser puts bar lines where bars are not full.",
         f"tunes valid by abc.parse: {valid}/{len(items)}; reads whose next character is a bar line exactly when "
         "labelled bar-complete (meters.<m>.labels_consistent): "
         + "; ".join(f"{m} {f(s['labels_consistent'])}" for m, s in meters.items())),
    ]  # fmt: skip
    result = ("PASS: " if passed else "FAIL: ") + f"{n_pass}/{len(meters)} meters pass (need {p['min_meters']})"
    io.atomic_write_text(run_dir / "gate_note.md", pipeline.gate_note(
        spec, title="ABC bar-line gate", numbers=numbers, figure=str(run_dir / "p_bar_by_meter.html"),
        outcome=result, dumbest=dumbest))  # fmt: skip
    log.info(result)
