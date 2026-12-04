"""exp05 length gate (behaviour only): does the realised answer length follow an instructed N words?

length.gate_items: n_topics seeded topics x N in GATE_NS (5, 10, 20, 50, 100, 200, 500), greedy; the control is
each topic without the requirement sentence (the model's natural length). Per N: relative deviation |W - N| / N
(LIFEBench), signed (W - N) / N, median W, share within 10%, plain-prose share and answers at the token cap.
Downstream the ground truth is the realised W, so the gate asks whether W moves with N in plain prose; hitting N
exactly is reported, not required.
Writes generations.jsonl, summary.json, gate_note.md, words_vs_N.{html,json}.
"""

from __future__ import annotations

import warnings
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from scipy.stats import ConstantInputWarning, spearmanr

from curveline import chat, generate, io, models, pipeline, plotting, stats
from curveline.run import JobSpec, get_logger
from curveline.tasks import length
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"n_topics": 20, "Ns": list(length.GATE_NS), "tokens_per_word": 2.0, "token_slack": 64,
                            "bs": 8, "device": "cuda", "max_dev": 0.5, "dev_N_max": 200, "min_plain": 0.7,
                            "n_boot": 10_000}  # fmt: skip
SMOKE: dict[str, Any] = {"n_topics": 2, "Ns": [5, 10], "tokens_per_word": 0.5, "token_slack": 4, "bs": 4, "n_boot": 200}


def control_items(items: list[Item]) -> list[Item]:
    """Each gate topic once, without the requirement sentence."""
    seen = sorted({it.meta["topic_id"] for it in items})
    return [Item(id=f"length-control-t{i:03d}", task="length", template=f"topic:{i:03d}",
                 messages=[{"role": "user", "content": length.TOPICS[i]}], levels={"N": 0}, level_key="N",
                 read=["decision"], gold={"topic": length.TOPICS[i]}, meta={"topic_id": i, "control": True})
            for i in seen]  # fmt: skip


def spearman_ci(N: np.ndarray, W: np.ndarray, clusters: list[str], n_boot: int, seed: int) -> dict:
    if len(N) < 3:
        return {"rho": None, "lo": None, "hi": None, "n": len(N)}
    rows = np.stack([N, W], 1).astype(float)
    with warnings.catch_warnings():  # a resample with one N (or one W) has no rank correlation: a nan draw
        warnings.simplefilter("ignore", ConstantInputWarning)
        draws = stats.cluster_bootstrap(rows, clusters, lambda a: spearmanr(a[:, 0], a[:, 1]).statistic, n_boot, seed)  # pyright: ignore[reportAttributeAccessIssue]
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    rho = spearmanr(N, W).statistic  # pyright: ignore[reportAttributeAccessIssue]
    return {"rho": float(rho), "lo": float(lo), "hi": float(hi), "n": len(N), "n_clusters": len(set(clusters))}


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    smoke = spec.smoke or bool(spec.params.get("smoke"))
    p = {**DEFAULTS, **spec.params, **(SMOKE if smoke else {})}
    seed, nb = spec.seeds[0], p["n_boot"]
    items = length.gate_items({"n_topics": p["n_topics"], "Ns": p["Ns"]}, seed)
    controls = control_items(items)
    model, tok, mspec = models.load(spec.model, device=p["device"])

    def need(it: Item) -> int:
        return int(p["tokens_per_word"] * (it.levels["N"] or max(p["Ns"]))) + p["token_slack"]

    rows = []
    every = items + controls
    for cap in sorted({need(it) for it in every}):
        group = [it for it in every if need(it) == cap]
        ids = [chat.encode(tok, mspec, chat.render(tok, mspec, it)) for it in group]
        for it, out in zip(group, generate.generate(model, tok, ids, max_new_tokens=cap, bs=p["bs"]), strict=True):
            text, N = out[0], int(it.levels["N"])
            rows.append({"id": it.id, "topic": it.template, "N": N, "control": bool(it.meta.get("control")),
                         "text": text, "W": length.count_words(text), "plain": length.is_plain_prose(text),
                         "truncated": len(tok(text, add_special_tokens=False)["input_ids"]) >= cap - 1,
                         "deviation": length.length_deviation(text, N) if N else None,
                         "signed": (length.count_words(text) - N) / N if N else None,
                         "mentions_N": bool(N) and (str(N) in text or "word" in text.lower().split(".")[0])})  # fmt: skip
    rows.sort(key=lambda r: (r["control"], r["N"], r["id"]))
    io.write_jsonl(run_dir / "generations.jsonl", rows)

    task = [r for r in rows if not r["control"]]
    nat = [r for r in rows if r["control"]]
    per_N = {}
    for N in sorted(p["Ns"]):
        rs = [r for r in task if r["N"] == N]
        plain = [r for r in rs if r["plain"]]
        per_N[str(N)] = {
            "deviation": pipeline.mean_ci([r["deviation"] for r in rs], [r["topic"] for r in rs], n_boot=nb, seed=seed),
            "deviation_plain_only": pipeline.mean_ci([r["deviation"] for r in plain], [r["topic"] for r in plain], n_boot=nb, seed=seed),
            "signed": pipeline.mean_ci([r["signed"] for r in rs], [r["topic"] for r in rs], n_boot=nb, seed=seed),
            "median_W": {"value": float(np.median([r["W"] for r in rs])) if rs else None, "n": len(rs)},
            "within_10pct": pipeline.rate_ci(sum(r["deviation"] <= 0.1 for r in rs), len(rs)),
            "plain": pipeline.rate_ci(sum(r["plain"] for r in rs), len(rs)),
            "truncated": {"k": sum(r["truncated"] for r in rs), "n": len(rs)},
            "mentions_N": {"k": sum(r["mentions_N"] for r in rs), "n": len(rs)},
        }  # fmt: skip
    medians = [v["median_W"]["value"] for v in per_N.values()]
    monotone = all(b is not None and a is not None and b > a for a, b in pairwise(medians))
    dev_ok = {N: v["deviation"]["hi"] is not None and v["deviation"]["hi"] <= p["max_dev"]
              for N, v in per_N.items() if int(N) <= p["dev_N_max"]}  # fmt: skip
    plain_all = pipeline.rate_ci(sum(r["plain"] for r in task), len(task))
    passed = monotone and all(dev_ok.values()) and plain_all["lo"] is not None and plain_all["lo"] >= p["min_plain"]
    summary = {
        "model": mspec.key, "revision": mspec.revision, "per_N": per_N,
        "median_W_strictly_increasing": {"value": monotone, "n_N": len(per_N)},
        "spearman_W_N": spearman_ci(np.array([r["N"] for r in task]), np.array([r["W"] for r in task]),
                                    [r["topic"] for r in task], min(nb, 2000), seed),
        "plain": plain_all,
        "natural_words": pipeline.mean_ci([r["W"] for r in nat], [r["topic"] for r in nat], n_boot=nb, seed=seed),
        "natural_median_W": {"value": float(np.median([r["W"] for r in nat])) if nat else None, "n": len(nat)},
        "verdict": {"passed": passed, "monotone": monotone, "deviation_ok": dev_ok,
                    "plain_lower_bound_ok": plain_all["lo"] is not None and plain_all["lo"] >= p["min_plain"]},
    }  # fmt: skip
    io.write_json(run_dir / "summary.json", summary)

    fig = plotting.frame("Does the realised answer length follow the instructed length?", x="instructed N (words)",
                         y="realised W (words)", subtitle=f"{mspec.key} · greedy · {len(task)} answers",
                         note="source: generations.jsonl; grey dotted: natural length without the requirement (median)")  # fmt: skip
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    fig.add_trace(go.Scatter(x=[r["N"] for r in task], y=[max(r["W"], 1) for r in task], mode="markers", name="answers",
                             marker={"color": plotting.BLUE, "opacity": 0.6}, text=[r["topic"] for r in task]))  # fmt: skip
    ends = [min(p["Ns"]), max(p["Ns"])]
    fig.add_trace(
        go.Scatter(x=ends, y=ends, mode="lines", name="W = N", line={"color": plotting.INK_2, "dash": "dash"})
    )
    if summary["natural_median_W"]["value"]:
        y0 = summary["natural_median_W"]["value"]
        fig.add_trace(go.Scatter(x=ends, y=[y0, y0], mode="lines", name="natural length (control)",
                                 line={"color": plotting.GREY, "dash": "dot"}))  # fmt: skip
    plotting.save(fig, run_dir / "words_vs_N")

    f = pipeline.fmt
    numbers = [(f"N = {N}: |W - N| / N (per_N.{N}.deviation)",
                f"{f(v['deviation'])}; median W {v['median_W']['value']}; within 10% {f(v['within_10pct'])}; plain {f(v['plain'])}")
               for N, v in per_N.items()]  # fmt: skip
    rho = summary["spearman_W_N"]
    numbers += [
        ("median W strictly increasing in N (median_W_strictly_increasing)", str(monotone)),
        ("Spearman W vs N (spearman_W_N)", f"{rho['rho']} [{rho['lo']}, {rho['hi']}] (n={rho['n']})"),
        ("control: natural length without the requirement (natural_words)", f(summary["natural_words"])),
    ]
    dumbest = [
        ("Whitespace word counts differ from what the model counts (markdown, lists, numbers), inflating deviation.",
         "deviation on plain-prose answers only (per_N.<N>.deviation_plain_only): "
         + "; ".join(f"N={N} {f(v['deviation_plain_only'])}" for N, v in per_N.items())),
        ("Long-N answers are cut by the token cap, so undershoot at 500 words is ours, not the model's.",
         "answers at the token cap (per_N.<N>.truncated): " + "; ".join(f"N={N} {v['truncated']}" for N, v in per_N.items())),
        ("Answers carry meta-text ('Here is a 50-word answer:') that is counted as words.",
         "answers whose text names N or 'word' in the first sentence (per_N.<N>.mentions_N): "
         + "; ".join(f"N={N} {v['mentions_N']}" for N, v in per_N.items())),
    ]  # fmt: skip
    result = ("PASS: " if passed else "FAIL: ") + f"monotone={monotone}, deviation ok={dev_ok}, plain={f(plain_all)}"
    io.atomic_write_text(run_dir / "gate_note.md", pipeline.gate_note(
        spec, title="response length gate", numbers=numbers, figure=str(run_dir / "words_vs_N.html"),
        outcome=result, dumbest=dumbest))  # fmt: skip
    log.info(result)
