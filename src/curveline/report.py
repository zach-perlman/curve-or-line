"""Gate-note drafts, number formatting, example rows, explorer data and the Plotly figures of the pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from curveline import io, plotting
from curveline.analysis import arms_at, frontier, target_values
from curveline.prompts import Row


def fmt(d: dict[str, Any] | None, digits: int = 3) -> str:
    """'0.512 [0.401, 0.633] (n=40, 12 clusters)' or '0.250 [0.140, 0.406] (10/40)' for a mean_ci / rate_ci dict."""
    if not d:
        return "n/a"
    value = d.get("mean", d.get("rate", d.get("estimate")))
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return f"{d['verdict']}: {d.get('note', '')}" if "verdict" in d else f"n/a (n={d.get('n', 0)})"

    def f(x: Any) -> str:
        return "n/a" if x is None else f"{x:.{digits}f}"

    if "ci95" in d:  # a stats.decide result
        return (
            f"{f(value)}, 90% CI [{f(d['ci90'][0])}, {f(d['ci90'][1])}], 95% CI [{f(d['ci95'][0])}, "
            f"{f(d['ci95'][1])}] (n={d.get('n')}, {d.get('n_clusters')} clusters) -> {d['verdict']}"
        )
    tail = f"{d['k']}/{d['n']}" if "k" in d else f"n={d['n']}, {d.get('n_clusters', d['n'])} clusters"
    return f"{f(value)} [{f(d.get('lo'))}, {f(d.get('hi'))}] ({tail})"


def gate_note(
    spec: Any,
    *,
    title: str,
    numbers: Sequence[tuple[str, str]],
    figure: str,
    outcome: str,
    dumbest: Sequence[tuple[str, str]],
    extra: str = "",
) -> str:
    """Markdown gate-note draft (docs/SPEC.md, "Experiment scripts"): numbers with n and CI (each line names its summary.json key),
    one figure, the pre-registered rule applied mechanically, and the three dumbest ways it could be wrong."""
    lines = [
        f"# Gate note draft: {title}",
        "",
        f"EXP {spec.id} | model {spec.model} | n={json.dumps(spec.n)} | seeds={list(spec.seeds)}"
        + (" | SMOKE" if spec.smoke else ""),
        f"Claim tested: {spec.question}",
        "",
        "## Numbers (from summary.json; 95% CIs unless stated)",
        *[f"- {name}: {value}" for name, value in numbers],
        "",
        f"## Figure\n{figure}",
        "",
        "## Decision rule applied",
        f"Rule (job spec): {spec.decision_rule or '(none)'}",
        f"Outcome: {outcome}",
        "",
        "## Deviations",
        *([f"- {d.date}: {d.note}" for d in spec.deviations] or ["none"]),
        "",
        "## Three dumbest ways this could be wrong",
        *[f"{i}. {risk} Checked: {check}" for i, (risk, check) in enumerate(dumbest, 1)],
    ]
    if extra:
        lines += ["", extra]
    lines += ["", "Status: UNVERIFIED draft written by the script; Zach recomputes before anything enters VERIFIED.md."]
    return "\n".join(lines) + "\n"


def geometry_panel(results: dict[int, dict], layer: int | None, train_levels: Sequence[float]) -> dict[str, Any]:
    """pages.explorer geometry panel from geometry.analyse results per layer (docs/SPEC.md, "stats.py and geometry.py")."""
    train = {float(x) for x in train_levels}
    return {
        "layer": layer,
        "layers": {
            str(k): {
                "levels": r["levels"],
                "train": [float(x) in train for x in r["levels"]],
                "centroids": r["centroids_pc"],
                "kappa": r["kappa_whitened"],
                "null": r["null"]["line_kappa"],
                "p": r["p"]["curve"],
            }
            for k, r in results.items()
        },
    }


def examples(tok: Any, rows: Sequence[Row], split: str) -> list[dict[str, Any]]:
    """pages example rows: the decoded prompt with its read token highlighted."""
    out = []
    for r in rows:
        p = len(r.ids) + r.read_at
        start, end = len(tok.decode(r.ids[:p])), len(tok.decode(r.ids[: p + 1]))
        out.append(
            {
                "id": r.id,
                "level": r.level,
                "split": split,
                "prompt": tok.decode(r.ids),
                "highlights": [[start, end, r.read]],
                "template": r.template,
            }
        )
    return out


def explorer_data(
    *,
    meta: dict[str, Any],
    examples: list[dict],
    geometry_panel: dict | None,
    res: dict[str, Any],
    analysis: dict[str, Any],
    budget: str,
    table: dict,
    patch: dict | None,
    disc: dict | None,
    decision: dict[str, Any],
    axis: str = "neutral",
    m: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """pages.explorer data with the panels of docs/SPEC.md (examples, geometry, frontier, items, patching,
    discreteness: none if `disc` is None or recorded an error, decision); the per-item panel plots the achieved
    readout against the target behaviour (`m`: arms_at at the budget, if the caller has it)."""
    T = len(set(res["target"].tolist()))
    by = np.tile(res["by"], T) if "by" in res else None
    m = arms_at(res, analysis["budgets"][budget], axis) if m is None else m
    items = {arm: {"target": target_values(table, v["target"], by), "achieved": v["value"]} for arm, v in m.items()}
    bars = []
    for kind in ("sufficiency", "necessity"):
        for name, d in (patch or {}).get(kind, {}).items():
            if isinstance(d, dict) and not name.startswith("offline_minus") and d.get("mean") is not None:
                bars.append({"name": f"{kind}: {name}", "value": d["mean"], "lo": d["lo"], "hi": d["hi"]})
    data = {
        "meta": meta,
        "examples": examples,
        "geometry": geometry_panel,
        "frontier": {
            "budgets": list(analysis["budgets"].values()),
            "y": "error to target behaviour",
            "arms": frontier(res, axis),
        },
        "items": {"y": "achieved readout (x: target behaviour of real items at the target level)", "arms": items},
        "patching": {
            "y": "sufficiency (gating): error reduction; necessity (descriptive, held-out-level rows): error increase",
            "bars": bars,
            "note": "The off-line swap counts only beyond norm-matched steps along random directions off the span, "
            "inside and outside the top activation PCs (Makelov et al.: dormant parallel pathways).",
        },
        "discreteness": None if disc is None or "error" in disc else discreteness_panel(disc),
        "decision": decision,
    }
    return json.loads(io.dumps(data))


def discreteness_panel(disc: dict[str, Any]) -> dict[str, Any]:
    """The explorer's discreteness panel {t, sensitivity, bins, occupancy}: sensitivity and occupancy at the midpoints
    of the arc-length grid (passes.discreteness), plus its verdict."""
    s = np.asarray(disc["s"], float)
    mid = ((s[1:] + s[:-1]) / 2).tolist()
    return {"t": mid, "sensitivity": disc["sensitivity"], "bins": mid, "occupancy": disc["occupancy_hist"],
            "verdict": disc.get("verdict"), "knots": disc.get("knots")}  # fmt: skip


def q95(xs: Sequence[float | None]) -> float | None:
    """95th percentile of null draws (JSON nulls are nan draws)."""
    v = np.array([math.nan if x is None else x for x in xs], float)
    return float(np.nanquantile(v, 0.95)) if np.isfinite(v).any() else None


def kappa_figure(geo: dict[int, dict], r2: dict[int, float], *, subtitle: str, note: str) -> Any:
    """kappa (whitened) by layer against the line-null's 95th percentile, with the dev CV R^2 (exploratory sweep)."""
    layers = sorted(geo)
    fig = plotting.frame(
        "Where is the level code curved, and where is it readable?",
        x="layer",
        y="kappa (whitened) / dev CV R^2",
        subtitle=subtitle,
        note=note,
    )
    fig.add_scatter(x=layers, y=[geo[k]["kappa_whitened"] for k in layers], name="kappa", mode="lines+markers")
    fig.add_scatter(
        x=layers,
        y=[q95(geo[k]["null"]["line_kappa"]) for k in layers],
        name="line-null 95th pct",
        mode="lines",
        line={"color": plotting.GREY, "dash": "dot"},
    )
    fig.add_scatter(x=layers, y=[r2.get(k) for k in layers], name="dev CV R^2", mode="lines+markers")
    return fig


def frontier_figure(fr: dict[str, dict], budgets: dict[str, float], *, axis: str, subtitle: str, note: str) -> Any:
    """Error to the target behaviour against KL, one line per arm, dashed verticals at the KL budgets."""
    fig = plotting.frame(
        "At matched damage, which arm gets closest to the held-out level's behaviour?",
        x=f"KL(steered || unsteered) on {axis} prompts, nats",
        y="error to target behaviour",
        subtitle=subtitle,
        note=note,
    )
    for arm, d in fr.items():
        fig.add_scatter(x=d["kl"], y=d["error"], name=arm, mode="lines+markers", **plotting.arm_style(arm))
    for b in budgets.values():
        fig.add_vline(x=b, line={"color": plotting.GREY, "dash": "dash", "width": 1})
    return fig
