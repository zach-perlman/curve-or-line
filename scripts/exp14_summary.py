"""exp14: the headline across rungs and models (CPU). Holm over every primary comparison, and the Gate D replication rule.

params.runs: {"<rung>/<model>": an exp13 run (dir or glob)}, e.g. "budget/qwen3.6-27b". From each run's summary.json:
the pooled affine vs curve at its primary budget (heldout.by_budget.<primary>.comparisons.affine_vs_curve: verdict,
estimate, CIs, p_equiv, p_superior) and its per-level verdicts. Holm across ALL of them (rungs x models), separately for
equivalence (p_equiv) and superiority (p_superior): a pooled "line enough" counts only with p_equiv_holm < 0.05, a
"curve better" only with p_superior_holm < 0.025 (the decision rule's one-sided 2.5%), and every gate of the run must
have passed (its verdict is the gated one).

Gate D (params.replication = {reference: "<model>", replica: "<model>"}; Gemma-4-31B-it replicates Qwen3.6-27B), per
rung with both runs: "replicated" iff both pooled verdicts (after Holm) are the same conclusive verdict ("line enough"
or "curve better"); "not replicated" iff the reference is conclusive and the replica reaches the other conclusive
verdict, or the two estimates have opposite signs with both 95% CIs excluding 0; "inconclusive" otherwise (the replica
gated, undetermined or unreached). The write-up claims a rung's headline for both models only if "replicated".

Writes summary.json and note.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from curveline import io, pipeline, stats
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {"runs": {}, "replication": None}
CONCLUSIVE = ("line enough", "curve better")


def headline(sdir: Path) -> dict[str, Any]:
    """The pooled primary comparison and its per-level verdicts at the run's primary budget."""
    s = io.read_json(sdir / "summary.json")
    entry = s["heldout"]["by_budget"][s["primary_budget"]]
    c = entry["comparisons"].get("affine_vs_curve", {})
    return {
        "run": str(sdir),
        "budget": s["primary_budget"],
        "verdict": c.get("verdict", "n/a"),
        "estimate": c.get("estimate"),
        "ci90": c.get("ci90"),
        "ci95": c.get("ci95"),
        "sesoi": c.get("sesoi"),
        "p_equiv": c.get("p_equiv"),
        "p_superior": c.get("p_superior"),
        "per_level": {h: d.get("affine_vs_curve", {}).get("verdict") for h, d in entry.get("per_level", {}).items()},
        "positive_control": (s.get("positive_control") or {}).get("passed"),
    }


def holm_family(rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Holm over the runs with p-values: the family verdict ("line enough" / "curve better" only when its Holm p
    passes, else "undetermined (Holm)"; gated and unreached verdicts stay)."""
    keys = [k for k, r in rows.items() if r["p_equiv"] is not None and r["p_superior"] is not None]
    if not keys:
        return {}
    eq = stats.holm([rows[k]["p_equiv"] for k in keys])
    sup = stats.holm([rows[k]["p_superior"] for k in keys])
    out = {}
    for k, e, s in zip(keys, eq, sup, strict=True):
        v = rows[k]["verdict"]
        if (v == "line enough" and e >= 0.05) or (v == "curve better" and s >= 0.025):
            v = "undetermined (Holm)"
        out[k] = {"p_equiv_holm": float(e), "p_superior_holm": float(s), "verdict": v}
    return out


def replication(ref: dict[str, Any], rep: dict[str, Any]) -> str:
    """Gate D's rule (module docstring) for one rung."""
    a, b = ref["verdict"], rep["verdict"]
    if a in CONCLUSIVE and a == b:
        return "replicated"
    if a in CONCLUSIVE and b in CONCLUSIVE and a != b:
        return "not replicated"
    ca, cb = ref.get("ci95"), rep.get("ci95")
    if ca and cb and None not in (*ca, *cb) and ((ca[0] > 0 and cb[1] < 0) or (ca[1] < 0 and cb[0] > 0)):
        return "not replicated"
    return "inconclusive"


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    rows: dict[str, dict[str, Any]] = {}
    for key, pattern in p["runs"].items():
        try:
            rows[key] = headline(pipeline.resolve_run(pattern, smoke=bool(p.get("smoke"))))
        except FileNotFoundError as e:
            rows[key] = {"missing": str(e), "verdict": "missing", "p_equiv": None, "p_superior": None}
    family = holm_family(rows)
    for k, h in family.items():
        rows[k]["family"] = h
    gate_d: dict[str, Any] = {}
    rep = p["replication"]
    if rep:
        rungs = sorted({k.split("/")[0] for k in rows})
        for rung in rungs:
            a, b = rows.get(f"{rung}/{rep['reference']}"), rows.get(f"{rung}/{rep['replica']}")
            if a is None or b is None or "missing" in a or "missing" in b:
                continue
            fa = {**a, "verdict": a.get("family", {}).get("verdict", a["verdict"])}
            fb = {**b, "verdict": b.get("family", {}).get("verdict", b["verdict"])}
            gate_d[rung] = {"reference": fa["verdict"], "replica": fb["verdict"], "result": replication(fa, fb)}
    io.write_json(run_dir / "summary.json", {"runs": rows, "holm": family, "gate_D": gate_d,
                                             "rule": spec.decision_rule})  # fmt: skip
    lines = [f"# Headline across rungs and models ({spec.id})", "", "| rung/model | verdict | Holm verdict |",
             "| --- | --- | --- |"]  # fmt: skip
    lines += [f"| {k} | {r['verdict']} | {r.get('family', {}).get('verdict', 'n/a')} |" for k, r in rows.items()]
    if gate_d:
        lines += [
            "",
            "Gate D:",
            *[f"- {r}: {d['result']} ({d['reference']} vs {d['replica']})" for r, d in gate_d.items()],
        ]
    (run_dir / "note.md").write_text("\n".join(lines) + "\n")
    log.info(f"{len(rows)} runs; Gate D {gate_d}")
