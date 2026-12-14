"""exp14: the headline across rungs and models (CPU). Holm over every coherent verdict and every primary line-vs-curve
comparison, and the Gate D replication rule.

params.runs: {"<rung>/<model>[/<rotation>]": an exp13 run (dir or glob)}, e.g. "budget/qwen3.8-27b" (rotation A, the
harvest's own held-out levels) and "budget/qwen3.8-27b/B" (budgets' rotation B: held out 3, 6 of the same harvest;
params.split.heldout in its exp11-13 specs).

The coherent setting (redesign 2026-12-12; exp13 dial.coherent at lambda 1): each run's pooled coherent verdict and
p_coherent (the largest TOST p over its gating cells, view x level x source). Holm across every run with a p_coherent
(rungs x models x rotations): "sets L (coherent)" reads "coherent (Holm)" only with p_coherent_holm < 0.05, else
"undetermined (Holm)"; a split ("two quantities: ...", "rate match without the policy (profile miss)", "population
switch", and tasks A / B's "distribution miss" and "not specific to confidence"), "no dial", "edit too local for
<view>" or a single-readout reading stays as it is (summary.json holm_coherent): only "coherent" enters Holm; the
splits stay descriptive, with no correction across rungs. A run without a coherent block (no roles: the action alone)
reads "n/a: no coherent block". Each run's claim line (exp13 dial.coherent.claim: the relabels of S3 and S5, V2's
necessity labels, C10's flags) rides beside its reading in note.md (runs.<key>.claim).

Line vs curve, kept: from each run's summary.json the pooled affine vs curve at its primary budget
(heldout.by_budget.<primary>.comparisons.affine_vs_curve: verdict, label, estimate, CIs, p_equiv, p_superior,
p_line_better) and its per-level verdicts. A verdict needs both damage axes (exp13 combine_axes), so each p-value is the
larger of the primary axis's (heldout) and the co-primary axis's (heldout_axes) for the same comparison (p_by_axis
beside it); a co-primary axis that reads "sampled check not run" where the primary's verdict stands alone ("task axis
not sampled") is left out, its p-values being the uncalibrated proxy's. Holm across ALL of them (rungs x models x
rotations), separately for equivalence (p_equiv), superiority (p_superior) and line superiority (p_line_better): a
pooled "line enough" counts only with p_equiv_holm < 0.05, "curve better" only with p_superior_holm < 0.025 and "line
better" only with p_line_better_holm < 0.025 (the one-sided 2.5%), and every gate of the run must have passed (its
verdict is the gated one). The line side is "line enough" or "line better" (both are conclusive for the line).

Gate D (params.replication = {reference: "<model>", replica: "<model>", gate_b: {"<model>": exp03 run}}; Nanbeige4.3-33B
replicates Qwen3.8-27B), per rung with both runs: the reference model is params.replication.reference, except for
budgets, where it is the model Gate B chose (pipeline.gate_b_branch: whose recommended primary comes earliest in exp03's
order; a tie or a missing Gate B run keeps the default). The rule (sign-off 3, 2026-12-12; GATE_D_RULE), on the
coherent readings after Holm: "coherent replicated" iff both read "coherent (Holm)"; "no dial replicated" iff both read
"no dial" (its own label, 2026-12-12: no dial is not a split); "same split replicated" iff both read the same split (a
split label or a single-readout reading); "not replicated" iff both are conclusive and differ; "inconclusive"
otherwise (also "edit too local", which says the test could not reach a view, a run excluded, or a dial read on a
first-token proxy the sampled check did not calibrate). Beside it, descriptive: line vs curve (line_vs_curve: "replicated" iff both
pooled verdicts after Holm are conclusive on the same side, line: line enough / line better, curve: curve better; "not
replicated" iff on opposite sides, or the two estimates have opposite signs with both 95% CIs excluding 0;
"inconclusive" otherwise) and whether the dial's (a) replicates: per held-out level, the replica's dial (a) answer at
lambda 1 (exp13 dial.hits_target: hit, miss or undetermined) against the reference's; "dial replicated" iff every level
reads the same conclusive answer (hit / hit or miss / miss) in both, "dial not replicated" iff some level is a hit in
one and a miss in the other, else "dial inconclusive" (also when either run's dial is read on a first-token proxy the
sampled check did not calibrate, or either run is excluded). Gate D is read per rotation (gate_D "<rung>" for rotation
A, "<rung>/<rotation>" for another), each on its own held-out levels. A run whose steer run set params.sampled but has
no usable sampled check (exp13 summary sampled.missing: its verdicts rest on an unchecked first-token proxy) is
EXCLUDED: outside both Holm families, its rung "inconclusive" in Gate D, listed loudly in note.md and summary.json
"excluded". A model whose Gate B recommended "none" has no budget steering runs (lanes: not_needed): its budget rung
reads "not steerable (Gate B: no readout)", outside Holm, and Gate D for budgets is then "inconclusive". A model with no
Gate B run is not "none": its runs are read as usual.

Pooled dial (a rung run in more than one rotation: budgets, A and B; summary.json pooled_dial, POOLED_RULE), per model:
"hits" iff every rotation's run is present, not excluded and not read on an uncalibrated first-token proxy, and every
held-out level it tests (budgets: 2, 5, 3, 6) reads hit in dial (a) at lambda 1; "misses" iff some tested level of a
usable run reads miss; else "undetermined". Beside it, descriptive like the dial line: the reference's pooled reading
against the replica's ("dial replicated" iff both hits or both misses, "dial not replicated" iff hits against misses,
else "dial inconclusive"). The write-up says the line hits the budget levels only where the pooled reading is "hits".

Writes summary.json and note.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from curveline import analysis, io, pipeline, stats
from curveline.run import JobSpec, get_logger

DEFAULTS: dict[str, Any] = {"runs": {}, "replication": None}
# the coherent setting (redesign 2026-12-12): Holm across rungs x models x rotations on p_coherent; Gate D's rule
COHERENT_ALPHA = 0.05  # a pooled "sets L (coherent)" stands only with p_coherent_holm below this (IUT of 5% TOSTs)
COHERENT_HOLM, UNDETERMINED_HOLM = "coherent (Holm)", "undetermined (Holm)"
NO_COHERENT = "n/a: no coherent block (the run reads the action alone)"
SINGLES = tuple(analysis.SINGLE.format(role=r) for r in ("action", "report"))
# conclusive split readings (descriptive: never corrected across rungs); NOT_SPECIFIC names its views, so it is matched
# by its prefix. "no dial" is conclusive but replicates under its own label; "edit too local" is not conclusive
SPLIT_READINGS = (*analysis.SPLITS, *SINGLES, analysis.DISTRIBUTION_MISS)
NOT_SPECIFIC_PREFIX = analysis.NOT_SPECIFIC.split("{")[0]
# leave-one-scenario-out (Task A fixes, 2026-12-13): coherent pooled but a held-out scenario fold reads otherwise, a
# conclusive split reading matched by its prefix (it names the scenarios); LOSO_UNDETERMINED is undetermined
SCENARIO_SPECIFIC_PREFIX = analysis.SCENARIO_SPECIFIC.split("{")[0]
COHERENT_REPLICATED, NO_DIAL_REPLICATED = "coherent replicated", "no dial replicated"
SAME_SPLIT = "same split replicated"
GATE_D_RULE = (f"per rung (and rotation), on each model's pooled coherent verdict after Holm: '{COHERENT_REPLICATED}' "
               f"iff both read '{COHERENT_HOLM}'; '{NO_DIAL_REPLICATED}' iff both read '{analysis.NO_DIAL}'; "
               f"'{SAME_SPLIT}' iff both read the same split ({', '.join(SPLIT_READINGS)}, "
               f"'{analysis.NOT_SPECIFIC.format(views='<view>')}', "
               f"'{analysis.SCENARIO_SPECIFIC.format(scenarios='<s>')}'); 'not replicated' iff both are conclusive (coherent, "
               "no dial or a split) and differ; 'inconclusive' otherwise (undetermined, 'edit too local for <view>', a "
               "run excluded or missing, or a dial read on a first-token proxy the sampled check did not calibrate). "
               "Only coherent enters Holm; splits are descriptive, uncorrected across rungs. Line vs curve replication is "
               "descriptive (sign-off 3, 2026-12-12)")  # fmt: skip
GATE_D_RESULTS = (COHERENT_REPLICATED, NO_DIAL_REPLICATED, SAME_SPLIT, "not replicated", "inconclusive")
SIDES = {"line enough": "line", "line better": "line", "curve better": "curve"}  # conclusive verdicts by side
THRESH = {"line enough": ("p_equiv_holm", 0.05), "line better": ("p_line_better_holm", 0.025),
          "curve better": ("p_superior_holm", 0.025)}  # fmt: skip
P_KEYS = ("p_equiv", "p_superior", "p_line_better")
DIAL_ROLE = "descriptive: the dial's (a) at lambda 1 per held-out level, replica vs reference; Gate D's rule unchanged"
ROTATION_A = "A"  # a run key without a rotation: the harvest's own held-out levels
POOLED_RULE = ("per model, over every rotation of the rung: 'hits' iff every rotation's run is present, not excluded and "
               "not read on an uncalibrated first-token proxy, and every held-out level it tests reads hit in dial (a) at "
               "lambda 1; 'misses' iff some tested level of a usable run reads miss; else 'undetermined'. Reference vs "
               "replica (descriptive): 'dial replicated' iff both hits or both misses, 'dial not replicated' iff hits "
               "against misses, else 'dial inconclusive'")  # fmt: skip


def key_parts(key: str) -> tuple[str, str, str]:
    """(rung, model, rotation) of a params.runs key "<rung>/<model>[/<rotation>]"; no rotation: ROTATION_A."""
    rung, model, rot = [*key.split("/"), ROTATION_A][:3]
    return rung, model, rot


def run_key(rung: str, model: str, rot: str) -> str:
    """The params.runs key of (rung, model, rotation): rotation A has no suffix."""
    return f"{rung}/{model}" if rot == ROTATION_A else f"{rung}/{model}/{rot}"


def p_by_axis(s: dict[str, Any], budget: str) -> dict[str, dict[str, Any]]:
    """The primary comparison's p-values (P_KEYS) on each damage axis at `budget`: the primary axis (heldout, exp13's
    combined entry) and every co-primary axis (heldout_axes) that has the comparison, except one reading "sampled
    check not run" where the primary's verdict stands alone (combine_axes: "task axis not sampled")."""
    c = s["heldout"]["by_budget"][budget]["comparisons"].get("affine_vs_curve", {})
    axes = s.get("axes") or ["primary"]
    out = {str(axes[0]): {q: c.get(q) for q in P_KEYS}}
    for ax, an in (s.get("heldout_axes") or {}).items():
        cb = (((an or {}).get("by_budget") or {}).get(budget) or {}).get("comparisons", {}).get("affine_vs_curve")
        if cb is None or (cb.get("verdict") == analysis.SAMPLED_NOT_RUN != c.get("verdict")):
            continue
        out[ax] = {q: cb.get(q) for q in P_KEYS}
    return out


def max_p(by_axis: dict[str, dict[str, Any]], q: str) -> float | None:
    """The larger p-value over the axes that have one (a verdict needs both axes); None when none has."""
    ps = [float(v[q]) for v in by_axis.values() if v.get(q) is not None]
    return max(ps) if ps else None


def dial_reading(answer: Any) -> str:
    """A dial (a) level answer as hit / miss / undetermined (analysis.dial_hits; a hit may name left-out sources)."""
    return "hit" if analysis.is_hits(answer) else "miss" if answer == analysis.MISSES else "undetermined"


def headline(sdir: Path) -> dict[str, Any]:
    """The pooled primary comparison and its per-level verdicts at the run's primary budget, with what every headline
    carries (AGENTS.md): n and clusters, the CIs, the baseline (unsteered error), the controls (random and prompting:
    their errors and their pairs with affine), the KL note, and the exp13 run's seeds and commit (manifest.json). The
    p-values are the larger over the damage axes (p_by_axis). Beside them the dial's (a) per level at lambda 1
    (dial_a: hit / miss / undetermined) for Gate D's descriptive dial line. A run whose steer run required the sampled
    check (exp13 summary sampled.missing) is "excluded": its p-values are dropped, so it is outside Holm, and Gate D
    reads its rung "inconclusive"."""
    s = io.read_json(sdir / "summary.json")
    entry = s["heldout"]["by_budget"][s["primary_budget"]]
    c = entry["comparisons"].get("affine_vs_curve", {})
    arms, cmp = entry.get("arms", {}), entry.get("comparisons", {})
    man = io.read_json(sdir / "manifest.json") if (sdir / "manifest.json").exists() else {}
    by_axis = p_by_axis(s, s["primary_budget"])
    dial = (s.get("dial") or {}).get("hits_target") or {}  # (a) at lambda 1 (exp13 dial_split)
    coh = (s.get("dial") or {}).get("coherent") or {}  # the coherent setting at lambda 1 (exp13; {} without roles)
    samp = s.get("sampled") or {}

    def control(arm: str, pair: str) -> dict[str, Any]:  # the arm's error at the budget and its pair with affine
        return {"error": (arms.get(arm) or {}).get("error"), "vs_affine": (cmp.get(pair) or {}).get("verdict"),
                "estimate": (cmp.get(pair) or {}).get("estimate"), "ci95": (cmp.get(pair) or {}).get("ci95")}  # fmt: skip

    row = {
        "run": str(sdir),
        "budget": s["primary_budget"],
        "verdict": c.get("verdict", "n/a"),
        "label": c.get("label", c.get("verdict", "n/a")),
        "estimate": c.get("estimate"),
        "ci90": c.get("ci90"),
        "ci95": c.get("ci95"),
        "sesoi": c.get("sesoi"),
        **{q: max_p(by_axis, q) for q in P_KEYS},  # the larger over the damage axes (a verdict needs both)
        "p_by_axis": by_axis,
        "n": c.get("n"),  # (target, row) pairs
        "n_clusters": c.get("n_clusters"),
        "kl": c.get("kl"),  # "matched" or "within budget" (an arm capped below the budget)
        "baseline": (arms.get("unsteered") or {}).get("error"),  # the unsteered error (mean_ci)
        "errors": {a: (arms.get(a) or {}).get("error") for a in ("affine", "curve")},
        "controls": {
            "random": control("random", "random_vs_affine"),
            "prompting": control("prompting", "prompting_vs_affine"),
        },
        "seeds": (man.get("spec") or {}).get("seeds"),
        "commit": (man.get("git") or {}).get("sha"),
        "dirty": (man.get("git") or {}).get("dirty"),
        "per_level": {h: d.get("affine_vs_curve", {}).get("verdict") for h, d in entry.get("per_level", {}).items()},
        "positive_control": (s.get("positive_control") or {}).get("passed"),
        "sampled": s.get("sampled"),
        "dial_a": {h: dial_reading(r.get("answer")) for h, r in dial.get("per_level", {}).items()},
        "dial_answers": {h: r.get("answer") for h, r in dial.get("per_level", {}).items()},
        "dial_proxy": bool(samp.get("applied") or samp.get("missing") or samp.get("not_run")),
        "heldout_levels": (s.get("split") or {}).get("heldout_levels"),  # the run's rotation (exp13 split)
        "rotation_override": (s.get("split") or {}).get("heldout_override"),
        "coherent": coh.get("verdict", NO_COHERENT),  # the pooled coherent verdict at lambda 1 (exp13 dial.coherent)
        "p_coherent": coh.get("p_coherent"),
        "coherent_levels": {h: r.get("verdict") for h, r in (coh.get("per_level") or {}).items()},
        "coherent_matched": (coh.get("matched") or {}).get("verdict"),
        "claim": (coh.get("claim") or {}).get("text"),  # the claim line (relabels, V2 labels, flags); None: older runs
    }
    if (s.get("sampled") or {}).get("missing"):  # proxy verdicts without their required sampled check
        row.update(excluded=f"sampled check missing: {s['sampled'].get('note')}", p_equiv=None, p_superior=None,
                   p_line_better=None, p_coherent=None)  # fmt: skip
    return row


def holm_family(rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Holm over the runs with p-values: the family verdict (a conclusive verdict only when its own Holm p passes
    THRESH, else "undetermined (Holm)"; gated and unreached verdicts stay)."""
    keys = [k for k, r in rows.items() if all(r.get(q) is not None for q in ("p_equiv", "p_superior", "p_line_better"))]
    if not keys:
        return {}
    adj = {q: stats.holm([rows[k][q] for k in keys]) for q in ("p_equiv", "p_superior", "p_line_better")}
    out = {}
    for i, k in enumerate(keys):
        h = {f"{q}_holm": float(adj[q][i]) for q in adj}
        v = rows[k]["verdict"]
        if v in THRESH and h[THRESH[v][0]] >= THRESH[v][1]:
            v = "undetermined (Holm)"
        out[k] = {**h, "verdict": v}
    return out


def coherent_holm(rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Holm over every run with a p_coherent (rungs x models x rotations; excluded runs have none): a pooled "sets L
    (coherent)" reads COHERENT_HOLM only with p_coherent_holm < COHERENT_ALPHA, else UNDETERMINED_HOLM; every other
    reading (a split, "no dial", undetermined) stays as it is."""
    keys = [k for k, r in rows.items() if r.get("p_coherent") is not None]
    if not keys:
        return {}
    adj = stats.holm([rows[k]["p_coherent"] for k in keys])
    out = {}
    for k, p in zip(keys, adj, strict=True):
        v = rows[k]["coherent"]
        if v == analysis.COHERENT:
            v = COHERENT_HOLM if p < COHERENT_ALPHA else UNDETERMINED_HOLM
        out[k] = {"p_coherent_holm": float(p), "verdict": v}
    return out


def coherent_reading(row: dict[str, Any]) -> str:
    """A run's coherent reading for Gate D: its Holm verdict (coherent_holm), else its own verdict."""
    return str((row.get("coherent_family") or {}).get("verdict", row.get("coherent", NO_COHERENT)))


def gate_d_rule(ref: dict[str, Any], rep: dict[str, Any], note: str | None = None) -> dict[str, Any]:
    """Gate D's rule for one rung (GATE_D_RULE, sign-off 3): on the coherent readings after Holm; `note` (an excluded
    run) or a dial read on an uncalibrated first-token proxy make it inconclusive."""
    a, b = coherent_reading(ref), coherent_reading(rep)
    if note is None and (ref.get("dial_proxy") or rep.get("dial_proxy")):
        note = "a dial read on a first-token proxy the sampled check did not calibrate"
    if note:
        result = "inconclusive"
    elif a == b == COHERENT_HOLM:
        result = COHERENT_REPLICATED
    elif a == b == analysis.NO_DIAL:
        result = NO_DIAL_REPLICATED
    elif a == b and is_split(a):
        result = SAME_SPLIT
    elif conclusive(a) and conclusive(b):
        result = "not replicated"
    else:
        result = "inconclusive"
    return {"result": result, "reference": a, "replica": b, **({"note": note} if note else {})}


def is_split(reading: str) -> bool:
    """A conclusive split reading (SPLIT_READINGS, or not specific to confidence whatever views it names, or
    scenario-specific whatever scenarios it names)."""
    return reading in SPLIT_READINGS or reading.startswith((NOT_SPECIFIC_PREFIX, SCENARIO_SPECIFIC_PREFIX))


def conclusive(reading: str) -> bool:
    """Gate D's conclusive readings: coherent after Holm, no dial, or a split; never undetermined or edit too local."""
    return reading in (COHERENT_HOLM, analysis.NO_DIAL) or is_split(reading)


def replication(ref: dict[str, Any], rep: dict[str, Any]) -> str:
    """The line-vs-curve replication for one rung (descriptive since sign-off 3; module docstring)."""
    a, b = SIDES.get(ref["verdict"]), SIDES.get(rep["verdict"])
    if a and a == b:
        return "replicated"
    if a and b and a != b:
        return "not replicated"
    ca, cb = ref.get("ci95"), rep.get("ci95")
    if ca and cb and None not in (*ca, *cb) and ((ca[0] > 0 and cb[1] < 0) or (ca[1] < 0 and cb[0] > 0)):
        return "not replicated"
    return "inconclusive"


def dial_replication(ref: dict[str, Any], rep: dict[str, Any], note: str | None = None) -> dict[str, Any]:
    """Gate D's descriptive dial line for one rung (module docstring): per held-out level the reference's and the
    replica's dial (a) at lambda 1, "replicated" (the same hit or miss), "not replicated" (a hit against a miss) or
    "inconclusive"; the rung's "dial replicated" iff every level replicated, "dial not replicated" iff one did not,
    else "dial inconclusive" (also with `note`: an excluded run, or a dial read on an uncalibrated proxy)."""
    a, b = ref.get("dial_a") or {}, rep.get("dial_a") or {}
    per = {}
    for h in sorted(set(a) | set(b), key=float):
        x, y = a.get(h, "undetermined"), b.get(h, "undetermined")
        same = x == y and x != "undetermined"
        per[h] = {"reference": x, "replica": y,
                  "result": "replicated" if same else "not replicated" if {x, y} == {"hit", "miss"} else "inconclusive"}  # fmt: skip
    if note is None and (ref.get("dial_proxy") or rep.get("dial_proxy")):
        note = "a dial read on a first-token proxy the sampled check did not calibrate"
    got = [r["result"] for r in per.values()]
    result = ("dial inconclusive" if note or not got else "dial not replicated" if "not replicated" in got
              else "dial replicated" if all(r == "replicated" for r in got) else "dial inconclusive")  # fmt: skip
    return {"result": result, "per_level": per, "role": DIAL_ROLE, **({"note": note} if note else {})}


def gate_b_recs(rep: dict[str, Any] | None, smoke: bool) -> dict[str, dict[str, Any]]:
    """Each model's Gate B recommended_primary (params.replication.gate_b: {model: exp03 run}); a missing run is left out."""
    out = {}
    for model, pattern in ((rep or {}).get("gate_b") or {}).items():
        try:
            out[model] = io.read_json(pipeline.resolve_run(pattern, smoke=smoke) / "summary.json")[
                "recommended_primary"
            ]
        except FileNotFoundError:
            continue
    return out


def references(rep: dict[str, Any], recs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The reference / replica pair per rung: the defaults, except budgets, whose reference is the model Gate B chose
    (recs: each model's Gate B): the earliest branch wins, a tie or a missing run keeps the default."""
    pair = {"reference": rep["reference"], "replica": rep["replica"], "how": "default"}
    branch = {m: pipeline.gate_b_branch(r) for m, r in recs.items()}
    out = {"default": pair, "budget": dict(pair, gate_b_branch=branch)}
    ref, other = rep["reference"], rep["replica"]
    if ref not in branch or other not in branch:
        out["budget"]["how"] = "no Gate B run for both models: the default"
    elif branch[other] < branch[ref]:
        out["budget"].update(reference=other, replica=ref, how="Gate B: the replica's branch comes earlier (swap)")
    else:
        out["budget"]["how"] = "Gate B: the default's branch is as early or earlier"
    return out


GATE_B_NONE = "not steerable (Gate B: no readout)"


def no_readout(key: str, recs: dict[str, dict[str, Any]]) -> bool:
    """A budget rung whose model's Gate B recommended "none": its pick, confirm and exp13 do not run (lanes marks them
    not_needed), so the rung reads GATE_B_NONE, never "missing". A model without a Gate B run (not in recs: no
    params.replication, or its exp03 run missing) is not "none": False."""
    rung, model, _ = key_parts(key)
    if rung != "budget" or model not in recs:
        return False
    rec = recs[model] or {}
    return rec.get("readout") in pipeline.GATE_B_NONE or rec.get("cue") in pipeline.GATE_B_NONE


def pooled_reading(rows: dict[str, dict[str, Any]], rung: str, model: str, rots: list[str]) -> dict[str, Any]:
    """POOLED_RULE for one model: its dial (a) answers over every rotation of the rung, per level (with the rotation
    that tested it), the reading, and why it is not "hits" (a rotation's run missing, excluded, not run or read on an
    uncalibrated proxy)."""
    per: dict[str, dict[str, str]] = {}
    why: list[str] = []
    for rot in rots:
        r = rows.get(run_key(rung, model, rot))
        if r is None or "missing" in r or r.get("dial_a") is None:
            why.append(f"rotation {rot}: no run" + (f" ({r['verdict']})" if r and r.get("verdict") else ""))
            continue
        if "excluded" in r:
            why.append(f"rotation {rot}: excluded ({r['excluded']})")
            continue
        if r.get("dial_proxy"):
            why.append(f"rotation {rot}: dial read on a first-token proxy the sampled check did not calibrate")
            continue
        if not r["dial_a"]:
            why.append(f"rotation {rot}: no dial levels")
        for h, ans in r["dial_a"].items():
            per[h] = {"rotation": rot, "answer": ans}
    answers = [v["answer"] for v in per.values()]
    reading = ("misses" if "miss" in answers else "hits" if answers and not why and all(a == "hit" for a in answers)
               else "undetermined")  # fmt: skip
    return {"reading": reading, "per_level": dict(sorted(per.items(), key=lambda kv: float(kv[0]))),
            **({"why": why} if why else {})}  # fmt: skip


def pooled_dial(rows: dict[str, dict[str, Any]], refs: dict[str, Any]) -> dict[str, Any]:
    """summary.json pooled_dial: per rung run in more than one rotation, each model's pooled reading (pooled_reading)
    and, with a replication pair, the reference's against the replica's (descriptive)."""
    out: dict[str, Any] = {}
    parts = [key_parts(k) for k in rows]
    for rung in sorted({r for r, _, _ in parts}):
        rots = sorted({rot for r, _, rot in parts if r == rung})
        if len(rots) < 2:
            continue
        models = {m: pooled_reading(rows, rung, m, rots) for m in sorted({m for r, m, _ in parts if r == rung})}
        entry: dict[str, Any] = {"rule": POOLED_RULE, "rotations": rots, "models": models}
        pair = refs.get(rung, refs.get("default")) if refs else None
        if pair and pair["reference"] in models and pair["replica"] in models:
            x, y = models[pair["reference"]]["reading"], models[pair["replica"]]["reading"]
            res = ("dial replicated" if x == y != "undetermined" else "dial not replicated" if {x, y} == {"hits", "misses"}
                   else "dial inconclusive")  # fmt: skip
            entry["replication"] = {"reference_model": pair["reference"], "replica_model": pair["replica"],
                                    "reference": x, "replica": y, "result": res, "role": "descriptive"}  # fmt: skip
        out[rung] = entry
    return out


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    recs = gate_b_recs(p["replication"], bool(p.get("smoke")))
    rows: dict[str, dict[str, Any]] = {}
    for key, pattern in p["runs"].items():
        if no_readout(key, recs):
            rows[key] = {"verdict": GATE_B_NONE, "label": GATE_B_NONE, "gate_b": recs[key_parts(key)[1]],
                         "p_equiv": None, "p_superior": None, "p_line_better": None}  # fmt: skip
            continue
        try:
            rows[key] = headline(pipeline.resolve_run(pattern, smoke=bool(p.get("smoke"))))
        except FileNotFoundError as e:
            rows[key] = {
                "missing": str(e),
                "verdict": "missing",
                "p_equiv": None,
                "p_superior": None,
                "p_line_better": None,
            }
    family = holm_family(rows)
    for k, h in family.items():
        rows[k]["family"] = h
    cfam = coherent_holm(rows)
    for k, h in cfam.items():
        rows[k]["coherent_family"] = h
    gate_d: dict[str, Any] = {}
    lvc = "descriptive (sign-off 3, 2026-12-12): line vs curve after Holm, the former Gate D rule"
    rep = p["replication"]
    refs = references(rep, recs) if rep else {}
    if rep:  # per rung and rotation: gate_D "<rung>" (rotation A), "<rung>/<rotation>" (another)
        for rung, rot in sorted({(r, rot) for r, _, rot in map(key_parts, rows)}):
            pair = refs.get(rung, refs["default"])
            a, b = rows.get(run_key(rung, pair["reference"], rot)), rows.get(run_key(rung, pair["replica"], rot))
            if a is None or b is None or "missing" in a or "missing" in b:
                continue
            gk = rung if rot == ROTATION_A else f"{rung}/{rot}"
            who = {"reference_model": pair["reference"], "replica_model": pair["replica"], "rotation": rot}
            if "excluded" in a or "excluded" in b:
                why = "excluded: " + "; ".join(r["excluded"] for r in (a, b) if "excluded" in r)
                gate_d[gk] = {**who, **gate_d_rule(a, b, why),
                              "line_vs_curve": {"reference": a["verdict"], "replica": b["verdict"],
                                                "result": "inconclusive", "role": lvc},
                              "dial": dial_replication(a, b, why)}  # fmt: skip
                continue
            fa = {**a, "verdict": a.get("family", {}).get("verdict", a["verdict"])}
            fb = {**b, "verdict": b.get("family", {}).get("verdict", b["verdict"])}
            gate_d[gk] = {**who, **gate_d_rule(a, b),
                          "line_vs_curve": {"reference": fa["verdict"], "replica": fb["verdict"],
                                            "result": replication(fa, fb), "role": lvc},
                          "dial": dial_replication(a, b)}  # fmt: skip
    pooled = pooled_dial(rows, refs)
    excluded = {k: r["excluded"] for k, r in rows.items() if "excluded" in r}
    if excluded:
        log.warning(f"EXCLUDED from Holm and Gate D: {excluded}")
    io.write_json(run_dir / "summary.json", {"runs": rows, "holm": family, "holm_coherent": cfam, "gate_D": gate_d,
                                             "gate_D_rule": GATE_D_RULE, "pooled_dial": pooled, "references": refs,
                                             "excluded": excluded, "rule": spec.decision_rule})  # fmt: skip

    def err(x: Any) -> str:
        return "n/a" if not x or x.get("mean") is None else f"{x['mean']:.3g} [{x['lo']:.3g}, {x['hi']:.3g}]"

    lines = [f"# Headline across rungs and models ({spec.id})", "",
             "| rung/model[/rotation] | coherent (Holm) | p_coherent [Holm] | verdict | Holm verdict | affine - curve "
             "[95% CI] | n (clusters) | unsteered error | random error | prompting error | KL | seeds @ commit |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for k, r in rows.items():
        ci = r.get("ci95") or [None, None]
        est = "n/a" if r.get("estimate") is None or None in ci else f"{r['estimate']:.3g} [{ci[0]:.3g}, {ci[1]:.3g}]"
        ctl = r.get("controls") or {}
        pc, ph = r.get("p_coherent"), (r.get("coherent_family") or {}).get("p_coherent_holm")
        pcs = "n/a" if pc is None else f"{pc:.3g} [{ph:.3g}]" if ph is not None else f"{pc:.3g}"
        said, claim = str(r.get("coherent") or ""), str(r.get("claim") or "")
        extra = claim[len(said) :] if said and claim.startswith(said) else ""  # the claim's relabels, V2, flags
        lines.append(
            f"| {k} | {coherent_reading(r)}{extra} | {pcs} | {r.get('label', r['verdict'])} | "
            f"{r.get('family', {}).get('verdict', 'n/a')} | {est} | "
            f"{r.get('n', 'n/a')} ({r.get('n_clusters', 'n/a')}) | {err(r.get('baseline'))} | "
            f"{err((ctl.get('random') or {}).get('error'))} | {err((ctl.get('prompting') or {}).get('error'))} | "
            f"{r.get('kl', 'n/a')} | {r.get('seeds', 'n/a')} @ {str(r.get('commit') or 'n/a')[:10]} |"
        )
    if excluded:
        lines += ["", "**EXCLUDED from Holm and Gate D** (their verdicts rest on an unchecked first-token proxy):",
                  *[f"- {k}: {why}" for k, why in excluded.items()]]  # fmt: skip
    if gate_d:
        lines += ["", f"Gate D (rule: {GATE_D_RULE}; beside it, descriptive, line vs curve and the dial's (a) at lambda 1 "
                      "per held-out level):"]  # fmt: skip
        for r, d in gate_d.items():
            dl, lc = d.get("dial") or {}, d.get("line_vs_curve") or {}
            lv = "; ".join(f"level {h}: {v['reference']} vs {v['replica']}" for h, v in dl.get("per_level", {}).items())
            lines += [
                f"- {r}: {d['result']} ({d['reference_model']} {d['reference']} vs {d['replica_model']} {d['replica']})"
                + (f"; {d['note']}" if d.get("note") else ""),
                f"  - line vs curve (descriptive): {lc.get('result')} ({lc.get('reference')} vs {lc.get('replica')})",
                f"  - {dl.get('result', 'dial inconclusive')} ({lv or 'no dial levels'}"
                + (f"; {dl['note']})" if dl.get("note") else ")"),
            ]
    if pooled:
        lines += ["", f"Pooled dial over rotations (descriptive; rule: {POOLED_RULE}):"]
        for rung, d in pooled.items():
            for m, r in d["models"].items():
                lv = "; ".join(f"level {h} ({v['rotation']}): {v['answer']}" for h, v in r["per_level"].items())
                why = f"; {'; '.join(r['why'])}" if r.get("why") else ""
                lines.append(f"- {rung} {m}: {r['reading']} ({lv or 'no dial levels'}{why})")
            if "replication" in d:
                x = d["replication"]
                lines.append(f"- {rung}: {x['result']} ({x['reference_model']} {x['reference']} vs "
                             f"{x['replica_model']} {x['replica']})")  # fmt: skip
    (run_dir / "note.md").write_text("\n".join(lines) + "\n")
    log.info(f"{len(rows)} runs; Gate D {dict((k, v['result']) for k, v in gate_d.items())}")
