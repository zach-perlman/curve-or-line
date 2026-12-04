"""exp04 lists gate (behaviour only): which closed sets does the model enumerate exactly and count correctly?

lists.gate_items: per closed set a "How many X are there?" item and a greedy enumeration per (order, format); per
open pool an instructed "List K X" per (K, format, rep). Scoring never deduplicates (lists.score_enumeration): an
enumeration is exact iff it has no omission, no extra and no duplicate. A (set, order, format) condition is KEPT iff
its enumeration is exact and the set's count answer equals K; the forced-cut experiments use kept conditions only.
Instructed lists are scored on the count (lists.score_instructed: exact iff K items, no duplicate).
Writes generations.jsonl, kept_sets.json, summary.json, gate_note.md, exact_by_condition.{html,json}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from curveline import chat, generate, io, models, pipeline, plotting
from curveline.run import JobSpec, get_logger
from curveline.tasks import lists
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"sets": None, "orders": ["canonical", "alphabetical", "any"], "formats": ["bullets", "commas"],
                            "instructed_pools": list(lists.POOLS), "instructed_K": list(range(3, 13)), "reps": 2,
                            "tokens_per_item": 12, "bs": 8, "device": "cuda", "min_kept_sets": 8, "min_kept_K": 4,
                            "K_range": [5, 12]}  # fmt: skip
SMOKE: dict[str, Any] = {"sets": ["days", "great_lakes"], "orders": ["canonical", "any"], "formats": ["bullets"],
                         "instructed_pools": ["fruits"], "instructed_K": [3], "reps": 1, "tokens_per_item": 2, "bs": 4}  # fmt: skip


def need_tokens(item: Item, per_item: int) -> int:
    return 16 + per_item * int(item.levels["K"]) if item.meta["gate"] == "enumerate" else 16


def score(item: Item, text: str) -> dict:
    """Count answer, exact enumeration (closed sets) or exact count (instructed pools); nothing deduplicated."""
    g, K = item.gold, int(item.levels["K"])
    if item.meta["gate"] == "count":
        answer = lists.parse_number(text)
        return {"answer": answer, "correct": answer == K}
    if item.meta["kind"] == "exhaustion":
        sc = lists.score_enumeration(text, g["members"], g["aliases"], item.meta["format"])
        return {k: sc[k] for k in ("n_items", "omissions", "extras", "duplicates", "exact", "canonical_order")}
    sc = lists.score_instructed(text, g["members"], K, item.meta["format"])
    return {"n_items": sc["n_items"], "count_error": sc["count_error"], "duplicates": sc["duplicates"],
            "off_pool": sc["off_pool"], "exact": sc["count_error"] == 0 and sc["duplicates"] == 0}  # fmt: skip


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    smoke = spec.smoke or bool(spec.params.get("smoke"))
    p = {**DEFAULTS, **spec.params, **(SMOKE if smoke else {})}
    seed = spec.seeds[0]
    gate_params = {k: p[k] for k in ("orders", "formats", "instructed_pools", "instructed_K", "reps")}
    items = lists.gate_items(gate_params | ({"sets": p["sets"]} if p["sets"] else {}), seed)
    model, tok, mspec = models.load(spec.model, device=p["device"])
    log.info(f"{len(items)} gate items")

    texts: dict[str, str] = {}
    for need in sorted({need_tokens(it, p["tokens_per_item"]) for it in items}):
        group = [it for it in items if need_tokens(it, p["tokens_per_item"]) == need]
        ids = [chat.encode(tok, mspec, chat.render(tok, mspec, it)) for it in group]
        outs = generate.generate(model, tok, ids, max_new_tokens=need, bs=p["bs"])
        texts |= {it.id: o[0] for it, o in zip(group, outs, strict=True)}
    rows = []
    for it in items:
        text, need = texts[it.id], need_tokens(it, p["tokens_per_item"])
        truncated = len(tok(text, add_special_tokens=False)["input_ids"]) >= need - 1
        rows.append({"id": it.id, "set": it.meta["set"], "gate": it.meta["gate"], "kind": it.meta.get("kind"),
                     "order": it.meta.get("order"), "format": it.meta.get("format"), "K": int(it.levels["K"]),
                     "text": text, "truncated": truncated, **score(it, text)})  # fmt: skip
    io.write_jsonl(run_dir / "generations.jsonl", rows)

    count = {r["set"]: r for r in rows if r["gate"] == "count"}
    enum = [r for r in rows if r["gate"] == "enumerate" and r["kind"] == "exhaustion"]
    sets: dict[str, dict] = {}
    for name, c in count.items():
        conds = {f"{r['order']}/{r['format']}": {k: r[k] for k in ("exact", "n_items", "omissions", "extras", "duplicates", "canonical_order")}
                 for r in enum if r["set"] == name}  # fmt: skip
        kept = [k for k, v in conds.items() if v["exact"] and c["correct"]]
        sets[name] = {"K": c["K"], "count_answer": c["answer"], "count_correct": c["correct"], "conditions": conds,
                      "kept": kept}  # fmt: skip
    kept_sets = sorted(n for n, s in sets.items() if s["kept"])
    lo, hi = p["K_range"]
    kept_K = sorted({sets[n]["K"] for n in kept_sets if lo <= sets[n]["K"] <= hi})
    passed = len(kept_sets) >= p["min_kept_sets"] and len(kept_K) >= p["min_kept_K"]
    rule = (f"kept iff exact greedy enumeration (no omission, extra or duplicate) and count answer == K; PASS iff "
            f">= {p['min_kept_sets']} sets keep a condition and kept sets cover >= {p['min_kept_K']} distinct K in {lo}..{hi}")  # fmt: skip
    io.write_json(run_dir / "kept_sets.json", {"rule": rule, "sets": sets, "kept_sets": kept_sets, "kept_K": kept_K})

    conds = sorted({(r["order"], r["format"]) for r in enum})
    exact = {f"{o}/{f}": pipeline.rate_ci(sum(r["exact"] for r in enum if (r["order"], r["format"]) == (o, f)),
                                          sum((r["order"], r["format"]) == (o, f) for r in enum)) for o, f in conds}  # fmt: skip
    ins = [r for r in rows if r["kind"] == "instructed"]
    summary = {
        "model": mspec.key, "revision": mspec.revision,
        "exact_enumeration": exact,
        "count_correct": pipeline.rate_ci(sum(c["correct"] for c in count.values()), len(count)),
        "kept_conditions": pipeline.rate_ci(sum(len(s["kept"]) for s in sets.values()), len(enum)),
        "kept_sets": {"k": len(kept_sets), "n": len(sets), "names": kept_sets},
        "kept_K": {"values": kept_K, "n_distinct": len(kept_K), "range": [lo, hi]},
        "instructed_exact_count": {f: pipeline.rate_ci(sum(r["exact"] for r in ins if r["format"] == f),
                                                       sum(r["format"] == f for r in ins)) for f in p["formats"]},
        "instructed_abs_count_error": pipeline.mean_ci([abs(r["count_error"]) for r in ins],
                                                       [r["set"] for r in ins], n_boot=2000, seed=seed),
        "truncated": {"k": sum(r["truncated"] for r in rows), "n": len(rows)},
        "verdict": {"passed": passed, "rule": rule},
    }  # fmt: skip
    io.write_json(run_dir / "summary.json", summary)

    fig = plotting.frame("Which list conditions does the model enumerate exactly?", x="order / format",
                         y="share of closed sets enumerated exactly", subtitle=f"{mspec.key} · greedy · no dedup",
                         note="source: summary.json exact_enumeration, count_correct; error bars Wilson 95%")  # fmt: skip
    bars = [*exact.items(), ("count answer (control)", summary["count_correct"])]
    ys = [b["rate"] or 0.0 for _, b in bars]
    fig.add_trace(go.Bar(x=[k for k, _ in bars], y=ys, marker={"color": [plotting.BLUE] * len(exact) + [plotting.GREY]},
                         error_y={"type": "data", "symmetric": False, "array": [(b["hi"] or 0) - y for (_, b), y in zip(bars, ys, strict=True)],
                                  "arrayminus": [y - (b["lo"] or 0) for (_, b), y in zip(bars, ys, strict=True)]}, name="exact"))  # fmt: skip
    plotting.save(fig, run_dir / "exact_by_condition")

    f = pipeline.fmt
    prose = [e for r in enum for e in r["extras"] if e.endswith(":") or len(e.split()) > 4]
    count_only = [
        n for n, s in sets.items() if s["count_correct"] and not any(v["exact"] for v in s["conditions"].values())
    ]
    enum_only = [
        n for n, s in sets.items() if not s["count_correct"] and any(v["exact"] for v in s["conditions"].values())
    ]
    numbers = [(f"exact enumeration {k} (exact_enumeration.{k})", f(v)) for k, v in exact.items()]
    numbers += [
        ("count answer correct (count_correct)", f(summary["count_correct"])),
        ("kept conditions (kept_conditions)", f(summary["kept_conditions"])),
        ("sets with a kept condition (kept_sets)", f"{len(kept_sets)}/{len(sets)}: {kept_sets}"),
        (f"distinct K among kept sets in {lo}..{hi} (kept_K)", str(kept_K)),
        ("control, instructed lists: exact count (instructed_exact_count)",
         "; ".join(f"{k} {f(v)}" for k, v in summary["instructed_exact_count"].items())),
    ]  # fmt: skip
    dumbest = [
        ("The parser counts a preamble ('Here are the planets:') or a closing remark as an extra item.",
         f"extras that look like prose (end with ':' or > 4 words): {len(prose)} across {len(enum)} enumerations; "
         f"examples {prose[:3]}; raw texts in generations.jsonl"),
        ("Long lists (US states) are cut by the token cap, so 'not exact' means truncated.",
         f"generations at the token cap: {summary['truncated']['k']}/{summary['truncated']['n']} (summary.json truncated)"),
        ("'Kept' leans on one half of the rule: a famous count recalled without being able to list, or the reverse.",
         f"count right but no exact enumeration: {count_only}; exact enumeration but count wrong: {enum_only} (kept_sets.json)"),
    ]  # fmt: skip
    result = ("PASS: " if passed else "FAIL: ") + f"{len(kept_sets)} kept sets, distinct K {kept_K}"
    io.atomic_write_text(run_dir / "gate_note.md", pipeline.gate_note(
        spec, title="lists enumeration gate", numbers=numbers, figure=str(run_dir / "exact_by_condition.html"),
        outcome=result, dumbest=dumbest))  # fmt: skip
    log.info(result)
