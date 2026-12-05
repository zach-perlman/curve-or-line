"""exp04 lists gate (behaviour only): which closed sets does the model enumerate exactly and count correctly?

lists.gate_items: per closed set a "How many X are there?" item and a greedy enumeration per (order, format); per
open pool an instructed "List K X" per (K, format, rep). Scoring never deduplicates (lists.score_enumeration): an
enumeration is exact iff it has no omission, no extra and no duplicate. A (set, order, format) condition is KEPT iff
its enumeration is exact and the set's count answer equals K; the forced-cut experiments use kept conditions only.
Instructed lists are scored on the count (lists.score_instructed: exact iff K items, no duplicate).
Roles (review 3, lists.role): any-order exhaustion and instructed lists are primary (a count is needed); canonical and
alphabetical orders are the lookup control. PASS iff either primary branch passes: >= min_kept_sets sets keep an
any-order condition, covering >= min_kept_K distinct K in K_range (exhaustion), or >= min_kept_K instructed K in
K_range reach an exact-count rate >= min_instructed_exact (instructed). K_range starts above the harvest's max_left.
Writes generations.jsonl, kept_sets.json, summary.json, gate_note.md, exact_by_condition.{html,json}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from curveline import analysis, chat, generate, io, models, pipeline, plotting, report
from curveline.run import JobSpec, get_logger
from curveline.tasks import lists
from curveline.tasks.base import Item

DEFAULTS: dict[str, Any] = {"sets": None, "orders": ["canonical", "alphabetical", "any"], "formats": ["bullets", "commas"],
                            "instructed_pools": list(lists.POOLS), "instructed_K": list(range(3, 13)), "reps": 2,
                            "tokens_per_item": 12, "bs": 8, "device": "cuda", "min_kept_sets": 8, "min_kept_K": 4,
                            "K_range": [7, 50], "min_instructed_exact": 0.8}  # fmt: skip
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
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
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
    primary_sets = sorted(n for n, s in sets.items() if any(k.startswith("any/") for k in s["kept"]))
    primary_K = sorted({sets[n]["K"] for n in primary_sets if lo <= sets[n]["K"] <= hi})
    ins = [r for r in rows if r["kind"] == "instructed"]
    ins_by_K = {K: analysis.rate_ci(sum(r["exact"] for r in ins if r["K"] == K), sum(r["K"] == K for r in ins))
                for K in sorted({r["K"] for r in ins})}  # fmt: skip
    ins_K = [K for K, v in ins_by_K.items() if lo <= K <= hi and (v["rate"] or 0) >= p["min_instructed_exact"]]
    passed_exh = len(primary_sets) >= p["min_kept_sets"] and len(primary_K) >= p["min_kept_K"]
    passed_ins = len(ins_K) >= p["min_kept_K"]
    passed = passed_exh or passed_ins
    rule = (f"kept iff exact greedy enumeration (no omission, extra or duplicate) and count answer == K; PASS iff "
            f"(exhaustion) >= {p['min_kept_sets']} sets keep an any-order condition covering >= {p['min_kept_K']} "
            f"distinct K in {lo}..{hi}, or (instructed) >= {p['min_kept_K']} K in {lo}..{hi} have an exact-count rate "
            f">= {p['min_instructed_exact']}")  # fmt: skip
    io.write_json(run_dir / "kept_sets.json", {"rule": rule, "sets": sets, "kept_sets": kept_sets, "kept_K": kept_K,
                                               "kept": {n: sets[n]["kept"] for n in kept_sets},
                                               "primary_sets": primary_sets, "primary_K": primary_K,
                                               "instructed_K": ins_K})  # fmt: skip

    conds = sorted({(r["order"], r["format"]) for r in enum})
    exact = {f"{o}/{f}": analysis.rate_ci(sum(r["exact"] for r in enum if (r["order"], r["format"]) == (o, f)),
                                          sum((r["order"], r["format"]) == (o, f) for r in enum)) for o, f in conds}  # fmt: skip
    summary = {
        "model": mspec.key, "revision": mspec.revision,
        "exact_enumeration": exact,
        "count_correct": analysis.rate_ci(sum(c["correct"] for c in count.values()), len(count)),
        "kept_conditions": analysis.rate_ci(sum(len(s["kept"]) for s in sets.values()), len(enum)),
        "kept_sets": {"k": len(kept_sets), "n": len(sets), "names": kept_sets},
        "kept_K": {"values": kept_K, "n_distinct": len(kept_K), "range": [lo, hi]},
        "instructed_exact_count": {f: analysis.rate_ci(sum(r["exact"] for r in ins if r["format"] == f),
                                                       sum(r["format"] == f for r in ins)) for f in p["formats"]},
        "instructed_abs_count_error": analysis.mean_ci([abs(r["count_error"]) for r in ins],
                                                       [r["set"] for r in ins], n_boot=2000, seed=seed),
        "instructed_exact_by_K": {str(K): v for K, v in ins_by_K.items()},
        "primary": {"sets": primary_sets, "K": primary_K, "instructed_K": ins_K, "passed_exhaustion": passed_exh,
                    "passed_instructed": passed_ins},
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

    f = report.fmt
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
        ("primary: sets keeping an any-order condition, their K in range (primary.sets / primary.K)",
         f"{len(primary_sets)}: {primary_sets}; K {primary_K}"),
        ("primary: instructed K with an exact-count rate in range (primary.instructed_K)", str(ins_K)),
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
    result = ("PASS: " if passed else "FAIL: ") + (f"exhaustion {'passes' if passed_exh else 'fails'} ({len(primary_sets)} "
              f"any-order sets, K {primary_K}); instructed {'passes' if passed_ins else 'fails'} (K {ins_K})")  # fmt: skip
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title="lists enumeration gate", numbers=numbers, figure=str(run_dir / "exact_by_condition.html"),
        outcome=result, dumbest=dumbest))  # fmt: skip
    log.info(result)
