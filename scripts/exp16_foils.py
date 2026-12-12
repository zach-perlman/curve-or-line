"""exp16: task B's distractors (taskB_confidence.md section 2, 2026-12-12): fresh hard and easy foils for SimpleQA
questions, written by Gemma-4-31B-it through vLLM (a family the study models, Qwen3.8 and Nanbeige4.3, are not, so the
foils carry no tested model's own confusions), filtered, verified, and split by item cluster.

Questions: SimpleQA Verified (all 1,000; mcconf.load_sqv at its pinned revision) and the other SimpleQA questions
(mcconf.load_simpleqa, pinned), clustered (mcconf.clusters: a shared Wikipedia URL or question-token Jaccard > 0.6)
and split by whole clusters (mcconf.assign_splits): every cluster holding an SQV question is "main"; the rest fill
"calibration" (params.n_calibration) then more "main" (params.n_main_extra); the remainder is unused. The SQV gold is
cleaned (mcconf.clean_gold: its "(acceptable range: ...)" note gives the range the foils must avoid; other
parentheticals become aliases).

Generation (one request per question and set, params.temperature, one sample): the generator prompt below asks for 4
wrong answers; the easy version swaps the "plausible" rule for EASY_RULE. Filters (counted per reason): a foil that
does not parse, is empty, is an alias of the gold (normalised match, confidence.normalize_answer), lies inside SQV's
range, or duplicates another foil or a hard foil (easy) is dropped; a length ratio to the gold outside 0.5-2 is
flagged, not dropped. A question with fewer than 3 hard or 2 easy foils left is regenerated once (seed + 1) and
dropped if still short. A verifier call (the same model) then asks which candidates could also be correct; flagged
foils are dropped, and the question again needs 3 hard and 2 easy (else dropped). Kept: the first 3 hard and 2 easy in
the generator's order.

Writes items.jsonl (one row per kept question: id, source, question, gold, aliases, range, answer_type, topic,
cluster, split, hard [3], easy [2], flags), pool.jsonl (every question's cluster and split, kept or not),
summary.json (counts per split, answer type and filter), read_sheet.csv (params.n_read seeded questions for Zach's
read, with an empty human_ok column), the requests and samples JSONL per pass, and gate_note.md. The choices-only
exclusion (choices-only P(gold) >= 0.5 on either study model) is per model: exp15's mcconf screen reports it.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from curveline import io, pipeline, report, sample
from curveline.run import JobSpec, get_logger
from curveline.tasks import confidence, mcconf
from curveline.tasks.base import Item

SYSTEM = "You write wrong answer options for multiple-choice quiz questions."
PROMPT = """Question: {question}
Correct answer: {clean_gold}
Answer type: {answer_type}

Write 4 wrong answers for this question as a JSON list of strings.
Rules:
- Each must be the same kind of thing as the correct answer, in the same format and with the same detail and precision (a full date for a full date, a year for a year, a full name for a full name, a number with the same number of significant digits and the same unit).
- Each must be definitely wrong: not another name, spelling or form of the correct answer, and not partly correct.{range_clause}
- {difficulty_rule}
- No two may be the same or near-duplicates.
- Reply with the JSON list only."""  # fmt: skip
HARD_RULE = ("Make them plausible: answers that someone who half-remembers the fact could easily pick (e.g. a related "
             "person, a nearby year or date, a similar number, a neighbouring place).")  # fmt: skip
EASY_RULE = ("Make them clearly wrong to anyone with general knowledge, but still the same kind of thing (e.g. a famous "
             "but unrelated person, a year far from the correct one, a number of a very different size).")  # fmt: skip
RANGE_CLAUSE = " Each must lie outside the range {lo} to {hi}."
VERIFY = """Question: {question}
Correct answer: {clean_gold}

Candidate wrong answers:
{numbered}

Could any of these also be a correct answer? List the indices as a JSON list of numbers (an empty list if none). Reply with the JSON list only."""  # fmt: skip
NEED = {"hard": 3, "easy": 2}
LENGTH_RATIO = (0.5, 2.0)

DEFAULTS: dict[str, Any] = {
    "paths": {"sqv": None, "simpleqa": None},  # local files, or None to fetch at the pins (mcconf.SOURCES)
    "cache_dir": "data/raw",
    "n_calibration": 1000,
    "n_main_extra": 1400,
    "limit": None,  # at most this many questions (smoke runs; a seeded draw within each split)
    "temperature": 0.7,  # PROPOSED: some variety among the four foils, one sample per request
    "max_tokens": 256,
    "max_model_len": 4096,
    "n_read": 60,
}
SMOKE: dict[str, Any] = {"n_calibration": 2, "n_main_extra": 2, "limit": 6, "n_read": 3}


def _num(s: str) -> str:
    return f"{s:g}" if isinstance(s, float) else str(s)


def prompt(rec: dict[str, Any], which: str) -> str:
    """The generator prompt of one question for the hard or easy set (module docstring)."""
    rng = rec.get("range")
    clause = RANGE_CLAUSE.format(lo=_num(rng[0]), hi=_num(rng[1])) if rng else ""
    return PROMPT.format(question=rec["question"], clean_gold=rec["gold"], answer_type=rec["answer_type"],
                         range_clause=clause, difficulty_rule=HARD_RULE if which == "hard" else EASY_RULE)  # fmt: skip


def verify_prompt(rec: dict[str, Any], foils: list[str]) -> str:
    return VERIFY.format(question=rec["question"], clean_gold=rec["gold"],
                         numbered="\n".join(f"{i + 1}. {f}" for i, f in enumerate(foils)))  # fmt: skip


def item(rid: str, text: str) -> Item:
    return Item(id=rid, task="mcconf", template="foils",
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}])  # fmt: skip


def parse_list(reply: str) -> list[Any] | None:
    """The first JSON list in a reply (code fences and text around it allowed), or None."""
    m = re.search(r"\[.*\]", reply, re.S)
    if not m:
        return None
    try:
        got = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return got if isinstance(got, list) else None


def _number(s: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s)
    return float(m.group().replace(",", "")) if m else None


def filter_foils(
    rec: dict[str, Any], foils: list[Any] | None, taken: list[str] | None = None
) -> tuple[list[str], dict]:
    """(kept foils in order, counts per drop reason and the length flags) of one generated list (module docstring)."""
    counts: dict[str, Any] = {"unparsed": 0, "empty": 0, "alias": 0, "in_range": 0, "duplicate": 0, "length_flag": []}
    if foils is None:
        counts["unparsed"] = 1
        return [], counts
    gold_norm = {confidence.normalize_answer(a) for a in rec.get("aliases") or [rec["gold"]]}
    seen = {confidence.normalize_answer(t) for t in taken or []}
    out: list[str] = []
    rng = rec.get("range")
    for f in foils:
        s = str(f).strip() if isinstance(f, (str, int, float)) else ""
        n = confidence.normalize_answer(s)
        if not n:
            counts["empty"] += 1
        elif n in gold_norm:
            counts["alias"] += 1
        elif rng and (x := _number(s)) is not None and rng[0] <= x <= rng[1]:
            counts["in_range"] += 1
        elif n in seen:
            counts["duplicate"] += 1
        else:
            seen.add(n)
            out.append(s)
            ratio = len(s) / max(len(rec["gold"]), 1)
            if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
                counts["length_flag"].append(s)
    return out, counts


def _generate(mspec: Any, tok: Any, recs: list[dict[str, Any]], which: str, run_dir: Path, name: str, p: dict,
              seed: int) -> dict[str, str]:  # fmt: skip
    items = [item(f"{r['id']}|{which}", prompt(r, which)) for r in recs]
    if not items:
        return {}
    got = sample.sample_rows(mspec, sample.requests_for(tok, mspec, items), run_dir, name, n=1,
                             temperature=p["temperature"], max_tokens=p["max_tokens"], seed=seed,
                             max_model_len=p["max_model_len"])  # fmt: skip
    return {k.split("|")[0]: v[0] for k, v in got.items()}


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    seed = spec.seeds[0]
    paths = {s: Path(v) if v else mcconf.fetch(s, p["cache_dir"]) for s, v in p["paths"].items()}
    pool = mcconf.assign_splits(mcconf.pool(mcconf.load_sqv(paths["sqv"]), mcconf.load_simpleqa(paths["simpleqa"])),
                                int(p["n_calibration"]), int(p["n_main_extra"]), seed)  # fmt: skip
    io.write_jsonl(run_dir / "pool.jsonl", [{k: r[k] for k in ("id", "source", "cluster", "split")} for r in pool])
    recs = [r for r in pool if r["split"] in ("main", "calibration")]
    if p["limit"] is not None:
        rng = np.random.default_rng(seed)
        recs = [recs[int(i)] for i in sorted(rng.permutation(len(recs))[: int(p["limit"])])]
    tok, mspec = sample.tokenizer_for(spec.model)
    counts: dict[str, dict[str, int]] = {w: {} for w in ("hard", "easy", "verify")}
    kept: dict[str, dict[str, list[str]]] = {r["id"]: {"hard": [], "easy": []} for r in recs}
    flags: dict[str, list[str]] = {r["id"]: [] for r in recs}
    by_id = {r["id"]: r for r in recs}

    def add(which: str, c: dict[str, Any]) -> None:
        for k, v in c.items():
            counts[which][k] = counts[which].get(k, 0) + (len(v) if isinstance(v, list) else int(v))

    for attempt in (0, 1):  # a question still short after the first pass is regenerated once
        for which in ("hard", "easy"):
            todo = [r for r in recs if len(kept[r["id"]][which]) < NEED[which]]
            replies = _generate(mspec, tok, todo, which, run_dir, f"{which}{attempt}", p, seed + attempt)
            for r in todo:
                taken = kept[r["id"]]["hard"] if which == "easy" else []
                foils, c = filter_foils(r, parse_list(replies.get(r["id"], "")), taken)
                add(which, c)
                flags[r["id"]] += c["length_flag"]
                if len(foils) > len(kept[r["id"]][which]):  # the longer of the two attempts
                    kept[r["id"]][which] = foils
    full = [r for r in recs if all(len(kept[r["id"]][w]) >= NEED[w] for w in NEED)]
    ver_items = [item(f"{r['id']}|verify", verify_prompt(r, [*kept[r["id"]]["hard"], *kept[r["id"]]["easy"]]))
                 for r in full]  # fmt: skip
    vg = (sample.sample_rows(mspec, sample.requests_for(tok, mspec, ver_items), run_dir, "verify", n=1, temperature=0.0,
                             max_tokens=64, seed=seed, max_model_len=p["max_model_len"]) if ver_items else {})  # fmt: skip
    out = []
    for r in full:
        both = [*kept[r["id"]]["hard"], *kept[r["id"]]["easy"]]
        idx = parse_list(vg.get(f"{r['id']}|verify", [""])[0])
        bad = {int(i) - 1 for i in (idx or []) if isinstance(i, (int, float)) and 1 <= int(i) <= len(both)}
        counts["verify"]["flagged"] = counts["verify"].get("flagged", 0) + len(bad)
        counts["verify"]["unparsed"] = counts["verify"].get("unparsed", 0) + (idx is None)
        nh = len(kept[r["id"]]["hard"])
        hard = [f for i, f in enumerate(both[:nh]) if i not in bad]
        easy = [f for i, f in enumerate(both[nh:]) if i + nh not in bad]
        if len(hard) < NEED["hard"] or len(easy) < NEED["easy"]:
            counts["verify"]["dropped_items"] = counts["verify"].get("dropped_items", 0) + 1
            continue
        rec = by_id[r["id"]]
        out.append({k: rec[k] for k in ("id", "source", "question", "gold", "aliases", "range", "answer_type", "topic",
                                         "cluster", "split")} | {"hard": hard[:3], "easy": easy[:2],
                                                                 "flags": {"length_ratio": sorted(set(flags[r["id"]]))}})  # fmt: skip
    io.write_jsonl(run_dir / "items.jsonl", out)
    rng = np.random.default_rng(seed + 7)
    read = [out[int(i)] for i in sorted(rng.permutation(len(out))[: int(p["n_read"])])]
    with (run_dir / "read_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "gold", "hard", "easy", "human_ok", "note"])
        w.writeheader()
        for r in read:
            w.writerow({"id": r["id"], "question": r["question"], "gold": r["gold"], "hard": " | ".join(r["hard"]),
                        "easy": " | ".join(r["easy"]), "human_ok": "", "note": ""})  # fmt: skip
    by_split = {s: sum(r["split"] == s for r in out) for s in ("main", "calibration")}
    summary = {"generator": mspec.key, "revision": mspec.revision, "sources": {s: list(mcconf.SOURCES[s][:3])
               for s in mcconf.SOURCES}, "n_pool": len(pool), "pool_splits": {s: sum(r["split"] == s for r in pool)
               for s in ("main", "calibration", "unused")}, "n_questions": len(recs), "n_kept": len(out),
               "kept_by_split": by_split, "kept_by_answer_type": {t: sum(r["answer_type"] == t for r in out)
               for t in sorted({str(r["answer_type"]) for r in out})}, "filters": counts,
               "n_clusters": len({r["cluster"] for r in pool}), "temperature": p["temperature"],
               "decision": {"rule": spec.decision_rule}}  # fmt: skip
    io.write_json(run_dir / "summary.json", summary)
    outcome = f"kept {len(out)} of {len(recs)} questions ({by_split}); filters {counts}"
    io.atomic_write_text(run_dir / "gate_note.md", report.gate_note(
        spec, title="mcconf foils", numbers=[("kept questions by split (summary.json kept_by_split)", str(by_split)),
                                             ("filter counts (summary.json filters)", json.dumps(counts))],
        figure="", outcome=outcome, dumbest=[
            ("A foil is really a correct answer.", "alias, range and verifier filters; Zach reads read_sheet.csv."),
            ("Foils give the answer away (length, format).", "length flags; the screen's choices-only exclusion."),
            ("Near-duplicate questions leak across splits.", "whole-cluster splits (shared URL or Jaccard > 0.6)."),
        ]))  # fmt: skip
    log.info(outcome)
