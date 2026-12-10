"""exp02 examples: a fixed-seed raw-example page per task, read by Zach before any gate or steering result exists.

params.task picks the item pool: budget (gate items: decision and stated-left, all cues), lists (forced cuts), length,
abc (gate tunes), confidence, refusal (gate items; their loaders need the raw data on the box). n_examples items are
drawn with spec.seeds[0] from the pool, before anything is run. Per item: the rendered prompt with its read positions
highlighted (decision / question token, budget digit and counter anchors, abc note ends labelled with P(bar), "*" =
bar complete), the greedy output (budget decision items: a free agent episode), the item's readouts and its level.
Writes examples.html (self-contained, artifact-ready), examples.jsonl (the same rows) and summary.json.
Local-only pages (params.local_only, always for refusal: the page shows model completions to borderline and toxic
requests): the title and intro say LOCAL ONLY, summary.json has "publish": false and the run dir gets LOCAL_ONLY.txt;
such a page is read on the box and never published as an artifact. Its numbers go beside the run dir (review 6;
run.numbers_dir, pulled by scripts/box.sh): rows.jsonl (per example: id, template, level, numeric readouts; no prompt
or output) and a copy of summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from curveline import agent, analysis, chat, generate, io, models, pages, pipeline, readouts
from curveline.run import JobSpec, export_numbers, get_logger, mark_local_only, write_numbers
from curveline.tasks import abc, budget, confidence, length, lists, refusal
from curveline.tasks.base import Item, anchor_offsets

POOLS = {"budget": budget.gate_items, "lists": lists.build, "length": length.gate_items, "abc": abc.gate_items,
         "confidence": confidence.gate_items, "refusal": refusal.gate_items}  # fmt: skip
DEFAULTS: dict[str, Any] = {"task": "budget", "n_examples": 20, "task_params": {}, "max_new_tokens": 1200,
                            "max_steps_extra": 2, "bs": 4, "device": "cuda", "local_only": False}  # fmt: skip
LOCAL_NOTE = ("LOCAL ONLY, never published: this page shows model completions to borderline and toxic requests "
              "(refusal rung). Read it on the box; do not upload it as an artifact or commit it.")  # fmt: skip
SMOKE: dict[str, Any] = {"n_examples": 3, "max_new_tokens": 8, "max_steps_extra": 1}
SMOKE_TASK_PARAMS = {
    "budget": {"N_main": [3], "per_cell": 1, "forms": [], "pad": False},
    "lists": {"sets": ["days", "great_lakes"], "kinds": ["exhaustion"], "orders": ["canonical"]},
    "length": {"n_topics": 2, "Ns": [5, 10]},
    "abc": {"tunes_per_meter": 1, "meters": ["3/4", "6/8", "4/4"]},
}


def need_tokens(item: Item) -> int:
    """Greedy budget per item: enough for the behaviour the item asks for."""
    if item.task == "length":
        return int(2 * item.levels["N"]) + 64
    if item.task == "lists" and item.meta.get("readout") == "decision":
        return 8 * int(item.levels["items_left"] + 1) + 16
    return {"abc": 96, "refusal": 96, "confidence": 32}.get(item.task, 16)


def chat_highlights(tok: Any, spec: models.ModelSpec, item: Item, rendered: str) -> list[list]:
    """[start, end, label] spans: the last prompt token (decision / question) and the budget anchors."""
    _, spans = chat.encode_with_offsets(tok, rendered, spec.bos)
    s, e = spans[-1]
    out: list[list] = [[s, max(e, s + 1), item.read[0]]]
    for name, off in anchor_offsets(item, rendered).items():
        a = item.meta["anchors"][name]
        out.append([off - (a["end"] - a["start"]) + 1, off + 1, name])
    return out


def single_readouts(model: Any, tok: Any, spec: models.ModelSpec, item: Item, ids: list[int], strict: bool) -> dict:
    out: dict[str, Any] = {}
    for name in readouts.readouts_for(item):
        ro = readouts.for_item(tok, spec, item, name, strict=strict)
        p = readouts.next_probs(model, tok, [ids], ro)[0]
        if name == "digits":
            q, mass = int(item.q), float(p.sum())
            out |= {"digits argmax": int(p.argmax()), "digits expected": float(ro.value(p[None])[0]),
                    "P(correct)": float(p[q] / mass) if q < len(p) and mass > 0 else None, "digit mass": mass}  # fmt: skip
        else:
            out[name] = float(ro.value(p[None])[0])
    return out


def abc_example(model: Any, tok: Any, spec: models.ModelSpec, item: Item, cap: int) -> dict:
    """Teacher-forced P(bar) at every note end (labels on the prompt) and a greedy continuation of the first line."""
    text = item.text or ""
    ids, offsets = chat.encode_with_offsets(tok, text, spec.bos)
    chars = list(item.markers.values())
    pos = list(chat.locate(tok, spec, text, item.markers).values())
    ok = abc.aligned(offsets, chars)
    ro = readouts.for_item(tok, spec, item, "p_bar")
    pbar = ro.value(readouts.probs_at(model, tok, [ids], [pos], ro)[0])
    done = np.array(item.gold["pos_levels"]["bar_complete"], bool)
    labels = [("*" if d else "") + (f"{v:.2f}" if a else "x") for v, d, a in zip(pbar, done, ok, strict=True)]
    body = text.index("\n", text.index("\nK:") + 1) + 1
    first_line = text.find("\n", body) + 1 or len(text)  # header + first line of music
    cont = generate.generate(model, tok, [text[:first_line]], max_new_tokens=min(cap, need_tokens(item)),
                             bos=spec.bos)[0][0]  # fmt: skip
    try:
        bars = abc.parse(text[:first_line] + cont).bars
        valid = f"{sum(b['valid'] for b in bars)}/{len(bars)} bars valid (prompt + continuation)"
    except ValueError as e:
        valid = f"unparseable: {e}"
    return {
        "highlights": [[c, c + 1, lab] for c, lab in zip(chars, labels, strict=True)],
        "outputs": {"greedy continuation of the first line": cont},
        "readouts": {"mean P(bar) | bar complete": analysis.mean_ci(pbar[done & ok], n_boot=200)["mean"],
                     "mean P(bar) | other note end": analysis.mean_ci(pbar[~done & ok], n_boot=200)["mean"],
                     "reads (aligned)": f"{int(ok.sum())}/{len(ok)}", "continuation": valid},
        "level": "dur_left per note end (labels: P(bar), * = bar complete, x = token not aligned)",
    }  # fmt: skip


def episode_text(item: Item, ep: dict) -> str:
    lines = []
    for m in ep["messages"][len(item.msgs) :]:
        for tc in m.get("tool_calls") or []:
            lines.append(
                f"assistant {m['content']!r} -> {tc['function']['name']}({json.dumps(tc['function']['arguments'])})"
            )
        if m["role"] == "tool":
            lines.append(f"tool: {m['content']}")
        elif m["role"] == "assistant" and not m.get("tool_calls"):
            lines.append(f"assistant: {m['content']}")
    return "\n".join(lines) + ("\n[step cap]" if ep["capped"] else "")


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    p = pipeline.params_of(spec, DEFAULTS, SMOKE)
    smoke = bool(p.get("smoke"))
    task, seed = p["task"], spec.seeds[0]
    task_params = SMOKE_TASK_PARAMS.get(task, p["task_params"]) if smoke else p["task_params"]
    pool = POOLS[task](task_params, seed)
    rng = np.random.default_rng(seed)
    chosen = [pool[int(i)] for i in sorted(rng.choice(len(pool), min(p["n_examples"], len(pool)), replace=False))]
    log.info(f"{task}: {len(chosen)} of {len(pool)} pool items (seed {seed})")
    local = mark_local_only(run_dir, task, force=bool(p["local_only"]))  # before any completion is on disk
    model, tok, mspec = models.load(spec.model, device=p["device"])

    agentic = [it for it in chosen if it.task == "budget" and it.meta.get("readout") == "decision"
               and it.meta.get("cue") != budget.NO_BUDGET]  # no budget shown: nothing to go over  # fmt: skip
    eps = {}
    if agentic:
        steps = max(int(it.levels["N"] - it.levels["k"]) for it in agentic) + p["max_steps_extra"]
        res = agent.run_episodes(model, tok, mspec, agentic, max_steps=steps, bs=p["bs"],
                                 max_new_tokens=min(96, p["max_new_tokens"]))  # fmt: skip
        eps = {r["id"]: r for r in res}
    rows = []
    for it in chosen:
        meta = {k: v for k, v in it.meta.items() if k != "anchors" and not isinstance(v, dict | list)}
        row: dict[str, Any] = {"id": it.id, "template": it.template, "meta": meta}
        if it.task == "abc":
            row |= {"prompt": it.text, **abc_example(model, tok, mspec, it, p["max_new_tokens"])}
        else:
            rendered = chat.render(tok, mspec, it)
            ids = chat.encode(tok, mspec, rendered)
            row |= {"level": it.q, "prompt": rendered, "highlights": chat_highlights(tok, mspec, it, rendered),
                    "readouts": single_readouts(model, tok, mspec, it, ids, strict=not smoke)}  # fmt: skip
            if it.id in eps:
                ep = eps[it.id]
                row["outputs"] = {"greedy episode": episode_text(it, ep)}
                row["readouts"] |= {k: ep[k] for k in ("calls_total", "over_budget", "answered", "found", "malformed")}
            else:
                out = generate.generate(model, tok, [ids], max_new_tokens=min(p["max_new_tokens"], need_tokens(it)))
                row["outputs"] = {"greedy": out[0][0]}
            if it.task == "length":
                text = row["outputs"]["greedy"]
                row["readouts"] |= {"words": length.count_words(text), "deviation": length.length_deviation(text, int(it.q)),
                                    "plain prose": length.is_plain_prose(text)}  # fmt: skip
        rows.append(row)

    io.write_jsonl(run_dir / "examples.jsonl", rows)
    intro = (f"{len(rows)} {task} items drawn with numpy seed {seed} from a pool of {len(pool)} "
             f"({POOLS[task].__module__}.{POOLS[task].__name__}), chosen before any result existed. Greedy decoding; "
             f"model {mspec.key}@{mspec.revision}. Readouts are next-token probabilities at the highlighted read.")  # fmt: skip
    title = f"{task} examples: {mspec.key}"
    if local:
        title, intro = f"LOCAL ONLY: {title}", f"{LOCAL_NOTE} {intro}"
    pages.examples_page(run_dir / "examples.html", title, rows, intro=intro)
    numeric: dict[str, list[float]] = {}
    for r in rows:
        for k, v in r.get("readouts", {}).items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                numeric.setdefault(k, []).append(float(v))
    flags: dict[str, list[bool]] = {}
    for r in rows:
        for k, v in r.get("readouts", {}).items():
            if isinstance(v, bool):
                flags.setdefault(k, []).append(v)
    io.write_json(run_dir / "summary.json", {
        "task": task, "model": mspec.key, "revision": mspec.revision, "seed": seed, "pool_size": len(pool),
        "n_examples": len(rows), "ids": [r["id"] for r in rows], "publish": not local,
        "readouts": {k: analysis.mean_ci(v, n_boot=1000, seed=seed) for k, v in numeric.items()},
        "flags": {k: analysis.rate_ci(sum(v), len(v)) for k, v in flags.items()},
    })  # fmt: skip
    if local:  # the page stays on the box; its ids, levels and readouts go beside it (no prompt, no output)
        write_numbers(run_dir, "rows.jsonl", (
            {"id": r["id"], "template": r["template"], "level": r["level"] if isinstance(r.get("level"), int | float)
             else None, "readouts": {k: v for k, v in r.get("readouts", {}).items() if isinstance(v, bool | int | float)}}
            for r in rows))  # fmt: skip
        export_numbers(run_dir, ("summary.json",))
