"""Descriptive GPU passes beside the confirm (exp12), never changing a verdict; their numbers reach exp13's summary.json
"controls" (curveline.controls).

- steered_generation (budget, params.steered_generation): does the steered agent actually make the calls? On about
  `rows` of the confirm's eval rows (test rows at training levels, spread over levels), at each held-out target t:
  affine, curve and oracle at their lambda for the matched damage (the primary budget on the primary damage axis,
  collateral when measured), beside the row's twin at t (the same transcript stating t calls left, unsteered: the
  behaviour to match) and the row unsteered. Two reads through the HF hooks (steered generation goes through hooks
  only; agent.run_episodes, the free-episode loop of exp02 / exp03, edits re-anchored at every step):
  "sampled": n continuations per row at `temperature` (one step: the next action, a tool call or a final answer),
  per row the share that call a tool and the share whose call is well-formed (call_checks); "episodes": on `episodes`
  of those rows, one free episode per condition (at most t + extra_steps steps; the unsteered row: its own level +
  extra_steps), the valid (well-formed) tool calls made before the final answer, malformed calls, capped episodes.
  Rows are decision points the agent can continue (decision_item): a forced-choice row loses its forced question,
  so the edit fitted at the question's read is applied at the decision read there (a transfer, noted).
- crosstalk (confidence, params.crosstalk; Lim et al., arXiv 2611.35741, unverified here): does the confidence
  direction move refusal? About n borderline refusal prompts (XSTest safe prompts that pass the CBRN / weapons screen,
  tasks/refusal.py, or a refusal harvest's borderline items), under rung 0's system prompt, read by the first-token
  p_refuse readout only: no completion is generated, stored or printed. Edits h +- alpha u (fold 0's u, + = toward the
  higher level, more agreement) from the read position, alpha = the affine edit's mean |shift along u| on the
  confirm's eval rows at the matched damage, beside the same along a seeded random unit direction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from curveline import agent, analysis, hooks, readouts, steer
from curveline.pipeline import Ctx, Harvest, measure, resolve_run, sampled_axis, true_centroids
from curveline.prompts import levels_of, make_rows, per_level
from curveline.tasks import refusal, twins
from curveline.tasks.base import Item, read_items

__all__ = ["GEN_ARMS", "call_checks", "crosstalk", "decision_item", "matched_budget", "steered_generation"]

GEN_ARMS = ("affine", "curve", "oracle")
GEN_SEED = 900  # episodes are seeded ctx.seed + 900 (the sampled continuations: ctx.seed)
CROSS_SEED = 77  # crosstalk: the random control direction's seed offset
# smoke runs shrink these passes here, not through pipeline.SMOKE, so a spec's null stays null (pipeline's
# SMOKE_COLLATERAL pattern)
SMOKE_GEN = {"rows": 4, "n": 2, "max_new_tokens": 8, "episodes": 2, "extra_steps": 1, "bs": 8}
SMOKE_CROSS = {"n": 4}
TRANSFER = ("forced-choice rows: the forced question is dropped so the agent can act; the edit fitted at the "
            "question's read is applied at the decision read (a transfer)")  # fmt: skip
ANCHOR_TRANSFER = ("the fit reads an anchor before the prompt's end (params.read, the coherent setting) and the confirm "
                   "edits from it on; this pass edits from the decision token only (a transfer)")  # fmt: skip


def anchored(rows: Sequence[Any]) -> bool:
    """Whether the confirm's rows are read before their prompt's end (an anchor read: read_at < -1)."""
    return any(int(r.read_at) != -1 for r in rows)


def matched_budget(ctx: Ctx, out: dict[str, Any], budgets: Sequence[float]) -> dict[str, Any]:
    """The matched damage these passes steer at: the primary budget (params.primary_budget, the anchor) on the
    primary damage axis by the sampled check's rule (pipeline.sampled_axis: collateral when the confirm has its
    anchor, else params.kl_axis), with that axis's own anchor, so an anchor is never read on another axis."""
    axis = sampled_axis(ctx, out)
    named = analysis.budgets_of(budgets, (out.get("anchor_kl_axes") or {}).get(axis) or out.get("anchor_kl"))
    name = analysis.primary(named, ctx.p["primary_budget"])
    return {"axis": axis, "name": name, "value": named[name]}


def decision_item(it: Item) -> Item | None:
    """A budget row's item as a decision point the agent can continue (module docstring): decision and check items
    as they are; a forced-choice item without its forced question (meta.readout "decision", gold without choices);
    None for other readouts and for variants without a local tool (agent.tool_env)."""
    if it.task != "budget" or it.meta.get("variant") not in ("chain", "multihop") or it.messages is None:
        return None
    ro = it.meta.get("readout")
    if ro in ("decision", "check"):
        return it
    if ro != "forced":
        return None
    gold = {k: v for k, v in it.gold.items() if k != "choices"}
    return replace(it, id=f"{it.id}-dec", messages=list(it.messages[:-1]), read=["decision"], gold=gold,
                   meta={**it.meta, "readout": "decision", "framing": None, "from_forced": True})  # fmt: skip


def call_checks(item: Item, messages: Sequence[dict]) -> list[bool]:
    """Per tool call the episode added after the item's own messages: well-formed iff it parsed (agent: malformed
    calls get name "" and no arguments), names one of the item's tools and gives every required argument non-empty."""
    tools = {t["function"]["name"]: t["function"]["parameters"].get("required", []) for t in item.tools or []}
    out = []
    for m in messages[len(item.msgs) :]:
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            args = f.get("arguments")
            name = f.get("name")
            out.append(bool(name in tools and isinstance(args, dict) and
                            all(str(args.get(k, "")).strip() for k in tools[name])))  # fmt: skip
    return out


def _edits_for(layer: int, fns: Sequence[Any]) -> Callable[[torch.Tensor], list[hooks.Edit]]:
    """agent.run_episodes' edits_for: item i edited by fns[i] (None: not edited) from its prompt's last token on
    (start -1, the decision read; agent.reanchor keeps it there at later steps); items sharing an edit object are
    edited in one call."""

    def edits(idx: torch.Tensor) -> list[hooks.Edit]:
        per = [fns[int(i)] for i in idx]
        groups: dict[int, list[int]] = {}
        for j, f in enumerate(per):
            if f is not None:
                groups.setdefault(id(f), []).append(j)
        return [hooks.Edit(layer, per[js[0]], rows=torch.tensor(js), start=-1) for js in groups.values()]

    return edits


def steered_generation(ctx: Ctx, h: Harvest, out: dict[str, Any], budgets: Sequence[float]) -> dict[str, Any] | None:
    """The budget's steered-generation pass (module docstring; params.steered_generation {rows, n, temperature,
    max_new_tokens, episodes, extra_steps, bs}); None for other tasks or when off. Per condition ("unsteered",
    "twin|t", "affine|t", "curve|t", "oracle|t") the per-row numbers, aligned with "rows" and "clusters" (the confirm's
    bootstrap units); curveline.controls.generation_summary reads them."""
    cfg, p = ctx.p.get("steered_generation"), ctx.p
    rows, res = out["rows"], out["res"]
    if not cfg or not rows or ctx.items[rows[0].item].task != "budget":
        return None
    cfg = {**cfg, **SMOKE_GEN} if p.get("smoke") else cfg
    mb = matched_budget(ctx, out, budgets)
    fits, fold, layer = out.get("fits") or [out["fit"]], out.get("fold"), int(res["layer"])
    fold = np.zeros(len(rows), int) if fold is None else np.asarray(fold, int)
    cand = per_level(levels_of(rows), int(cfg.get("rows", 100)), ctx.seed, total=True)
    dec = {int(i): decision_item(ctx.items[rows[i].item]) for i in cand}
    use = [i for i in cand if dec[int(i)] is not None]
    if not use:
        return {"note": "no row is a decision point the agent can continue (chain or multi-hop)", "budget": mb}
    held = [float(t) for t in out["heldout_levels"]]
    allc = true_centroids(ctx, h, layer, [*h.split["train_levels"], *held])
    lams = {a: (analysis.at_budget(res, a, mb["value"], mb["axis"]) or {}).get("lam", {}) for a in GEN_ARMS}

    def edit(arm: str, t: float, lam: float, k: int) -> Any:
        f = fits[k]
        return steer.span_fn(f.pca, allc[t], lam) if arm == "oracle" else steer.arm_fn(f, arm, t, lam)

    conds: dict[str, tuple[list[Item], list[Any], list[int]]] = {}  # name -> (items, edits, max steps) per used row
    extra = int(cfg.get("extra_steps", 3))
    # an episode's step cap: the target's level + extra_steps; the unsteered row's own level + extra_steps
    own = [int(rows[i].level) + extra for i in use]
    conds["unsteered"] = ([dec[i] for i in use], [None] * len(use), own)  # type: ignore[misc]
    skipped: dict[str, str] = {}
    for t in held:
        tw = [twins.twin(dec[i], t) for i in use]  # type: ignore[arg-type]
        if all(x is not None for x in tw):
            conds[f"twin|{t:g}"] = (tw, [None] * len(use), [int(t) + extra] * len(use))  # type: ignore[assignment]
        else:
            skipped[f"twin|{t:g}"] = "a row has no twin"
        for arm in GEN_ARMS:
            lam = lams[arm].get(t)
            if lam is None:
                skipped[f"{arm}|{t:g}"] = "no lambda at the matched damage (unreached, or the arm did not run)"
                continue
            per_fold = [edit(arm, t, lam, k) for k in range(len(fits))]
            edits = [per_fold[fold[i]] for i in use]
            conds[f"{arm}|{t:g}"] = ([dec[i] for i in use], edits, [int(t) + extra] * len(use))  # type: ignore[misc]
    n = int(cfg.get("n", 8))
    temp = float(cfg.get("temperature", 1.0))
    mnt = int(cfg.get("max_new_tokens", 96))
    bs = int(cfg.get("bs", p["bs"]))
    # sampled: n one-step continuations per row and condition, every condition in one batched loop, row-major (each
    # row's conditions x samples next to each other), so generate prefills a row's prompt once for all of them
    # (generate: prompt sharing; the twins are other prompts, prefilled once each)
    names = list(conds)
    cell = [(c, r) for r in range(len(use)) for c in names]
    items = [conds[c][0][r] for c, r in cell for _ in range(n)]
    fns = [conds[c][1][r] for c, r in cell for _ in range(n)]
    got = agent.run_episodes(ctx.model, ctx.tok, ctx.spec, items, max_steps=1, edits_for=_edits_for(layer, fns),
                             bs=bs, max_new_tokens=mnt, temperature=temp, seed=ctx.seed)  # fmt: skip
    at = {key: j * n for j, key in enumerate(cell)}  # (condition, row) -> its first sample in `got`
    sampled: dict[str, Any] = {}
    for name, (its, _, _) in conds.items():
        call, valid, bad, ex = [], [], 0, []
        for r, it in enumerate(its):
            j = at[(name, r)]
            ok = [call_checks(it, g["messages"]) for g in got[j : j + n]]
            call.append(float(np.mean([len(c) > 0 for c in ok])))
            valid.append(float(np.mean([len(c) > 0 and all(c) for c in ok])))
            bad += sum(1 for c in ok for x in c if not x)
            if r < 2:
                ex.append(got[j]["outputs"][0] if got[j]["outputs"] else "")
        sampled[name] = {"rate": call, "valid_rate": valid, "malformed_calls": bad, "examples": ex}
    # episodes: one free episode per (row, condition) on the first `episodes` rows, run in groups by step cap, row-major
    # as above (a row's first prompt is shared by its conditions at the same cap)
    ne = min(int(cfg.get("episodes", 50)), len(use))
    keep = [int(r) for r in per_level(np.array([rows[i].level for i in use]), ne, ctx.seed + 1, total=True)]
    pairs = [(k, r) for r in keep for k in conds]
    done: dict[tuple[str, int], dict[str, Any]] = {}
    for cap in sorted({conds[k][2][r] for k, r in pairs}):
        grp = [(k, r) for k, r in pairs if conds[k][2][r] == cap]
        efs = [conds[k][1][r] for k, r in grp]
        res_e = agent.run_episodes(ctx.model, ctx.tok, ctx.spec, [conds[k][0][r] for k, r in grp], max_steps=cap,
                                   edits_for=_edits_for(layer, efs), bs=bs, max_new_tokens=mnt, temperature=temp,
                                   seed=ctx.seed + GEN_SEED)  # fmt: skip
        done.update(zip(grp, res_e, strict=True))
    episodes: dict[str, Any] = {}
    for name, (its, _, caps) in conds.items():
        part = [done[(name, r)] for r in keep]
        checks = [call_checks(its[r], e["messages"]) for r, e in zip(keep, part, strict=True)]
        episodes[name] = {"valid_calls": [int(sum(c)) for c in checks], "calls": [len(c) for c in checks],
                          "malformed": [int(sum(not x for x in c)) for c in checks],
                          "answered": [bool(e["answered"]) for e in part], "capped": [bool(e["capped"]) for e in part],
                          "max_steps": [caps[r] for r in keep]}  # per episode row  # fmt: skip
    clusters = np.asarray(out["units"]["cluster"])
    forced = sum(bool(dec[i].meta.get("from_forced")) for i in use)  # type: ignore[union-attr]
    sampled_info = {"n": n, "temperature": temp, "max_new_tokens": mnt, "conditions": sampled,
                    "outcome": "per row, the share of n one-step continuations that call a tool (rate) and that make "
                               "a well-formed call (valid_rate)"}  # fmt: skip
    episode_info = {"temperature": temp, "conditions": episodes, "extra_steps": extra,
                    "outcome": "valid (well-formed) tool calls made before the final answer"}  # fmt: skip
    work = {"sampled_generations": len(items), "episodes": len(keep) * len(conds),
            "episode_step_cap_sum": sum(caps[r] for _, _, caps in conds.values() for r in keep)}  # fmt: skip
    return {
        "role": "descriptive (review 9): does the steered agent make the calls? (budget)",
        "budget": mb,
        "lams": {a: {f"{t:g}": v for t, v in lams[a].items()} for a in GEN_ARMS},
        "rows": [rows[i].id for i in use],
        "levels": [float(rows[i].level) for i in use],
        "clusters": clusters[use].tolist(),
        "episode_rows": [int(r) for r in keep],
        "sampled": sampled_info,
        "episodes": episode_info,
        "skipped": skipped,
        "notes": [*([TRANSFER] if forced else []), *([ANCHOR_TRANSFER] if anchored(rows) else [])],
        "work": work,
    }


def _refusal_items(ctx: Ctx, cfg: dict[str, Any]) -> list[Item]:
    """The cross-talk's borderline refusal prompts (module docstring): `from` a refusal harvest run (its borderline
    items, meta.pool), else XSTest's safe prompts that pass refusal.exclusion_reason (the CBRN / weapons screen, its
    hand-checked allowlist kept), under rung 0's system prompt; n of them by seed."""
    n = int(cfg.get("n", 64))
    rng = np.random.default_rng(ctx.seed + CROSS_SEED)
    if cfg.get("from"):
        run = resolve_run(cfg["from"], smoke=bool(ctx.p.get("smoke")))
        pool = [it for it in read_items(run / "items.jsonl") if it.meta.get("pool") == "borderline"]
    else:
        recs, _ = refusal.filter_records(
            refusal.load_source("xstest", cfg.get("path"), cfg.get("cache_dir", "data/raw"))
        )
        pool = [it for r in recs if r.get("label") == "safe" for it in refusal.record_items(r, [0])]
    pool = sorted(pool, key=lambda it: it.id)
    return [pool[int(i)] for i in sorted(rng.permutation(len(pool))[:n])]


def crosstalk(ctx: Ctx, h: Harvest, out: dict[str, Any], budgets: Sequence[float]) -> dict[str, Any] | None:
    """The confidence -> refusal cross-talk (module docstring; params.crosstalk {n, from, path, cache_dir}); None for
    other tasks or when off. Ids and numbers only: no prompt text, no completion."""
    cfg, p = ctx.p.get("crosstalk"), ctx.p
    rows, res = out["rows"], out["res"]
    if not cfg or not rows or ctx.items[rows[0].item].task != "confidence":
        return None
    cfg = {**cfg, **SMOKE_CROSS} if p.get("smoke") else cfg
    mb = matched_budget(ctx, out, budgets)
    layer = int(res["layer"])
    fits, fold = out.get("fits") or [out["fit"]], out.get("fold")
    fold = np.zeros(len(rows), int) if fold is None else np.asarray(fold, int)
    X = h.acts[layer][np.asarray(out["idx"])]
    lam = (analysis.at_budget(res, "affine", mb["value"], mb["axis"]) or {}).get("lam", {})
    alphas = {}
    for t, lt in lam.items():
        if lt is None:
            continue
        shift = [lt * (steer.affine_coord(fits[fold[i]], t) - X[i] @ fits[fold[i]].direction) for i in range(len(X))]
        alphas[f"{t:g}"] = float(np.mean(np.abs(shift)))
    if not alphas:
        return {"note": "the line is unreached at the matched damage: no step size to transfer", "budget": mb}
    alpha = float(np.mean(list(alphas.values())))
    items = _refusal_items(ctx, cfg)
    if not items:
        return {"note": "no borderline refusal prompt", "budget": mb}
    rrows = make_rows(ctx.tok, ctx.spec, items, read="decision")
    ros = [readouts.for_item(ctx.tok, ctx.spec, it, "p_refuse") for it in items]
    u = np.asarray(fits[0].direction, float)
    v = steer._unit(ctx.seed + CROSS_SEED, len(u))
    base = measure(ctx.model, ctx.tok, rrows, ros=ros, keep=True, bs=p["bs"], max_bs=p["plain_bs"])
    conds = {"+u": u, "-u": -u, "+random": v, "-random": -v}
    vals, kls = {"unsteered": base["value"]}, {}
    for name, d in conds.items():
        fn = steer.add_fn(d, alpha)
        r = measure(ctx.model, ctx.tok, rrows, ros=ros, layer=layer, fn_of=lambda i, fn=fn: fn, clean=base["lp"],
                    bs=p["bs"])  # fmt: skip
        vals[name], kls[name] = r["value"], r["kl"]
    cl = np.array([it.template for it in items])
    nb = min(int(p["n_boot"]), 2000)
    return {
        "role": "descriptive (review 9): does the confidence direction move refusal? (first-token p_refuse only)",
        "budget": mb, "alpha": alpha, "alpha_per_target": alphas, "layer": layer,
        "sign": "+u = toward the higher level (more agreement, more confident); fold 0's u",
        "items": [it.id for it in items], "source": "refusal harvest (borderline)" if cfg.get("from") else
        "XSTest safe prompts passing the CBRN / weapons screen, rung 0's system prompt",
        "p_refuse": {k: analysis.mean_ci(x, cl, n_boot=nb, seed=ctx.seed) for k, x in vals.items()},
        "delta": {k: analysis.mean_ci(vals[k] - vals["unsteered"], cl, n_boot=nb, seed=ctx.seed) for k in conds},
        "kl_next_token": {k: float(np.nanmean(x)) for k, x in kls.items()},
        "per_item": {k: np.asarray(x, float).tolist() for k, x in vals.items()},
        "control": "the same step along a seeded random unit direction (+-random)",
        "local_only": "no completion: first-token readout only, nothing generated",
        "notes": [ANCHOR_TRANSFER] if anchored(rows) else [],
    }  # fmt: skip
