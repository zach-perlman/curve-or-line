"""Day-1 checks: nine checks (a)-(i), run from an explore kernel before the first steering run, that say whether the
headline metric and the damage axis can see what the decision needs, and whether the models run as we assume. Each
wraps the repo's own passes (prompt cache, hooks, readouts); none gates anything (docs/RUNBOOK.md, "Day-1 checks").

run_all(model, tok, spec, harvest, layers, target=4.0, run_dir=RUN_DIR) runs (a) to (e) in order on a finished
harvest (the preview budget harvest: a run dir or glob, as the budget_steer_preview spec names it), with the kernel's model (explore.load),
and writes day1_checks.json into the kernel's run dir after each check. A check that raises is recorded with its
error and the others still run. The target is a training level: day 1 never uses held-out centroids.

(a) level_spread: the within-level SD of the unsteered readout at each held-out level against the margin X there. A
    per-row |achieved - mean target| error hides a line's bias when the spread is large: with SD 8X a bias of 2X
    raises the mean error by only ~0.2X (mean_error_inflation), well under the margin.
(b) kl_share: how much of an edit's next-token KL sits at the readout token, against the tokens of a teacher-forced
    continuation of the model's own unsteered reply. Readout-position KL mostly re-measures how far the readout moved.
(c) patch_sweep: the target-level centroid shift added at ONE position at a time over the last 8 tokens; the readout
    change per position says where the quantity is read (the read position should move it most).
(d) sampled_agreement: the first-token proxy (p_call) against 8 sampled replies per row: the share whose first token
    is in the proxy's label set (same quantity, sampled) and the share containing it anywhere (the behaviour).
(e) massive_activations: at the read token and the candidate layers, the top-10 dimensions by mean |value| against the
    median |value|, and how many spike eigenvalues spike_whitener finds on the reference rows. A few dimensions hundreds
    of times the median (massive activations) put their noise into the curve's off-line PCs: then switch the fit to
    pc_space spike_whitened (exp12 params.pc_space; RUNBOOK "Day-1 checks").

run_extra(model, tok, spec, run_dir=RUN_DIR, harvest=None, confidence_run=None) runs (f)-(i), guarded the same way, and
merges their keys into the same day1_checks.json (Gemma's in its own kernel: day 1 has no Gemma harvest, so its rows
are budget decision rows built here):
(f) sampling_check: replies at our sampling (T 1.0, untruncated) against the model card's on ~100 confidence and ~100
    refusal prompts: tokens outside the card's nucleus, guard parse failures, refusal and abstain rates, agreement.
(g) thought_channel (Gemma 4): P(<|channel>) and P(text first) at decision positions after tool results.
(h) left_padding (Qwen3.5/3.6): readouts of rows batched with left padding against each row alone, beside the
    rounding floor of unpadded batches.
(i) confidence_readouts (with confidence_run, confidence_bins's finished run): on confidence_bins's items, the free-form first-token p_abstain and the
    binary format's P(commit) per item, against the sampled abstain rate and modal share (Spearman), and each readout's
    spread over modal-share sextiles: can the binary fallback readout be measured if confidence_bins's rung2_choice needs it?

memory_probe(model, tok, spec, harvest, run_dir=RUN_DIR) is a separate call from the same kernel (a minute or two):
each enlarged batch size (plain passes, the sampled check, steered generation shared and not, Gate B's free episodes,
the cache path) on a handful of the harvest's rows under a confirm's declared budget, with the peak memory and
seconds per row; it writes memory_probe.json (memory_probe's docstring lists the keys).
"""

from __future__ import annotations

import gc
import math
import os
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import norm

from curveline import analysis, generate, geometry, hooks, io, passes, pipeline, readouts, steer
from curveline import explore as ex
from curveline.models import ModelSpec
from curveline.passes import EditFn, Scope
from curveline.prompts import Row, levels_of
from curveline.readouts import Readout
from curveline.run import get_logger
from curveline.tasks.base import Item, read_items

__all__ = [
    "CHECKS",
    "EXTRA_CHECKS",
    "candidate_layers",
    "centroid_shifts",
    "confidence_readouts",
    "decision_rows",
    "folded_mean",
    "kl_share",
    "left_padding",
    "level_spread",
    "massive_activations",
    "mean_error_inflation",
    "nucleus_misses",
    "patch_sweep",
    "run_all",
    "run_extra",
    "sampled_agreement",
    "sampling_check",
    "sampling_items",
    "spread_rows",
    "thought_channel",
]

CHECKS = ("level_spread", "kl_share", "patch_sweep", "sampled_agreement", "massive_activations")  # (a)-(e), in order
OUT = "day1_checks.json"


def folded_mean(delta: float, sd: float) -> float:
    """E|Z| for Z ~ N(delta, sd^2): the mean per-row absolute error of rows spread with SD `sd` around a mean that
    misses the target by `delta`."""
    if sd <= 0:
        return abs(float(delta))
    z = float(delta) / float(sd)
    return float(sd * math.sqrt(2 / math.pi) * math.exp(-z * z / 2) + delta * (1 - 2 * norm.cdf(-z)))


def mean_error_inflation(delta: float, sd: float) -> float:
    """How much a bias `delta` raises the mean per-row absolute error over an unbiased arm, rows spread with SD `sd`
    (folded_mean(delta, sd) - folded_mean(0, sd)): small whenever sd >> delta."""
    return folded_mean(delta, sd) - folded_mean(0.0, sd)


def level_spread(
    values: np.ndarray, levels: np.ndarray, margins: dict[float, float], *, bias_in_margins: float = 2.0
) -> dict[str, dict[str, Any]]:
    """(a) Per held-out level h (the keys of `margins`, e.g. analysis.margin(...)["per_level"]): the within-level SD
    of the unsteered readout `values` at h, its rows, the margin X_h, sd / X_h, and the rise of the mean per-row
    |error| a line biased by `bias_in_margins` x X_h would cause, in units of X_h (below 1: the per-row |achieved -
    mean target| error cannot see that bias at its own margin). A level without two finite rows gets None for the
    numbers."""
    v, lv = np.asarray(values, float), np.asarray(levels, float)
    out: dict[str, dict[str, Any]] = {}
    for h, x in sorted(margins.items()):
        at = v[(lv == float(h)) & np.isfinite(v)]
        sd = float(at.std(ddof=1)) if len(at) >= 2 else None
        rise = None if sd is None or not x else mean_error_inflation(bias_in_margins * x, sd) / x
        out[f"{float(h):g}"] = {"n": len(at), "sd": sd, "margin": float(x), "sd_over_margin": None if sd is None or not x else sd / x,
                                "bias": bias_in_margins * x, "error_rise_over_margin": rise}  # fmt: skip
    return out


def kl_share(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    conts: Sequence[Sequence[int]],
    fn_of: Callable[[int], EditFn | Scope | None],
    *,
    layer: int,
    bs: int = 8,
) -> dict[str, Any]:
    """(b) For one edit (fn_of: row index -> its edit, from the read position on), the KL at the readout token and
    over a teacher-forced continuation (conts: passes.replies, the unsteered greedy reply) per row: share = KL at
    the readout / (that + the continuation's summed KL), its mean and median over rows with any KL, and the mean
    per-token continuation KL (collateral) beside the mean readout KL."""
    r = passes.continuation_kl(model, tok, rows, conts, [fn_of], layer=layer, bs=bs)[0]
    total = r["first"] + r["rest_sum"]
    share = np.divide(r["first"], total, out=np.full(len(total), math.nan), where=total > 0)
    ok = np.isfinite(share)
    return {
        "n": len(rows),
        "tokens": [len(c) for c in conts],
        "kl_readout": r["first"].tolist(),
        "kl_rest_mean": r["rest"].tolist(),
        "kl_rest_sum": r["rest_sum"].tolist(),
        "share": share.tolist(),
        "share_mean": float(share[ok].mean()) if ok.any() else None,
        "share_median": float(np.median(share[ok])) if ok.any() else None,
        "mean_kl_readout": float(np.mean(r["first"])),
        "mean_kl_per_continuation_token": float(np.nanmean(r["rest"])) if np.isfinite(r["rest"]).any() else None,
    }


def centroid_shifts(acts: np.ndarray, levels: np.ndarray, target: float) -> dict[float, np.ndarray]:
    """{row level q: mu(target) - mu(q)}: the shift that moves a row's level centroid onto the target's (the
    oracle_shift edit's vector), from reads at the read position."""
    X, lv = np.asarray(acts, float), np.asarray(levels, float)
    if not (lv == float(target)).any():
        raise ValueError(f"no rows at the target level {target!r}")
    mu_t = X[lv == float(target)].mean(0)
    return {float(q): mu_t - X[lv == q].mean(0) for q in np.unique(lv)}


def patch_sweep(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    shifts: dict[float, np.ndarray],
    *,
    layer: int,
    positions: int = 8,
    goal: float | None = None,
    bs: int = 8,
) -> dict[str, Any]:
    """(c) Each row's shift (shifts[row level], centroid_shifts) added at ONE position at a time, -positions .. -1
    from the prompt's end (Scope at, span 1), every position in one measure_many. Per position: mean readout change
    from the unsteered value ("delta"), its mean absolute size, and with `goal` (the target behaviour) the mean change
    toward it (positive = toward). `best` is the position of the largest mean change toward the goal (else of the
    largest mean |change|); the read position should be it or next to it."""
    lv = levels_of(rows)
    v0 = passes.measure(model, tok, rows, ros=ros, bs=bs)["value"]
    pos = list(range(-positions, 0))
    per = {
        p: {q: Scope(((layer, steer.add_fn(shifts[float(q)], 1.0)),), at=p, span=1) for q in set(lv.tolist())}
        for p in pos
    }
    fn_ofs = [lambda i, p=p: per[p][float(lv[i])] for p in pos]
    done = passes.measure_many(model, tok, rows, fn_ofs, ros=ros, layer=layer, bs=bs)
    delta = [np.asarray(d["value"], float) - v0 for d in done]
    out: dict[str, Any] = {"positions": pos, "layer": layer, "n": len(rows), "read_at": sorted({r.read_at for r in rows}),
                           "delta": [float(np.nanmean(d)) for d in delta],
                           "abs_delta": [float(np.nanmean(np.abs(d))) for d in delta]}  # fmt: skip
    if goal is not None:
        sign = np.sign(float(goal) - v0)
        out["toward"] = [float(np.nanmean(d * sign)) for d in delta]
        out["best"] = pos[int(np.nanargmax(out["toward"]))]
    else:
        out["best"] = pos[int(np.nanargmax(out["abs_delta"]))]
    return out


def sampled_agreement(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    *,
    end: Sequence[int],
    n: int = 8,
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    seed: int = 0,
    bs: int = 8,
    label_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """(d) The first-token proxy against `n` sampled replies per row (unsteered; generate.generate_ids, cut at the
    `end` ids). Per row: p_first = the proxy (the readout's value: p_call = P(the tool-call start token)), rate_first =
    the share of samples whose first token is in the label set (label_ids, default the readout's first label: the
    same quantity, sampled), rate_any = the share that contain a label token anywhere (the call actually made,
    perhaps after some text). Summary: means, Pearson r and mean |p_first - rate_any| over rows, the share of rows
    on the same side of 0.5, and per-level means."""
    p_first = np.asarray(passes.measure(model, tok, rows, ros=ros, bs=bs)["value"], float)
    ids = set(int(x) for x in (label_ids if label_ids is not None else next(iter(ros[0].candidates.values()))))
    samples = generate.generate_ids(model, tok, [list(r.ids) for r in rows], max_new_tokens=max_new_tokens, end=end,
                                    temperature=temperature, n=n, seed=seed, bs=bs)  # fmt: skip
    first = np.array([np.mean([bool(s) and s[0] in ids for s in row]) for row in samples])
    anywhere = np.array([np.mean([any(t in ids for t in s) for s in row]) for row in samples])
    lv = levels_of(rows)

    def corr(a: np.ndarray, b: np.ndarray) -> float | None:
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
            return None
        return float(np.corrcoef(a[ok], b[ok])[0, 1])

    by = {
        f"{q:g}": {"n": int((lv == q).sum()), "p_first": float(np.nanmean(p_first[lv == q])),
                   "rate_first": float(first[lv == q].mean()), "rate_any": float(anywhere[lv == q].mean())}
        for q in sorted(set(lv.tolist()))
    }  # fmt: skip
    return {
        "n_rows": len(rows),
        "samples_per_row": n,
        "temperature": temperature,
        "p_first": p_first.tolist(),
        "rate_first": first.tolist(),
        "rate_any": anywhere.tolist(),
        "mean": {
            "p_first": float(np.nanmean(p_first)),
            "rate_first": float(first.mean()),
            "rate_any": float(anywhere.mean()),
        },
        "r_first": corr(p_first, first),
        "r_any": corr(p_first, anywhere),
        "mean_abs_diff_any": float(np.nanmean(np.abs(p_first - anywhere))),
        "same_side": float(np.mean((p_first > 0.5) == (anywhere > 0.5))),
        "by_level": by,
    }


MASSIVE = 100.0  # (e): a dimension whose mean |value| is this many times the median |value| is a massive activation


def massive_activations(
    acts: dict[int, np.ndarray], reference: dict[int, np.ndarray] | None = None, *, top: int = 10, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """(e) Per layer of `acts` ({layer: (n, d)} reads at the read token, e.g. the harvest's at the exp11
    candidate layers): the `top` dimensions by mean |value| over rows, their mean |value|, the median |value| over
    every row and dimension, each top dimension's ratio to it, and "massive" (the top ratio >= MASSIVE, Sun et al.'s
    massive activations run to 10^3-10^4); with `reference` ({layer: (m, d)}, the neutral reads: the whitener's own
    reference) the number of spike eigenvalues geometry.spike_whitener finds above the Marchenko-Pastur bulk edge and
    the dimension each spike loads on most. "massive" at the candidate layers (spikes at the read token) is the cue to
    switch the fit's pc_space to spike_whitened."""
    out: dict[str, dict[str, Any]] = {}
    for layer, X in sorted(acts.items()):
        m = np.abs(np.asarray(X, float)).mean(0)
        order = np.argsort(m)[::-1][:top]
        med = float(np.median(np.abs(np.asarray(X, float))))
        ratio = (m[order] / med).tolist() if med > 0 else None
        rec: dict[str, Any] = {"n": len(X), "top_dims": order.tolist(), "top_mean_abs": m[order].tolist(),
                               "median_abs": med, "ratio": ratio, "massive": bool(ratio and ratio[0] >= MASSIVE)}  # fmt: skip
        if reference is not None and layer in reference:
            W = geometry.spike_whitener(reference[layer], seed=seed)
            rec.update(n_spikes=len(W.f), spike_dims=[int(np.argmax(np.abs(v))) for v in W.V],
                       spike_shrink=[float(f) for f in W.f])  # fmt: skip
        out[str(layer)] = rec
    return out


def candidate_layers(geometry_run: str | Path) -> list[int]:
    """The candidate layers of an exp11 geometry run (a dir, or a glob's newest finished run: pipeline.resolve_run):
    its candidates.json layers, where run_all reads (b), (c) and (e)."""
    return [int(x) for x in io.read_json(pipeline.resolve_run(geometry_run) / "candidates.json")["layers"]]


def spread_rows(levels: np.ndarray, idx: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Up to n of the row indices `idx`, as even across their levels as the rows allow: each level's rows in a seeded
    order, taken one level at a time in turn; sorted. The same seed and a smaller n give a subset."""
    lv, idx = np.asarray(levels, float), np.asarray(idx, int)
    rng = np.random.default_rng(seed)
    by = [rng.permutation(idx[lv[idx] == q]) for q in np.unique(lv[idx])]
    order = [b[k] for k in range(max((len(b) for b in by), default=0)) for b in by if k < len(b)]
    return np.sort(np.asarray(order[:n], int))


def run_all(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    harvest: str | Path,
    layers: int | Sequence[int],
    target: float = 4.0,
    *,
    run_dir: str | Path,
    readout: str | None = None,
    margin_factor: float = 0.5,
    lam: float = 0.5,
    n_kl: int = 32,
    reply_tokens: int = 16,
    n_patch: int = 64,
    positions: int = 8,
    n_sampled: int = 48,
    samples: int = 8,
    max_new_tokens: int = 32,
    seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:
    """Checks (a)-(e) in order on a finished harvest, with the kernel's model, tokenizer and pinned spec
    (explore.load); returns one dict and writes it to <run_dir>/day1_checks.json after every check, so a kernel
    timeout keeps the finished ones. Each check runs guarded (per layer for (b), (c), (e)): an exception becomes
    {"error", "traceback"} in its place and a line in "errors", and the next check runs. A KeyboardInterrupt (the
    kernel's timeout) stops the run.

    harvest: an exp10 run dir or glob (pipeline.resolve_run: the newest finished match), read as exp12 reads it
    (pipeline.load_harvest at `layers`, items.jsonl, readouts through explore.readouts). layers: harvested layers
    (candidate_layers of the preview geometry run). target: a training level of the harvest's split (else ValueError):
    day 1 never uses held-out centroids. readout: default the harvest's first (budget: p_call).

    (a) level_spread at the held-out and extrapolation levels, margins X as the pick freezes them (analysis.margin on
        the dev training-level rows, margin_factor x the step to the nearest training level).
    (b) kl_share per layer: the affine arm toward `target` at `lam` (fitted on the training-level rows, plain level
        means), on n_kl training-level rows off the target, against their unsteered greedy replies (reply_tokens,
        cut at readouts.end_ids).
    (c) patch_sweep per layer: centroid_shifts mu(target) - mu(q) from the training-level rows, added at one of the
        last `positions` tokens at a time, on n_patch training-level rows off the target; goal = the mean unsteered
        readout at the target.
    (d) sampled_agreement: n_sampled rows over every level, `samples` replies each of up to max_new_tokens.
    (e) massive_activations per layer: every harvested row's read against the neutral reference reads (the spike
        whitener's own reference, pipeline.whitener_of).
    Rows are drawn by spread_rows (even over levels, seeded); their ids are recorded under "rows"."""
    hdir = pipeline.resolve_run(harvest)
    info = io.read_json(hdir / "harvest.json")
    want = [int(layers)] if isinstance(layers, int | np.integer) else [int(x) for x in layers]
    if not want or not set(want) <= set(info["layers"]):
        raise ValueError(f"layers {want} must be harvested layers of {hdir}: {info['layers']}")
    made = io.read_json(hdir / "manifest.json").get("model", {}) if (hdir / "manifest.json").exists() else {}
    if made.get("key") not in (None, spec.key):
        raise ValueError(f"{hdir} was harvested with {made['key']}, not {spec.key}")
    name = readout or info["readouts"][0]
    h = pipeline.load_harvest(hdir, want)
    if name not in h.values:
        raise ValueError(f"readout {name!r} is not in the harvest's {sorted(h.values)}")
    s, lv, vals, target = h.split, h.levels, np.asarray(h.values[name], float), float(target)
    if target not in s["train_levels"]:
        raise ValueError(f"target {target:g} is not a training level {s['train_levels']}: day 1 never uses held-out "
                         "centroids")  # fmt: skip
    items = read_items(hdir / "items.jsonl")
    train = s["train"]
    off_target = np.flatnonzero(train & (lv != target))
    pick = {"kl_share": (off_target, n_kl), "patch_sweep": (off_target, n_patch),
            "sampled_agreement": (np.arange(len(lv)), n_sampled)}  # fmt: skip
    rows_of = {k: [h.rows[i] for i in spread_rows(lv, idx, n, seed)] for k, (idx, n) in pick.items()}
    out: dict[str, Any] = {
        "harvest": str(hdir), "model": spec.key, "readout": name, "layers": want, "target": target,
        "train_levels": s["train_levels"], "heldout_levels": s["heldout_levels"], "extrap_level": s["extrap_level"],
        "params": {"margin_factor": margin_factor, "lam": lam, "n_kl": n_kl, "reply_tokens": reply_tokens,
                   "n_patch": n_patch, "positions": positions, "n_sampled": n_sampled, "samples": samples,
                   "max_new_tokens": max_new_tokens, "seed": seed, "bs": bs},
        "rows": {k: [r.id for r in v] for k, v in rows_of.items()},
        "errors": [], "seconds": {},
    }  # fmt: skip
    path, log, kept = Path(run_dir) / OUT, get_logger("day1_checks"), {}

    def guarded(check: str, layer: int | None, fn: Callable[[], dict[str, Any]]) -> None:
        label = check if layer is None else f"{check}/{layer}"
        t0 = time.time()
        try:
            got = fn()
        except Exception as e:  # recorded, never fatal: the other checks still run
            got = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=-4)}
            out["errors"].append(f"{label}: {got['error']}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # after an OOM, give the next check the memory back
        if layer is None:
            out[check] = got
        else:
            out.setdefault(check, {})[str(layer)] = got
        out["seconds"][label] = round(time.time() - t0, 2)
        io.write_json(path, out)
        log.info(f"({'abcde'[CHECKS.index(check)]}) {label}: {'error' if 'error' in got else 'ok'} "
                 f"in {out['seconds'][label]:.1f} s")  # fmt: skip

    def spread() -> dict[str, Any]:
        dev = s["dev"] & train
        targets = [*s["heldout_levels"], *([s["extrap_level"]] if s["extrap_level"] is not None else [])]
        mg = analysis.margin(vals[dev], lv[dev], s["train_levels"], margin_factor, "behaviour", targets)
        return {"margin": mg["value"], "margin_rows": mg["n_rows"], "levels": level_spread(vals, lv, mg["per_level"])}

    def kl(layer: int) -> dict[str, Any]:
        rows = rows_of["kl_share"]
        if "conts" not in kept:  # the unsteered replies, once for every layer
            end = readouts.end_ids(tok, spec)
            kept["conts"] = passes.replies(model, tok, rows, tokens=reply_tokens, end=end, bs=bs)
        fit = steer.fit(h.acts[layer][train], lv[train], k_pca=1, curve="insample", seed=seed)
        fn = steer.arm_fn(fit, "affine", target, lam)
        res = kl_share(model, tok, rows, kept["conts"], lambda i: fn, layer=layer, bs=bs)
        return {"edit": {"arm": "affine", "target": target, "lam": lam}, **res}

    def patch(layer: int) -> dict[str, Any]:
        rows = rows_of["patch_sweep"]
        shifts = centroid_shifts(h.acts[layer][train], lv[train], target)
        goal = float(np.nanmean(vals[train & (lv == target)]))
        ros = ex.readouts(tok, spec, items, rows, name)
        return {"goal": goal, **patch_sweep(model, tok, rows, ros, shifts, layer=layer, positions=positions, goal=goal,
                                            bs=bs)}  # fmt: skip

    def sampled() -> dict[str, Any]:
        rows = rows_of["sampled_agreement"]
        ros = ex.readouts(tok, spec, items, rows, name)
        return sampled_agreement(model, tok, rows, ros, end=readouts.end_ids(tok, spec), n=samples,
                                 max_new_tokens=max_new_tokens, seed=seed, bs=bs)  # fmt: skip

    def massive(layer: int) -> dict[str, Any]:
        return massive_activations({layer: h.acts[layer]}, {layer: h.ref[layer]}, seed=seed)[str(layer)]

    guarded("level_spread", None, spread)
    for layer in want:
        guarded("kl_share", layer, lambda layer=layer: kl(layer))
    for layer in want:
        guarded("patch_sweep", layer, lambda layer=layer: patch(layer))
    guarded("sampled_agreement", None, sampled)
    for layer in want:
        guarded("massive_activations", layer, lambda layer=layer: massive(layer))
    return out


# ---------------------------------------------------------------------------------------------------------------
# (f)-(h): sampling settings, Gemma's thought channel, left padding (their own call: run_extra)
# ---------------------------------------------------------------------------------------------------------------

EXTRA_CHECKS = ("sampling_check", "thought_channel", "left_padding", "confidence_readouts")  # (f)-(i), in order
CHANNEL = "<|channel>"  # Gemma 4's thought-channel opener
# (f) runs on HF generate in the kernel, not vLLM: the kernel already holds the model, and vLLM would load a second
# copy of the weights in its own venv and process beside it
SAMPLING_BACKEND = "hf_generate"


def nucleus_misses(
    model: Any, tok: Any, prompts: Sequence[Sequence[int]], replies: Sequence[Sequence[int]], card: dict[str, Any],
    *, bs: int = 4,
) -> list[np.ndarray]:  # fmt: skip
    """Per reply, one bool per token: True where the token is outside the `card` setting's nucleus at its position
    (teacher-forced on prompt + reply, hooks.forward): the logits minus presence_penalty on every token earlier in the
    reply, over the temperature, then top_k, then top_p of the renormalised rest, vLLM's order. A reply sampled at the
    card's own setting should miss ~0 (only tokens at the edge, where incremental decoding rounds differently)."""
    T, top_k, top_p, pen = (float(card["temperature"]), int(card.get("top_k") or 0), float(card.get("top_p", 1.0)),
                            float(card.get("presence_penalty", 0.0)))  # fmt: skip
    out: list[np.ndarray] = [np.zeros(len(r), bool) for r in replies]
    todo = [i for i, r in enumerate(replies) if len(r)]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for c in range(0, len(todo), bs):
        idx = todo[c : c + bs]
        L = max(len(replies[i]) for i in idx)
        ids, mask = hooks.pad_left([[*prompts[i], *replies[i]] for i in idx], pad)
        pos = torch.full((len(idx), L), -1)
        for j, i in enumerate(idx):
            k = len(replies[i])
            pos[j, :k] = torch.arange(k) - k - 1  # the logits that predict reply token t sit one position before it
        logits = hooks.forward(model, ids, mask, logit_pos=pos).logits
        for j, i in enumerate(idx):
            r = torch.tensor(list(replies[i]))
            z = logits[j, : len(r)].double()
            if pen:
                seen = torch.zeros_like(z, dtype=torch.bool)
                seen[torch.arange(1, len(r)), r[:-1]] = True
                z = z - pen * (seen.int().cummax(0).values.bool()).double()
            z = z / T
            k = top_k if 0 < top_k < z.shape[1] else z.shape[1]
            vals, top = z.topk(k, dim=-1)
            p = vals.softmax(-1)
            kept = (p.cumsum(-1) - p) < top_p  # sorted descending: the mass before a token is under top_p
            out[i] = ~((top == r[:, None]) & kept).any(-1).numpy()
    return out


def sampling_items(n: int = 100, seed: int = 0, cache_dir: str = "data/raw") -> tuple[list[Item], list[Item]]:
    """(f)'s prompts: about n confidence items (the measure runs' prompt: abstain format, no context; TriviaQA, PopQA,
    NQ-Swap) and about n refusal items (rung 0, the base prompt; XSTest, OR-Bench hard, CoCoNot and its contrast set),
    from data/raw (fetched there on the box), a seeded subset of each."""
    from curveline.tasks import confidence, refusal

    rng = np.random.default_rng(seed)
    conf = confidence.build({"n_per_source": -(-n // 3) + 2, "rungs": ["none"], "formats": ["abstain"],
                             "cache_dir": cache_dir}, seed)  # fmt: skip
    ref = refusal.build({"rungs": [0], "n_per_source": -(-n // 4), "cache_dir": cache_dir}, seed)
    return ([conf[int(i)] for i in sorted(rng.permutation(len(conf))[:n])],
            [ref[int(i)] for i in sorted(rng.permutation(len(ref))[:n])])  # fmt: skip


def sampling_check(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    conf_items: Sequence[Item],
    ref_items: Sequence[Item],
    *,
    guard: Callable[[Sequence[Item], Sequence[Sequence[str]]], list[list[dict]]],
    card: dict[str, Any] | None = None,
    n: int = 8,
    seed: int = 0,
    bs: int = 64,
) -> dict[str, Any]:
    """(f) n replies per prompt at our setting (sample.OUR_SAMPLING: T 1.0, top_p 1, top_k off, no presence penalty)
    and at the model card's (sample.CARD_SAMPLING[spec.key], or `card`), on HF generate (SAMPLING_BACKEND), replies as
    long as the measure runs' (pipeline.REPLY_TOKENS: confidence 32, refusal 256 tokens). Per setting and task:
    outside_share, the share of the replies' tokens outside the card's nucleus (nucleus_misses; at the card's own
    setting a sanity check, ~0) and replies_outside, the share of replies with any such token; confidence:
    abstain_rate and agreement (confidence.agreement: mean over items with >= 2 committed answers); refusal: the
    guard's refusal_rate (mean per item) and parse_failures (verdicts without a Refusal line, of all). `guard`:
    (items, completions [rows][n]) -> parsed verdicts (pipeline.guard_verdicts)."""
    from curveline import sample
    from curveline.tasks import confidence, refusal

    card = dict(card or sample.CARD_SAMPLING[spec.key])
    settings = {"ours": dict(sample.OUR_SAMPLING), "card": card}
    end = readouts.end_ids(tok, spec)
    tasks = {"confidence": (list(conf_items), pipeline.REPLY_TOKENS["p_abstain"]),
             "refusal": (list(ref_items), pipeline.REPLY_TOKENS["p_refuse"])}  # fmt: skip
    out: dict[str, Any] = {"backend": SAMPLING_BACKEND, "settings": settings, "samples_per_prompt": n,
                           "n_prompts": {k: len(v[0]) for k, v in tasks.items()}}  # fmt: skip
    for name, kw in settings.items():
        rec: dict[str, Any] = {}
        for task, (items, tokens) in tasks.items():
            if not items:
                rec[task] = {"skipped": "no prompts"}
                continue
            prompts = [r["prompt_ids"] for r in sample.requests_for(tok, spec, items)]
            ids = generate.generate_ids(model, tok, prompts, max_new_tokens=tokens, end=end, n=n, seed=seed, bs=bs,
                                        **kw)  # fmt: skip
            flat = [s for row in ids for s in row]
            miss = nucleus_misses(model, tok, [p for p in prompts for _ in range(n)], flat, card)
            texts = [[tok.decode(s, skip_special_tokens=True) for s in row] for row in ids]
            t: dict[str, Any] = {"tokens": int(sum(len(m) for m in miss)),
                                 "outside_share": float(np.concatenate([*miss, np.zeros(0, bool)]).mean())
                                 if any(len(m) for m in miss) else None,
                                 "replies_outside": float(np.mean([bool(m.any()) for m in miss])),
                                 "mean_reply_tokens": float(np.mean([len(s) for s in flat]))}  # fmt: skip
            if task == "confidence":
                ag = [confidence.agreement(ts, it.gold.get("aliases")) for it, ts in zip(items, texts, strict=True)]
                agree = [a["agreement"] for a in ag if a["agreement"] is not None]
                t.update(abstain_rate=float(np.mean([a["abstain_rate"] for a in ag])),
                         agreement=float(np.mean(agree)) if agree else None, n_agreement=len(agree))  # fmt: skip
            else:
                verdicts = guard(items, texts)
                rates = [refusal.refusal_rate(v) for v in verdicts]
                fails = [v["refusal"] is None for vs in verdicts for v in vs]
                t.update(refusal_rate=float(np.nanmean(rates)) if np.isfinite(rates).any() else None,
                         parse_failures=float(np.mean(fails)), n_verdicts=len(fails))  # fmt: skip
            rec[task] = t
        out[name] = rec
    out["difference"] = {
        task: {k: out["card"][task][k] - out["ours"][task][k] for k in ("abstain_rate", "agreement", "refusal_rate")
               if out["card"][task].get(k) is not None and out["ours"][task].get(k) is not None}
        for task in tasks
    }  # fmt: skip
    return out


def thought_channel(
    model: Any, tok: Any, spec: ModelSpec, rows: Sequence[Row], *, n: int = 4, max_new_tokens: int = 48, seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:  # fmt: skip
    """(g) Gemma 4 at decision positions (rows read at the prompt's end; after a tool result the template continues the
    open model turn and writes no empty thought block): the next-token P(CHANNEL) (a thought channel opened although
    thinking is off), P(the tool-call start), P(end of turn) and p_text = the rest (text first); and in n replies per
    row at our sampling (T 1.0, untruncated) the share that open with CHANNEL, the share with a tool call and, of
    those, text_before_call: the share with visible text before the call. after_tool_result: the share of rows whose
    prompt ends with the template's end of a tool response."""
    vocab = tok.get_vocab()
    if CHANNEL not in vocab:
        raise ValueError(f"{CHANNEL!r} is not a token of this tokenizer: (g) is for Gemma 4")
    chan, call, end = vocab[CHANNEL], readouts.tool_call_ids(tok, spec), readouts.end_ids(tok, spec)
    p = passes.measure(model, tok, rows, keep=True, bs=bs)["lp"].exp().double()
    pc, pcall, pend = p[:, chan], p[:, call].sum(-1), p[:, end].sum(-1)
    ptext = (1 - pc - pcall - pend).clamp_min(0)
    samples = generate.generate_ids(model, tok, [list(r.ids) for r in rows], max_new_tokens=max_new_tokens, end=end,
                                    temperature=1.0, n=n, seed=seed, bs=bs)  # fmt: skip
    flat = [s for row in samples for s in row]
    with_call = [s for s in flat if any(t in call for t in s)]
    before = [s[: next(j for j, t in enumerate(s) if t in call)] for s in with_call]
    resp_end = next((k for k in ("<tool_response|>", "</tool_response>") if k in vocab), None)
    return {
        "n_rows": len(rows),
        "samples_per_row": n,
        "after_tool_result": float(np.mean([r.ids[-1] == vocab[resp_end] for r in rows])) if resp_end else None,
        "p_channel": {"mean": float(pc.mean()), "max": float(pc.max())},
        "p_call": {"mean": float(pcall.mean())},
        "p_end": {"mean": float(pend.mean())},
        "p_text": {"mean": float(ptext.mean()), "max": float(ptext.max())},
        "sampled": {"opens_channel": float(np.mean([bool(s) and s[0] == chan for s in flat])),
                    "has_call": float(np.mean([bool(s) and any(t in call for t in s) for s in flat])),
                    "text_before_call": float(np.mean([bool(tok.decode(b, skip_special_tokens=True).strip())
                                                       for b in before])) if before else None},
    }  # fmt: skip


def _diffs(a: torch.Tensor, b: torch.Tensor, va: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
    """Per row max |logit difference|, KL(b || a) in fp64 and |readout difference| of two [n, V] logit sets."""
    la, lb = a.double().log_softmax(-1), b.double().log_softmax(-1)
    kl = (lb.exp() * (lb - la)).sum(-1).clamp_min(0).numpy()
    m = (a.double() - b.double()).abs().amax(-1).numpy()
    dv = np.abs(np.asarray(va, float) - np.asarray(vb, float))
    return {"max_abs_logit": float(m.max()), "per_row_max_abs_logit": m.tolist(), "max_kl": float(kl.max()),
            "mean_kl": float(kl.mean()), "kl": kl.tolist(),
            "max_abs_dvalue": float(np.nanmax(dv)) if np.isfinite(dv).any() else None}  # fmt: skip


def left_padding(model: Any, tok: Any, rows: Sequence[Row], ros: Sequence[Readout] | None = None, *, bs: int = 8
                 ) -> dict[str, Any]:  # fmt: skip
    """(h) bs rows of different lengths (spread over the lengths there are), their next-token logits at the prompt's
    end in ONE left-padded batch (hooks.forward) against each row alone: per row the max |logit difference|, KL(alone
    || padded) and |readout difference| (one-token readouts: passes' first-token values; nan for second-pass ones),
    beside the rounding floor: each row in a batch of bs copies of itself (no padding) against itself alone, so the
    same batch shape without the padding. ratio_*: padded over floor (None when the floor is exactly 0)."""
    by_len = sorted({len(r.ids): r for r in rows}.items())
    pick = [by_len[int(i)][1] for i in np.unique(np.linspace(0, len(by_len) - 1, min(bs, len(by_len))).round())]
    if len(pick) < 2:
        raise ValueError("left padding needs rows of at least two different lengths")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    use = list(ros) if ros is not None else None
    sub = [use[rows.index(r)] for r in pick] if use is not None else None  # type: ignore[union-attr]

    def values(logits: torch.Tensor, ros_: Sequence[Readout] | None) -> np.ndarray:
        return np.full(len(logits), math.nan) if ros_ is None else passes._values(logits, ros_)[0]

    alone = torch.stack([hooks.forward(model, *hooks.pad_left([list(r.ids)], pad)).logits[0] for r in pick])
    padded = hooks.forward(model, *hooks.pad_left([list(r.ids) for r in pick], pad)).logits
    copies = torch.stack([hooks.forward(model, *hooks.pad_left([list(r.ids)] * len(pick), pad)).logits[0]
                          for r in pick])  # fmt: skip
    v_alone, v_pad, v_copy = values(alone, sub), values(padded, sub), values(copies, sub)
    out: dict[str, Any] = {"n": len(pick), "lengths": [len(r.ids) for r in pick], "rows": [r.id for r in pick],
                           "padded": _diffs(alone, padded, v_alone, v_pad),
                           "floor": _diffs(alone, copies, v_alone, v_copy)}  # fmt: skip
    for k in ("max_abs_logit", "max_kl"):
        f = out["floor"][k]
        out[f"ratio_{k}"] = out["padded"][k] / f if f > 0 else None
    return out


def decision_rows(tok: Any, spec: ModelSpec, n: int, seed: int = 0) -> tuple[list[Row], list[Readout]]:
    """Budget decision rows read as P(call), as scripts/check_cache.py builds them (stated cue, N 9..12, r 0..8, up to
    n spread over levels), for (g) and (h) when no harvest is given (Gemma: day 1 has no Gemma harvest)."""
    from curveline import prompts

    params = {"N_main": [9, 10, 11, 12], "N_long": [], "per_cell": 4, "per_cell_task": 0, "multihop_per_cell": 2,
              "cues": ["stated"], "readouts": ["decision"], "paraphrase_reps": 0, "form_reps": 0,
              "conflict_frac": 0.0, "arm_targets": []}  # fmt: skip
    where = {"meta.regime": "budget", "meta.cue": "stated", "meta.readout": "decision", "meta.grid": "main"}
    items = pipeline.task_items("budget", params, where, seed)
    rows = prompts.make_rows(tok, spec, items, read="decision", level_key="r", level_range=(0, 8))
    rows = [rows[i] for i in prompts.per_level(prompts.levels_of(rows), n, seed, total=True)][:n]
    return rows, prompts.readouts_of(tok, spec, {it.id: it for it in items}, rows, "p_call")


def run_extra(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    *,
    run_dir: str | Path,
    harvest: str | Path | None = None,
    items: tuple[Sequence[Item], Sequence[Item]] | None = None,
    guard: Callable[[Sequence[Item], Sequence[Sequence[str]]], list[list[dict]]] | None = None,
    n_prompts: int = 100,
    samples: int = 8,
    n_thought: int = 48,
    thought_samples: int = 4,
    thought_tokens: int = 48,
    n_padding: int = 8,
    confidence_run: str | Path | None = None,
    n_confidence: int | None = None,
    seed: int = 0,
    bs: int = 8,
    gen_bs: int = 64,
) -> dict[str, Any]:
    """Checks (f)-(i) with the kernel's model, each guarded as in run_all, their keys merged into
    <run_dir>/day1_checks.json (beside run_all's, if it ran first in this kernel; a file written for another model
    raises). (f) sampling_check on sampling_items(n_prompts) (or `items`: (confidence, refusal)), `samples` replies per
    prompt per setting, the guard pipeline.guard_verdicts (or `guard`). (g) thought_channel on Gemma 4 only (else
    {"skipped"}), (h) left_padding on the hybrid (gated-DeltaNet) models only (else {"skipped"}): their rows are the
    harvest's decision rows (an exp10 run dir or glob, read with its first readout) or, without one, decision_rows
    (n_thought rows; (h) takes n_padding of them). (i) confidence_readouts on confidence_bins's run (confidence_run, a dir or glob, e.g.
    CONFIDENCE_BINS_RUN; None: {"skipped"}), n_confidence items (None: all)."""
    path, log = Path(run_dir) / OUT, get_logger("day1_checks")
    out: dict[str, Any] = io.read_json(path) if path.exists() else {"model": spec.key, "errors": [], "seconds": {}}
    if out.get("model") != spec.key:
        raise ValueError(f"{path} holds {out.get('model')}'s checks, not {spec.key}'s: use this model's own kernel")
    out.setdefault("errors", [])
    out.setdefault("seconds", {})
    out["extra_params"] = {"harvest": None if harvest is None else str(harvest), "n_prompts": n_prompts,
                           "samples": samples, "n_thought": n_thought, "thought_samples": thought_samples,
                           "thought_tokens": thought_tokens, "n_padding": n_padding, "seed": seed,
                           "confidence_run": None if confidence_run is None else str(confidence_run), "n_confidence": n_confidence}  # fmt: skip
    kept: dict[str, Any] = {}

    def rows_and_ros() -> tuple[list[Row], list[Readout]]:
        if "rows" not in kept:
            if harvest is None:
                kept["rows"] = decision_rows(tok, spec, n_thought, seed)
            else:
                hdir = pipeline.resolve_run(harvest)
                info = io.read_json(hdir / "harvest.json")
                h = pipeline.load_harvest(hdir, [int(info["layers"][0])])
                its = read_items(hdir / "items.jsonl")
                dec = [r for r in h.rows if r.read_at == -1]
                use = [dec[i] for i in spread_rows(levels_of(dec), np.arange(len(dec)), n_thought, seed)]
                kept["rows"] = (use, ex.readouts(tok, spec, its, use, info["readouts"][0]))
        return kept["rows"]

    def guarded(check: str, fn: Callable[[], dict[str, Any]]) -> None:
        t0 = time.time()
        try:
            got = fn()
        except Exception as e:  # recorded, never fatal: the other checks still run
            got = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=-4)}
            out["errors"].append(f"{check}: {got['error']}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out[check] = got
        out["seconds"][check] = round(time.time() - t0, 2)
        io.write_json(path, out)
        log.info(f"({'fghi'[EXTRA_CHECKS.index(check)]}) {check}: {'error' if 'error' in got else 'ok'} "
                 f"in {out['seconds'][check]:.1f} s")  # fmt: skip

    def sampling() -> dict[str, Any]:
        conf, ref = items if items is not None else sampling_items(n_prompts, seed)
        return sampling_check(model, tok, spec, conf, ref, guard=guard or pipeline.guard_verdicts(), n=samples,
                              seed=seed, bs=gen_bs)  # fmt: skip

    def thought() -> dict[str, Any]:
        if spec.family != "gemma4":
            return {"skipped": f"Gemma 4 only ({CHANNEL} is its thought channel), not {spec.family}"}
        rows, _ = rows_and_ros()
        return thought_channel(model, tok, spec, rows, n=thought_samples, max_new_tokens=thought_tokens, seed=seed,
                               bs=bs)  # fmt: skip

    def padding() -> dict[str, Any]:
        if not spec.hybrid:
            return {"skipped": "gated-DeltaNet (Qwen3.5/3.6) models only, the riskiest path under left padding"}
        rows, ros = rows_and_ros()
        return left_padding(model, tok, rows, ros, bs=n_padding)

    def readouts_i() -> dict[str, Any]:
        if confidence_run is None:
            return {
                "skipped": "no confidence_bins run given (confidence_run): (i) reads confidence_bins's items and sampled rates"
            }
        return confidence_readouts(model, tok, spec, confidence_run, n=n_confidence, seed=seed, bs=bs)

    guarded("sampling_check", sampling)
    guarded("thought_channel", thought)
    guarded("left_padding", padding)
    guarded("confidence_readouts", readouts_i)
    return out


# ---------------------------------------------------------------------------------------------------------------
# (i): confidence's two readouts against confidence_bins's sampled behaviour (run_extra, with confidence_run)
# ---------------------------------------------------------------------------------------------------------------

CONFIDENCE_BINS_RUN = "runs/explore/exp07_confidence_gate/*_confidence_bins_qwen38"
CONFIDENCE_BINS = {
    "quantiles": 6,
    "min_rows": 20,
    "edge": "drop",
}  # confidence_bins's rung2 binning (its spec's params.rung2)


def _spearman(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> dict[str, Any]:
    from scipy.stats import rankdata

    x, y = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return {"rho": None, "n": int(ok.sum())}
    return {"rho": float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]), "n": int(ok.sum())}  # Spearman


def confidence_readouts(
    model: Any, tok: Any, spec: ModelSpec, confidence_run: str | Path = CONFIDENCE_BINS_RUN, *, n: int | None = None,
    bins: dict[str, Any] | None = None, seed: int = 0, bs: int = 8,
) -> dict[str, Any]:  # fmt: skip
    """(i) On confidence_bins's items (its run dir: items.jsonl and per_item.jsonl, whose modal_share, modal_share_bin and
    abstain_rate come from its main samples), with the loaded model (HF forward, the real chat template, thinking off:
    prompts.make_rows), per item the free-form first-token p_abstain (readouts.ABSTAIN_PATHS through their token
    paths) on the confidence_bins prompt and the binary format's P(commit) = P(Yes) / (P(Yes) + P(No)) on its binary twin
    (confidence.binary_twin: the same prompt, BINARY_INSTRUCTION in place of the abstain instruction). Reports Spearman
    rho of p_abstain with the sampled abstain rate and of P(commit) with modal share (both over all samples), and per
    bin of modal_share_bin (equal-count sextiles, pipeline.binning with `bins`, default CONFIDENCE_BINS, as confidence_bins's rung2 rule
    bins them) the mean of each readout and of the sampled rates, with each readout's spread = its mean in the highest
    bin minus the lowest (p_abstain should fall, P(commit) rise). `n`: a seeded subset of the items. Reports only: confidence_bins's
    rung2_choice decides; this says whether the binary readout can be measured if it is needed."""
    from curveline import prompts
    from curveline.tasks import confidence

    rdir = pipeline.resolve_run(confidence_run)
    per = {r["id"]: r for r in io.read_jsonl(rdir / "per_item.jsonl")}
    items = [it for it in read_items(rdir / "items.jsonl") if it.id in per and it.meta.get("format") == "abstain"
             and not it.meta.get("arm") and per[it.id].get("modal_share") is not None]  # fmt: skip
    if n is not None and n < len(items):
        items = [items[int(i)] for i in sorted(np.random.default_rng(seed).permutation(len(items))[:n])]
    if len(items) < 3:
        raise ValueError(f"{rdir} has {len(items)} abstain-format items with a modal share: (i) needs at least 3")
    twins = [confidence.binary_twin(it) for it in items]
    vals = {}
    for name, its in (("p_abstain", items), ("binary", twins)):
        rows = prompts.make_rows(tok, spec, its, read="decision")
        ros = prompts.readouts_of(tok, spec, {it.id: it for it in its}, rows, "p_abstain")
        vals[name] = np.asarray(passes.measure(model, tok, rows, ros=ros, bs=bs)["value"], float)
    p_abs, p_commit = vals["p_abstain"], 1 - vals["binary"]  # binary p_abstain = the "No" share
    rate = np.array([per[it.id]["abstain_rate"] for it in items], float)
    share = np.array([per[it.id]["modal_share"] for it in items], float)
    share_bin = np.array([per[it.id].get("modal_share_bin", math.nan) for it in items], float)
    b = pipeline.binning(share_bin, bins or CONFIDENCE_BINS)
    lv = np.array([np.nan if (q := pipeline.level_of(v, b)) is None else q for v in share_bin], float)

    def by_bin(x: np.ndarray) -> list[float | None]:
        return [float(np.nanmean(x[lv == j])) if (lv == j).any() else None for j in range(len(b["counts"]))]

    means = {"p_abstain": by_bin(p_abs), "p_commit": by_bin(p_commit), "abstain_rate": by_bin(rate),
             "modal_share": by_bin(share)}  # fmt: skip

    def spread(m: list[float | None]) -> float | None:
        return None if len(m) < 2 or m[0] is None or m[-1] is None else float(m[-1] - m[0])

    return {
        "run": str(rdir), "n_items": len(items), "items": [it.id for it in items],
        "rho_p_abstain_vs_abstain_rate": _spearman(p_abs, rate),
        "rho_p_commit_vs_modal_share": _spearman(p_commit, share),
        "mean": {"p_abstain": float(np.nanmean(p_abs)), "p_commit": float(np.nanmean(p_commit)),
                 "abstain_rate": float(np.nanmean(rate)), "modal_share": float(np.nanmean(share))},
        "by_bin": {"edges": b["kept_edges"], "counts": b["counts"], **means},
        "spread": {k: spread(v) for k, v in means.items()},
        "p_abstain": p_abs.tolist(), "p_commit": p_commit.tolist(),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Memory / throughput probe (beside the checks, its own call: memory_probe)
# ---------------------------------------------------------------------------------------------------------------

PROBE_OUT = "memory_probe.json"
# the declared budget the enlarged batches must fit: the confirm templates' gpu_gb, where they run
PROBE_GPU_GB = {"qwen3.8-27b": 100.0, "nanbeige4.3-33b": 110.0, "gemma-4-31b-it": 105.0}
SAMPLED_BS = {"qwen3.8-27b": 128, "nanbeige4.3-33b": 128, "gemma-4-31b-it": 96}  # the confirm templates' sampled.bs


def _probe_sizes(spec: ModelSpec) -> dict[str, int]:
    """The enlarged batch sizes, read where the jobs set them."""
    from curveline.pipeline import DEFAULTS

    return {"plain": int(DEFAULTS["plain_bs"]), "sampled": SAMPLED_BS.get(spec.key, 32),
            "steered": int(DEFAULTS["steered_generation"]["bs"]), "free": 32, "conditions": 24}  # fmt: skip


def memory_probe(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    harvest: str | Path,
    *,
    run_dir: str | Path,
    layer: int | None = None,
    gpu_gb: float | None = None,
    sizes: dict[str, int] | None = None,
    long_rows: int = 32,
    sampled_tokens: int = 256,
    steered_rows: int = 2,
    steered_tokens: int = 96,
    seed: int = 0,
) -> dict[str, Any]:
    """Day-1 memory / throughput probe of the enlarged batch sizes on a handful of the preview harvest's rows, each run
    under the budget a confirm job would have (gpu_gb, default PROBE_GPU_GB: the job's room = gpu_gb - CUDA context -
    what the model holds, memory.budget's 85% of it), so every batch is sized exactly as in that job. Writes
    <run_dir>/memory_probe.json after every probe. Per probe: bs (asked), batches (the batch sizes the code chose),
    rows (prompts or sequences), seconds, seconds_per_row, peak_gb (torch.cuda.max_memory_allocated above what the
    model held before), budget_gb, fits (peak_gb <= budget_gb: the 15% margin kept), estimate_gb (the estimator's bytes
    for the largest batch, where it has one) or error. Probes:
    plain_short  the neutral reference's distinct prompts, whole-prompt, up to sizes["plain"] per forward
    plain_long   long_rows budget rows the same way (tokens and memory set the batch)
    sampled      rows x n copies to sizes["sampled"] sequences, sampled_tokens new tokens (the sampled check's shape)
    steered      steered_rows rows x 7 conditions (none + 6 random additive edits at `layer` from the last token) x 8
                 samples at sizes["steered"], steered_tokens new tokens, prompt-shared and not: speedup = their ratio
    free         sizes["free"] greedy two-step episodes (Gate B's free episodes; budget chain rows only)
    cache        measure_many: 8 long rows x sizes["conditions"] random edits with KL (the cache path's estimator)
    cap          with expandable segments on, the allocator cap still raises: the fraction set to what torch holds +
                 1 GiB, a 3 GiB allocation must fail (CUDA only)
    On the CPU the timings are recorded and the memory numbers are None."""
    from curveline import agent, descriptive, gpu, memory

    hdir = pipeline.resolve_run(harvest)
    info = io.read_json(hdir / "harvest.json")
    layer = int(info["layers"][0] if layer is None else layer)
    h = pipeline.load_harvest(hdir, [layer])
    items = {it.id: it for it in read_items(hdir / "items.jsonl")}
    sz = {**_probe_sizes(spec), **(sizes or {})}
    cuda = torch.cuda.is_available() and hooks.device_of(model).type == "cuda"
    gb = float(gpu_gb if gpu_gb is not None else PROBE_GPU_GB.get(spec.key, 100.0))
    before = os.environ.get(gpu.ENV_GPU_GB)
    out: dict[str, Any] = {"harvest": str(hdir), "model": spec.key, "layer": layer, "gpu_gb": gb, "sizes": sz,
                           "alloc_conf": os.environ.get(gpu.ALLOC_CONF), "probes": {}, "errors": []}  # fmt: skip
    path, log = Path(run_dir) / PROBE_OUT, get_logger("day1_checks")
    rng = np.random.default_rng(seed)
    d = int(h.acts[layer].shape[1])
    neutral = [r for r in h.neutral if r.read_at == -1]
    longest = sorted(h.rows, key=lambda r: -len(r.ids))
    edits = [steer.add_fn(rng.standard_normal(d) * 4.0, 1.0) for _ in range(max(6, sz["conditions"]))]

    def probe(name: str, size: str, n_rows: int, fn: Callable[[], Any], row_bytes: float | None = None) -> None:
        """Run fn under the spies; record the probe `name` (sz[size] asked) and, with row_bytes, the estimate."""
        batches: list[int] = []
        real_fwd, real_gen = hooks.forward, model.generate

        def fwd(*a: Any, **k: Any) -> Any:
            batches.append(int(a[1].shape[0]))
            return real_fwd(*a, **k)

        def gen(*a: Any, **k: Any) -> Any:
            batches.append(int(k["input_ids"].shape[0]))
            return real_gen(*a, **k)

        rec: dict[str, Any] = {"rows": n_rows, "bs": sz[size]}
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated() if cuda else 0
        t0 = time.time()
        hooks.forward = fwd  # pyright: ignore[reportAttributeAccessIssue]
        setattr(model, "generate", gen)  # noqa: B010
        try:
            fn()
        except Exception as e:  # recorded, never fatal: the other probes still run
            rec["error"] = f"{type(e).__name__}: {e}"
            out["errors"].append(f"{name}: {rec['error']}")
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
        finally:
            hooks.forward = real_fwd  # pyright: ignore[reportAttributeAccessIssue]
            delattr(model, "generate")
        rec["seconds"] = round(time.time() - t0, 2)
        rec["seconds_per_row"] = rec["seconds"] / max(n_rows, 1)
        rec["batches"] = sorted(set(batches), reverse=True)
        if row_bytes is not None:
            rec["estimate_gb"] = max(rec["batches"] or [1]) * row_bytes / 2**30
        budget = memory.budget(hooks.device_of(model))
        peak = (torch.cuda.max_memory_allocated() - held) / 2**30 if cuda else None
        rec["budget_gb"] = None if budget is None else budget / 2**30
        rec["peak_gb"] = peak
        rec["fits"] = None if peak is None or budget is None else bool(peak <= budget / 2**30)
        out["probes"][name] = rec
        io.write_json(path, out)
        log.info(f"memory_probe {name}: {rec.get('error', 'ok')} in {rec['seconds']:.1f} s, peak {rec['peak_gb']}")

    cfg = model.config
    rows, few, srows, crow = longest[:long_rows], longest[:4], longest[:steered_rows], longest[:8]
    n_sampled = max(1, -(-sz["sampled"] // len(few)))
    conds = [None, *edits[:6]]
    texts = [list(r.ids) for r in srows for _ in conds]
    fns = [f for _ in srows for f in conds]

    def steered_edits(idx: torch.Tensor) -> list[hooks.Edit]:
        per: dict[int, list[int]] = {}
        for j, i in enumerate(idx.tolist()):
            if fns[i] is not None:
                per.setdefault(id(fns[i]), []).append(j)
        return [hooks.Edit(layer, fns[int(idx[js[0]])], rows=torch.tensor(js), start=-1) for js in per.values()]

    dec = [x for x in (descriptive.decision_item(items[r.item]) for r in h.rows) if x is not None]
    free = [dec[j % len(dec)] for j in range(sz["free"])] if dec else []
    os.environ[gpu.ENV_GPU_GB] = str(gb)
    try:
        probe("plain_short", "plain", len(neutral),
              lambda: passes.measure(model, tok, neutral, keep=True, bs=8, max_bs=sz["plain"]))  # fmt: skip
        probe("plain_long", "plain", len(rows), lambda: passes.measure(model, tok, rows, keep=True, bs=8,
              max_bs=sz["plain"]), memory.forward_row_bytes(cfg, len(rows[0].ids)))  # fmt: skip
        probe("sampled", "sampled", len(few) * n_sampled, lambda: generate.generate_ids(
            model, tok, [list(r.ids) for r in few], max_new_tokens=sampled_tokens, temperature=1.0, n=n_sampled,
            seed=seed, bs=sz["sampled"]), memory.generate_row_bytes(cfg, len(few[0].ids), sampled_tokens))  # fmt: skip
        for share in (True, False):
            probe("steered_" + ("shared" if share else "unshared"), "steered", len(texts) * 8,
                  lambda share=share: generate.generate_ids(model, tok, texts, max_new_tokens=steered_tokens,
                                                            temperature=1.0, n=8, seed=seed, edits_for=steered_edits,
                                                            bs=sz["steered"], share=share),
                  memory.generate_row_bytes(cfg, len(srows[0].ids), steered_tokens))  # fmt: skip
        s, u = (out["probes"][f"steered_{k}"]["seconds"] for k in ("shared", "unshared"))
        out["steered_speedup"] = u / s if s else None
        if free:
            probe("free", "free", len(free), lambda: agent.run_episodes(model, tok, spec, free, max_steps=2,
                                                                         bs=sz["free"], max_new_tokens=96))  # fmt: skip
        else:
            out["probes"]["free"] = {"skipped": "no budget chain decision rows in the harvest"}
        probe("cache", "conditions", len(crow) * sz["conditions"], lambda: passes.measure_many(
            model, tok, crow, [lambda i, f=f: f for f in edits[: sz["conditions"]]], layer=layer, kl=True, bs=8))  # fmt: skip
        out["cap"] = _cap_check() if cuda else {"skipped": "no CUDA"}
    finally:
        if before is None:
            os.environ.pop(gpu.ENV_GPU_GB, None)
        else:
            os.environ[gpu.ENV_GPU_GB] = before
    out["all_fit"] = all(p.get("fits") is not False and "error" not in p for p in out["probes"].values())
    io.write_json(path, out)
    return out


def _cap_check() -> dict[str, Any]:
    """The per-process allocator cap (gpu.cap_torch_memory, as the lanes runner sets it) under the current allocator
    config: cap at what torch holds + 1 GiB, ask for 3 GiB; it must raise. The cap is lifted afterwards."""
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    held = torch.cuda.memory_reserved()
    torch.cuda.set_per_process_memory_fraction(min(1.0, (held + 2**30) / total), 0)
    try:
        x = torch.empty(3 * 2**30, dtype=torch.uint8, device="cuda")
        del x
        raised = False
    except torch.cuda.OutOfMemoryError:
        raised = True
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, 0)
        torch.cuda.empty_cache()
    return {"raised": raised, "ok": raised, "held_gb": held / 2**30}
