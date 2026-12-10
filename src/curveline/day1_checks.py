"""Day-1 checks (review 6: metric): four quick looks, run from the explore kernel before the first steering run, that
say whether the headline metric and the damage axis can see what the decision needs. Each wraps the repo's own
passes (prompt cache, hooks, readouts); none gates anything (docs/RUNBOOK.md, "Day-1 checks").

(a) level_spread: the within-level SD of the unsteered readout at each held-out level against the margin X there. A
    per-row |achieved - mean target| error hides a line's bias when the spread is large: with SD 8X a bias of 2X
    raises the mean error by only ~0.2X (mean_error_inflation), well under the margin.
(b) kl_share: how much of an edit's next-token KL sits at the readout token, against the tokens of a teacher-forced
    continuation of the model's own unsteered reply. Readout-position KL mostly re-measures how far the readout moved.
(c) patch_sweep: the target-level centroid shift added at ONE position at a time over the last 8 tokens; the readout
    change per position says where the quantity is read (the read position should move it most).
(d) sampled_agreement: the first-token proxy (p_call) against 8 sampled replies per row: the share whose first token
    is in the proxy's label set (same quantity, sampled) and the share containing it anywhere (the behaviour).
(e) massive_activations (review 7): at the read token and the candidate layers, the top-10 dimensions by mean |value|
    against the median |value|, and how many spike eigenvalues spike_whitener finds on the reference rows. A few
    dimensions hundreds of times the median (massive activations) put their noise into the curve's off-line PCs:
    then switch the fit to pc_space spike_whitened (exp12 params.pc_space; Zach's call, RUNBOOK "Day-1 checks").
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import norm

from curveline import generate, geometry, passes, steer
from curveline.passes import EditFn, Scope
from curveline.prompts import Row, levels_of
from curveline.readouts import Readout

__all__ = [
    "centroid_shifts",
    "folded_mean",
    "kl_share",
    "level_spread",
    "massive_activations",
    "mean_error_inflation",
    "patch_sweep",
    "sampled_agreement",
]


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
    |error| a line biased by `bias_in_margins` x X_h would cause, in units of X_h (below 1: the old metric cannot see
    that bias at its own margin). A level without two finite rows gets None for the numbers."""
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
    """(e) Review 7, per layer of `acts` ({layer: (n, d)} reads at the read token, e.g. the harvest's at the exp11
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
