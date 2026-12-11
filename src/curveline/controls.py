"""Descriptive analyses exp13 attaches under summary.json "controls", beside the dial and the line-vs-curve verdicts.
None of them changes a verdict or a dial answer; each says what it measured and on which rows. CPU only (numpy, scipy).

- vs_prompting_same_rows (line vs prompting on the same damage rows): prompting's collateral KL has no QA set (no QA
  prompt carries its words) and, for a ladder rung (confidence, refusal), no neutral set (a rung rewrites the prompt,
  so no neutral prompt carries it), while the line's averages every set. Here both are read on the sets where both
  are defined (shared_sets; analysis._kl_axis "collateral:<set>+<set>"): the line at prompting's own KL on those sets,
  then the dial's comparison (score(prompting) - score(affine), stats.decide at the pooled margin).
- kl_to_match_prompting: the KL the line needs to match prompting's effect, interpolated along lambda on the line's
  own grid from the unsteered point (lambda 0, KL 0): where its headline score first reaches prompting's ("score"),
  and where its mean readout shift first reaches prompting's ("shift"), per held-out target and pooled, on each axis.
- random_pc_report: the random_pc null (steer.RANDOM_PC: a random direction in the top 8 activation PCs, u projected
  out, affine's schedule) read at affine's KL budget (KL-matched) beside the norm-schedule random arm, and the patch
  test's inside_pc8 null (descriptive).
- switch_test (dial vs switch per item): per condition, per-item binary outcomes (k of n sampled replies) tested for
  overdispersion, beta-binomial against binomial by likelihood ratio (overdispersion). A population rate can sit on
  the target while every item is at 0 or 1; the binomial says every item shares the population's rate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special
from scipy.stats import chi2

from curveline import analysis, steer
from curveline.analysis import COLLATERAL_SETS

__all__ = [
    "GRADED",
    "SWITCH",
    "SWITCH_ON",
    "condition_score",
    "crosstalk_summary",
    "exp13_block",
    "generation_summary",
    "kl_to_match_prompting",
    "note_lines",
    "overdispersion",
    "pc_dirs",
    "random_pc_at",
    "random_pc_report",
    "shared_sets",
    "switch_test",
    "vs_prompting_same_rows",
]

GRADED = "per-item graded"
SWITCH_ON = "per-item switch (population on target, items at 0/1)"
SWITCH = "per-item switch (items at 0/1; population off target or no target)"
SWITCH_RHO = 0.5  # rho above this: items mostly at 0 or 1 (items uniform on [0, 1] give rho = 1/3, all at 0/1 rho = 1)
SWITCH_ALPHA = 0.05  # the likelihood-ratio test's level (boundary null: half chi2(1))


# ---------------------------------------------------------------------------------------------------------------
# random_pc: the second null of the line
# ---------------------------------------------------------------------------------------------------------------


def pc_dirs(res: dict[str, Any]) -> list[str]:
    """The random_pc arm's directions in `res` (random_pc_0, random_pc_1, ...)."""
    head = f"{steer.RANDOM_PC}_"
    dirs = (a for a in set(res["arm"].tolist()) if a.startswith(head) and a[len(head) :].isdigit())
    return sorted(dirs, key=lambda a: int(a[len(head) :]))


def random_pc_at(res: dict[str, Any], budget: float, axis: str) -> dict[str, Any] | None:
    """The random_pc arm at a KL budget: the median direction (analysis.median_arm) of its directions read there by
    analysis.at_budget, as the random arm; None when the run has none."""
    got = [v for v in (analysis.at_budget(res, d, budget, axis) for d in pc_dirs(res)) if v]
    return analysis.median_arm(got) if got else None


def random_pc_report(
    held: dict[str, Any],
    budgets_ax: dict[str, dict[str, float]],
    budget: str,
    *,
    sesoi: float,
    patching: dict[str, Any] | None,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Per damage axis at the primary budget: random_pc vs affine and random vs affine (analysis.compare_metric at the
    pooled margin, labelled as analysis's controls: "<y> beats <x>" / "equivalent"), each null's headline score; and
    the patch test's descriptive inside_pc8 null (patching.json sufficiency offline_minus_random_inside_pc8)."""
    if not pc_dirs(held):
        return {"note": "no random_pc arm in the steer run (params.random_pc_dirs 0, or a run before review 9)"}
    out: dict[str, Any] = {"role": "descriptive (review 9): a second null for the line, KL-matched to affine",
                           "arm": f"{steer.RANDOM_PC}: a random direction in the top {steer.PC_NULL_K} activation PCs "
                                  "of the training rows, u projected out, on affine's schedule", "by_axis": {}}  # fmt: skip
    for ax, b in budgets_ax.items():
        if budget not in b:
            continue
        aff = analysis.at_budget(held, "affine", b[budget], ax)
        nulls = {"random_pc": random_pc_at(held, b[budget], ax)}
        dirs = analysis.random_dirs(held)
        if dirs:
            got = [v for v in (analysis.at_budget(held, d, b[budget], ax) for d in dirs) if v]
            nulls["random"] = analysis.median_arm(got) if got else None
        row: dict[str, Any] = {"budget": b[budget]}
        for name, v in nulls.items():
            if not v or not aff:
                row[f"{name}_vs_affine"] = {"verdict": "n/a"}
                continue
            if v["unreached"] or aff["unreached"]:
                row[f"{name}_vs_affine"] = {"verdict": "unreached",
                                            "unreached_targets": sorted(set(v["unreached"]) | set(aff["unreached"]))}  # fmt: skip
                continue
            c = analysis.compare_metric(v, aff, sesoi, n_boot=n_boot, seed=seed)
            c["verdict"] = analysis.control_label(c["verdict"], name, "affine")
            row[f"{name}_vs_affine"] = {**{k: c.get(k) for k in ("verdict", "estimate", "ci90", "ci95", "n")},
                                        "score": analysis.score_ci(v, n_boot=n_boot, seed=seed),
                                        "directions": v.get("directions")}  # fmt: skip
        out["by_axis"][ax] = row
    suff = (patching or {}).get("sufficiency") or {}
    out["patch_inside_pc8"] = suff.get("offline_minus_random_inside_pc8") or {"note": "not in patching.json"}
    return out


# ---------------------------------------------------------------------------------------------------------------
# line vs prompting on the same rows, and the KL the line needs to match prompting
# ---------------------------------------------------------------------------------------------------------------


def shared_sets(res: dict[str, Any], arm: str = "affine") -> list[str]:
    """The collateral sets (COLLATERAL_SETS) on which both the prompting arm and `arm` have finite KL at every target
    the prompting arm has: the rows both are defined on."""
    targets = sorted({float(t) for t in res["target"][res["arm"] == "prompting"].tolist()})
    out = []
    for s in COLLATERAL_SETS:
        key = f"kl_coll_{s}"
        if key not in res:
            continue
        ok = True
        for t in targets:
            for a in ("prompting", arm):
                cs = np.flatnonzero((res["arm"] == a) & (res["target"] == t))
                if not any(np.isfinite(np.asarray(res[key][c], float)).any() for c in cs):
                    ok = False
        if ok and targets:
            out.append(s)
    return out


def vs_prompting_same_rows(held: dict[str, Any], *, sesoi: float, n_boot: int, seed: int) -> dict[str, Any]:
    """Line vs prompting on the same damage rows (module docstring): the budget is the prompting arm's mean collateral
    KL over the shared sets at the held-out targets; affine is read there on the same sets (analysis.at_budget on
    "collateral:<sets>"); the comparison is the dial's (b) (stats.decide on score(prompting) - score(affine) at the
    pooled margin), with each target's difference beside it. Without collateral KL or a shared set: a note."""
    if "prompting" not in set(held["arm"].tolist()) or "affine" not in set(held["arm"].tolist()):
        return {"note": "no prompting or no affine arm"}
    if not any(f"kl_coll_{s}" in held for s in COLLATERAL_SETS):
        return {"note": "the steer run measured no collateral KL"}
    sets = shared_sets(held)
    every = [s for s in COLLATERAL_SETS if f"kl_coll_{s}" in held]
    head = {"sets": sets, "line_sets": every, "prompting_sets": shared_sets(held, "prompting"),
            "left_out": [s for s in every if s not in sets],
            "why": "prompting has no QA rows (no QA prompt carries its words) and a ladder rung no neutral rows (it "
                   "rewrites the prompt); the dial's own (b) averages the line over every set"}  # fmt: skip
    if not sets:
        return {**head, "note": "no collateral set where both arms are defined"}
    axis = "collateral:" + "+".join(sets)
    sel = np.flatnonzero(held["arm"] == "prompting")
    per = [analysis._kl_axis(held, c, axis) for c in sel]
    per = [x for x in per if math.isfinite(x)]
    if not per:
        return {**head, "axis": axis, "note": "the prompting arm has no finite KL on the shared sets"}
    budget = float(np.mean(per))
    aff, pr = analysis.at_budget(held, "affine", budget, axis), analysis.at_budget(held, "prompting", budget, axis)
    out = {**head, "axis": axis, "budget": budget, "affine_lam": aff.get("lam"), "affine_status": aff.get("status")}
    if aff["unreached"]:
        return {**out, "answer": "n/a: the line's grid does not reach prompting's KL on the shared sets"}
    c = analysis.compare_metric(pr, aff, sesoi, n_boot=n_boot, seed=seed)
    metric = analysis.metric_of(aff)
    per_t = {f"{h:g}": analysis.diff_ci(analysis._subset_pairs(pr, h), analysis._subset_pairs(aff, h), metric,
                                         level=0.95, n_boot=n_boot, seed=seed) for h in sorted(aff["status"])}  # fmt: skip
    return {**out, "answer": analysis.VS_PROMPTING.get(c["verdict"], "undetermined"),
            "diff": "score(prompting) - score(affine)", "per_target": per_t,
            **{k: c.get(k) for k in ("verdict", "estimate", "ci90", "ci95", "n", "n_clusters")}}  # fmt: skip


def condition_score(res: dict[str, Any], c: int | np.integer, metric: str) -> float:
    """The headline score of one condition (headline() applied): the mean |signed| (twin, row) or, for bias, the mean
    over the rows' source levels of |mean signed| (analysis.score's rule); nan without finite rows."""
    s = np.asarray(res["signed"][c], float)
    if not np.isfinite(s).any():
        return math.nan
    if metric != "bias":
        return float(np.abs(s[np.isfinite(s)]).mean())
    n = len(s)
    level = np.asarray(res["level"], float) if "level" in res else None
    return analysis.score({"signed": s, "target": np.zeros(n), "level": level, "cluster": np.arange(n)}, "bias")


def _cross(xs: Sequence[float], ys: Sequence[float], goal: float, *, below: bool) -> tuple[int, float] | None:
    """The first segment j-1 -> j of ys where it reaches goal (below: ys[j] <= goal; else ys[j] >= goal), with the
    weight w on point j of the linear interpolation; (0, 1.0) when ys[0] already reaches it; None when no point does."""
    for j, y in enumerate(ys):
        if not math.isfinite(y):
            continue
        if (y <= goal) if below else (y >= goal):
            if j == 0:
                return 0, 1.0
            y0 = ys[j - 1]
            w = 1.0 if not math.isfinite(y0) or y == y0 else float((y0 - goal) / (y0 - y))
            return j, min(max(w, 0.0), 1.0)
    return None


def _match(points: list[dict[str, Any]], goal: float, key: str, *, below: bool, axes: Sequence[str]) -> dict:
    """Interpolate lambda and each axis's KL where points[key] first reaches goal (points ordered by lambda, the
    first one the unsteered point at lambda 0)."""
    hit = _cross([p["lam"] for p in points], [p[key] for p in points], goal, below=below)
    if hit is None:
        ok = [p for p in points if math.isfinite(p[key])]
        best = (min if below else max)(ok, key=lambda p: p[key]) if ok else None
        return {"reached": False, "goal": goal,
                "best": None if best is None else {"lam": best["lam"], key: best[key],
                                                   **{ax: best["kl"][ax] for ax in axes}}}  # fmt: skip
    j, w = hit
    a, b = points[max(j - 1, 0)], points[j]
    lerp = (lambda x, y: (1 - w) * x + w * y) if j > 0 else (lambda x, y: y)
    return {"reached": True, "goal": goal, "lam": lerp(a["lam"], b["lam"]),
            "kl": {ax: lerp(a["kl"][ax], b["kl"][ax]) for ax in axes},
            "already_unsteered": j == 0}  # fmt: skip


def kl_to_match_prompting(held: dict[str, Any], axes: Sequence[str] = ("collateral", "task")) -> dict[str, Any]:
    """The KL the line needs to match prompting's effect (module docstring), per held-out target and pooled: the line's
    grid from the unsteered point (lambda 0, KL 0) through its lambdas; "score": the first lambda where its headline
    score (condition_score) reaches prompting's, "shift": where its mean readout shift from the unsteered rows reaches
    prompting's (in prompting's direction); each with the KL interpolated there on every axis (the shared collateral
    sets' axis added, vs_prompting_same_rows), beside prompting's own KL and the ratio line / prompting. Pooled: the
    scores and shifts averaged over targets at each lambda of the line's common grid. Descriptive."""
    arms = set(held["arm"].tolist())
    if "prompting" not in arms or "affine" not in arms or "signed" not in held:
        return {"note": "needs the prompting and affine arms and a headline-scored result"}
    metric = str(held.get("metric", "row"))
    sets = shared_sets(held) if any(f"kl_coll_{s}" in held for s in COLLATERAL_SETS) else []
    axes = [ax for ax in axes if ax != "collateral" or "kl_coll_task" in held]
    axes = [*axes, *(["collateral:" + "+".join(sets)] if sets else [])]
    v0 = np.asarray(held["value0"], float)
    targets = sorted({float(t) for t in held["target"][held["arm"] == "prompting"].tolist()})

    def point(c: int, lam: float) -> dict[str, Any]:
        v = np.asarray(held["value"][c], float)
        return {"lam": lam, "score": condition_score(held, c, metric), "shift": float(np.nanmean(v - v0)),
                "kl": {ax: 0.0 if lam == 0 else analysis._kl_axis(held, c, ax) for ax in axes}}  # fmt: skip

    per: dict[str, Any] = {}
    grids: dict[float, list[dict[str, Any]]] = {}
    prom: dict[float, dict[str, Any]] = {}
    for h in targets:
        cp = np.flatnonzero((held["arm"] == "prompting") & (held["target"] == h))
        cu = np.flatnonzero((held["arm"] == "unsteered") & (held["target"] == h))
        if not len(cp) or not len(cu):
            continue
        p = point(int(cp[0]), math.nan)
        p["kl"] = {ax: analysis._kl_axis(held, int(cp[0]), ax) for ax in axes}
        pts = [point(int(cu[0]), 0.0), *[point(c, float(held["lam"][c])) for c in analysis._grid(held, "affine", h)]]
        grids[h], prom[h] = pts, p
        per[f"{h:g}"] = _matched(pts, p, axes)
    pooled: dict[str, Any] = {"note": "the line's lambda grids differ across targets"}
    lam_sets = {tuple(round(q["lam"], 12) for q in g) for g in grids.values()}
    if grids and len(lam_sets) == 1:
        first = next(iter(grids.values()))
        pts = [{"lam": q["lam"], **{k: float(np.mean([grids[h][i][k] for h in grids])) for k in ("score", "shift")},
                "kl": {ax: float(np.mean([grids[h][i]["kl"][ax] for h in grids])) for ax in axes}}
               for i, q in enumerate(first)]  # fmt: skip
        p: dict[str, Any] = {k: float(np.mean([prom[h][k] for h in prom])) for k in ("score", "shift")}
        p["kl"] = {ax: float(np.mean([prom[h]["kl"][ax] for h in prom])) for ax in axes}
        pooled = _matched(pts, p, axes)
    return {"role": "descriptive (review 9): the KL the line needs to match prompting's effect, interpolated along "
                    "lambda from the unsteered point", "metric": metric, "axes": axes, "per_target": per,
            "pooled": pooled}  # fmt: skip


def _matched(pts: list[dict[str, Any]], p: dict[str, Any], axes: Sequence[str]) -> dict[str, Any]:
    """One target's (or the pooled) match of the line's grid `pts` to prompting's point `p`."""
    sign = 1.0 if p["shift"] >= 0 else -1.0
    signed = [{**q, "shift": sign * q["shift"]} for q in pts]
    out = {"prompting": {"score": p["score"], "shift": p["shift"], "kl": p["kl"]},
           "score": _match(pts, p["score"], "score", below=True, axes=axes),
           "shift": _match(signed, abs(p["shift"]), "shift", below=False, axes=axes)}  # fmt: skip
    for kind in ("score", "shift"):
        m = out[kind]
        if m["reached"]:
            m["ratio_to_prompting"] = {ax: (m["kl"][ax] / p["kl"][ax] if p["kl"][ax] and math.isfinite(p["kl"][ax])
                                            else None) for ax in axes}  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------
# dial vs switch per item: overdispersion of per-item binary outcomes
# ---------------------------------------------------------------------------------------------------------------


def _binom_ll(k: np.ndarray, n: np.ndarray, p: float) -> float:
    lc = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(k > 0, k * np.log(p), 0.0) + np.where(n - k > 0, (n - k) * np.log1p(-p), 0.0)
    return float(np.sum(lc + t))


def _betabinom_ll(k: np.ndarray, n: np.ndarray, mu: float, rho: float) -> float:
    s = 1.0 / rho - 1.0
    a, b = mu * s, (1 - mu) * s
    lc = special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
    return float(np.sum(lc + special.betaln(k + a, n - k + b) - special.betaln(a, b)))


def overdispersion(k: Sequence[float] | np.ndarray, n: Sequence[float] | np.ndarray | int) -> dict[str, Any]:
    """Beta-binomial vs binomial across items for per-item binary outcomes, k_i of n_i (descriptive). Binomial: every
    item shares p = sum k / sum n. Beta-binomial: item rates p_i ~ Beta with mean mu and intra-item correlation rho
    (rho = var(p_i) / (mu (1 - mu)): 0 = binomial, 1 = every item at 0 or 1), by maximum likelihood. LR = 2 (ll_bb -
    ll_binom); rho = 0 is on the boundary, so p = chi2(1).sf(LR) / 2. Also the share of items at 0 or n against its
    binomial expectation. label: SWITCH-like ("switch") when p < SWITCH_ALPHA and rho >= SWITCH_RHO (items mostly at 0
    / 1), "graded" otherwise ("heterogeneous" when overdispersed with rho below it, "binomial" when not); "degenerate"
    when every item is at 0 or every item at n (no rate between)."""
    kk = np.asarray(k, float)
    nn = np.broadcast_to(np.asarray(n, float), kk.shape).astype(float)
    ok = np.isfinite(kk) & np.isfinite(nn) & (nn > 0)
    kk, nn = np.clip(np.round(kk[ok]), 0, nn[ok]), nn[ok]
    if len(kk) < 3:
        return {"label": "undetermined", "note": f"{len(kk)} items (need >= 3)", "n_items": len(kk)}
    p = float(kk.sum() / nn.sum())
    ends = float(np.mean((kk == 0) | (kk == nn)))
    expect = float(np.mean((1 - p) ** nn + p**nn))
    head = {"n_items": len(kk), "n_per_item": float(np.mean(nn)), "rate": p, "share_at_0_or_n": ends,
            "share_at_0_or_n_binomial": expect}  # fmt: skip
    if p in (0.0, 1.0):
        return {**head, "label": "degenerate", "note": "every item at 0" if p == 0 else "every item at n"}
    ll0 = _binom_ll(kk, nn, p)

    def nll(x: np.ndarray) -> float:
        mu, rho = special.expit(x[0]), special.expit(x[1])
        return -_betabinom_ll(kk, nn, float(mu), float(min(max(rho, 1e-9), 1 - 1e-9)))

    best = None
    for r0 in (0.01, 0.2, 0.6, 0.95):  # a few starts: the likelihood can be flat near rho = 0
        fit = optimize.minimize(nll, np.array([special.logit(p), special.logit(r0)]), method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})  # fmt: skip
        if best is None or fit.fun < best.fun:
            best = fit
    assert best is not None
    mu, rho = float(special.expit(best.x[0])), float(special.expit(best.x[1]))
    lr = max(0.0, 2 * (-float(best.fun) - ll0))
    pval = float(0.5 * chi2.sf(lr, 1)) if lr > 0 else 1.0
    over = pval < SWITCH_ALPHA
    switch = over and rho >= SWITCH_RHO
    kind = "switch" if switch else "graded"
    return {**head, "mu": mu, "rho": rho, "lr": lr, "p": pval, "overdispersed": over, "label": kind,
            "detail": "items mostly at 0 or 1" if switch else "heterogeneous item rates" if over else
            "consistent with one shared rate (binomial)",
            "rule": f"switch iff LR p < {SWITCH_ALPHA:g} (boundary: chi2(1) / 2) and rho >= {SWITCH_RHO:g}"}  # fmt: skip


def switch_test(
    conditions: dict[str, dict[str, Any]],
    n: int,
    *,
    targets: Mapping[str, float | None] | None = None,
    margins: Mapping[str, float | None] | None = None,
) -> dict[str, Any]:
    """Dial vs switch per item at the steered targets (module docstring): per condition {name: {"rate": [per-item
    share of n binary outcomes]}} (sampled.json arms; the budget's steered_generation "sampled" conditions),
    overdispersion of k_i = round(rate_i n) of n, labelled GRADED or SWITCH_ON / SWITCH; population_on_target: |mean
    rate - target| <= margin, where the condition's target ("affine|2" -> targets["2"]) and margin are given (None:
    unknown). Descriptive: a population rate on target says nothing about per-item rates; this does."""
    out: dict[str, Any] = {}
    for name, cond in conditions.items():
        rate = np.asarray(cond.get("rate", []), float)
        od = overdispersion(rate * n, n)
        level = name.split("|")[1] if "|" in name else None
        t = None if level is None else (targets or {}).get(level)
        mg = None if level is None else (margins or {}).get(level)
        pop = float(np.nanmean(rate)) if np.isfinite(rate).any() else None
        on = None if t is None or mg is None or pop is None else bool(abs(pop - t) <= mg)
        lab = od["label"]
        label = (GRADED if lab == "graded" else SWITCH_ON if lab == "switch" and on else SWITCH if lab == "switch"
                 else lab)  # fmt: skip
        out[name] = {**od, "label": label, "population": pop, "target": t, "margin": mg, "population_on_target": on}
    return {"role": "descriptive (review 9): is each item a dial or a switch at the steered target?",
            "test": "beta-binomial vs binomial likelihood ratio across items (controls.overdispersion)",
            "n_per_item": n, "conditions": out}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# the steer run's descriptive passes (curveline.descriptive), and exp13's block
# ---------------------------------------------------------------------------------------------------------------


def _level(name: str) -> str | None:
    """The target level in a condition name ("affine|2" -> "2"; "affine|2.0" -> "2"), None without one."""
    return f"{float(name.split('|')[1]):g}" if "|" in name else None


def _norm_keys(d: dict | None) -> dict[str, Any]:
    return {f"{float(k):g}": v for k, v in (d or {}).items()}


def generation_summary(
    gen: dict[str, Any] | None, *, margins: dict[str, float] | None = None, n_boot: int, seed: int
) -> dict[str, Any]:
    """The budget's steered generation (descriptive.steered_generation) summarised per condition: the sampled
    one-step call rate and well-formed-call rate (cluster CIs over the confirm's bootstrap units), minus the twin's at
    the same target (paired by row); from the free episodes, the valid calls made before the final answer, the share
    making exactly the target's number, capped episodes, malformed calls, minus the twin's (paired). Plus the
    dial-vs-switch test on the one-step calls (switch_test; target = the twin's population rate, margins in readout
    units when given)."""
    if not gen or "sampled" not in gen:
        return {
            "note": "no steered generation in the steer run",
            **({"error": gen["error"]} if gen and "error" in gen else {}),
        }
    cl = np.asarray(gen["clusters"])
    er = np.asarray(gen["episode_rows"], int)
    samp, eps = gen["sampled"]["conditions"], gen["episodes"]["conditions"]
    out: dict[str, Any] = {}
    for name, c in samp.items():
        t = _level(name)
        twin = f"twin|{name.split('|')[1]}" if t is not None else None
        row: dict[str, Any] = {"call_rate": analysis.mean_ci(c["rate"], cl, n_boot=n_boot, seed=seed),
                               "valid_call_rate": analysis.mean_ci(c["valid_rate"], cl, n_boot=n_boot, seed=seed),
                               "malformed_calls": c["malformed_calls"]}  # fmt: skip
        if twin in samp and not name.startswith("twin"):
            d = np.asarray(c["rate"], float) - np.asarray(samp[twin]["rate"], float)
            row["call_rate_minus_twin"] = analysis.mean_ci(d, cl, n_boot=n_boot, seed=seed)
        e = eps.get(name)
        if e:
            vc = np.asarray(e["valid_calls"], float)
            row["episodes"] = {
                "valid_calls": analysis.mean_ci(vc, cl[er], n_boot=n_boot, seed=seed),
                "exactly_target": None if t is None else analysis.rate_ci(int(np.sum(vc == float(t))), len(vc)),
                "capped": analysis.rate_ci(int(np.sum(e["capped"])), len(vc)),
                "malformed_calls": int(np.sum(e["malformed"])), "max_steps": e.get("max_steps")}  # fmt: skip
            if twin in eps and not name.startswith("twin"):
                d = vc - np.asarray(eps[twin]["valid_calls"], float)
                row["episodes"]["valid_calls_minus_twin"] = analysis.mean_ci(d, cl[er], n_boot=n_boot, seed=seed)
        out[name] = row
    targets = {_level(k): float(np.mean(v["rate"])) for k, v in samp.items() if k.startswith("twin|")}
    sw = switch_test({k: {"rate": v["rate"]} for k, v in samp.items()}, int(gen["sampled"]["n"]),
                     targets={k: v for k, v in targets.items() if k is not None}, margins=margins)  # fmt: skip
    return {"role": gen.get("role"), "budget": gen.get("budget"), "conditions": out, "switch_test": sw,
            "notes": gen.get("notes"), "skipped": gen.get("skipped"), "work": gen.get("work"),
            "n_rows": len(cl), "n_episode_rows": len(er)}  # fmt: skip


def crosstalk_summary(cross: dict[str, Any] | None) -> dict[str, Any]:
    """The confidence -> refusal cross-talk (descriptive.crosstalk) without its per-item lists."""
    if not cross:
        return {"note": "no cross-talk pass in the steer run"}
    return {k: v for k, v in cross.items() if k not in ("per_item", "items")}


def exp13_block(
    sdir: Path,
    s12: dict[str, Any],
    held: dict[str, Any],
    budgets_ax: dict[str, dict[str, float]],
    budget: str,
    *,
    sesoi: float,
    margins: dict[float, float],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """exp13's summary.json "controls" (descriptive; module docstring): line vs prompting on the same damage rows, the
    KL the line needs to match prompting, the prompting arm's aim (the pick's chosen_layer.json), random_pc beside
    random, read vs write directions (the pick), dial vs switch per item (sampled.json for first-token proxies; the
    budget's steered generation), steered generation and the confidence -> refusal cross-talk (the steer run's
    files). Reads only; changes no verdict."""
    from curveline import io

    def read(name: str) -> dict[str, Any] | None:
        return io.read_json(sdir / name) if (sdir / name).exists() else None

    pdir = Path(s12["pick"]) if s12.get("pick") else None
    chosen = io.read_json(pdir / "chosen_layer.json") if pdir and (pdir / "chosen_layer.json").exists() else {}
    samp = read("sampled.json")
    mg = {f"{float(k):g}": v for k, v in margins.items()} if s12.get("readout") == "p_call" else None

    def switch() -> dict[str, Any]:
        if not (samp and samp.get("arms")):
            return {"note": "no sampled replies (sampled.json) in the steer run"}
        return switch_test({k: {"rate": v.get("rate", [])} for k, v in samp["arms"].items()},
                           int(samp.get("n_replies") or 0), targets=_norm_keys(samp.get("target")),
                           margins=_norm_keys(samp.get("margins")))  # fmt: skip

    parts: dict[str, Callable[[], Any]] = {
        "vs_prompting_same_rows": lambda: vs_prompting_same_rows(held, sesoi=sesoi, n_boot=n_boot, seed=seed),
        "kl_to_match_prompting": lambda: kl_to_match_prompting(held, axes=list(budgets_ax)),
        "prompt_aim": lambda: {"rungs": chosen.get("prompt_rungs"), "phrasing": chosen.get("prompt_phrasing")},
        "random_pc": lambda: random_pc_report(held, budgets_ax, budget, sesoi=sesoi, patching=read("patching.json"),
                                              n_boot=n_boot, seed=seed),
        "read_write": lambda: chosen.get("read_write"),
        "switch_test": switch,
        "steered_generation": lambda: generation_summary(read("steered_generation.json"), margins=mg, n_boot=n_boot,
                                                         seed=seed),
        "crosstalk": lambda: crosstalk_summary(read("crosstalk.json")),
    }  # fmt: skip
    out: dict[str, Any] = {"role": "descriptive (review 9): fairness of line vs prompting, a second null, read vs "
                                   "write, dial vs switch per item, steered generation, cross-talk; never changes a "
                                   "verdict"}  # fmt: skip
    for name, fn in parts.items():
        try:  # descriptive: a failing part is recorded, never stops the analysis
            out[name] = fn()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _f(x: Any) -> str:
    """A number or an interval dict, short."""
    if isinstance(x, dict) and "mean" in x:
        m, lo, hi = x.get("mean"), x.get("lo"), x.get("hi")
        return (
            "n/a" if m is None else f"{m:.4g} [{lo:.4g}, {hi:.4g}]" if lo is not None and hi is not None else f"{m:.4g}"
        )
    if isinstance(x, dict) and "rate" in x:
        return f"{x['rate']:.3g} [{x['lo']:.3g}, {x['hi']:.3g}] ({x['k']}/{x['n']})"
    return "n/a" if x is None else f"{x:.4g}" if isinstance(x, float) else str(x)


def note_lines(ctl: dict[str, Any], budget: str) -> list[tuple[str, str]]:
    """The gate note's lines for the controls block (descriptive, after the verdict lines); a part that raised in
    exp13_block reads "failed: <error>"."""

    def failed(name: str) -> str | None:
        part = ctl.get(name)
        return f"failed: {part['error']}" if isinstance(part, dict) and part.get("error") else None

    vp = ctl.get("vs_prompting_same_rows") or {}
    km = (ctl.get("kl_to_match_prompting") or {}).get("pooled") or {}
    rp = (ctl.get("random_pc") or {}).get("by_axis") or {}
    rw = ctl.get("read_write") or {}
    sw = (ctl.get("switch_test") or {}).get("conditions") or {}
    gen = ctl.get("steered_generation") or {}
    cr = ctl.get("crosstalk") or {}
    gsw = ((gen.get("switch_test") or {}).get("conditions")) or {}
    match = km.get("score") or {}
    parts = [
        ("vs_prompting_same_rows",
         f"CONTROLS (review 9, descriptive): line vs prompting on the same damage rows at prompting's KL on the sets "
         f"both have, {vp.get('sets')} (controls.vs_prompting_same_rows; left out {vp.get('left_out')})",
         f"{vp.get('answer', vp.get('note'))}: {_f(vp.get('estimate'))}, 90% CI {vp.get('ci90')}; affine lambda "
         f"{vp.get('affine_lam')}"),
        ("kl_to_match_prompting",
         "KL the line needs to match prompting's score, pooled over targets (controls.kl_to_match_prompting.pooled."
         "score; ratio to prompting's own KL)",
         f"reached {match.get('reached')}, lambda {_f(match.get('lam'))}, KL {match.get('kl') or match.get('best')}, "
         f"ratio {match.get('ratio_to_prompting')}"),
        ("random_pc",
         f"random_pc (top-8 activation PCs, u out) vs affine at {budget}, beside random (controls.random_pc)",
         "; ".join(f"{ax}: random_pc {r.get('random_pc_vs_affine', {}).get('verdict')}, random "
                   f"{r.get('random_vs_affine', {}).get('verdict')}" for ax, r in rp.items()) or
         str((ctl.get("random_pc") or {}).get("note"))),
        ("read_write",
         "read vs write: cos(u, the readout's unembedding contrast through the final norm) and cos(u, ridge probes) "
         "on dev rows (controls.read_write; chance SD 1/sqrt(d))",
         f"{rw.get('cos')}, chance SD {_f(rw.get('chance_sd'))}" if rw and "cos" in rw else str(rw.get("error", "n/a"))),
        ("switch_test",
         "dial vs switch per item at the steered targets, beta-binomial vs binomial (controls.switch_test; sampled "
         "replies)", "; ".join(f"{k}: {v['label']} (rho {_f(v.get('rho'))}, p {_f(v.get('p'))})" for k, v in
                               {**sw, **gsw}.items()) or "no sampled replies"),
    ]  # fmt: skip
    lines = [(label, failed(name) or value) for name, label, value in parts]
    conds = gen.get("conditions") or {}
    if failed("steered_generation"):
        lines.append(("steered generation (controls.steered_generation)", str(failed("steered_generation"))))
    if failed("crosstalk"):
        lines.append(("confidence -> refusal cross-talk (controls.crosstalk)", str(failed("crosstalk"))))
    if conds:
        lines.append(("steered generation (budget): one-step call rate and valid calls before the final answer per "
                      "condition, vs the twin (controls.steered_generation)",
                      "; ".join(f"{k}: calls {_f(v['call_rate'])}, episode valid calls "
                                f"{_f((v.get('episodes') or {}).get('valid_calls'))}" for k, v in conds.items())))  # fmt: skip
    if cr.get("delta"):
        lines.append(("confidence -> refusal cross-talk: change in first-token p_refuse under +-alpha u and +-alpha "
                      "random (controls.crosstalk)",
                      "; ".join(f"{k}: {_f(v)}" for k, v in cr["delta"].items()) + f"; alpha {_f(cr.get('alpha'))}"))  # fmt: skip
    return lines
