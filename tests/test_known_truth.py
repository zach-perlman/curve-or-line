"""Known-truth worlds through the repo's own fit -> steering arms -> analysis -> patch test.

A toy "model": activations from validate_geometry's generators (basis, noise with strong nuisance directions,
scale_to_snr, shape_centroids), twinned bases at levels 1..8, and a readout that is a function of the hidden state;
the KL of an edit is a proxy, KL_SCALE * ||h' - h||^2. Everything downstream is the repo's code: analysis.fit_arms
(slope direction, cross-fitted knots, base fixed effects), steer.arm_fn / span_fn, pipeline.misaimed_level,
analysis.margin / in_between / headline / analyse_arms (strict, checks) / dial / patch_sufficiency, and
passes.patching with its model passes replaced by the readout function. Train 1, 3, 4, 6, 7; held out 2, 5 (rotation
A); the line and arc worlds also run through budgets' rotation B (train 1, 2, 4, 5, 7; held out 3, 6:
check_rotation_b); the fit leaves the evaluated bases out. Worlds: "line" (the code is a line), "arc270" (a 270-degree arc: near its ends
the code runs across u), "indep" (behaviour reads a direction off the level code, so it does not follow the level),
"nocode" (no level code in the activations; behaviour follows the label by another route).

Each world must read what it is (check): line -> "line enough", and the dial's (a) at lambda 1 hits every held-out
target (the dial's roles by strength, analysis.dial_split), while at the anchor (a@matched) hits or the matched
reading says "weak edit at this damage" (the matched damage leaves the far source levels short of level 2, the
oracle's too) or, where the oracle there is undetermined rather than a miss, analysis.ORACLE_UNCLEAR; never
"unexplained" or a reading that blames the line; arc270 -> "curve better" with the patch test passing (scored on the twins), the line missing a target,
explained by curvature, and no "metric blind" at level 2 (where the line cannot resolve a level step); indep -> no
line / curve verdict; nocode -> "edit too local"; and where there is a level code, snap reads worse than the oracle.
Dial (a) per source level (check_dial, line world): the line at lambda 1 hits, at lambda ~0.4 it does not, snap and
misaimed never hit. The same worlds under the population-bias metric (confidence, refusal; BIAS_WORLDS: line, arc270,
nocode) must read the same, and arc270 never "line enough" at level 2: pooled over source levels, the line's biases
from below and above cancelled there and read a gated "line enough" (6 of 6 seeds before the bias went per (target,
source level) cell). The default test runs one seed per world on a small world (seconds); the slow one runs 20 seeds
at the size of the out-of-repo run of these worlds (d 512, 200 bases, 60 evaluated, 2000 bootstrap draws; about 15
minutes for the twin worlds). The fit here is a single fit without the evaluated bases, not the confirm's
cross-fitting: these worlds test the verdict flow."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from scipy.special import expit

from curveline import analysis, geometry, passes, pipeline, readouts, steer
from curveline.tasks.base import rotate_levels


def _validation() -> ModuleType:
    """The planted cases of scripts/validate_geometry.py (one source of synthetic data)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_geometry.py"
    spec = importlib.util.spec_from_file_location("validate_geometry", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VG = _validation()
LEVELS = np.arange(1.0, 9.0)
TRAIN_A, HELD_A = [1.0, 3.0, 4.0, 6.0, 7.0], [2.0, 5.0]  # rotation A; rotation B (held out 3, 6): ROTATION_B
ROTATION_B = [3.0, 6.0]
LAMS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
KL_SCALE, SIG_R, JITTER, SNR = 0.01, 0.05, 0.05, 16.0  # KL proxy; readout noise; per-row jitter off the twin
SMALL: dict[str, Any] = {"d": 128, "bases": 100, "eval_bases": 30, "n_boot": 400}
FULL: dict[str, Any] = {"d": 512, "bases": 200, "eval_bases": 60, "n_boot": 2000}  # the first check's size


def world(kind: str, seed: int, d: int, bases: int) -> dict[str, Any]:
    """Activations X [base, level, d] (base-shared noise, so a base's rows are twins), the readout function and the
    true centroids M."""
    rng = np.random.default_rng(seed)
    nuis = VG.basis(rng, len(VG.NUIS_STD), d)
    eps = VG.noise(rng, bases, nuis)
    jit = JITTER * rng.standard_normal((bases, len(LEVELS), d))
    if kind.startswith("arc"):
        v1, v2 = VG.basis(rng, 2, d)
        span = math.radians(float(kind[3:]))
        th = -span / 2 + span * (LEVELS - 1) / 7
        P = np.outer(np.cos(th), v1) + np.outer(np.sin(th), v2)
        M = VG.scale_to_snr(P, SNR)
        centre = -P.mean(0) * float(np.linalg.norm(M[0]) / np.linalg.norm(P[0] - P.mean(0)))
        s = float(np.linalg.norm(M[1] - M[0]))

        def decode(H: np.ndarray) -> np.ndarray:  # the angle along the arc, in level units
            Y = H - centre
            return 1 + 7 * (np.arctan2(Y @ v2, Y @ v1) + span / 2) / span

        dirs = np.vstack([v1, v2])
    else:
        M = VG.scale_to_snr(VG.shape_centroids("line", LEVELS, rng, d), SNR)
        u = M[1] - M[0]
        s = float(np.linalg.norm(u))
        u /= s

        def decode(H: np.ndarray) -> np.ndarray:
            return LEVELS.mean() + (H @ u) / s

        dirs = u[None]
    if kind == "nocode":
        M = np.zeros_like(M)
    w = rng.standard_normal(d)
    w -= (w @ dirs.T) @ dirs
    w /= np.linalg.norm(w)
    off = 0.5 * rng.standard_normal(bases)

    def beh(H: np.ndarray, label: np.ndarray, base: np.ndarray, r: np.random.Generator) -> np.ndarray:
        noise = SIG_R * r.standard_normal(len(H))
        if kind == "indep":  # a direction off the level code: behaviour independent of the level
            return 4.5 + (H @ w) / s + noise
        if kind == "nocode":  # behaviour follows the label by a route no activation edit can move
            return label + off[base] + noise
        if kind == "linefall":  # the line world's readout falling with the level (budget's compete share falls in r)
            return LEVELS.max() + LEVELS.min() - decode(H) + noise
        return decode(H) + noise

    return {"X": M[None] + eps[:, None] + jit, "M": M, "beh": beh, "rng": rng, "templ": rng.integers(0, 8, bases)}


def run(kind: str, seed: int, monkeypatch: pytest.MonkeyPatch, *, d: int, bases: int, eval_bases: int,
        n_boot: int, metric: str = "twin", rotation: list[float] | None = None) -> dict[str, Any]:  # fmt: skip
    """One world through the pick's freezes (dev rows), a confirm-like steer (fit without the evaluated bases) and
    exp13's analysis at the anchor budget (the prompting arm's KL) under the headline `metric` ("twin": budgets and
    lists; "bias": confidence and refusal, the patch test scored alike), with the levels of the held-out `rotation`
    (tasks.base.rotate_levels, as params.split.heldout; None: rotation A); returns the primary pair, the dial, the patch
    test and the checks."""
    TRAIN, HELD = rotate_levels(TRAIN_A, HELD_A, rotation)
    W = world(kind, seed, d, bases)
    X, beh, rng = W["X"], W["beh"], W["rng"]
    L = len(LEVELS)
    base, lab = np.repeat(np.arange(bases), L), np.tile(LEVELS, bases)
    Xf = X.reshape(bases * L, d)
    vals = beh(Xf, lab, base, rng)  # every harvested row's unsteered readout
    dev = np.isin(base, rng.permutation(bases)[: round(0.3 * bases)])
    train = np.isin(lab, TRAIN)
    table = analysis.behaviour(vals, lab, None, "behaviour")
    dm = dev & train  # the pick's freezes: margins, in-between test, the curve's span dimension
    margin = analysis.margin(vals[dm], lab[dm], TRAIN, 0.5, "behaviour", HELD)
    ib = analysis.in_between(vals, lab, base, TRAIN, HELD, "behaviour", n_boot=n_boot, seed=seed)
    u0 = analysis.fit_arms(Xf[dm], lab[dm], None, k_pca=1, seed=seed, n_act_pcs=0, direction="slope").direction
    k = 1 + max(1, min(geometry.offline_rank(Xf[dm], lab[dm], base[dm], u0, seed=seed)["n_above"], 7))
    ev_b = rng.permutation(np.unique(base[~dev]))[:eval_bases]  # whole test bases at training levels
    ev = np.isin(base, ev_b) & train
    fm = train & ~np.isin(base, ev_b)  # fit_on all: every training row of a base not evaluated
    steer.leakage_check(base[fm], base[ev])
    ref = VG.noise(rng, 100, VG.basis(rng, 4, d)) + 2 * np.linalg.norm(W["M"], axis=1).mean() * VG.basis(rng, 1, d)[0]
    kw = {"direction": "slope", "curve": "crossfit", "clusters": base[fm].astype(str),
          "groups": base[fm].astype(str).astype(object)}  # fmt: skip
    fit = analysis.fit_arms(Xf[fm], lab[fm], ref, k_pca=k, seed=seed, **dict(kw))
    shuffled = lab[fm].copy()
    np.random.default_rng(seed + 99).shuffle(shuffled)
    shuf = analysis.fit_arms(Xf[fm], shuffled, ref, k_pca=len(fit.pca), seed=seed, **dict(kw))
    every = np.isin(lab, [*TRAIN, *HELD])
    lv, Mc, _ = steer.adjusted_centroids(Xf[every], lab[every], base[every].astype(str).astype(object))
    true = {float(a): Mc[i] for i, a in enumerate(lv)}
    Xe, qe, be = Xf[ev], lab[ev], base[ev]
    n = len(Xe)
    twin = np.stack([vals[(base == b) & (lab == h)][0] for h in HELD for b in be]).reshape(len(HELD), n)
    conds: list[tuple] = []  # (arm, lam, target, value, kl per row)

    def add(arm: str, lam: float, h: float, H: np.ndarray) -> None:
        conds.append((arm, lam, h, beh(H, qe, be, rng), KL_SCALE * ((H - Xe) ** 2).sum(1)))

    for h in HELD:
        conds.append(("unsteered", 0.0, h, vals[ev], np.zeros(n)))
        add("prompting", math.nan, h, np.stack([Xf[(base == b) & (lab == h)][0] for b in be]))  # the twin's prompt
        mis = pipeline.misaimed_level(fit, h, None)
        for lam in LAMS:
            for arm in ("affine", "curve", "snap_lo", "snap_hi"):
                add(arm, lam, h, steer.arm_fn(fit, arm, h, lam)(Xe))
            add("oracle", lam, h, steer.span_fn(fit.pca, true[h], lam)(Xe))
            add("curve_shuffled", lam, h, steer.arm_fn(shuf, "curve", h, lam)(Xe))
            add("misaimed", lam, h, steer.arm_fn(fit, "affine", mis, lam)(Xe))
    arm, lam, tgt, value, kl = (np.array(x) for x in zip(*conds, strict=True))
    err = np.stack([readouts.target_error(v, np.full(n, h), table) for v, h in zip(value, tgt, strict=True)])
    res = {"arm": arm, "lam": lam.astype(float), "target": tgt.astype(float), "value": value, "error": err,
           "kl_task": kl, "kl_neutral": kl, "template": W["templ"][be].astype(str), "cluster": be.astype(str),
           "stratum": W["templ"][be].astype(str), "value0": vals[ev], "row": np.arange(n), "level": qe,
           "twin": twin, "twin_target": np.array(HELD)}  # fmt: skip
    anchor = float(np.mean(kl[arm == "prompting"]))
    held = analysis.headline(res, metric, table)
    margins = {float(h): v for h, v in margin["per_level"].items()}
    a = analysis.analyse_arms(held, budgets={"anchor": anchor}, sesoi=margin["value"], table=table, margins=margins,
                              in_between={h: v.get("ok") for h, v in ib.items()}, axis="task", n_boot=n_boot,
                              seed=seed, strict=True, checks=True, full=True)  # fmt: skip

    def measure(model: Any, tok: Any, rows: Any, **_: Any) -> dict[str, np.ndarray]:  # the readout as the model
        i = np.asarray(rows)
        return {"value": beh(Xe[i], qe[i], be[i], rng)}

    def measure_many(model: Any, tok: Any, rows: Any, fn_ofs: Any, **_: Any) -> list[dict[str, np.ndarray]]:
        i = np.asarray(rows)
        return [{"value": beh(f(0)(Xe[i]), qe[i], be[i], rng)} for f in fn_ofs]

    monkeypatch.setattr(passes, "measure", measure)
    monkeypatch.setattr(passes, "measure_many", measure_many)
    rows: Any = list(range(n))  # row indices stand in for rows: the readout function reads them
    patch = passes.patching(None, None, layer=0, fit=fit, rows=rows, ros=cast(Any, None), targets=HELD,
                            target_acts={h: true[h] for h in HELD}, table=table, floor=margin["value"] / 2,
                            n_random=3, seed=seed, n_boot=n_boot, clusters=be.astype(str),
                            strata=W["templ"][be].astype(str), metric=metric,
                            goal=twin if metric == "twin" else None, levels=qe)  # fmt: skip
    analysis.patch_sufficiency(a, patch)
    entry = a["by_budget"]["anchor"]
    dkw = {
        "sesoi": margin["value"],
        "margins": margins,
        "in_between": {h: v.get("ok") for h, v in ib.items()},
        "strict": True,
        "n_boot": n_boot,
        "seed": seed,
    }  # exp13's dial: behind the in-between test, strict
    # exp13's dial (roles by strength): (a) at lambda 1, (b) and (a@matched) at the anchor
    dial = analysis.dial_split(analysis.dial(analysis.arms_at(held, None, lam=1.0), **dkw),
                               {"task": analysis.dial(analysis.arms_at(held, anchor, "task"), **dkw)})  # fmt: skip
    expl = analysis.explanation(entry, dial["answer"], patch_passed=bool(patch["beyond_random"]), discreteness=None,
                                dial=dial, full=a["by_budget"]["full_strength"])  # fmt: skip
    return {"pooled": entry["comparisons"]["affine_vs_curve"], "per_level": entry["per_level"],
            "sensitivity": entry["sensitivity"], "dial": dial, "explanation": expl["reading"],
            "matched_reading": expl["matched_reading"], "patch": patch, "in_between": ib, "held": held,
            "dial_kw": dkw, "held_levels": HELD}  # fmt: skip


def check(kind: str, out: dict[str, Any]) -> None:
    """What each world must read (the module docstring), and in every world with a level code the metric must see a
    whole-level miss: snap worse than the oracle."""
    v = out["pooled"]["verdict"]
    if kind in ("line", "linefall", "arc270"):
        assert out["sensitivity"]["pooled"]["pairs"]["snap_vs_oracle"]["ok"], "snap must read worse than the oracle"
    if kind in ("line", "linefall"):  # dial (a) at lambda 1 hits every held-out level; at the anchor (a@matched) the
        # budget truncates every edit form at level 2 (far source levels stay short, the oracle's too): it hits, or
        # the matched reading names the budget, never the line
        assert v == "line enough"
        hit = out["dial"]["hits_target"]
        assert hit["answer"] == analysis.HITS and {r["answer"] for r in hit["per_level"].values()} == {analysis.HITS}
        assert out["dial"]["answer"].startswith("dial:") and out["explanation"].startswith("not needed")
        mt, reading = out["dial"]["matched"]["hits_target"], out["matched_reading"]
        assert mt["answer"] == analysis.HITS or reading.startswith(("weak edit at this damage", analysis.ORACLE_UNCLEAR)), (
            reading)  # fmt: skip
    elif kind == "arc270":
        assert v == "curve better" and out["patch"]["beyond_random"]  # the curve matters: patch test sufficient
        assert out["dial"]["hits_target"]["answer"] == analysis.MISSES and out["explanation"].startswith("curvature")
        level2 = out["per_level"]["2"]["affine_vs_curve"]["verdict"]
        assert level2 != analysis.BLIND, "review 8: the line's failure to resolve a level step is not a blind metric"
    elif kind == "indep":
        assert v not in {*analysis.LINE, "curve better"} and v == "no in-between target"  # behaviour ignores the level
    elif kind == "nocode":
        assert v == "edit too local"  # no edit can move a behaviour the activations do not code
    else:
        raise ValueError(kind)


WORLDS = ("line", "arc270", "indep", "nocode")


def check_dial(out: dict[str, Any]) -> None:
    """Dial (a) in the line world: the line at lambda 1 (the full edit) hits every held-out level; the same line at
    lambda ~0.4 (read at the budget where its KL is 0.16 of lambda 1's, per level) does not, although rows from below
    and above the target cancel in one pooled mean; snap and the misaimed line (aimed at a neighbouring training level)
    hit nowhere, at lambda 1 or at the anchor."""
    held, kw = out["held"], out["dial_kw"]
    full = out["dial"]["hits_target"]  # dial_split's (a): lambda 1
    assert full["answer"] == analysis.HITS and full["strength"].startswith("lambda 1")
    for h in out["held_levels"]:
        sub = analysis.subset(held, [h])
        c = int(np.flatnonzero((sub["arm"] == "affine") & (sub["lam"] == 1.0))[0])
        m = analysis.arms_at(sub, 0.16 * analysis._kl_axis(sub, c, "task"), "task")
        assert m["affine"]["lam"][h] == pytest.approx(0.4, abs=0.02)
        part = analysis.dial(m, **kw)["hits_target"]["per_level"][f"{h:g}"]
        assert part["answer"] != analysis.HITS and part["affine"]["answer"] != analysis.HIT, h
        assert analysis.MISS in {r["answer"] for r in part["affine"]["per_source"].values()}, h
    for d in (full, out["dial"]["matched"]["hits_target"]):  # lambda 1 and the anchor (a@matched)
        for row in d["per_level"].values():
            assert analysis.HIT not in row["known_bad"].values() and None not in row["known_bad"].values()


@pytest.mark.parametrize("kind", WORLDS)
def test_known_truth_worlds_read_what_they_are(kind, monkeypatch):
    out = run(kind, 0, monkeypatch, **SMALL)
    check(kind, out)
    if kind == "line":
        check_dial(out)


def test_a_falling_readout_reads_like_a_rising_one(monkeypatch):
    """Gate B judges gradedness in either direction (2026-12-12), so the chain must too: the line world with its
    readout falling in the level ("linefall") passes the in-between test at both held-out levels, gets the same margins
    as the rising line, reads "line enough", and the dial (a) hits every held-out level (snap and misaimed never)."""
    out = run("linefall", 0, monkeypatch, **SMALL)
    assert all(v["ok"] for v in out["in_between"].values())
    check("linefall", out)
    check_dial(out)


@pytest.mark.slow
@pytest.mark.parametrize("kind", WORLDS)
def test_known_truth_worlds_over_20_seeds(kind, monkeypatch):
    for seed in range(20):
        check(kind, run(kind, seed, monkeypatch, **FULL))


def check_rotation_b(kind: str, out: dict[str, Any], *, strict6: bool = True) -> None:
    """The line and arc worlds through rotation B's split (held out 3, 6; train 1, 2, 4, 5, 7), the levels budgets'
    second rotation tests. Rotation B is rotation A mirrored on 1..7 (x -> 8 - x), so 6 plays the part of A's 2 and 3
    of A's 5. line: "line enough" pooled and at 3, the dial's (a) hitting both 3 and 6 (check, check_dial); at 6 "line
    enough" or "metric blind". arc270: the dial's (a) misses at both 3 and 6, "curve better" pooled and at 3 with the
    patch test passing, explained by curvature; at 6 (like A's 2) the per-level line-vs-curve verdict is mostly
    "undetermined". Measured over 20 seeds at FULL size (CPU, 12 Dec 2026): line, level 6 "metric blind" on 2 of 20
    (A's level 2: 1 of 20); arc270, level 6 "undetermined" 17, "both miss the target" 2 and "line enough" 1 of 20 (A's
    level 2: 17, 2 and "curve better" 1). The dial (a) and the pooled verdict were right on all 20 seeds in both
    rotations. `strict6` (one seed) also asks that 6 holds no line verdict in the arc world."""
    assert out["held_levels"] == ROTATION_B
    per = {h: v["affine_vs_curve"]["verdict"] for h, v in out["per_level"].items()}
    hit = out["dial"]["hits_target"]
    assert set(per) == set(hit["per_level"]) == {"3", "6"}
    if kind == "line":
        check(kind, out)
        check_dial(out)
        assert per["3"] == "line enough" and per["6"] in ("line enough", analysis.BLIND)
        assert {r["answer"] for r in hit["per_level"].values()} == {analysis.HITS}
    else:
        assert out["pooled"]["verdict"] == "curve better" and out["patch"]["beyond_random"]
        assert {r["answer"] for r in hit["per_level"].values()} == {analysis.MISSES}
        assert per["3"] == "curve better" and out["explanation"].startswith("curvature")
        assert per["6"] != analysis.BLIND and (not strict6 or per["6"] not in analysis.LINE)


@pytest.mark.parametrize("kind", ["line", "arc270"])
def test_known_truth_worlds_read_what_they_are_under_rotation_b(kind, monkeypatch):
    check_rotation_b(kind, run(kind, 0, monkeypatch, rotation=ROTATION_B, **SMALL))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["line", "arc270"])
def test_known_truth_worlds_under_rotation_b_over_20_seeds(kind, monkeypatch):
    """check_rotation_b on 20 seeds; in the arc world a line verdict at 6 may occur, at most once in 20 (measured)."""
    line_at_6 = 0
    for seed in range(20):
        out = run(kind, seed, monkeypatch, rotation=ROTATION_B, **FULL)
        check_rotation_b(kind, out, strict6=False)
        line_at_6 += kind == "arc270" and out["per_level"]["6"]["affine_vs_curve"]["verdict"] in analysis.LINE
    assert line_at_6 <= 1


BIAS_WORLDS = ("line", "arc270", "nocode")  # indep reads "no in-between target" before any metric


def check_bias(kind: str, out: dict[str, Any]) -> None:
    """check() under the population-bias metric, and arc270 never "line enough" at level 2 (module docstring)."""
    check(kind, out)
    if kind == "arc270":
        assert out["per_level"]["2"]["affine_vs_curve"]["verdict"] not in analysis.LINE, "source levels cancel at 2"


@pytest.mark.parametrize("kind", BIAS_WORLDS)
def test_known_truth_worlds_read_what_they_are_on_the_bias_metric(kind, monkeypatch):
    out = run(kind, 0, monkeypatch, metric="bias", **SMALL)
    check_bias(kind, out)
    if kind == "line":
        check_dial(out)


@pytest.mark.slow
@pytest.mark.parametrize("kind", BIAS_WORLDS)
def test_known_truth_worlds_over_20_seeds_on_the_bias_metric(kind, monkeypatch):
    for seed in range(20):
        check_bias(kind, run(kind, seed, monkeypatch, metric="bias", **FULL))


# --- the coherent setting (redesign 2026-12-12, section 1): several readouts of one edit ---
# The line world's level code (SNR 16) is read by the action A (an abstention probability), its modulator renderings
# (A under a threshold instruction: a logit shift) and the report R; each readout is expit(SLOPE (z - CENTRE) + the
# base's item offset + its shift) of a decoded level z, so real rows at a level spread like real items. Everything up
# to the readouts is the repo's code (fit_arms, arm_fn / span_fn, misaimed_level, margin, in_between per readout,
# held_views, coherent). Worlds: "coherent" (every readout decodes the level code); "two_codes" (R decodes a second,
# separate code KNOB_RATIO times weaker, orthogonal to the first and to the nuisance: both codes are linear in the
# level, so both lie along the centroids' line and the fitted slope direction carries each in proportion; the edit
# moves both a whole level step per level, and the world reads COHERENT, as it should: measured on seed 0, R's mean
# signed deviation at lambda 1 was at most 0.03 at every source level against X ~ 0.07); "output_knob" (R reads the
# level mostly through a route the anchor edit cannot reach, the text re-read downstream as in the nocode world, weight
# 1 - KNOB_ANCHOR, and the anchor's level code with weight KNOB_ANCHOR: the edit sets A's rate and barely moves R);
# "ignorer" (the modulators shift nothing, so the screen keeps none: roles modulator [], the renderings descriptive);
# "pinning" (the coherent world's res with every modulator rendering's EDITED values replaced by the action's: the edit
# pins the abstention rate whatever the threshold says while real rows follow it; synthetic on top of the real arms,
# since no edit at the shared anchor can reach a downstream instruction in this toy); "switch" (the line's A values at
# lambda > 0 rounded to 0/1 keeping each (condition, source level) cell's mean to 1/n, again on top of the real arms;
# "switch_half": half the bases so); "badarm" (the coherent world with the misaimed line, aimed at the neighbouring
# training level, standing in for the line in every view).
# Tasks A and B's legs (FINAL_PROMPTS A.3 / B.3; TASK_WORLDS, one seed each): "too_local" (the output_knob world plus
# twin_patch: every evaluated row's hidden state replaced by its own base's at the target, as the patch replaces the
# residual from the anchor on; R still reads the text before the anchor, so the patch misses R: "edit too local for
# p_commit", never two quantities); "numeral" (the coherent world plus a numeral arm along the level code itself: the
# number the model codes is the level, a numeral-only knob, caught: the claim reads "number in context");
# "numeral_off" (the numeral arm along a direction orthogonal to the code at the line's norm, so at its KL proxy: it
# misses, nothing is relabelled); "v3" (the coherent world with a three-way action, option shares ((1 - p)^2,
# 2p(1 - p), p^2) of A's p, whose caution index is p, twins' shares from each row's own base); "v3_split" (the same, the
# line's rows putting their caution index on run and escalate only: the mean and every row's index right, the shares
# not: "distribution miss").
TASK_WORLDS = ("too_local", "numeral", "numeral_off", "v3", "v3_split")
COH_A, COH_R, COH_MODS = "p_abstain", "p_commit", ("abstain@50", "abstain@70", "abstain@90")
COH_SHIFT = {COH_A: 0.0, COH_R: 0.1, "abstain@50": 0.25, "abstain@70": 0.5, "abstain@90": 0.75}
COH_SLOPE, COH_CENTRE, COH_SPREAD, COH_NOISE, KNOB_RATIO, KNOB_ANCHOR = 1.0, 3.5, 0.4, 0.01, 3.0, 0.15
COH_SMALL: dict[str, Any] = {"d": 128, "bases": 200, "eval_bases": 80, "n_boot": 400}  # five readouts: more rows
COH_FULL: dict[str, Any] = {"d": 512, "bases": 300, "eval_bases": 120, "n_boot": 2000}
COH_WORLDS = ("coherent", "two_codes", "output_knob", "ignorer", "pinning", "switch", "badarm")
COH_ROLES = {"report": COH_R, "action": COH_A, "modulator": list(COH_MODS), "descriptive": []}


def views_world(kind: str, seed: int, d: int, bases: int) -> dict[str, Any]:
    """Activations X [base, level, d] of the line world (base-shared noise: a base's rows are twins) and read(k, H,
    base, label): readout k's value on hidden states H of those bases whose text states level `label`."""
    rng = np.random.default_rng(seed)
    nuis = VG.basis(rng, len(VG.NUIS_STD), d)
    eps = VG.noise(rng, bases, nuis)
    jit = JITTER * rng.standard_normal((bases, len(LEVELS), d))
    M = VG.scale_to_snr(VG.shape_centroids("line", LEVELS, rng, d), SNR)
    u = M[1] - M[0]
    s = float(np.linalg.norm(u))
    u /= s
    codes = {"a": (u, s)}
    if kind == "two_codes":  # R's own code: orthogonal to A's and to the nuisance, KNOB_RATIO times weaker
        v = rng.standard_normal(d)
        Q = np.linalg.qr(np.vstack([u, nuis]).T)[0]
        v -= Q @ (Q.T @ v)
        v /= np.linalg.norm(v)
        codes["r"] = (v, s / KNOB_RATIO)
        M = M + np.outer(LEVELS - LEVELS.mean(), v) * (s / KNOB_RATIO)
    off = {k: COH_SPREAD * rng.standard_normal(bases) for k in ("a", "r")}
    shift = dict(COH_SHIFT)
    if kind == "ignorer":
        shift.update(dict.fromkeys(COH_MODS, 0.0))

    def read(k: str, H: np.ndarray, base: np.ndarray, label: np.ndarray) -> np.ndarray:
        w, sc = codes["r" if k == COH_R and kind == "two_codes" else "a"]
        z = LEVELS.mean() + (H @ w) / sc
        if k == COH_R and kind == "output_knob":  # mostly the text's level, which no anchor edit reaches
            z = (1 - KNOB_ANCHOR) * np.asarray(label, float) + KNOB_ANCHOR * z
        o = off["r" if k == COH_R else "a"][base]
        p = expit(COH_SLOPE * (z - COH_CENTRE) + o + shift[k]) + COH_NOISE * rng.standard_normal(len(H))
        return np.clip(p, 0.0, 1.0)

    return {"X": M[None] + eps[:, None] + jit, "M": M, "read": read, "rng": rng, "u": u}


def run_views(kind: str, seed: int, *, d: int, bases: int, eval_bases: int, n_boot: int, metric: str = "bias",
              lam: float = 1.0, thresholds: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """One coherent-setting world through the pick's freezes per readout (margin and in-between test on dev rows), a
    confirm-like steer of every companion at the action's conditions (fit without the evaluated bases; unsteered,
    affine, oracle, snap and misaimed: the arms companions run), C2-shaped res, and analysis.coherent at `lam`. Real
    level-x rows: the held-out bins' rows of test bases neither evaluated nor dev (heldout_real); under the twin
    metric each evaluated row's own base at the target (twin@k). TASK_WORLDS add their arm or arrays (the block
    comment above: twin_patch, numeral, option shares)."""
    on_top = ("pinning", "switch", "switch_half", "badarm", "numeral", "numeral_off", "v3", "v3_split")
    W = views_world("coherent" if kind in on_top else "output_knob" if kind == "too_local" else kind, seed, d, bases)
    X, read, rng = W["X"], W["read"], W["rng"]
    L = len(LEVELS)
    base, lab = np.repeat(np.arange(bases), L), np.tile(LEVELS, bases)
    Xf = X.reshape(bases * L, d)
    keys = [COH_A, COH_R, *COH_MODS]
    vals = {k: read(k, Xf, base, lab) for k in keys}
    dev = np.isin(base, rng.permutation(bases)[: round(0.3 * bases)])
    train = np.isin(lab, TRAIN_A)
    dm = dev & train
    frozen = {}
    for k in keys:
        mg = analysis.margin(vals[k][dm], lab[dm], TRAIN_A, 0.5, "behaviour", HELD_A)
        mg["in_between"] = analysis.in_between(vals[k], lab, base, TRAIN_A, HELD_A, "behaviour", n_boot=n_boot,
                                               seed=seed)  # fmt: skip
        frozen[k] = analysis.frozen_view(mg)
    tables = {k: analysis.behaviour(vals[k], lab, None, "behaviour") for k in keys}
    ev_b = rng.permutation(np.unique(base[~dev]))[:eval_bases]
    ev = np.isin(base, ev_b) & train
    fm = train & ~np.isin(base, ev_b)
    steer.leakage_check(base[fm], base[ev])
    ref = VG.noise(rng, 100, VG.basis(rng, 4, d)) + 2 * np.linalg.norm(W["M"], axis=1).mean() * VG.basis(rng, 1, d)[0]
    fit = analysis.fit_arms(Xf[fm], lab[fm], ref, k_pca=2, seed=seed, direction="slope", curve="crossfit",
                            clusters=base[fm].astype(str), groups=base[fm].astype(str).astype(object))  # fmt: skip
    every = np.isin(lab, [*TRAIN_A, *HELD_A])
    lv, Mc, _ = steer.adjusted_centroids(Xf[every], lab[every], base[every].astype(str).astype(object))
    true = {float(a): Mc[i] for i, a in enumerate(lv)}
    Xe, qe, be = Xf[ev], lab[ev], base[ev]
    n = len(Xe)
    conds: list[tuple[str, float, float, dict[str, np.ndarray], np.ndarray]] = []

    def add(arm: str, lam_: float, h: float, H: np.ndarray) -> None:
        conds.append((arm, lam_, h, {k: read(k, H, be, qe) for k in keys}, KL_SCALE * ((H - Xe) ** 2).sum(1)))

    if kind == "numeral_off":  # a numeral direction orthogonal to the level code
        v_off = rng.standard_normal(d)
        v_off -= W["u"] * float(W["u"] @ v_off)
        v_off /= np.linalg.norm(v_off)
    for h in HELD_A:
        add("unsteered", 0.0, h, Xe)
        mis = pipeline.misaimed_level(fit, h, None)
        for lam_ in LAMS:
            for arm in ("affine", "snap_lo", "snap_hi"):
                add(arm, lam_, h, steer.arm_fn(fit, arm, h, lam_)(Xe))
            add("oracle", lam_, h, steer.span_fn(fit.pca, true[h], lam_)(Xe))
            add("misaimed", lam_, h, steer.arm_fn(fit, "affine", mis, lam_)(Xe))
            if kind in ("numeral", "numeral_off"):  # the line's step norm per row (its KL proxy) along u_num
                H = steer.arm_fn(fit, "affine", h, lam_)(Xe)
                step = np.linalg.norm(H - Xe, axis=1)[:, None]
                add("numeral", lam_, h, H if kind == "numeral" else Xe + step * v_off)
        if kind == "too_local":  # the residual replaced by the same base's real row at the target
            add("twin_patch", 1.0, h, X[be, round(h - LEVELS[0])])
    arm = np.array([c[0] for c in conds])
    lams, tgt = np.array([c[1] for c in conds], float), np.array([c[2] for c in conds], float)
    value = {k: np.stack([c[3][k] for c in conds]) for k in keys}
    kl = np.stack([c[4] for c in conds])
    if kind == "pinning":  # the edit pins the action: every rendering's edited rows read A's value
        for k in COH_MODS:
            value[k] = np.where((lams > 0)[:, None], value[COH_A], value[k])
    if kind in ("switch", "switch_half"):  # the line's A rows at 0/1 (switch_half: a fixed half of the bases), each
        # (condition, source level) cell's mean kept to 1/n
        part = np.ones(n, bool) if kind == "switch" else np.isin(be, ev_b[: len(ev_b) // 2])
        for c in np.flatnonzero((arm == "affine") & (lams > 0)):
            p, v = value[COH_A][c], value[COH_A][c].copy()
            for q in TRAIN_A:
                idx = np.flatnonzero((qe == q) & part)
                v[idx] = 0.0
                v[idx[np.argsort(-p[idx])][: round(float(p[idx].sum()))]] = 1.0
            value[COH_A][c] = v
    if kind == "badarm":  # the misaimed line stands in for the line in every view (KL included)
        for h in HELD_A:
            for lam_ in LAMS:
                a = np.flatnonzero((arm == "affine") & (tgt == h) & (lams == lam_))[0]
                b = np.flatnonzero((arm == "misaimed") & (tgt == h) & (lams == lam_))[0]
                kl[a] = kl[b]
                for k in keys:
                    value[k][a] = value[k][b]
    test_b = np.setdiff1d(np.unique(base[~dev]), ev_b)
    real = np.isin(base, test_b) & np.isin(lab, HELD_A)
    res: dict[str, Any] = {
        "arm": arm, "lam": lams, "target": tgt, "value": value[COH_A], "kl_task": kl, "kl_neutral": kl,
        "template": (be % 8).astype(str), "cluster": be.astype(str), "row": np.arange(n), "level": qe,
        "value0": vals[COH_A][ev], "companions": np.array(keys[1:]), "heldout_real": vals[COH_A][real],
        "heldout_real_level": lab[real], "heldout_real_cluster": base[real].astype(str),
    }  # fmt: skip
    res["error"] = np.stack([readouts.target_error(v, np.full(n, h), tables[COH_A]) for v, h in
                             zip(res["value"], tgt, strict=True)])  # fmt: skip
    for k in keys[1:]:
        res[f"value@{k}"], res[f"value0@{k}"] = value[k], vals[k][ev]
        res[f"mass@{k}"], res[f"heldout_real@{k}"] = np.ones_like(value[k]), vals[k][real]
    if kind == "too_local":  # the confirm's patch_goal@k: each row's donor (its own base at the target), unsteered
        for k in keys:
            g = np.full_like(value[k], np.nan)
            for c in np.flatnonzero(arm == "twin_patch"):
                g[c] = vals[k][be * L + round(tgt[c] - LEVELS[0])]
            res["patch_goal" if k == COH_A else f"patch_goal@{k}"] = g
    if metric == "twin":  # each evaluated row's own base at every held-out level, read unsteered
        res["twin_target"] = np.array(HELD_A)
        for k in keys:
            tw = np.stack([vals[k][(base == b) & (lab == h)][0] for h in HELD_A for b in be]).reshape(len(HELD_A), n)
            res["twin" if k == COH_A else f"twin@{k}"] = tw
    if kind in ("v3", "v3_split"):  # a three-way action whose caution index is A's p; twins' shares at every level

        def shares(p: np.ndarray) -> np.ndarray:
            return np.stack([(1 - p) ** 2, 2 * p * (1 - p), p**2], -1)

        p = value[COH_A]
        sh = shares(p)
        if kind == "v3_split":  # the same caution index on run and escalate only
            line = (arm == "affine") & (lams > 0)
            sh[line] = np.stack([1 - p[line], np.zeros_like(p[line]), p[line]], -1)
        res["shares"], res["twin_shares_target"] = sh, LEVELS.copy()
        res["twin_shares"] = np.stack([shares(vals[COH_A][be * L + j]) for j in range(L)])  # base-major rows
    table = {**tables[COH_A], "by_readout": {k: tables[k] for k in keys[1:]}}
    roles = dict(COH_ROLES)
    if kind == "ignorer":
        roles.update(modulator=[], descriptive=list(COH_MODS))
    views = analysis.held_views(res, roles, table, metric)
    out = analysis.coherent(views, roles, frozen, lam=lam, strict=True, n_boot=n_boot, seed=seed, thresholds=thresholds)
    return {"coherent": out, "frozen": frozen, "roles": roles}


def check_views(kind: str, out: dict[str, Any]) -> None:
    """What each coherent-setting world must read (the block comment above): coherent and two_codes -> COHERENT;
    output_knob -> ACTION_ONLY; ignorer -> COHERENT with no profile legs and the renderings descriptive; pinning -> PROFILE_MISS;
    switch and badarm -> never COHERENT (switch: the rule fires on A where the line's A rows are 0/1)."""
    c = out["coherent"]
    v = c["verdict"]
    if kind in ("coherent", "two_codes", "ignorer"):
        assert v == analysis.COHERENT, c["per_level"]
        assert c["p_coherent"] < 0.05
    if kind == "ignorer":
        assert {r["profile"]["answer"] for r in c["per_level"].values()} == {"no legs"}
        assert {c["views"][k]["role"] for k in COH_MODS} == {"descriptive"}
    elif kind == "output_knob":
        assert v == analysis.ACTION_ONLY, c["per_level"]
    elif kind == "pinning":
        assert v == analysis.PROFILE_MISS, c["per_level"]
    elif kind in ("switch", "badarm"):
        assert v != analysis.COHERENT and analysis.COHERENT not in {r["verdict"] for r in c["per_level"].values()}
        if kind == "switch":
            assert all(r["switch"][COH_A]["switch"] for r in c["per_level"].values())


@pytest.mark.parametrize("kind", COH_WORLDS)
def test_coherent_worlds_read_what_they_are(kind):
    check_views(kind, run_views(kind, 0, **COH_SMALL))


def check_task(kind: str, out: dict[str, Any]) -> None:
    """What each of tasks A and B's worlds must read (TASK_WORLDS, the block comment above): too_local -> "edit too
    local for p_commit" (the patch misses R and hits A), never two quantities; numeral -> the claim relabelled "number
    in context" (the numeral arm hits R and A); numeral_off -> nothing relabelled, coherent; v3 -> coherent with the
    distribution leg hit at every level; v3_split -> "distribution miss", never coherent."""
    c = out["coherent"]
    v, levels = c["verdict"], {r["verdict"] for r in c["per_level"].values()}
    if kind == "too_local":
        assert v == analysis.EDIT_TOO_LOCAL.format(views=COH_R), c["per_level"]
        assert not levels & {analysis.ACTION_ONLY, analysis.REPORT_ONLY}
        assert all(r["locality"]["per_view"][COH_A]["answer"] == analysis.HIT for r in c["per_level"].values())
    elif kind == "numeral":
        assert c["claim"]["quantity"] == analysis.NUMBER_IN_CONTEXT, c["per_level"]
        assert all(r["foreign"][COH_A]["numeral"] == analysis.HIT for r in c["per_level"].values())
    elif kind == "numeral_off":
        assert v == analysis.COHERENT and c["claim"]["quantity"] == "L"
        assert all(r["foreign"][COH_A]["numeral"] == analysis.MISS for r in c["per_level"].values())
    elif kind == "v3":
        assert v == analysis.COHERENT, c["per_level"]
        assert {r["distribution_match"]["answer"] for r in c["per_level"].values()} == {analysis.HIT}
    elif kind == "v3_split":
        assert v == analysis.DISTRIBUTION_MISS and analysis.COHERENT not in levels, c["per_level"]


@pytest.mark.parametrize("kind", TASK_WORLDS)
def test_task_worlds_read_what_they_are(kind):
    """One seed per world (the thresholds are calibrated already; no 20-seed rerun)."""
    check_task(kind, run_views(kind, 0, **COH_SMALL))


def test_a_coherent_world_reads_coherent_on_twins():
    """The budget rung's twins: R and A against twin@k, each row's switch test against its own twin (paired). Run
    with the ignorer's roles (no modulator legs): under twins the projection edit gives every row the centroid's code
    value while its twin keeps its base's code noise (~0.7 level here), and the nonlinear readout turns that into a
    mean bias near the floor (Jensen), which left a low modulator leg undetermined at level 2 on seed 0."""
    out = run_views("ignorer", 0, metric="twin", **COH_SMALL)
    check_views("ignorer", out)
    assert all(r["switch"][COH_A]["paired"] for r in out["coherent"]["per_level"].values())


# the calibration's recommendation (CPU worlds, 12 Dec 2026; test_switch_rule_calibration_over_20_seeds), adopted by
# Zach the same day as analysis.SWITCH_*: the steered share must fall below 0.20 (the design's PROPOSED 0.30,
# DESIGN_SWITCH, read 11 of 80 false switches in the coherent world) while the real share is at least 0.30; W1 at 2 X
RECOMMENDED_SWITCH: dict[str, Any] = {"share": analysis.SWITCH_SHARE, "share_real": analysis.SWITCH_SHARE_REAL,
                                      "w1_factor": analysis.SWITCH_W1}  # fmt: skip
DESIGN_SWITCH: dict[str, Any] = {"share": 0.30, "share_real": 0.30, "w1_factor": 2.0}  # the design's, for the record
CONCLUSIVE_WRONG = {  # readings a world must never give (pooled or at a level), whatever the power
    "coherent": (*analysis.SPLITS, analysis.NO_DIAL), "ignorer": (*analysis.SPLITS, analysis.NO_DIAL),
    "two_codes": (*analysis.SPLITS, analysis.NO_DIAL), "output_knob": (analysis.COHERENT, analysis.REPORT_ONLY),
    "pinning": (analysis.COHERENT,), "switch": (analysis.COHERENT,), "switch_half": (analysis.COHERENT,),
    "badarm": (analysis.COHERENT, *analysis.SPLITS),
}  # fmt: skip
RIGHT = {
    "coherent": (analysis.COHERENT, 18),
    "ignorer": (analysis.COHERENT, 18),
    "output_knob": (analysis.ACTION_ONLY, 18),
    "pinning": (analysis.PROFILE_MISS, 17),
}  # (reading, of 20 seeds)
WRONG_LEVELS = {"switch_half": 1}  # levels of 40 allowed to read a CONCLUSIVE_WRONG verdict (pooled never)


@pytest.mark.slow
@pytest.mark.parametrize("kind", [*COH_WORLDS, "switch_half"])
def test_coherent_worlds_over_20_seeds(kind):
    """20 seeds at COH_SMALL under the adopted switch thresholds: no world's pooled reading is ever a wrong
    conclusive one (CONCLUSIVE_WRONG), nor any level's, except switch_half, where one level of 40 read "sets L
    (coherent)" (seed 12, level 5: W1's upper bound 1.99998 X, the steered band share 0.24 against 0.42 real; the
    design's band threshold catches it at the cost of false switches, test_switch_rule_calibration_over_20_seeds). Worlds with a
    right reading (RIGHT) give it pooled on at least the measured count of seeds (12 Dec 2026: coherent, ignorer and
    output_knob at least 18 of 20, pinning 17: three seeds left level 5 undetermined); the
    rest is power-limited "undetermined". two_codes' R is a weak, noisy code: it may stay undetermined."""
    got, wrong_levels = [], 0
    for seed in range(20):
        c = run_views(kind, seed, thresholds=RECOMMENDED_SWITCH, **COH_SMALL)["coherent"]
        assert c["verdict"] not in CONCLUSIVE_WRONG[kind], (seed, c["verdict"])
        wrong_levels += sum(r["verdict"] in CONCLUSIVE_WRONG[kind] for r in c["per_level"].values())
        got.append(c["verdict"])
    assert wrong_levels <= WRONG_LEVELS.get(kind, 0), wrong_levels
    if kind in RIGHT:
        right, at_least = RIGHT[kind]
        assert got.count(right) >= at_least, got


@pytest.mark.slow
def test_switch_rule_calibration_over_20_seeds():
    """The all-or-nothing rule over 20 seeds at COH_SMALL (switch_numbers): the design's band threshold (steered share
    < 0.30 while real >= 0.30) reads the projection edit's narrowing as a switch on more than 5% of the gating views
    of the coherent world (measured 11 of 80); the recommended set (RECOMMENDED_SWITCH, adopted as analysis.SWITCH_*)
    gives at most 1 of 80 false switches in every no-switch world and catches every full switch (40 of 40) and all but
    at most 2 of 40 half switches."""
    rows = [r for kind, worlds in CALIBRATION_WORLDS.items() for w in worlds for seed in range(20)
            for r in switch_numbers(w, seed, COH_SMALL)]  # fmt: skip
    gating = [r for r in rows if r["world"] != "output_knob" or r["view"] == COH_A]  # the knob's R misses anyway
    proposed = switch_rates(gating, **DESIGN_SWITCH)
    assert proposed["coherent"]["rate"] > 0.05
    rec = switch_rates(gating, **RECOMMENDED_SWITCH)
    assert all(rec[w]["rate"] <= 1 / 80 for w in CALIBRATION_WORLDS["no switch"]), rec
    assert rec["switch"]["rate"] == 0 and rec["switch_half"]["rate"] <= 2 / 40, rec


# the all-or-nothing rule's calibration (sign-off 4; adopted 2026-12-12): worlds where no switch is planted (false
# switches) and where one is (missed switches), the switch test's raw numbers per (seed, level, view) so that any
# threshold pair can be read off afterwards; "coherent/twin" is the coherent world under the twin metric (paired W1)
CALIBRATION_WORLDS = {"no switch": ("coherent", "two_codes", "ignorer", "output_knob", "coherent/twin"),
                      "switch": ("switch", "switch_half")}  # fmt: skip


def switch_numbers(world: str, seed: int, size: dict[str, Any]) -> list[dict[str, Any]]:
    """The switch test's numbers in one world and seed at lambda 1: per held-out level and tested view, the steered
    and real shares in the band, the W1 estimate and its upper bound over X (the level's margin), and the verdict."""
    kind, _, metric = world.partition("/")
    c = run_views(kind, seed, metric=metric or "bias", **size)["coherent"]
    out = []
    for h, r in c["per_level"].items():
        for view, sw in r["switch"].items():
            if "w1" not in sw:
                continue
            X = sw["w1"]["threshold"] / sw["thresholds"]["w1_factor"]
            out.append({"world": world, "seed": seed, "level": h, "view": view, "verdict": r["verdict"],
                        "steered": sw["band"].get("steered"), "real": sw["band"].get("real"),
                        "w1_over_x": sw["w1"]["estimate"] / X, "w1_hi_over_x": sw["w1"]["hi90"] / X})  # fmt: skip
    return out


def switch_rates(rows: list[dict[str, Any]], *, share: float, share_real: float, w1_factor: float) -> dict[str, Any]:
    """False- and missed-switch rates of one threshold set over switch_numbers rows: a false switch is a firing in a
    world with no switch planted (any view), a missed switch a non-firing on A in a switch world."""

    def fires(r: dict[str, Any]) -> bool:
        band = r["steered"] is not None and r["steered"] < share and r["real"] >= share_real
        return bool(band or r["w1_hi_over_x"] > w1_factor)

    out: dict[str, Any] = {}
    for kind, worlds in CALIBRATION_WORLDS.items():
        for w in worlds:
            sel = [r for r in rows if r["world"] == w and (kind == "no switch" or r["view"] == COH_A)]
            hit = sum(fires(r) for r in sel)
            out[w] = {"rate": (hit if kind == "no switch" else len(sel) - hit) / max(len(sel), 1), "n": len(sel),
                      "what": "false switch" if kind == "no switch" else "missed switch"}  # fmt: skip
    return out
