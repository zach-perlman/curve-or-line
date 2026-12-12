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
