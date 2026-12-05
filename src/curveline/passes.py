"""Model passes, all through hooks.forward: reads, readouts and KL per row; every arm x lambda x target on the same
rows, hook, layer and positions (steer_eval); off-line patches on top of the one-direction edit against norm-matched
random directions (patching); Spokes-style discreteness along the curve (discreteness).

An edit per row (`fn_of(i)`) is an EditFn, applied at `layer` from the row's read position on, or a Scope: fns at
several layers, from `back` tokens before the read position (or at an absolute position `at`), for `span` positions
(None: every later one). Rows sharing one EditFn / Scope object share one hooks.Edit."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from curveline import hooks, readouts, steer
from curveline.analysis import LAMBDA_ARMS, PARTS, bracket, mean_ci
from curveline.prompts import Row, levels_of
from curveline.readouts import Readout

EditFn = Callable[[Any], Any]


@dataclass(frozen=True, eq=False)
class Scope:
    """A row's edit beyond (one layer, read position on): `fns` = ((layer, fn), ...) applied from `back` tokens before
    the row's read position, or from the absolute position `at` (negative = from the prompt's end) when set, for `span`
    positions (None: every later position too)."""

    fns: tuple[tuple[int, EditFn], ...]
    back: int = 0
    span: int | None = None
    at: int | None = None


def _groups(objs: Sequence[Any]) -> list[list[int]]:
    """Indices grouped by object identity (None skipped), in first-seen order."""
    out: dict[int, list[int]] = {}
    for i, o in enumerate(objs):
        if o is not None:
            out.setdefault(id(o), []).append(i)
    return list(out.values())


def _edits(layer: int, fns: Sequence[EditFn | Scope | None], rows: Sequence[Row]) -> list[hooks.Edit]:
    """One Edit per distinct fn (or per layer of a distinct Scope) over the rows that use it, each from its row's read
    position on (a Scope: from `back` tokens earlier, or from its absolute `at`, for its `span`)."""
    start = torch.tensor([r.read_at for r in rows])
    out = []
    for js in _groups(fns):
        fn = fns[js[0]]
        assert fn is not None
        sel = torch.tensor(js)
        if isinstance(fn, Scope):
            first = torch.full_like(start, fn.at) if fn.at is not None else start - fn.back
            out += [hooks.Edit(lay, f, rows=sel, start=first, span=fn.span) for lay, f in fn.fns]
        else:
            out.append(hooks.Edit(layer, fn, rows=sel, start=start))
    return out


def _pad_id(tok: Any) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def _second_pass(ro: Readout) -> bool:
    """Readouts next_probs completes with a second forward: two-digit answers, and a tool's name after the call."""
    return (ro.max_n is not None and ro.max_n > 9) or ro.follow is not None


def _values(logits: torch.Tensor, ros: Sequence[Readout]) -> np.ndarray:
    """Readout value of each row from its next-token logits (second-pass readouts are left nan for next_probs)."""
    p = logits.softmax(-1)
    out = np.full(len(ros), math.nan)
    for idx in _groups(ros):
        ro = ros[idx[0]]
        if _second_pass(ro):
            continue
        probs = np.stack([p[idx][:, sorted(set(ids))].sum(-1).double().numpy() for ids in ro.candidates.values()], -1)
        out[idx] = ro.value(probs)
    return out


def measure(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    *,
    ros: Sequence[Readout] | None = None,
    layer: int = 0,
    fn_of: Callable[[int], EditFn | Scope | None] | None = None,
    clean: torch.Tensor | None = None,
    read_layers: Sequence[int] = (),
    keep: bool = False,
    bs: int = 8,
) -> dict[str, Any]:
    """One pass over rows with edit fn_of(i) at `layer` (None: unsteered): readout values, KL(steered || clean) at the
    last position (with clean log-probs [n, V]), fp32 reads at each row's read position, and the log-probs (keep).
    Rows are batched in length order (less padding); every output is in the rows' own order."""
    n = len(rows)
    value = np.full(n, math.nan) if ros is not None else None
    kl = np.zeros(n) if clean is not None else None
    acts: dict[int, np.ndarray] = {}
    lp_all: torch.Tensor | None = None
    order = np.argsort([len(r.ids) for r in rows], kind="stable")
    for c in range(0, n, bs):
        at = order[c : c + bs]
        chunk = [rows[i] for i in at]
        ids, mask = hooks.pad_left([r.ids for r in chunk], _pad_id(tok))
        edits = _edits(layer, [fn_of(int(i)) for i in at], chunk) if fn_of else []
        read_pos = torch.tensor([[r.read_at] for r in chunk]) if read_layers else None
        out = hooks.forward(model, ids, mask, read_layers=read_layers, read_pos=read_pos, edits=edits)
        lp = out.logits.log_softmax(-1)
        if value is not None and ros is not None:
            value[at] = _values(out.logits, [ros[i] for i in at])
        if kl is not None and clean is not None:
            kl[at] = (lp.exp() * (lp - clean[torch.as_tensor(at)])).sum(-1).clamp_min(0).double().numpy()
        for layer_, a in out.acts.items():
            acts.setdefault(layer_, np.zeros((n, a.shape[-1]), np.float32))[at] = a[:, 0].numpy()
        if keep:
            lp_all = torch.empty((n, lp.shape[-1])) if lp_all is None else lp_all
            lp_all[torch.as_tensor(at)] = lp
    if value is not None and ros is not None:
        for idx in _groups([ro if _second_pass(ro) else None for ro in ros]):
            sub = [rows[i] for i in idx]

            def chunk_edits(local: torch.Tensor, idx: list[int] = idx, sub: list[Row] = sub) -> list[hooks.Edit]:
                fns = [fn_of(idx[j]) if fn_of else None for j in local.tolist()]
                return _edits(layer, fns, [sub[j] for j in local.tolist()])

            probs = readouts.next_probs(model, tok, [r.ids for r in sub], ros[idx[0]], edits=chunk_edits, bs=bs)
            value[idx] = ros[idx[0]].value(probs)
    return {"value": value, "kl": kl, "acts": acts, "lp": lp_all}


def self_test(model: Any, tok: Any, rows: Sequence[Row], layer: int) -> dict[str, Any]:
    """hooks.self_test on the first rows (identity edit bit-identical, injection read back); raises if it fails."""
    ids, mask = hooks.pad_left([r.ids for r in rows[:4]], _pad_id(tok))
    out = hooks.self_test(model, ids, mask, layer)
    if not out["passed"]:
        raise RuntimeError(f"hook self-test failed: {out}")
    return out


def harvest(
    model: Any, tok: Any, rows: Sequence[Row], layers: Sequence[int], ros: dict[str, list[Readout]], bs: int = 8
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    """fp32 block outputs at each row's read position ({layer: [n, d]}) and its unsteered readout values per name."""
    names = list(ros)
    first = measure(model, tok, rows, ros=ros[names[0]] if names else None, read_layers=layers, bs=bs)
    values = {names[0]: first["value"]} if names else {}
    for name in names[1:]:
        values[name] = measure(model, tok, rows, ros=ros[name], bs=bs)["value"]
    return first["acts"], values


def calibrate(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    clean: torch.Tensor,
    fn_at: Callable[[float], EditFn],
    lams: Sequence[float],
    budgets: Sequence[float],
    *,
    layer: int,
    bs: int = 8,
) -> list[float]:
    """The lambdas of `lams` worth running in full for an edit family: by its mean KL on a few rows (clean: their
    log-probs), the two that bracket each budget plus one more on each side, so the budget stays bracketed when the
    full rows' KL differs a little (the smallest two below the grid, the largest two above it)."""
    kl = []
    for lam in lams:
        fn = fn_at(lam)
        r = measure(model, tok, rows, layer=layer, fn_of=lambda i, fn=fn: fn, clean=clean, bs=bs)
        kl.append(float(np.mean(r["kl"])))
    keep: set[int] = set()
    for b in budgets:
        _, lo, hi, _ = bracket(kl, b)
        lo, hi = max(lo, 0), max(hi, 0)  # unreached: lo = hi = -1
        keep |= set(range(max(0, lo - 1), min(len(lams), hi + 2)))
    return [lams[i] for i in sorted(keep)]


def steer_eval(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    neutral: Sequence[Row],
    targets: Sequence[float],
    arms: Sequence[str],
    lams: Sequence[float],
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    prompt_rows: dict[float, list[Row]] | None = None,
    neutral_prompt_rows: dict[float, list[Row]] | None = None,
    extra: dict[str, Callable[[float, float], Any]] | None = None,
    snap: dict[float, str] | None = None,
    random_dirs: int = 1,
    budgets: Sequence[float] = (),
    anchor_targets: Sequence[float] = (),
    calib_rows: int = 16,
    axis: str = "task",
    qa: Sequence[Row] = (),
    qa_gold: Sequence[set[int]] = (),
    seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:
    """Every arm x lambda x target level on the same rows through the same hook, layer and positions. Returns arrays
    over conditions C (arm, lam, target) and rows n: value [C, n], error [C, n], kl_task [C, n], kl_neutral [C, m]
    (m neutral rows), acc_qa [C, k] (top-1 correct on k held-out QA rows, edited at their last token like the neutral
    rows; nan for prompting), plus the rows' own level, template and id. "unsteered" is lam 0 at each target; the
    LAMBDA_ARMS are steer.arm_fn ("snap" runs as the neighbour `snap` names per target, chosen on dev rows by the
    pick, else as both PARTS snap_lo and snap_hi); `extra` arms are (target, lam) -> an edit (EditFn or Scope) or a
    dict {row level: edit, "other": edit for the neutral and QA rows} (pipeline.extra_arms: oracle, oracle_shift,
    curve_shuffled, the scope variants). "random" runs as random_0 .. random_{random_dirs - 1} (seeds seed + k; analysis
    takes the median), each direction at each target only at the lambdas `calibrate` keeps for `budgets` plus the
    anchor (the prompting arm's mean KL on the `axis` rows at `anchor_targets`) on `calib_rows` rows of the `axis`
    (every lambda when no budget is given)."""
    n = len(rows)
    clean = measure(model, tok, rows, ros=ros, keep=True, bs=bs)
    clean_n = measure(model, tok, neutral, keep=True, bs=bs)["lp"]
    src = levels_of(rows)
    extra = extra or {}
    out: dict[str, list] = {
        k: [] for k in ("arm", "lam", "target", "value", "error", "kl_task", "kl_neutral", "acc_qa")
    }

    def correct(lp: Any) -> np.ndarray:
        return np.array([float(int(lp[i].argmax()) in qa_gold[i]) for i in range(len(qa))])

    acc0 = correct(measure(model, tok, qa, keep=True, bs=bs)["lp"]) if qa else np.zeros(0)

    def add(arm: str, lam: float, h: float, value: np.ndarray, kl_task: np.ndarray, kl_n: np.ndarray, acc: np.ndarray):
        err = readouts.target_error(value, np.full(n, h), table, by, period=period)
        for k, v in zip(out, (arm, lam, h, value, err, kl_task, kl_n, acc), strict=True):
            out[k].append(v)

    def run(fn_of: Callable[[int], Any], other_fn: Any) -> tuple[np.ndarray, ...]:
        r = measure(model, tok, rows, ros=ros, layer=layer, fn_of=fn_of, clean=clean["lp"], bs=bs)
        kn = measure(model, tok, neutral, layer=layer, fn_of=lambda i: other_fn, clean=clean_n, bs=bs)["kl"]
        acc = np.zeros(0)
        if qa:
            acc = correct(measure(model, tok, qa, layer=layer, fn_of=lambda i: other_fn, keep=True, bs=bs)["lp"])
        return r["value"], r["kl"], kn, acc

    def lam_arm(name: str, fn_at: Callable[[float], Any], h: float) -> None:
        for lam in lams:
            fn = fn_at(lam)
            if isinstance(fn, dict):  # one edit per row level, "other" for the neutral and QA rows
                add(name, lam, h, *run(lambda i, fn=fn: fn[float(src[i])], fn["other"]))
            else:
                add(name, lam, h, *run(lambda i, fn=fn: fn, fn))

    zeros_n, zeros_m = np.zeros(n), np.zeros(len(neutral))
    prompt_kl: dict[float, float] = {}
    for h in targets:
        add("unsteered", 0.0, h, clean["value"], zeros_n, zeros_m, acc0)
        for arm in arms:
            if arm in extra:
                lam_arm(arm, lambda lam, f=extra[arm], h=h: f(h, lam), h)
            elif arm in LAMBDA_ARMS and arm != "random":
                chosen = (snap or {}).get(h) if arm == "snap" else None  # the dev rows' neighbour, run as "snap"
                for part in [chosen] if chosen else PARTS.get(arm, (arm,)):
                    lam_arm(arm if chosen else part, lambda lam, a=part, h=h: steer.arm_fn(fit, a, h, lam, rng=seed), h)
            elif arm == "prompting" and prompt_rows is not None and h in prompt_rows:
                p = measure(model, tok, prompt_rows[h], ros=ros, clean=clean["lp"], bs=bs)
                kn = np.full(len(neutral), math.nan)  # no neutral rows carry this prompt: its KL there is unknown
                if neutral_prompt_rows is not None and h in neutral_prompt_rows:
                    kn = measure(model, tok, neutral_prompt_rows[h], clean=clean_n, bs=bs)["kl"]
                kl_axis = kn if axis == "neutral" else p["kl"]
                if np.isfinite(kl_axis).any():
                    prompt_kl[h] = float(np.nanmean(kl_axis))
                add(arm, math.nan, h, p["value"], p["kl"], kn, np.full(len(qa), math.nan))
    if "random" in arms:
        anchor = [prompt_kl[h] for h in anchor_targets if h in prompt_kl]
        goal = [*budgets, *([float(np.mean(anchor))] if anchor else [])]
        cal = np.unique(np.linspace(0, (len(neutral) if axis == "neutral" else n) - 1, calib_rows).astype(int))
        cal_rows = [(neutral if axis == "neutral" else rows)[i] for i in cal]
        cal_clean = (clean_n if axis == "neutral" else clean["lp"])[torch.as_tensor(cal)]
        for h in targets:
            for k in range(random_dirs):

                def fn_at(lam: float, k: int = k, h: float = h) -> EditFn:
                    return steer.arm_fn(fit, "random", h, lam, rng=seed + k)

                use = (
                    calibrate(model, tok, cal_rows, cal_clean, fn_at, lams, goal, layer=layer, bs=bs) if goal else lams
                )
                for lam in use:
                    fn = fn_at(lam)
                    add(f"random_{k}", lam, h, *run(lambda i, fn=fn: fn, fn))
    res: dict[str, Any] = {k: np.array(v) for k, v in out.items()}
    res.update(
        level=src,
        template=np.array([r.template for r in rows]),
        row=np.array([r.id for r in rows]),
        value0=clean["value"],
        layer=layer,
        qa_row=np.array([r.id for r in qa]),
    )
    if by is not None:
        res["by"] = np.asarray(by)
    return res


def patching(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    targets: Sequence[float],
    target_acts: dict[float, np.ndarray],
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    floor: float,
    n_random: int = 3,
    seed: int = 0,
    n_boot: int = 10_000,
    bs: int = 8,
    clusters: np.ndarray | None = None,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """Is the off-line part the reason (Method tab, measurement 3)? Sufficiency, on every row and target: the
    one-direction edit to the target (affine, lam 1) plus a swap of the off-line coordinates (steer.offline_basis) to
    those of the real target-level mean (target_acts), against the one-direction edit alone; effect = error(affine) -
    error(affine + swap), positive = the off-line part moves behaviour toward the target beyond what the line does.
    Control: the same affine edit plus a step of the same size per row along a random direction off the curve's and the
    centroids' span (steer.matched_fn, n_random seeds), inside and outside the top activation PCs. Necessity, on every
    row at its own level: the off-line coordinates set to the training mean, effect = error after - before, against
    the same norm-matched random steps. beyond_random: both sufficiency offline-minus-random lower 95% bounds exceed
    `floor` (readout units; params.patch_floor), never merely 0. CIs: bootstrap over `clusters` (default the rows'
    templates) within `strata`, small-G t check (mean_ci). "line" = unsteered error minus affine's (context)."""
    off = steer.offline_basis(fit)
    if len(off) == 0:
        return {"skipped": "the curve's span has no off-line direction (k = 1)", "floor": floor, "beyond_random": False}
    src = levels_of(rows)
    tmpl = np.array([r.template for r in rows]) if clusters is None else np.asarray(clusters)
    v0 = measure(model, tok, rows, ros=ros, bs=bs)["value"]

    def err(v: np.ndarray, lv: np.ndarray) -> np.ndarray:
        return readouts.target_error(v, lv, table, by, period=period)

    def run(fn: EditFn) -> np.ndarray:
        return measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i: fn, bs=bs)["value"]

    dirs: dict[str, list[np.ndarray]] = {}
    for where in ("inside", "outside"):
        try:
            dirs[where] = [steer.random_direction(fit, seed + 1 + s, where) for s in range(n_random)]
        except ValueError:  # no room for a random direction there (tiny d)
            dirs[where] = []

    def randoms(base: EditFn | None, point: np.ndarray, where: str, lv: np.ndarray) -> np.ndarray:
        fns = [steer.matched_fn(off, point, d) for d in dirs[where]]
        if not fns:
            return np.full(len(rows), math.nan)
        return np.mean([err(run(f if base is None else steer.compose(base, f)), lv) for f in fns], 0)

    suff: dict[str, list[np.ndarray]] = {"line": [], "offline": [], "random_inside": [], "random_outside": []}
    for h in targets:
        lv = np.full(len(rows), h)
        line, t = steer.arm_fn(fit, "affine", h, 1.0), np.asarray(target_acts[h], float)
        e_line = err(run(line), lv)
        suff["line"].append(err(v0, lv) - e_line)
        suff["offline"].append(e_line - err(run(steer.compose(line, steer.span_fn(off, t, 1.0))), lv))
        for where in ("inside", "outside"):
            suff[f"random_{where}"].append(e_line - randoms(line, t, where, lv))
    e_own = err(v0, src)
    nec = {"offline": err(run(steer.span_fn(off, fit.mean, 1.0)), src) - e_own}
    for where in ("inside", "outside"):
        nec[f"random_{where}"] = randoms(None, fit.mean, where, src) - e_own
    T = len(targets)
    st = None if strata is None else np.asarray(strata)
    out: dict[str, Any] = {
        "dim": len(off),
        "n_random": n_random,
        "n_rows": len(rows),
        "floor": floor,
        "control": "norm-matched random directions off the span",
        "sufficiency": {},
        "necessity": {},
    }
    for kind, d, cl, sa in (
        ("sufficiency", {k: np.concatenate(v) for k, v in suff.items()}, np.tile(tmpl, T), None if st is None else np.tile(st, T)),
        ("necessity", nec, tmpl, st),
    ):  # fmt: skip
        for name, v in d.items():
            out[kind][name] = mean_ci(v, cl, strata=sa, n_boot=n_boot, seed=seed)
        for where in ("inside", "outside"):
            diff = d["offline"] - d[f"random_{where}"]
            if np.isfinite(diff).sum() >= 2:
                out[kind][f"offline_minus_random_{where}"] = mean_ci(diff, cl, strata=sa, n_boot=n_boot, seed=seed)
    diffs = [out["sufficiency"].get(f"offline_minus_random_{w}") for w in ("inside", "outside")]
    out["beyond_random"] = all(d is not None and d["lo"] is not None and d["lo"] > floor for d in diffs)
    return out


def _concepts(lp: torch.Tensor, ros: Sequence[Readout]) -> np.ndarray:
    """Per row, the readout's label probabilities plus "other" (1 - their sum) from next-token log-probs [n, V]: the
    concept distribution Spokes' Hellinger distance is taken over (first token only for second-pass readouts)."""
    p = lp.exp().double()
    out = []
    for i, ro in enumerate(ros):
        q = [float(p[i, sorted(set(ids))].sum()) for ids in ro.candidates.values()]
        out.append([*q, max(0.0, 1.0 - sum(q))])
    width = max(len(r) for r in out)
    return np.array([r + [0.0] * (width - len(r)) for r in out])


def hellinger(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hellinger distance per row between distributions [n, k]."""
    return np.sqrt(np.clip(1 - np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None)).sum(-1), 0, None))


def arc_grid(fit: steer.Fit, per_step: int, fine: int = 2000) -> dict[str, np.ndarray]:
    """The curve arm's path over the training range sampled uniformly in arc length (Spokes): level values `t` of
    per_step x (L - 1) + 1 points, their arc length `s` (activation-space distance along the path, span coordinates)
    and the knots' (training levels') arc lengths."""
    lv = fit.levels
    tt = np.linspace(lv[0], lv[-1], fine)
    c = np.stack([steer.target(fit, "curve", t) for t in tt]) @ fit.pca.T
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    grid_s = np.linspace(0, s[-1], per_step * (len(lv) - 1) + 1)
    return {"t": np.interp(grid_s, s, tt), "s": grid_s, "knots": np.interp(lv, tt, s)}


def discreteness_verdict(
    sens: np.ndarray, rand: np.ndarray, mid_s: np.ndarray, knots: np.ndarray, spread: float
) -> dict:
    """Pre-registered criterion (Spokes, not a Ring): "discrete-like" iff (1) a local minimum of the tangential
    sensitivity lies within a quarter of the local knot spacing of >= 75% of the interior knots, (2) its max/min ratio
    is >= 2 and >= 2x that of the random-orthogonal control, and (3) real rows sit near their knots (median within-level
    RMS offset along the path < half the neighbour spacing); else "continuous-like"."""
    interior = knots[1:-1]
    gap = np.diff(knots)
    mins = [i for i in range(1, len(sens) - 1) if sens[i] <= sens[i - 1] and sens[i] <= sens[i + 1]]
    near = [any(abs(mid_s[i] - k) <= 0.25 * min(gap[j], gap[j + 1]) for i in mins) for j, k in enumerate(interior)]
    share = float(np.mean(near)) if near else math.nan
    ratio = float(np.max(sens) / max(float(np.min(sens)), 1e-12))
    rratio = float(np.nanmax(rand) / max(float(np.nanmin(rand)), 1e-12)) if np.isfinite(rand).any() else math.nan
    ok = (share >= 0.75) and ratio >= 2 and (not math.isfinite(rratio) or ratio >= 2 * rratio) and spread < 0.5
    return {"minima_at_knots": share, "contrast": ratio, "random_contrast": rratio, "occupancy_rms": spread,
            "verdict": "discrete-like" if ok else "continuous-like"}  # fmt: skip


def discreteness(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    acts: np.ndarray,
    levels: np.ndarray,
    per_step: int = 4,
    n_random: int = 1,
    seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:
    """Spokes-style discreteness test (Gupta et al.) on DEV rows, in the model's own dtype. The curve arm's path is
    sampled uniformly in arc length (arc_grid); at each point every row's span coordinates are set to the path's (span
    form: the rest of the row kept, never a whole-state replacement). Sensitivity = Hellinger distance between the
    readout's concept distributions (labels + "other") at neighbouring points, per unit arc length, averaged over
    rows; control = the same step along random unit directions orthogonal to the span. Occupancy: real rows (`acts`
    at `levels`) projected to the nearest path point; their RMS offset along the path from their level's knot, in
    units of the neighbour spacing. `step_over_rounding`: the path step against the dtype's rounding of the state
    (< 4 flags a step the cast to bf16/fp16 may swamp). discreteness_verdict applies the criterion."""
    g = arc_grid(fit, per_step)
    pts = np.stack([steer.target(fit, "curve", t) for t in g["t"]])
    ds = float(g["s"][1] - g["s"][0])
    rng = np.random.default_rng(seed)
    span = np.linalg.qr(fit.pca.T)[0].T

    def concepts(fn: EditFn) -> np.ndarray:
        lp = measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i: fn, keep=True, bs=bs)["lp"]
        assert lp is not None
        return _concepts(lp, ros)

    on_path = [concepts(steer.span_fn(fit.pca, p, 1.0)) for p in pts]
    sens = np.array([float(hellinger(a, b).mean()) / ds for a, b in itertools.pairwise(on_path)])
    rand = []
    for j, p in enumerate(pts[:-1]):
        vals = []
        for _ in range(n_random):
            w = rng.standard_normal(len(fit.mean))
            w -= (w @ span.T) @ span
            w /= np.linalg.norm(w)
            q = concepts(steer.compose(steer.span_fn(fit.pca, p, 1.0), steer.add_fn(w, ds)))
            vals.append(float(hellinger(on_path[j], q).mean()) / ds)
        rand.append(float(np.mean(vals)) if vals else math.nan)
    fine = arc_grid(fit, 50)
    path = (np.stack([steer.target(fit, "curve", t) for t in fine["t"]]) - fit.mean) @ fit.pca.T
    coords = (np.asarray(acts, float) - fit.mean) @ fit.pca.T
    pos = fine["s"][np.argmin(((coords[:, None, :] - path[None, :, :]) ** 2).sum(-1), 1)]
    gap = np.diff(g["knots"])
    spacing = np.array([np.mean([gap[max(j - 1, 0)], gap[min(j, len(gap) - 1)]]) for j in range(len(g["knots"]))])
    lv = np.asarray(levels, float)
    rms = {
        float(x): float(np.sqrt(np.mean((pos[lv == x] - g["knots"][j]) ** 2)) / spacing[j])
        for j, x in enumerate(fit.levels)
        if np.any(lv == x)
    }
    dtype = next(model.parameters()).dtype
    eps = {torch.bfloat16: 2.0**-9, torch.float16: 2.0**-12}.get(dtype, 2.0**-25)
    rounding = float(np.median(np.linalg.norm(np.asarray(acts, float), axis=1))) * eps
    mid = (g["s"][1:] + g["s"][:-1]) / 2
    spread = float(np.median(list(rms.values()))) if rms else math.nan
    return {
        "t": g["t"].tolist(),
        "s": g["s"].tolist(),
        "knots": g["knots"].tolist(),
        "sensitivity": sens.tolist(),
        "random": rand,
        "occupancy_rms": rms,
        "occupancy_hist": np.histogram(pos, bins=g["s"])[0].tolist(),
        "step": ds,
        "step_over_rounding": ds / rounding if rounding > 0 else math.inf,
        "n_rows": len(rows),
        "n_occupancy": len(coords),
        "dtype": str(dtype),
        **discreteness_verdict(sens, np.array(rand, float), mid, g["knots"], spread),
    }


def sample_completions(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    *,
    layer: int,
    fn: EditFn | None,
    n: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    seed: int = 0,
    bs: int = 8,
) -> list[list[str]]:
    """n sampled completions per row with edit `fn` at `layer` from each row's read position on, generated tokens
    included (None: unsteered): the sampled check of a first-token proxy readout (A7)."""
    from curveline import generate

    def edits_for(chunk: torch.Tensor) -> list[hooks.Edit]:
        if fn is None:
            return []
        return [hooks.Edit(layer, fn, start=torch.tensor([rows[int(i)].read_at for i in chunk]))]

    return generate.generate(model, tok, [list(r.ids) for r in rows], max_new_tokens=max_new_tokens,
                             temperature=temperature, n=n, seed=seed, edits_for=edits_for, bs=bs)  # fmt: skip
